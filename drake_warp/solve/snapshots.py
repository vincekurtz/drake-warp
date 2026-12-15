"""Copy contiguous timestep snapshots together on CUDA.

A snapshot copies an array's live extent, not necessarily all of it. An
extent is either the whole array, a static prefix, a prefix counted on the
device, or, for a 2D array, a per-row prefix counted on the device (one int32
count per row). Bytes past the extent are left unset; the reverse kernels
that read a snapshot read only within it.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})

# Pass descriptors by value: CUDA graph replay then needs no host-to-device
# upload. One launch copies up to _BATCH arrays. A row-limited array gets one
# block per row; any other array gets one block per _BLOCK_BYTES of its
# capacity, at most _MAX_FLAT_BLOCKS, and strides over the rest.
_BATCH = 64
_LANES = 128
_BLOCK_BYTES = 8192
_MAX_FLAT_BLOCKS = 256
_Addresses = wp.types.vector(length=_BATCH, dtype=wp.uint64)
_Ints = wp.types.vector(length=_BATCH, dtype=wp.int32)


@wp.func_native("""
    auto src = reinterpret_cast<const unsigned char*>(source);
    auto dst = reinterpret_cast<unsigned char*>(dest);
    if ((((source + begin) | (dest + begin) | (end - begin)) & 3) == 0) {
        auto words = reinterpret_cast<const unsigned int*>(src + begin);
        auto out = reinterpret_cast<unsigned int*>(dst + begin);
        for (int i = lane; i < (end - begin) / 4; i += stride)
            out[i] = words[i];
    } else {
        for (int i = begin + lane; i < end; i += stride)
            dst[i] = src[i];
    }
""")
def _copy_range(
    source: wp.uint64,
    dest: wp.uint64,
    begin: int,
    end: int,
    lane: int,
    stride: int,
): ...


@wp.func_native("return reinterpret_cast<const int*>(address)[index];")
def _load_count(address: wp.uint64, index: int) -> int: ...


@wp.kernel(enable_backward=False)
def _copy_snapshots(
    sources: _Addresses,
    dests: _Addresses,
    counts: _Addresses,
    rows: _Ints,
    row_bytes: _Ints,
    limit_bytes: _Ints,
    elem_bytes: _Ints,
    first_block: _Ints,
    blocks: _Ints,
    num: int,
):
    """Thread (block, lane): copy part of one array's extent.

    Array a owns blocks `first_block[a] ... + blocks[a]`. Row r of a
    row-limited array (rows[a] > 1) copies min(`limit_bytes`,
    counts[r]·`elem_bytes`) bytes at r·`row_bytes`; any other array copies
    min(`limit_bytes`, counts[0]·`elem_bytes`) bytes from its start, where a
    zero `counts` address means no count.
    """
    block, lane = wp.tid()
    a = int(0)
    for k in range(1, num):
        if first_block[k] <= block:
            a = k
    local = block - first_block[a]
    if local >= blocks[a]:
        return
    n = limit_bytes[a]
    if rows[a] > 1:
        if counts[a] != wp.uint64(0):
            c = wp.max(_load_count(counts[a], local), 0)
            n = wp.min(n, c * elem_bytes[a])
        begin = local * row_bytes[a]
        _copy_range(sources[a], dests[a], begin, begin + n, lane, _LANES)
    else:
        if counts[a] != wp.uint64(0):
            c = wp.max(_load_count(counts[a], 0), 0)
            n = wp.min(n, c * elem_bytes[a])
        _copy_range(
            sources[a],
            dests[a],
            0,
            n,
            local * _LANES + lane,
            blocks[a] * _LANES,
        )


class Extent:
    """The part of an array a snapshot must copy.

    Args:
        counts: Optional int32 device array of live element counts: one per
            row for a row-limited 2D array, else its first entry limits a
            flat prefix.
        length: Optional static limit on live elements per row (2D) or in
            total (flat).
        per_row: Whether `counts` holds one count per row of a 2D array.
    """

    def __init__(self, counts=None, length=None, per_row=False):
        self.counts = counts
        self.length = length
        self.per_row = per_row


def flush_snapshots(pairs):
    """Submit the pending (source, destination, extent) copies and clear them.

    `extent` is an `Extent` or None for the whole array.
    """
    for start in range(0, len(pairs), _BATCH):
        group = pairs[start : start + _BATCH]
        fields = [_Addresses() for _ in range(3)] + [_Ints() for _ in range(6)]
        (
            sources,
            dests,
            counts,
            rows,
            row_bytes,
            limits,
            elems,
            first,
            blocks,
        ) = fields
        total = 0
        for i, (src, dst, extent) in enumerate(group):
            elem = wp.types.type_size_in_bytes(src.dtype)
            nbytes = src.size * elem
            per_row = extent is not None and extent.per_row
            nrows = int(src.shape[0]) if per_row else 1
            stride = nbytes // nrows
            limit = stride
            if extent is not None and extent.length is not None:
                limit = min(limit, int(extent.length) * elem)
            count = 0
            if extent is not None and extent.counts is not None:
                count = extent.counts.ptr
            if per_row:
                nblocks = nrows
            else:
                nblocks = min(
                    max(1, -(-limit // _BLOCK_BYTES)), _MAX_FLAT_BLOCKS
                )
            sources[i], dests[i], counts[i] = src.ptr, dst.ptr, count
            rows[i], row_bytes[i], limits[i], elems[i] = (
                nrows,
                stride,
                limit,
                elem,
            )
            first[i], blocks[i] = total, nblocks
            total += nblocks
        wp.launch(
            _copy_snapshots,
            dim=(total, _LANES),
            block_dim=_LANES,
            inputs=[*fields, len(group)],
            device=group[0][0].device,
        )
    pairs.clear()
