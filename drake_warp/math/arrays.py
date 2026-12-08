"""Fused clears and copies of same-dtype device arrays.

`zero_many` and `copy_many` combine several small clears or copies into one
launch. Whether fusion helps depends on array sizes and execution mode, so
compare synchronized timings before changing which arrays are grouped.
"""

from functools import cache

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.kernel
def copy_f32(src: wp.array[wp.float32], dst: wp.array[wp.float32]):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def copy_f32_where(
    src: wp.array[wp.float32],
    flag: wp.array[int],
    dst: wp.array[wp.float32],
):
    """Copy `src[i]` to `dst[i]` at indices with a nonzero flag."""
    i = wp.tid()
    if flag[i] != 0:
        dst[i] = src[i]


@cache
def _make_zero_kernel(dtype, count: int):
    """Build a kernel that zeros `count` (2-4) 1D arrays of `dtype`.

    One thread per index of the longest array; each array is bounds-checked,
    so lengths may differ.
    """
    if not 2 <= count <= 4:
        raise ValueError(f"zero_many fuses 2-4 arrays, not {count}.")
    zero = dtype(0)

    if count == 2:

        @wp.kernel(module="unique", enable_backward=False)
        def k2(a: wp.array[dtype], b: wp.array[dtype]):
            i = wp.tid()
            if i < a.shape[0]:
                a[i] = zero
            if i < b.shape[0]:
                b[i] = zero

        return k2

    if count == 3:

        @wp.kernel(module="unique", enable_backward=False)
        def k3(a: wp.array[dtype], b: wp.array[dtype], c: wp.array[dtype]):
            i = wp.tid()
            if i < a.shape[0]:
                a[i] = zero
            if i < b.shape[0]:
                b[i] = zero
            if i < c.shape[0]:
                c[i] = zero

        return k3

    @wp.kernel(module="unique", enable_backward=False)
    def k4(
        a: wp.array[dtype],
        b: wp.array[dtype],
        c: wp.array[dtype],
        d: wp.array[dtype],
    ):
        i = wp.tid()
        if i < a.shape[0]:
            a[i] = zero
        if i < b.shape[0]:
            b[i] = zero
        if i < c.shape[0]:
            c[i] = zero
        if i < d.shape[0]:
            d[i] = zero

    return k4


@cache
def _make_copy_kernel(dtype, count: int):
    """Build a kernel that runs `count` (2-3) 1D copies of `dtype`.

    One thread per index of the longest destination; each destination is
    bounds-checked, so lengths may differ.
    """
    if not 2 <= count <= 3:
        raise ValueError(f"copy_many fuses 2-3 pairs, not {count}.")
    if count == 2:

        @wp.kernel(module="unique", enable_backward=False)
        def c2(
            a_src: wp.array[dtype],
            a_dst: wp.array[dtype],
            b_src: wp.array[dtype],
            b_dst: wp.array[dtype],
        ):
            i = wp.tid()
            if i < a_dst.shape[0]:
                a_dst[i] = a_src[i]
            if i < b_dst.shape[0]:
                b_dst[i] = b_src[i]

        return c2

    @wp.kernel(module="unique", enable_backward=False)
    def c3(
        a_src: wp.array[dtype],
        a_dst: wp.array[dtype],
        b_src: wp.array[dtype],
        b_dst: wp.array[dtype],
        c_src: wp.array[dtype],
        c_dst: wp.array[dtype],
    ):
        i = wp.tid()
        if i < a_dst.shape[0]:
            a_dst[i] = a_src[i]
        if i < b_dst.shape[0]:
            b_dst[i] = b_src[i]
        if i < c_dst.shape[0]:
            c_dst[i] = c_src[i]

    return c3


def copy_many(*pairs: tuple[wp.array, wp.array]) -> None:
    """Copy `src` into `dst` for 2-3 same-dtype `(src, dst)` pairs at once.

    Arrays are flattened. The launch is sized by the longest destination, so
    group arrays of similar size. Any other number of pairs falls back to one
    float32 `copy_f32` launch per pair.

    Args:
        *pairs: `(src, dst)` arrays; each `src` is at least as long as its
            `dst`.

    Raises:
        TypeError: The fused path received arrays of different dtypes.
    """
    if not 2 <= len(pairs) <= 3:
        for src, dst in pairs:
            wp.launch(
                copy_f32, dim=dst.shape[0], inputs=[src, dst], device=dst.device
            )
        return
    dtype = pairs[0][1].dtype
    flat: list[wp.array] = []
    for src, dst in pairs:
        if src.dtype is not dtype or dst.dtype is not dtype:
            raise TypeError(
                f"copy_many needs one dtype, got {dtype}, "
                f"{src.dtype} and {dst.dtype}"
            )
        flat.append(src if src.ndim == 1 else src.reshape(src.size))
        flat.append(dst if dst.ndim == 1 else dst.reshape(dst.size))
    wp.launch(
        _make_copy_kernel(dtype, len(pairs)),
        dim=max(a.shape[0] for a in flat[1::2]),
        inputs=flat,
        device=flat[1].device,
    )


def zero_many(*arrays: wp.array) -> None:
    """Zero 2-4 same-dtype arrays in one launch.

    Arrays are flattened. The launch is sized by the longest array, so group
    small per-world accumulators and leave a large buffer to its own
    `zero_()`. Any other number of arrays falls back to `zero_()` on each.

    Args:
        *arrays: The arrays to zero.

    Raises:
        TypeError: The fused path received arrays of different dtypes.
    """
    if not 2 <= len(arrays) <= 4:
        for arr in arrays:
            arr.zero_()
        return
    dtype = arrays[0].dtype
    flat = []
    for arr in arrays:
        if arr.dtype is not dtype:
            raise TypeError(
                f"zero_many needs one dtype, got {dtype} and {arr.dtype}"
            )
        flat.append(arr if arr.ndim == 1 else arr.reshape(arr.size))
    wp.launch(
        _make_zero_kernel(dtype, len(flat)),
        dim=max(a.shape[0] for a in flat),
        inputs=flat,
        device=flat[0].device,
    )


__all__ = ["copy_f32", "copy_f32_where", "copy_many", "zero_many"]
