"""Warp tape scopes and copies between solver work arrays."""

from functools import cache

import warp as wp

from drake_warp._warp_internal import active_tape

wp.set_module_options({"enable_backward": False})


class RecordingTape(wp.Tape):
    """A tape that records one `SolverDrake.step` for its implicit adjoint."""

    def __init__(self):
        super().__init__()
        self.snapshot_extents = {}

    def limit_snapshot(self, array, *, counts=None, length=None, per_row=False):
        """Declare the live extent of `array` for this step's snapshots.

        Reverse kernels must read `array` only within the extent: snapshots
        copy no other element.

        Args:
            array: A contiguous array the step's recorded kernels read.
            counts: Optional int32 device array of live element counts. With
                `per_row`, entry r limits row r of a 2D `array`; otherwise
                entry 0 limits the flattened array.
            length: Optional static limit on live elements per row (with
                `per_row`) or in total.
            per_row: Whether the extent is a prefix of each row.
        """
        key = (array.ptr, tuple(array.shape))
        self.snapshot_extents[key] = (counts, length, per_row)


def recording():
    """Return the active step recorder, or `None` outside a recorded step."""
    tape = active_tape()
    return tape if isinstance(tape, RecordingTape) else None


@cache
def _copy_kernel(dtype):
    @wp.kernel(module="unique", enable_backward=True)
    def copy(src: wp.array[dtype], dst: wp.array[dtype]):
        i = wp.tid()
        dst[i] = src[i]

    return copy


def copy_array(dst, src, *, count=None):
    """Record a differentiable copy even when solver scratch has no grad."""
    if count is None:
        count = src.size
    if count == 0:
        return
    if not 0 < count <= min(src.size, dst.size) or src.dtype != dst.dtype:
        raise ValueError(
            "Copy requires matching dtypes and sufficient storage."
        )
    if recording() is not None:
        wp.launch(
            _copy_kernel(src.dtype),
            dim=count,
            inputs=[src.flatten(), dst.flatten()],
            device=src.device,
        )
    else:
        wp.copy(dst, src, count=count)
