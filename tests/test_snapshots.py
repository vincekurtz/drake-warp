"""Extent-limited step snapshots.

A recorded step snapshots the arrays its reverse kernels read. An array with
a declared live extent copies only that extent and leaves the rest of the
destination untouched.
"""

import unittest

import numpy as np
import warp as wp

from drake_warp.solve.snapshots import Extent, flush_snapshots
from unittest_utils import add_function_test, get_test_devices


class TestSnapshots(unittest.TestCase):
    pass


def test_snapshot_extents(test, device):
    """Row, flat-count and static-length extents copy only their prefix."""
    if not wp.get_device(device).is_cuda:
        return  # Snapshots on the CPU are plain clones.
    rows = np.arange(12, dtype=np.float32).reshape(3, 4) + 1.0
    flat = np.arange(10, dtype=np.float32) + 1.0
    src_rows = wp.array(rows, device=device)
    src_flat = wp.array(flat, device=device)
    src_len = wp.array(flat, device=device)
    src_all = wp.array(flat, device=device)
    row_counts = wp.array([2, 0, 7], dtype=int, device=device)
    flat_count = wp.array([3], dtype=int, device=device)
    sentinel = -1.0
    dsts = [
        wp.full(a.shape, sentinel, dtype=float, device=device)
        for a in (src_rows, src_flat, src_len, src_all)
    ]
    flush_snapshots(
        [
            (src_rows, dsts[0], Extent(row_counts, per_row=True)),
            (src_flat, dsts[1], Extent(flat_count)),
            (src_len, dsts[2], Extent(length=4)),
            (src_all, dsts[3], None),
        ]
    )
    expected_rows = np.full((3, 4), sentinel, dtype=np.float32)
    expected_rows[0, :2] = rows[0, :2]
    expected_rows[2] = rows[2]  # A count past the row is clamped to it.
    np.testing.assert_array_equal(dsts[0].numpy(), expected_rows)
    expected = np.full(10, sentinel, dtype=np.float32)
    expected[:3] = flat[:3]
    np.testing.assert_array_equal(dsts[1].numpy(), expected)
    expected[:4] = flat[:4]
    np.testing.assert_array_equal(dsts[2].numpy(), expected)
    np.testing.assert_array_equal(dsts[3].numpy(), flat)


add_function_test(
    TestSnapshots,
    "test_snapshot_extents",
    test_snapshot_extents,
    devices=get_test_devices(),
    check_output=False,
)


if __name__ == "__main__":
    unittest.main()
