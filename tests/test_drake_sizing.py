"""Tile and block sizing (`solve/sizing.py`), against hand-written tables.

The host arithmetic decides which kernel path a model runs on: the line-search
block width, the Hessian contraction depth, the Cholesky tile and whether the
single-tile assembly fits. Each rule is pinned to a table of DOF counts from 1
up past the largest routed size, and the shared-memory budget those rules
assume is checked against the device.

The routing itself is then observed on a real solver: a small model takes the
tiled assembly and allocates no GEMM scratch, and forcing a narrower Cholesky
tile pads the system and drops it to the thread-per-entry path.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.math.blocked_cholesky import single_tile_cholesky_block_dim
from drake_warp.params import DrakeParams
from drake_warp.solve import sizing
from drake_warp.solve.sizing import (
    HESSIAN_TILE_SHARED_BYTES,
    HESSIAN_TILE_THREADS,
    default_cholesky_block_size,
    device_block_dim,
    hessian_k_block,
    ls_block_dim,
)
from unittest_utils import add_function_test, get_test_devices

# The CUDA static shared-memory limit, used where the device does not report one.
CUDA_STATIC_SHARED_LIMIT = 48 * 1024

# The widest single-tile Cholesky, and so the widest DOF count the tiled
# assembly can be routed to at all.
MAX_SINGLE_TILE = sizing._MAX_SINGLE_TILE


def tiled_assembly_bytes(n: int, slots: int) -> int:
    """Shared bytes the tiled assembly stages for one env.

    The env has `n` dofs and `slots` body-pair slots.

    Mirrors the estimate in `solve/buffers.py`: the `n x n` accumulator plus two
    `k x n` staging operands, all f32.
    """
    k = hessian_k_block(6 * slots)
    return 4 * (n * n + 2 * k * n)


def takes_tiled_assembly(n: int, slots: int) -> bool:
    """Whether `solve/buffers.py` routes to the single-tile assembly."""
    padded = n if default_cholesky_block_size(n) == n else None
    return (
        padded == n
        and slots > 0
        and tiled_assembly_bytes(n, slots) <= HESSIAN_TILE_SHARED_BYTES
    )


@wp.kernel
def _record_block_dim(width: wp.array[int]):
    _, lane = wp.tid()
    if lane == 0:
        width[0] = wp.block_dim()


class TestDrakeSizing(unittest.TestCase):
    """See the module docstring."""

    def test_ls_block_dim_table(self):
        """Round max(dofs, pairs) up to a warp width, clamped to [32, 64]."""
        table = [
            # (dof_per_env, pair_capacity, expected)
            (1, 0, 32),
            (1, 1, 32),
            (6, 8, 32),
            (32, 0, 32),
            (32, 32, 32),
            (33, 0, 64),
            (0, 33, 64),
            (6, 40, 64),
            (64, 64, 64),
            (65, 0, 64),
            (25, 17, 32),
            (49, 42, 64),
            (200, 1000, 64),
        ]
        for dof, pairs, expected in table:
            with self.subTest(dof=dof, pairs=pairs):
                self.assertEqual(ls_block_dim(dof, pairs), expected)

    def test_ls_block_dim_is_a_warp_multiple_in_range(self):
        """Return only 32 or 64, and 32 when nothing exceeds a warp."""
        for dof in range(0, 2 * MAX_SINGLE_TILE + 1):
            for pairs in (0, 1, 16, 32, 33, 64, 65, 512):
                width = ls_block_dim(dof, pairs)
                self.assertIn(width, (32, 64))
                self.assertEqual(
                    width == 32,
                    max(dof, pairs) <= 32,
                    f"dof {dof}, pairs {pairs}",
                )

    def test_hessian_k_block_table(self):
        """Stage `6 P` rows per step, up to 24 and a multiple of 6.

        Never fewer than one patch.
        """
        table = [
            # (rows = 6 * slots, expected)
            (0, 6),
            (6, 6),
            (12, 12),
            (18, 18),
            (24, 24),
            (30, 24),
            (102, 24),
            (252, 24),
        ]
        for rows, expected in table:
            with self.subTest(rows=rows):
                self.assertEqual(hessian_k_block(rows), expected)
        for slots in range(0, 200):
            k = hessian_k_block(6 * slots)
            self.assertEqual(k % 6, 0)
            self.assertGreaterEqual(k, 6)
            self.assertLessEqual(k, sizing._HESSIAN_K_BLOCK)

    def test_default_cholesky_block_size_table(self):
        """One tile up to 64 dofs, then the 24-wide blocked walk."""
        table = [
            # (dof_per_env, expected)
            (0, 1),
            (1, 1),
            (6, 6),
            (25, 25),
            (49, 49),
            (63, 63),
            (64, 64),
            (65, 24),
            (100, 24),
            (1000, 24),
        ]
        for dof, expected in table:
            with self.subTest(dof=dof):
                self.assertEqual(default_cholesky_block_size(dof), expected)
        for dof in range(1, MAX_SINGLE_TILE + 1):
            self.assertEqual(default_cholesky_block_size(dof), dof)
        for dof in range(MAX_SINGLE_TILE + 1, 4 * MAX_SINGLE_TILE):
            self.assertEqual(
                default_cholesky_block_size(dof), sizing._BLOCKED_TILE
            )

    def test_single_tile_cholesky_block_dim_table(self):
        """One warp up to 32 dofs, two up to 40, four beyond."""
        table = [
            (1, 32),
            (6, 32),
            (32, 32),
            (33, 64),
            (40, 64),
            (41, 128),
            (49, 128),
            (64, 128),
        ]
        for dof, expected in table:
            with self.subTest(dof=dof):
                self.assertEqual(single_tile_cholesky_block_dim(dof), expected)

    def test_tiled_assembly_routing_matches_the_measured_shapes(self):
        """Route the listed robot shapes by shared-memory footprint."""
        self.assertTrue(takes_tiled_assembly(25, 17))  # robot_h1, 7.3 KB
        self.assertTrue(takes_tiled_assembly(18, 13))  # robot_anymal_d, 4.8 KB
        self.assertFalse(takes_tiled_assembly(49, 42))  # robot_g1, 19.0 KB
        self.assertEqual(tiled_assembly_bytes(25, 17), 7300)
        self.assertEqual(tiled_assembly_bytes(18, 13), 4752)
        self.assertEqual(tiled_assembly_bytes(49, 42), 19012)
        # No slots at all means no contraction, so nothing to tile.
        self.assertFalse(takes_tiled_assembly(6, 0))
        # The widest routed env with a full k-block (12580 bytes) and the
        # first that is not routed (13072 bytes).
        self.assertTrue(takes_tiled_assembly(37, 4))
        self.assertFalse(takes_tiled_assembly(38, 4))
        # Past the single tile nothing is routed, however few slots.
        self.assertFalse(takes_tiled_assembly(MAX_SINGLE_TILE + 1, 1))

    def test_routed_sizes_stay_within_the_assembly_budget(self):
        """Route shapes only up to `HESSIAN_TILE_SHARED_BYTES`."""
        routed = 0
        for n in range(1, 2 * MAX_SINGLE_TILE + 1):
            for slots in range(0, 65):
                if takes_tiled_assembly(n, slots):
                    routed += 1
                    self.assertLessEqual(
                        tiled_assembly_bytes(n, slots),
                        HESSIAN_TILE_SHARED_BYTES,
                    )
                    self.assertLessEqual(n, MAX_SINGLE_TILE)
                elif 0 < slots and n <= MAX_SINGLE_TILE:
                    self.assertGreater(
                        tiled_assembly_bytes(n, slots),
                        HESSIAN_TILE_SHARED_BYTES,
                    )
        self.assertGreater(routed, 0)

    def test_hessian_tile_threads_is_a_warp_multiple(self):
        """Launch the tiled assembly with a whole number of warps."""
        self.assertEqual(HESSIAN_TILE_THREADS % 32, 0)
        self.assertGreater(HESSIAN_TILE_THREADS, 0)


def _shared_limit(device) -> int:
    limit = getattr(device, "max_shared_memory_per_block", None)
    return int(limit) if limit else CUDA_STATIC_SHARED_LIMIT


def test_shared_memory_budget_fits_the_device(test, device):
    """The budget and every routed tile fit the device's shared memory."""
    limit = _shared_limit(device)
    test.assertLessEqual(HESSIAN_TILE_SHARED_BYTES, CUDA_STATIC_SHARED_LIMIT)
    test.assertLessEqual(HESSIAN_TILE_SHARED_BYTES, limit)
    for n in range(1, MAX_SINGLE_TILE + 1):
        # The single-tile Cholesky holds the scaled matrix, its factor and the
        # right-hand side for every dof count it is routed.
        cholesky_bytes = 4 * (2 * n * n + 2 * n)
        test.assertLessEqual(cholesky_bytes, limit, f"n = {n}")
        for slots in (1, 4, 16, 64):
            if takes_tiled_assembly(n, slots):
                test.assertLessEqual(
                    tiled_assembly_bytes(n, slots),
                    limit,
                    f"n = {n}, slots = {slots}",
                )
    # The line-search reduction is one vec3 per lane at its widest.
    test.assertLessEqual(12 * ls_block_dim(10**6, 10**6), limit)


def test_device_block_dim_matches_the_launch_width(test, device):
    """CUDA keeps the requested width; the CPU runs one lane per block.

    A kernel that writes `wp.block_dim()` from each lane reports the width
    Warp actually launched, which `device_block_dim` must predict.
    """
    for threads in (1, 32, 64, 128):
        width = wp.zeros(1, dtype=int, device=device)
        wp.launch_tiled(
            _record_block_dim,
            dim=1,
            inputs=[width],
            block_dim=threads,
            device=device,
        )
        expected = device_block_dim(device, threads)
        test.assertEqual(int(width.numpy()[0]), expected)
        if device.is_cuda:
            test.assertEqual(expected, threads)


def test_small_model_takes_the_tiled_path(test, device):
    """A six-dof world takes the tiled assembly with no GEMM scratch.

    It also uses the sizing module's widths.
    """
    scene = fixtures.free_cube(
        device=device, num_worlds=2, rigid_contact_max=16
    )
    solver = SolverDrake(
        scene.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    solve = solver.convex_solve
    n = solve.dof_per_env
    test.assertEqual(n, 6)
    test.assertTrue(takes_tiled_assembly(n, solve.num_slots))
    test.assertIsNotNone(solve._tiled_solve)
    test.assertIsNone(solve.jgj)
    test.assertEqual(solve.padded_dof, n)
    test.assertEqual(
        solve.ls_block_dim,
        device_block_dim(device, ls_block_dim(n, solver.max_rigid_contacts)),
    )
    test.assertEqual(
        solve._tiled_block_dim, device_block_dim(device, HESSIAN_TILE_THREADS)
    )
    test.assertEqual(
        solve._chol_block_dim,
        device_block_dim(device, single_tile_cholesky_block_dim(n)),
    )


def test_padded_cholesky_tile_falls_back_to_the_per_entry_path(test, device):
    """A padded Cholesky tile drops to the per-entry assembly.

    That path allocates the [E, n, n] slot-product scratch.
    """
    scene = fixtures.free_cube(
        device=device, num_worlds=2, rigid_contact_max=16
    )
    config = replace(DrakeParams(), max_rigid_contacts=8, cholesky_block_size=4)
    solver = SolverDrake(scene.newton_model, config=config)
    solve = solver.convex_solve
    n = solve.dof_per_env
    test.assertGreater(solve.padded_dof, n)
    test.assertIsNone(solve._tiled_solve)
    test.assertEqual(solve.jgj.shape, (2, n, n))


devices = get_test_devices()

add_function_test(
    TestDrakeSizing,
    "test_device_block_dim_matches_the_launch_width",
    test_device_block_dim_matches_the_launch_width,
    devices=devices,
)
add_function_test(
    TestDrakeSizing,
    "test_shared_memory_budget_fits_the_device",
    test_shared_memory_budget_fits_the_device,
    devices=devices,
)
add_function_test(
    TestDrakeSizing,
    "test_small_model_takes_the_tiled_path",
    test_small_model_takes_the_tiled_path,
    devices=devices,
)
add_function_test(
    TestDrakeSizing,
    "test_padded_cholesky_tile_falls_back_to_the_per_entry_path",
    test_padded_cholesky_tile_falls_back_to_the_per_entry_path,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
