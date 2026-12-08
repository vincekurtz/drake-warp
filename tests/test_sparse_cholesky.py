"""The tile-sparse blocked Cholesky.

`BlockCholeskySolverBatched` skips products with zero tiles of L. The skipped
products are exactly zero, so the factor and solution must match a dense
float64 reference, including on tiles that only fill-in makes nonzero, and
zero tiles of L must be stored as exact zeros.
"""

import unittest

import numpy as np
import warp as wp

from drake_warp.math.blocked_cholesky import BlockCholeskySolverBatched
from unittest_utils import add_function_test, get_test_devices


class TestSparseCholesky(unittest.TestCase):
    pass


def _block_sparse_spd(rng, sizes, couplings):
    """SPD matrix of dense diagonal blocks plus coupled off-diagonal blocks.

    `couplings` lists (i, j) block pairs that share a random rank-3 term.
    """
    starts = np.cumsum([0, *sizes])
    n = starts[-1]
    A = np.zeros((n, n))
    for b, m in enumerate(sizes):
        X = rng.standard_normal((m, m))
        s = slice(starts[b], starts[b + 1])
        A[s, s] = X @ X.T + m * np.eye(m)
    for i, j in couplings:
        U = np.zeros((n, 3))
        U[starts[i] : starts[i + 1]] = rng.standard_normal((sizes[i], 3))
        U[starts[j] : starts[j + 1]] = rng.standard_normal((sizes[j], 3))
        A += U @ U.T
    return A


def test_factor_and_solve(test, device):
    """Block-diagonal, banded, and fill-producing patterns, with padding."""
    rng = np.random.default_rng(0)
    block = 8
    cases = [
        # Independent blocks: L stays block diagonal.
        ([8, 8, 8, 8, 6], []),
        # A chain of couplings: banded, no fill outside the band.
        ([8, 8, 8, 8, 6], [(0, 1), (1, 2), (2, 3)]),
        # Coupling the first block to two later ones fills in between them.
        ([8, 8, 8, 8, 6], [(0, 2), (0, 4)]),
    ]
    n = sum(cases[0][0])
    solver = BlockCholeskySolverBatched(
        max_num_equations=n,
        batch_size=len(cases),
        block_size=block,
        device=device,
    )
    N = solver.max_num_equations
    A = np.tile(np.eye(N), (len(cases), 1, 1))
    b = np.zeros((len(cases), N, 1))
    for e, (sizes, couplings) in enumerate(cases):
        A[e, :n, :n] = _block_sparse_spd(rng, sizes, couplings)
        b[e, :n, 0] = rng.standard_normal(n)
    A_wp = wp.array(A.astype(np.float32), device=device)
    b_wp = wp.array(b.astype(np.float32), device=device)
    x_wp = wp.zeros_like(b_wp)
    active = wp.ones(len(cases), dtype=int, device=device)
    solver.factorize_and_solve_masked(A_wp, b_wp, x_wp, n, active)
    L = solver.L.numpy()
    x = x_wp.numpy()
    tiles = N // block
    for e in range(len(cases)):
        L_ref = np.linalg.cholesky(A[e, :n, :n])
        np.testing.assert_allclose(L[e, :n, :n], L_ref, rtol=0, atol=2e-5)
        x_ref = np.linalg.solve(A[e, :n, :n], b[e, :n, 0])
        np.testing.assert_allclose(x[e, :n, 0], x_ref, rtol=2e-5, atol=2e-6)
        # Tiles of L that are zero in exact arithmetic are stored as zeros.
        L_full = np.linalg.cholesky(A[e])
        for i in range(tiles):
            for j in range(i):
                s_i = slice(i * block, (i + 1) * block)
                s_j = slice(j * block, (j + 1) * block)
                if not np.any(np.abs(L_full[s_i, s_j]) > 1e-12):
                    test.assertTrue(np.all(L[e, s_i, s_j] == 0.0))


for case in [test_factor_and_solve]:
    add_function_test(
        TestSparseCholesky,
        case.__name__,
        case,
        devices=get_test_devices(),
        check_output=False,
    )


if __name__ == "__main__":
    unittest.main()
