"""The dense Newton-direction solve: exactness, conditioning and fail-safe.

The direction solves (S H S + εI) y = -S ∇ℓ and returns Δv = S y, with the
Jacobi scaling S = diag(H)^(-1/2) (README, "Solving the problem"). The scales
come from `make_padded_solve_kernels` and are applied by `hessian_from_products`
during assembly. Checked here:

1. Scaling is a change of variables, so Δv equals an unscaled solve of H Δv =
   -∇ℓ to float32 round-off.
2. Scaling lets a float32 Cholesky factor a Hessian whose diagonal spans many
   orders of magnitude, as an articulated mass matrix plus a stiff contact
   produces.
3. If a factorization is unusable, the unpack substitutes the preconditioned
   steepest-descent direction Δv = -S² ∇ℓ. A NaN in Δv would reach the state
   and, since NaN fails every comparison, hold the Newton loop at its iteration
   cap.
"""

from __future__ import annotations

import unittest

import numpy as np
import warp as wp

from drake_warp.constraints.dof.base import DofConstraintSet
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.intake.maps import Layout
from drake_warp.math.blocked_cholesky import BlockCholeskySolverBatched
from drake_warp.math.linalg import make_padded_solve_kernels
from drake_warp.solve.assembly import make_hessian_from_products
from unittest_utils import add_function_test, get_test_devices


class TestDrakeDenseSolve(unittest.TestCase):
    """See the module docstring."""


BLOCK = 16


def _flag_kernel():
    return make_padded_solve_kernels()[3]


def _solve(device, H_list, g_list, *, rel_shift=0.0, force_fallback=False):
    """Scale, assemble, factor and unpack; return Δv per env and usable flags.

    `hessian_from_products` applies the Jacobi scaling as it assembles H, so the
    dense H is passed as the momentum operator `a_env` with no body-pair slots
    (`env_active_count = 0`) and a zero `dof_hdiag`; the assembled matrix is
    then exactly H.
    """
    envs = len(H_list)
    n = H_list[0].shape[0]
    init_padding, scale_and_rhs, unpack, flag = make_padded_solve_kernels()
    solver = BlockCholeskySolverBatched(
        max_num_equations=n,
        batch_size=envs,
        block_size=BLOCK,
        device=device,
        dtype=wp.float32,
    )
    padded = solver.max_num_equations

    hess = wp.array(
        np.stack(H_list).astype(np.float32), dtype=wp.float32, device=device
    )
    grad = wp.array(
        np.stack(g_list).astype(np.float32), dtype=wp.float32, device=device
    )
    chol_a = wp.zeros((envs, padded, padded), dtype=wp.float32, device=device)
    rhs = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
    x = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
    scale = wp.zeros((envs, padded), dtype=wp.float32, device=device)
    usable = wp.zeros(envs, dtype=int, device=device)
    dv = wp.zeros((envs, n), dtype=wp.float32, device=device)
    active = wp.full(envs, 1, dtype=int, device=device)

    # An empty contraction: no slots, no per-dof diagonal and no constraints,
    # so the assembled matrix is exactly `hess`. An empty `DofConstraintSet`
    # yields the payload struct and folds for a model with no constraints.
    constraints = DofConstraintSet(
        [],
        Layout(
            num_envs=envs,
            body_count=envs,
            bodies_per_env=1,
            dof_count=envs * n,
            dof_per_env=n,
            device=device,
        ),
    )
    assemble = make_hessian_from_products(
        constraints.CliquePayload, constraints.clique_hessian_entry
    )
    # The assembly reads only the active slot count from the slot bundle (no
    # active slots), and `hess` as A in an identity solve space.
    pairs = BodyPairSlots()
    pairs.env_active_count = wp.zeros(envs, dtype=int, device=device)
    no_patches = wp.zeros(envs, dtype=int, device=device)
    empty_pack = wp.zeros((envs, 6, n), dtype=wp.float32, device=device)
    zero_hdiag = wp.zeros((envs, n), dtype=wp.float32, device=device)
    hess_out = wp.zeros((envs, n, n), dtype=wp.float32, device=device)

    wp.launch(
        init_padding,
        dim=(envs, padded, padded),
        inputs=[chol_a, rhs, scale, n],
        device=device,
    )
    wp.launch(
        scale_and_rhs,
        dim=(envs, n),
        inputs=[
            0,
            active,
            no_patches,
            n,
            hess,
            empty_pack,
            empty_pack,
            zero_hdiag,
            grad,
            scale,
            rhs,
        ],
        device=device,
    )
    wp.launch(
        assemble,
        dim=(envs, n, n),
        inputs=[
            0,
            active,
            pairs,
            n,
            wp.array(np.arange(n), dtype=int, device=device),
            hess,
            empty_pack,
            empty_pack,
            zero_hdiag,
            constraints.clique_payload,
            constraints.row_hessian,
            scale,
            wp.float32(rel_shift),
            hess_out,
            chol_a,
        ],
        device=device,
    )
    solver.factorize_and_solve_masked(chol_a, rhs, x, n, active)
    wp.launch(
        flag, dim=envs, inputs=[active, x, rhs, scale, n, usable], device=device
    )
    if force_fallback:
        usable.zero_()
    wp.launch(
        unpack,
        dim=(envs, padded),
        inputs=[active, x, rhs, dv, scale, usable, n],
        device=device,
    )
    wp.synchronize_device(device)
    return dv.numpy(), usable.numpy()


def _spd(n, rng, cond_spread=1.0):
    """A random SPD matrix whose diagonal spans `cond_spread`."""
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eig = np.geomspace(1.0, cond_spread, n)
    A = Q @ np.diag(eig) @ Q.T
    return 0.5 * (A + A.T)


# --- exactness --------------------------------------------------------------


def test_scaled_solve_matches_numpy(test, device, n):
    """H Δv = -∇ℓ, since the Jacobi scaling is a change of variables."""
    rng = np.random.default_rng(4)
    H = _spd(n, rng, cond_spread=50.0)
    g = rng.standard_normal(n)
    dv, usable = _solve(device, [H], [g])
    assert usable[0] == 1, "well-conditioned system should factor cleanly"
    expected = np.linalg.solve(H, -g)
    np.testing.assert_allclose(dv[0], expected, rtol=2e-4, atol=2e-5)


def test_scaling_is_invariant_to_row_rescaling(test, device):
    """Rescaling a DOF's units does not change the physical direction.

    Replacing H by T H T and ∇ℓ by T ∇ℓ (T diagonal) is what changing a joint's
    unit scale does; the recovered direction must become T⁻¹ Δv.
    """
    rng = np.random.default_rng(9)
    n = 12
    H = _spd(n, rng, cond_spread=10.0)
    g = rng.standard_normal(n)
    t = np.geomspace(1e-3, 1e3, n)
    T = np.diag(t)

    dv_a, _ = _solve(device, [H], [g])
    dv_b, _ = _solve(device, [T @ H @ T], [T @ g])
    np.testing.assert_allclose(dv_b[0] * t, dv_a[0], rtol=5e-3, atol=1e-6)


def test_multiple_environments_are_independent(test, device):
    """Each environment gets its own scaling with no cross-contamination."""
    rng = np.random.default_rng(11)
    n = 8
    Hs = [_spd(n, rng, cond_spread=s) for s in (1.0, 1e3, 1e6)]
    gs = [rng.standard_normal(n) for _ in Hs]
    dv, usable = _solve(device, Hs, gs)
    assert (usable == 1).all()
    for i, (H, g) in enumerate(zip(Hs, gs, strict=True)):
        np.testing.assert_allclose(
            dv[i],
            np.linalg.solve(H, -g),
            rtol=5e-3,
            atol=1e-4,
            err_msg=f"environment {i} wrong",
        )


# --- wide diagonal spread ---------------------------------------------------


def test_wide_diagonal_spread_still_solves(test, device):
    """A wide-spread Hessian still yields a finite descent direction.

    A few DOFs with about 1e-6 effective inertia alongside contact terms near
    1e4 give a diagonal spanning ten orders of magnitude.
    """
    rng = np.random.default_rng(5)
    n = 21
    scales = np.concatenate(
        [
            np.full(6, 1e-6),
            np.full(6, 1e-2),
            np.full(9, 1e4),
        ]
    )
    base = _spd(n, rng, cond_spread=20.0)
    H = base * np.sqrt(scales)[:, None] * np.sqrt(scales)[None, :]
    H = 0.5 * (H + H.T)
    g = rng.standard_normal(n) * np.sqrt(scales)

    dv, _usable = _solve(device, [H], [g], rel_shift=1e-5)
    assert np.all(np.isfinite(dv)), "solve produced non-finite direction"
    # Must be a genuine descent direction for the quadratic model.
    assert float(dv[0] @ g) < 0.0, "not a descent direction"


# --- the fused factor+solve --------------------------------------------------


def test_blocked_factor_solve_matches_numpy(test, device, n):
    """The fused factor+solve matches a float64 solve.

    The blocked kernel reads back `L` tiles it stored earlier in the same
    launch, so a missing block-level barrier between the factorization and the
    substitutions shows up here. n = 12 fits one tile; n = 18 and n = 40 take
    the blocked walk.
    """
    rng = np.random.default_rng(23)
    envs = 4
    Hs = [_spd(n, rng, cond_spread=100.0) for _ in range(envs)]
    gs = [rng.standard_normal(n) for _ in range(envs)]

    solver = BlockCholeskySolverBatched(
        max_num_equations=n,
        batch_size=envs,
        block_size=BLOCK,
        device=device,
        dtype=wp.float32,
    )
    padded = solver.max_num_equations
    a = np.zeros((envs, padded, padded), dtype=np.float32)
    for e, H in enumerate(Hs):
        a[e, :n, :n] = H
        for i in range(n, padded):
            a[e, i, i] = 1.0
    chol_a = wp.array(a, dtype=wp.float32, device=device)
    rhs_np = np.zeros((envs, padded, 1), dtype=np.float32)
    rhs_np[:, :n, 0] = -np.stack(gs)
    rhs = wp.array(rhs_np, dtype=wp.float32, device=device)
    x = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
    active = wp.full(envs, 1, dtype=int, device=device)
    solver.factorize_and_solve_masked(chol_a, rhs, x, n, active)
    wp.synchronize_device(device)
    got = x.numpy()[:, :n, 0]

    for e, (H, g) in enumerate(zip(Hs, gs, strict=True)):
        np.testing.assert_allclose(
            got[e],
            np.linalg.solve(H, -g),
            rtol=5e-3,
            atol=1e-5,
            err_msg=f"environment {e} wrong",
        )


def test_single_tile_path_matches_the_blocked_walk(test, device, n):
    """The single-tile kernel (block_size == n) agrees with the blocked walk.

    `default_cholesky_block_size` routes every model up to 64 DOF to the
    single-tile kernel, which shares no code with the blocked walk; 64 is the
    widest tile the kernel builds.
    """
    rng = np.random.default_rng(31)
    envs = 3
    Hs = [_spd(n, rng, cond_spread=50.0) for _ in range(envs)]
    gs = [rng.standard_normal(n) for _ in range(envs)]

    def run(block_size):
        solver = BlockCholeskySolverBatched(
            max_num_equations=n,
            batch_size=envs,
            block_size=block_size,
            device=device,
            dtype=wp.float32,
        )
        padded = solver.max_num_equations
        a = np.zeros((envs, padded, padded), dtype=np.float32)
        for e, H in enumerate(Hs):
            a[e, :n, :n] = H
            for i in range(n, padded):
                a[e, i, i] = 1.0
        rhs_np = np.zeros((envs, padded, 1), dtype=np.float32)
        rhs_np[:, :n, 0] = -np.stack(gs)
        x = wp.zeros((envs, padded, 1), dtype=wp.float32, device=device)
        solver.factorize_and_solve_masked(
            wp.array(a, dtype=wp.float32, device=device),
            wp.array(rhs_np, dtype=wp.float32, device=device),
            x,
            n,
            wp.full(envs, 1, dtype=int, device=device),
        )
        wp.synchronize_device(device)
        return solver.single_tile_factor_solve_masked is not None, x.numpy()[
            :, :n, 0
        ]

    took_single, single = run(n)
    assert took_single, "block_size == n should select the single-tile kernel"
    # A tile width that divides n into >1 block forces the blocked walk.
    _, blocked = run(max(n // 2, 1) if n > 1 else 1)

    for e, (H, g) in enumerate(zip(Hs, gs, strict=True)):
        expected = np.linalg.solve(H, -g)
        np.testing.assert_allclose(
            single[e],
            expected,
            rtol=5e-3,
            atol=1e-4,
            err_msg=f"single tile, environment {e}",
        )
        np.testing.assert_allclose(
            blocked[e],
            expected,
            rtol=5e-3,
            atol=1e-4,
            err_msg=f"blocked walk, environment {e}",
        )


def test_fused_factor_solve_respects_the_active_mask(test, device):
    """A masked-off environment is left exactly as found."""
    rng = np.random.default_rng(29)
    n, envs = 12, 3
    solver = BlockCholeskySolverBatched(
        max_num_equations=n,
        batch_size=envs,
        block_size=BLOCK,
        device=device,
        dtype=wp.float32,
    )
    padded = solver.max_num_equations
    a = np.zeros((envs, padded, padded), dtype=np.float32)
    for e in range(envs):
        a[e, :n, :n] = _spd(n, rng)
        for i in range(n, padded):
            a[e, i, i] = 1.0
    chol_a = wp.array(a, dtype=wp.float32, device=device)
    rhs = wp.array(
        rng.standard_normal((envs, padded, 1)).astype(np.float32),
        dtype=wp.float32,
        device=device,
    )
    sentinel = rng.standard_normal((envs, padded, 1)).astype(np.float32)
    x = wp.array(sentinel, dtype=wp.float32, device=device)
    active = wp.array(
        np.array([1, 0, 1], dtype=np.int32), dtype=int, device=device
    )

    solver.factorize_and_solve_masked(chol_a, rhs, x, n, active)
    wp.synchronize_device(device)
    got = x.numpy()
    np.testing.assert_array_equal(got[1], sentinel[1])
    assert not np.array_equal(got[0], sentinel[0])
    assert not np.array_equal(got[2], sentinel[2])


def test_the_blocked_walk_reads_the_padding_as_identity(test, device):
    """Entries past the active size are identity whatever the caller left there.

    The kernel documents that tiles of `A` are set to identity past
    `active_matrix_size`, so a caller need not clear them. Here the padding of
    `A` holds a constant that would wreck the factor if it were read: 18 active
    equations in tiles of 16 pad the second tile, in both the diagonal tile and
    the off-diagonal tile below the first. The solver is sized for 48 equations,
    so the last tile is never walked, and its entries of `x` must stay as the
    caller left them.
    """
    rng = np.random.default_rng(41)
    n, size, envs = 18, 48, 3
    walked = ((n + BLOCK - 1) // BLOCK) * BLOCK
    solver = BlockCholeskySolverBatched(
        max_num_equations=size,
        batch_size=envs,
        block_size=BLOCK,
        device=device,
        dtype=wp.float32,
    )
    assert solver.max_num_equations == size
    Hs = [_spd(n, rng, cond_spread=30.0) for _ in range(envs)]
    gs = [rng.standard_normal(n) for _ in range(envs)]

    junk = 7.0
    a = np.full((envs, size, size), junk, dtype=np.float32)
    rhs_np = np.zeros((envs, size, 1), dtype=np.float32)
    for e, H in enumerate(Hs):
        a[e, :n, :n] = H
        rhs_np[e, :n, 0] = -gs[e]
    left = 5.0
    x_np = np.full((envs, size, 1), left, dtype=np.float32)

    a_dev = wp.array(a, dtype=wp.float32, device=device)
    rhs = wp.array(rhs_np, dtype=wp.float32, device=device)
    x = wp.array(x_np, dtype=wp.float32, device=device)
    active = wp.full(envs, 1, dtype=int, device=device)
    solver.factorize_and_solve_masked(a_dev, rhs, x, n, active)
    wp.synchronize_device(device)
    got = x.numpy()[:, :, 0]

    for e, (H, g) in enumerate(zip(Hs, gs, strict=True)):
        np.testing.assert_allclose(
            got[e, :n],
            np.linalg.solve(H, -g),
            rtol=5e-3,
            atol=1e-5,
            err_msg=f"environment {e} wrong",
        )
        # The padded unknowns solve their identity rows against a zero rhs.
        np.testing.assert_allclose(got[e, n:walked], 0.0, atol=1e-6)
        np.testing.assert_array_equal(got[e, walked:], left)


# --- the fail-safe ----------------------------------------------------------


def test_fallback_is_preconditioned_steepest_descent(test, device):
    """Δv = -S² ∇ℓ = -diag(H)⁻¹ ∇ℓ when the factor is marked unusable."""
    rng = np.random.default_rng(7)
    n = 12
    H = _spd(n, rng, cond_spread=100.0)
    g = rng.standard_normal(n)
    dv, _ = _solve(device, [H], [g], force_fallback=True)
    expected = -g / np.diag(H)
    np.testing.assert_allclose(dv[0], expected, rtol=1e-5, atol=1e-8)


def test_fallback_is_always_a_descent_direction(test, device):
    """The fallback direction decreases the objective for any SPD Hessian."""
    rng = np.random.default_rng(13)
    for trial in range(8):
        n = 12
        H = _spd(n, rng, cond_spread=10.0 ** rng.integers(0, 9))
        g = rng.standard_normal(n)
        dv, _ = _solve(device, [H], [g], force_fallback=True)
        assert np.all(np.isfinite(dv)), f"trial {trial}: non-finite fallback"
        assert float(dv[0] @ g) < 0.0, f"trial {trial}: fallback not descent"


def test_flag_detects_nonfinite_solution(test, device):
    """The usable-flag kernel rejects a solution containing NaN or Inf."""
    flag = _flag_kernel()
    n, padded, envs = 5, 8, 3
    x_np = np.ones((envs, padded, 1), dtype=np.float32)
    x_np[1, 2, 0] = np.nan
    x_np[2, 4, 0] = np.inf
    x = wp.array(x_np, dtype=wp.float32, device=device)
    rhs = wp.ones((envs, padded, 1), dtype=float, device=device)
    scale = wp.ones((envs, padded), dtype=float, device=device)
    active = wp.ones(envs, dtype=int, device=device)
    usable = wp.zeros(envs, dtype=int, device=device)
    wp.launch(
        flag, dim=envs, inputs=[active, x, rhs, scale, n, usable], device=device
    )
    wp.synchronize_device(device)
    assert usable.numpy().tolist() == [1, 0, 0]


def test_flag_ignores_padding_rows(test, device):
    """Entries past `active_size` are padding and do not fail the solve."""
    flag = _flag_kernel()
    n, padded, envs = 4, 16, 1
    x_np = np.ones((envs, padded, 1), dtype=np.float32)
    x_np[0, n:, 0] = np.nan  # padding region
    x = wp.array(x_np, dtype=wp.float32, device=device)
    rhs = wp.ones((envs, padded, 1), dtype=float, device=device)
    scale = wp.ones((envs, padded), dtype=float, device=device)
    active = wp.ones(envs, dtype=int, device=device)
    usable = wp.zeros(envs, dtype=int, device=device)
    wp.launch(
        flag, dim=envs, inputs=[active, x, rhs, scale, n, usable], device=device
    )
    wp.synchronize_device(device)
    assert usable.numpy().tolist() == [1]


def test_inactive_env_is_neither_flagged_nor_unpacked(test, device):
    """An inactive environment's flag and direction are left untouched.

    Nothing factors an inactive environment, so its solution buffer is stale
    and its `usable` flag may still be zero; reading either would emit the
    fallback warning for a solve that never happened.
    """
    _, _, unpack, flag = make_padded_solve_kernels()
    n, padded, envs = 3, 4, 2
    active = wp.array([0, 1], dtype=int, device=device)
    x = wp.array(
        np.full((envs, padded, 1), np.nan, dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )
    rhs = wp.array(
        np.ones((envs, padded, 1), dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )
    scale = wp.array(
        np.ones((envs, padded), dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )
    usable = wp.zeros(envs, dtype=int, device=device)
    dv = wp.array(
        np.full((envs, padded), 7.0, dtype=np.float32),
        dtype=wp.float32,
        device=device,
    )

    wp.launch(
        flag, dim=envs, inputs=[active, x, rhs, scale, n, usable], device=device
    )
    x.fill_(1.0)
    wp.launch(
        flag, dim=envs, inputs=[active, x, rhs, scale, n, usable], device=device
    )
    wp.launch(
        unpack,
        dim=(envs, padded),
        inputs=[active, x, rhs, dv, scale, usable, n],
        device=device,
    )
    wp.synchronize_device(device)
    assert usable.numpy().tolist() == [0, 1]
    np.testing.assert_array_equal(dv.numpy()[0], np.full(padded, 7.0))
    np.testing.assert_array_equal(dv.numpy()[1], [1.0, 1.0, 1.0, 7.0])


devices = get_test_devices()

add_function_test(
    TestDrakeDenseSolve,
    "test_scaled_solve_matches_numpy_6",
    test_scaled_solve_matches_numpy,
    devices=devices,
    n=6,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_scaled_solve_matches_numpy_12",
    test_scaled_solve_matches_numpy,
    devices=devices,
    n=12,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_scaled_solve_matches_numpy_21",
    test_scaled_solve_matches_numpy,
    devices=devices,
    n=21,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_the_blocked_walk_reads_the_padding_as_identity",
    test_the_blocked_walk_reads_the_padding_as_identity,
    devices=devices,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_scaling_is_invariant_to_row_rescaling",
    test_scaling_is_invariant_to_row_rescaling,
    devices=devices,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_multiple_environments_are_independent",
    test_multiple_environments_are_independent,
    devices=devices,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_wide_diagonal_spread_still_solves",
    test_wide_diagonal_spread_still_solves,
    devices=devices,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_blocked_factor_solve_matches_numpy_12",
    test_blocked_factor_solve_matches_numpy,
    devices=devices,
    n=12,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_blocked_factor_solve_matches_numpy_18",
    test_blocked_factor_solve_matches_numpy,
    devices=devices,
    n=18,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_blocked_factor_solve_matches_numpy_40",
    test_blocked_factor_solve_matches_numpy,
    devices=devices,
    n=40,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_single_tile_path_matches_the_blocked_walk_8",
    test_single_tile_path_matches_the_blocked_walk,
    devices=devices,
    n=8,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_single_tile_path_matches_the_blocked_walk_18",
    test_single_tile_path_matches_the_blocked_walk,
    devices=devices,
    n=18,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_single_tile_path_matches_the_blocked_walk_25",
    test_single_tile_path_matches_the_blocked_walk,
    devices=devices,
    n=25,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_single_tile_path_matches_the_blocked_walk_49",
    test_single_tile_path_matches_the_blocked_walk,
    devices=devices,
    n=49,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_single_tile_path_matches_the_blocked_walk_64",
    test_single_tile_path_matches_the_blocked_walk,
    devices=devices,
    n=64,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_fused_factor_solve_respects_the_active_mask",
    test_fused_factor_solve_respects_the_active_mask,
    devices=devices,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_fallback_is_preconditioned_steepest_descent",
    test_fallback_is_preconditioned_steepest_descent,
    devices=devices,
    # This test provokes a SolverDrake warning on purpose (a fallback, an
    # iteration cap or a dropped contact), so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_fallback_is_always_a_descent_direction",
    test_fallback_is_always_a_descent_direction,
    devices=devices,
    # This test provokes a SolverDrake warning on purpose (a fallback, an
    # iteration cap or a dropped contact), so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_flag_detects_nonfinite_solution",
    test_flag_detects_nonfinite_solution,
    devices=devices,
    # This test provokes a SolverDrake warning on purpose (a fallback, an
    # iteration cap or a dropped contact), so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_flag_ignores_padding_rows",
    test_flag_ignores_padding_rows,
    devices=devices,
)
add_function_test(
    TestDrakeDenseSolve,
    "test_inactive_env_is_neither_flagged_nor_unpacked",
    test_inactive_env_is_neither_flagged_nor_unpacked,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_finite_non_descent_solutions_use_whole_direction_fallback(
    test, device
):
    """Reject finite solves with ∇ℓᵀΔv ≥ 0 and keep a descending one."""
    _, _, unpack, flag = make_padded_solve_kernels()
    # rhs=-S*g with S=I. The first two candidate directions have g·dv >= 0.
    candidates = np.array([[-1, 0], [1, -1], [1, 1]], dtype=np.float32)
    x = wp.array(candidates[:, :, None], dtype=float, device=device)
    rhs = wp.ones((3, 2, 1), dtype=float, device=device)
    scale = wp.ones((3, 2), dtype=float, device=device)
    active = wp.ones(3, dtype=int, device=device)
    usable = wp.zeros(3, dtype=int, device=device)
    dv = wp.zeros((3, 2), dtype=float, device=device)
    wp.launch(flag, 3, [active, x, rhs, scale, 2, usable], device=device)
    wp.launch(
        unpack, (3, 2), [active, x, rhs, dv, scale, usable, 2], device=device
    )
    wp.synchronize_device(device)
    np.testing.assert_array_equal(usable.numpy(), [0, 0, 1])
    np.testing.assert_array_equal(dv.numpy(), np.ones((3, 2)))
    test.assertTrue(np.all(-dv.numpy().sum(axis=1) < 0))


def test_unusable_fallback_returns_zero_direction(test, device):
    """Apply neither an overflowing direction nor an overflowing fallback."""
    _, _, unpack, flag = make_padded_solve_kernels()
    x = wp.full((1, 2, 1), 1e30, dtype=float, device=device)
    rhs = wp.full((1, 2, 1), 1e30, dtype=float, device=device)
    scale = wp.full((1, 2), 1e10, dtype=float, device=device)
    active = wp.ones(1, dtype=int, device=device)
    usable = wp.zeros(1, dtype=int, device=device)
    dv = wp.full((1, 2), 5.0, dtype=float, device=device)
    wp.launch(flag, 1, [active, x, rhs, scale, 2, usable], device=device)
    wp.launch(
        unpack, (1, 2), [active, x, rhs, dv, scale, usable, 2], device=device
    )
    np.testing.assert_array_equal(usable.numpy(), [-1])
    np.testing.assert_array_equal(dv.numpy(), 0)


for function in (
    test_finite_non_descent_solutions_use_whole_direction_fallback,
    test_unusable_fallback_returns_zero_direction,
):
    add_function_test(
        TestDrakeDenseSolve,
        function.__name__,
        function,
        devices=get_test_devices(),
        check_output=False,
    )
