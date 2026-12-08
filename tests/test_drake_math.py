"""Finite-difference checks of the DrakeWarp objective's derivatives.

The cost ℓ, gradient ∇ℓ and Hessian H produced by the solver kernels are checked
against each other:

    ∇ℓ = dℓ/dv,      H = d(∇ℓ)/dv,      H symmetric positive definite.

The scene is `two_cubes` with a stacked contact set, so both a cube-on-ground
patch (one dynamic body) and a cube-on-cube patch (two dynamic bodies, which
exercises the A-side impulse shift) are active.

H is also cross-checked between per-entry accumulation,

    H = A + Σ_s J_sᵀ G_s J_s + diag(dof_hdiag),

and the packed contraction `J_packᵀ · GJ_pack` the Newton direction uses. Here s
runs over body-pair slots, J_s is a slot's 6 x n Jacobian, G_s its 6x6 curvature
(`G_Bp` in code) and `dof_hdiag` the diagonal curvature of the DOF constraints.
"""

from __future__ import annotations

import functools
import unittest
from dataclasses import replace

import numpy as np
import warp as wp

import fixtures
from drake_warp.intake.field_readers import resolve_joint_targets
from drake_warp.params import DrakeParams
from drake_warp.solve import DrakeConvexSolve
from unittest_utils import add_function_test, get_test_devices


def _cache_per_device(build):
    """Memoize a scene builder per device.

    `wp.Device` is unhashable, so `functools.cache` cannot key on it directly;
    its string alias identifies it uniquely.
    """
    cached = {}

    @functools.wraps(build)
    def wrapper(device):
        key = str(device)
        if key not in cached:
            cached[key] = build(device)
        return cached[key]

    return wrapper


class TestDrakeMath(unittest.TestCase):
    """See the module docstring."""


NUM_ENVS = 2
MAX_CONTACT = 16
DT = 0.005
HALF = 0.02
CUBE1_Z = 0.019  # lower cube, penetrating the ground
CUBE2_Z = 0.058  # upper cube, penetrating the lower one
RNG = np.random.default_rng(0xABCD)


@_cache_per_device
def _solve_at_rest(device):
    """Build the two-cube stack solver for evaluation at any v."""
    config = DrakeParams()
    loaded = fixtures.two_cubes(
        device=device,
        rigid_contact_max=MAX_CONTACT * NUM_ENVS,
        num_worlds=NUM_ENVS,
    )
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )

    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        bq = env * 14
        joint_q[bq : bq + 7] = [0.0, 0.0, CUBE1_Z, 0.0, 0.0, 0.0, 1.0]
        joint_q[bq + 7 : bq + 14] = [0.0, 0.0, CUBE2_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 12 : env * 12 + 12] = 0.05 * RNG.standard_normal(12)
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    patches = fixtures.build_patches(
        model, replace(config, max_rigid_contacts=MAX_CONTACT)
    )

    # Four corner contacts on each of the two patches, per env.
    ground, body_shape = fixtures.find_shapes(model)
    entries = []
    for env in range(NUM_ENVS):
        lower, upper = body_shape[env * 2], body_shape[env * 2 + 1]
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                entries.append(
                    (
                        ground,
                        lower,
                        (sx * HALF, sy * HALF, 0.0),
                        (sx * HALF, sy * HALF, -HALF),
                        (0.0, 0.0, 1.0),
                    )
                )
                entries.append(
                    (
                        lower,
                        upper,
                        (sx * HALF, sy * HALF, HALF),
                        (sx * HALF, sy * HALF, -HALF),
                        (0.0, 0.0, 1.0),
                    )
                )
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)

    _result, dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    solve = DrakeConvexSolve(patches.dynamics, patches, config=config)
    # One full solve populates the per-step data the evaluation reads (the
    # momentum r, the active-body mask, the DOF-constraint arrays); the tests
    # then re-evaluate at velocities of their own choosing.
    fm = patches.dynamics.free_motion
    target_q, target_qd = resolve_joint_targets(control)
    solve.solve(
        dyn,
        fm.free_motion_joint_r,
        DT,
        state=state,
        joint_target_q=target_q,
        joint_target_vel=target_qd,
    )
    wp.synchronize_device(device)
    return device, patches, dyn, solve


def _eval_at(device, dyn, solve, v):
    """Return ℓ(v) and ∇ℓ(v) of the DrakeWarp objective."""
    solve.v_flat.assign(np.asarray(v, dtype=np.float32))
    solve._eval_state(dyn, DT, solve._ones_envs)
    wp.synchronize_device(device)
    cost = solve.momentum_cost.numpy() + solve.cost_c.numpy()
    return cost.copy(), solve.grad.numpy().copy()


def _dense_hessian(device, patches, dyn, solve):
    """H = A + Σ_s J_sᵀ G_s J_s + diag(dof_hdiag), entry by entry."""
    E, N = solve.num_envs, solve.dof_per_env
    Hc = wp.zeros((E, N, N), dtype=wp.float32, device=device)
    wp.launch(
        solve.k.accumulate_pair_hessian_dense,
        dim=(E, N, N),
        inputs=[
            patches.slots,
            dyn,
            N,
            solve.pool["G_ww"],
            solve.pool["G_wv"],
            solve.pool["G_vv"],
            Hc,
        ],
        device=device,
    )
    wp.synchronize_device(device)
    H = solve.dynamics.dense_matrix().numpy() + Hc.numpy()
    dof_hdiag = solve.dof_hdiag.numpy()
    for e in range(E):
        H[e] += np.diag(dof_hdiag[e])
    return H


def test_gradient_is_the_derivative_of_the_cost(test, device):
    """The kernel gradient is a central difference of the cost."""
    device, _patches, dyn, solve = _solve_at_rest(device)
    E, N = solve.num_envs, solve.dof_per_env

    v0 = 0.05 * RNG.standard_normal(E * N)
    _, grad = _eval_at(device, dyn, solve, v0)

    # Below h ~ 1e-4 float32 cancellation in the cost dominates the error;
    # above ~1e-3 the curvature of the friction regularization does.
    h = 3.0e-4
    grad_fd = np.zeros((E, N))
    for i in range(E * N):
        step = np.zeros(E * N)
        step[i] = h
        cost_p, _ = _eval_at(device, dyn, solve, v0 + step)
        cost_m, _ = _eval_at(device, dyn, solve, v0 - step)
        grad_fd[i // N, i % N] = (cost_p[i // N] - cost_m[i // N]) / (2.0 * h)

    np.testing.assert_allclose(
        grad, grad_fd, rtol=1e-3, atol=1e-4 * np.abs(grad).max()
    )


def test_hessian_is_the_derivative_of_the_gradient(test, device):
    """The dense Hessian is a central difference of the gradient."""
    device, patches, dyn, solve = _solve_at_rest(device)
    E, N = solve.num_envs, solve.dof_per_env

    v0 = 0.05 * RNG.standard_normal(E * N)
    _eval_at(device, dyn, solve, v0)
    H = _dense_hessian(device, patches, dyn, solve)

    h = 3.0e-4
    H_fd = np.zeros((E, N, N))
    for j in range(E * N):
        step = np.zeros(E * N)
        step[j] = h
        _, grad_p = _eval_at(device, dyn, solve, v0 + step)
        _, grad_m = _eval_at(device, dyn, solve, v0 - step)
        H_fd[j // N, :, j % N] = (grad_p[j // N] - grad_m[j // N]) / (2.0 * h)

    np.testing.assert_allclose(H, H_fd, rtol=1e-3, atol=1e-4 * np.abs(H).max())


def test_hessian_is_symmetric_positive_definite(test, device):
    """Every world's dense Hessian is symmetric positive definite."""
    device, patches, dyn, solve = _solve_at_rest(device)
    E, N = solve.num_envs, solve.dof_per_env
    _eval_at(device, dyn, solve, 0.02 * RNG.standard_normal(E * N))
    H = _dense_hessian(device, patches, dyn, solve)
    for e in range(E):
        np.testing.assert_allclose(H[e], H[e].T, rtol=1e-5, atol=1e-7)
        assert np.linalg.eigvalsh(H[e]).min() > 0.0


def test_packed_contraction_matches_dense_accumulation(test, device):
    """The packed contraction `J_packᵀ·GJ_pack` equals the dense H."""
    device, patches, dyn, solve = _solve_at_rest(device)
    E, N = solve.num_envs, solve.dof_per_env
    _eval_at(device, dyn, solve, 0.05 * RNG.standard_normal(E * N))
    H_dense = _dense_hessian(device, patches, dyn, solve)

    solve.newton_active.fill_(1)
    solve._solve_newton_direction(dyn)
    wp.synchronize_device(device)
    H_packed = solve.hessian.numpy()

    scale = np.abs(H_dense).max()
    np.testing.assert_allclose(H_packed, H_dense, rtol=1e-4, atol=1e-5 * scale)


def _search_along_newton(device, scale):
    """Run the exact line search from a velocity away from the solution.

    The start is `scale` times a fixed random vector, so the contacts slide and
    the friction is far from its static regime. Returns the pieces both tests
    below need: a function giving ℓ and ∇ℓ at a velocity, the start, the Newton
    direction, the step the search chose, and the slope of ℓ along the
    direction at the start, all per environment.
    """
    device, _patches, dyn, solve = _solve_at_rest(device)
    E, N = solve.num_envs, solve.dof_per_env

    def evaluate(v):
        cost, grad = _eval_at(device, dyn, solve, v)
        return cost.astype(np.float64), grad.astype(np.float64).reshape(E, N)

    v0 = scale * np.random.default_rng(3).standard_normal(E * N)
    _cost, grad0 = evaluate(v0)
    solve.newton_active.fill_(1)
    solve._solve_newton_direction(dyn)
    dv = solve.dv_flat.numpy().astype(np.float64).reshape(E, N)
    config = solve.config
    solve._run_exact_line_search(
        dyn,
        DT,
        alpha_max=4.0,
        ls_tolerance=float(config.line_search_tolerance),
        max_ls_iterations=int(config.line_search_max_iterations),
    )
    wp.synchronize_device(device)
    alpha = solve.alpha.numpy().astype(np.float64)
    return evaluate, v0.reshape(E, N), dv, alpha, (grad0 * dv).sum(axis=1)


def test_the_line_search_ends_where_the_gradient_vanishes(test, device):
    """At the step the search returns, ∇ℓ·Δv is a negligible part of the start.

    The search finds the root of the slope with its own contact terms, built
    from the trial velocity of each patch. The full gradient is assembled by a
    separate path, so it is an independent measure of the slope at the step: a
    wrong trial term lands on a step where ∇ℓ·Δv is still a sizable fraction
    of its starting value, not within the search tolerance.
    """
    for scale in (0.1, 0.3):
        evaluate, v0, dv, alpha, slope0 = _search_along_newton(device, scale)
        _cost, grad = evaluate((v0 + alpha[:, None] * dv).ravel())
        slope = (grad * dv).sum(axis=1)
        assert np.all(slope0 < 0.0)
        ratio = np.abs(slope / slope0)
        # Clean code ends within 8e-5 of the start slope (float32 gradient
        # noise past the 1e-5 search tolerance); the weakest wrong term, a
        # swapped friction weight, leaves 4e-4.
        assert np.all(ratio < 2e-4), (scale, ratio)


def test_the_cost_integrates_the_gradient_while_sliding(test, device):
    """Along the search step the cost falls by the integral of ∇ℓ·Δv.

    The sliding friction cost is a different expression from its gradient, and
    near rest it is the smaller term, so a check at velocities close to the
    solution barely sees it. Here the patches slide, and composite Simpson of
    the slope along the step is compared with the change in the cost.
    """
    intervals = 8
    weights = np.array(
        [1.0] + [4.0 if i % 2 else 2.0 for i in range(1, intervals)] + [1.0]
    )
    for scale in (0.1, 0.3):
        evaluate, v0, dv, alpha, _slope0 = _search_along_newton(device, scale)
        start, _ = evaluate(v0.ravel())
        end, _ = evaluate((v0 + alpha[:, None] * dv).ravel())
        slopes = []
        for i in range(intervals + 1):
            _c, grad = evaluate(
                (v0 + (i / intervals) * alpha[:, None] * dv).ravel()
            )
            slopes.append((grad * dv).sum(axis=1))
        integral = alpha / (3.0 * intervals) * (weights @ np.array(slopes))
        change = end - start
        assert np.all(change < 0.0)
        np.testing.assert_allclose(integral, change, rtol=0.1)


devices = get_test_devices()

add_function_test(
    TestDrakeMath,
    "test_gradient_is_the_derivative_of_the_cost",
    test_gradient_is_the_derivative_of_the_cost,
    devices=devices,
)
add_function_test(
    TestDrakeMath,
    "test_hessian_is_the_derivative_of_the_gradient",
    test_hessian_is_the_derivative_of_the_gradient,
    devices=devices,
)
add_function_test(
    TestDrakeMath,
    "test_hessian_is_symmetric_positive_definite",
    test_hessian_is_symmetric_positive_definite,
    devices=devices,
)
add_function_test(
    TestDrakeMath,
    "test_packed_contraction_matches_dense_accumulation",
    test_packed_contraction_matches_dense_accumulation,
    devices=devices,
)
add_function_test(
    TestDrakeMath,
    "test_the_line_search_ends_where_the_gradient_vanishes",
    test_the_line_search_ends_where_the_gradient_vanishes,
    devices=devices,
)
add_function_test(
    TestDrakeMath,
    "test_the_cost_integrates_the_gradient_while_sliding",
    test_the_cost_integrates_the_gradient_while_sliding,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
