"""Test the Newton loop (`solve/loop.py`) and its stopping test.

`update_active_conditional` is launched directly with hand-built per-env data so
that each stop criterion (iteration cap, gradient norm, predicted decrease, step
size, step floor, and convergence to precision at the floor) fires on its own
env only, and the threshold follows the
momentum scale max(‖D r‖, ‖D A v‖, ‖D j‖). Here j = Σ_c J_cᵀ γ_c is the total
constraint impulse, so ∇ℓ = A v - r - j. The loop is then driven through
`SolverDrake.step()`: a one-iteration cap on a contact-heavy stack leaves a
finite state, tightening `newton_tolerance` never raises the final residual, a
light pendulum at a small step swings under the default tolerance, and a world
that converges in one iteration matches itself simulated alone beside a
still-iterating world.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake, SolveStatus
from drake_warp.params import DrakeParams
from drake_warp.solve.assembly import update_active_conditional
from unittest_utils import add_function_test, get_test_devices


class TestDrakeNewtonLoop(unittest.TestCase):
    """Test the Newton loop and its stopping test."""


DT = 0.005
MAX_CONTACT = 32
HALF = 0.02


# -- the stopping test, in isolation -----------------------------------------


def _launch_update_active(
    device,
    *,
    max_iterations,
    closing,
    tol,
    rows,
    return_status=False,
    require_stationarity=False,
):
    """Run `update_active_conditional` with one dict of inputs per env.

    D = I, so the momentum scale is max(|r|, |∇ℓ + r + j|, |j|) of the row
    and `tol` is the relative tolerance. Returns the arrays it may have written:
    `(iterations, ls_total, active, converged, scaled_tolerance, active_count)`.
    """
    E = len(rows)
    N = 3

    def col(name, dtype=np.float32):
        return np.array([r[name] for r in rows], dtype=dtype)

    def mat(name):
        return wp.array(
            np.stack([np.asarray(r[name], dtype=np.float32) for r in rows]),
            dtype=wp.float32,
            device=device,
        )

    grad = mat("grad")
    r_env = mat("r")
    constraint_impulse = mat("j")
    dof_impulse = wp.zeros((E, N), dtype=wp.float32, device=device)
    d_scale = wp.full((E, N), 1.0, dtype=wp.float32, device=device)
    alpha = wp.array(col("alpha"), dtype=wp.float32, device=device)
    dell0 = wp.array(col("dell0"), dtype=wp.float32, device=device)
    step_norm_sq = wp.array(
        col("step_norm_sq"), dtype=wp.float32, device=device
    )
    direction_kind = wp.array(
        [r.get("direction_kind", 1) for r in rows], dtype=int, device=device
    )
    ls_iterations = wp.array(col("ls", np.int32), dtype=int, device=device)
    ls_total = wp.array(col("ls_total", np.int32), dtype=int, device=device)
    iterations = wp.array(col("k", np.int32), dtype=int, device=device)
    active = wp.array(col("active", np.int32), dtype=int, device=device)
    converged = wp.zeros(E, dtype=int, device=device)
    scaled_tolerance = wp.zeros(E, dtype=wp.float32, device=device)
    active_count = wp.zeros(1, dtype=int, device=device)
    status = wp.array(
        np.array([r.get("status", 0) for r in rows], dtype=np.int32),
        dtype=int,
        device=device,
    )

    wp.launch(
        update_active_conditional,
        dim=E,
        inputs=[
            N,
            int(max_iterations),
            int(closing),
            require_stationarity,
            float(tol),
            d_scale,
            grad,
            r_env,
            constraint_impulse,
            dof_impulse,
            alpha,
            dell0,
            step_norm_sq,
            direction_kind,
            ls_iterations,
            status,
            ls_total,
            iterations,
            active,
            converged,
            scaled_tolerance,
            active_count,
            wp.full(E, -1, dtype=int, device=device),
        ],
        device=device,
    )
    result = (
        iterations.numpy(),
        ls_total.numpy(),
        active.numpy(),
        converged.numpy(),
        scaled_tolerance.numpy(),
        int(active_count.numpy()[0]),
    )
    return (*result, status.numpy()) if return_status else result


def _row(**overrides):
    """Build an env row that no criterion stops.

    It has a large gradient, decrease and step, on a momentum scale near 1.

    r is a unit vector orthogonal to ∇ℓ, so the scale is |A v| = √(1 + |∇ℓ|²):
    √2 for this row, and 1 to float32 for the small gradients that are meant to
    pass.
    """
    row = {
        "grad": [1.0, 0.0, 0.0],
        "r": [0.0, 1.0, 0.0],
        "j": [0.0, 0.0, 0.0],
        "alpha": 1.0,
        "dell0": -1.0,
        "step_norm_sq": 1.0,
        "ls": 3,
        "ls_total": 10,
        "k": 1,
        "active": 1,
    }
    row.update(overrides)
    return row


def test_each_stop_criterion_fires_in_isolation(test, device):
    """Each criterion stops only the env it targets.

    `tol = 1e-2` on the default row's momentum scale of √2, so the decrease
    criterion needs -∇ℓᵀΔv ≤ 2e-4 and the step criterion ‖D⁻¹ α Δv‖ ≤ 1.4e-2.
    The env that hits the iteration cap prints the solver's warning, which is
    why this test runs without output checking.
    """
    tol = 1.0e-2
    ulp = float(np.finfo(np.float32).eps)
    rows = [
        _row(active=0, k=2, grad=[0.0, 0.0, 0.0]),  # 0: inactive, untouched
        _row(
            k=4, grad=[0.0, 0.0, 0.0]
        ),  # 1: gradient converges at the iteration cap (k becomes 5)
        _row(grad=[1.0e-3, 0.0, 0.0]),  # 2: gradient
        _row(dell0=-0.5e-4),  # 3: predicted decrease (sqrt(2 dl) = 7e-3)
        _row(
            step_norm_sq=(4.0 * ulp) ** 2
        ),  # 4: step at the float32 floor, under tol: converges
        _row(),  # 5: nothing fires
        _row(alpha=0.0, dell0=1.0),  # 6: non-descent direction, no step: stops
        _row(dell0=-1.0e-3),  # 7: decrease too large for the criterion
        _row(
            step_norm_sq=(0.5 * tol) ** 2
        ),  # 8: step under tol, far above the floor: converges
        _row(
            alpha=0.5, dell0=-1.0
        ),  # 9: damping a large full direction cannot establish progress
    ]
    iterations, ls_total, active, converged, _, count = _launch_update_active(
        device, max_iterations=5, closing=1, tol=tol, rows=rows
    )

    # Closing an iteration counts it and folds this step's line-search trips
    # into the total, on active envs only.
    np.testing.assert_array_equal(iterations, [2, 5, 2, 2, 2, 2, 2, 2, 2, 2])
    np.testing.assert_array_equal(
        ls_total, [10, 13, 13, 13, 13, 13, 13, 13, 13, 13]
    )

    np.testing.assert_array_equal(active, [0, 0, 0, 0, 0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(converged, [0, 1, 1, 1, 1, 0, 0, 0, 1, 0])
    test.assertEqual(count, 3)

    # With stationarity required, a small decrease (row 3) or step (row 8)
    # no longer stops a solve. The gradient criterion still stops row 2.
    _, _, active, converged, _, _ = _launch_update_active(
        device,
        max_iterations=5,
        closing=1,
        tol=tol,
        rows=[rows[2], rows[3], rows[8]],
        require_stationarity=True,
    )
    np.testing.assert_array_equal(active, [0, 1, 1])
    np.testing.assert_array_equal(converged, [1, 0, 0])


def test_step_threshold_ignores_the_constraint_impulse(test, device):
    """A large constraint impulse alone does not pass a short step.

    A stiff contact early in a solve carries an impulse far above the momentum
    terms while its Hessian keeps the step small; scaling the step threshold
    by that impulse would stop the solve before the contact resolves.
    """
    tol = 1.0e-2
    # `A v = g + r + j = (0, 1, 0)`: momentum scale 1, impulse 100, and an
    # unresolved gradient of 100. The gradient threshold is ~1, the step
    # threshold ~1e-2.
    big = {"grad": [0.0, 0.0, -100.0], "j": [0.0, 0.0, 100.0], "dell0": -1e2}
    rows = [
        _row(**big, step_norm_sq=0.1**2),  # step above the momentum scale
        _row(**big, step_norm_sq=1.0e-3**2),  # step under it: converges
    ]
    _, _, active, converged, threshold, count = _launch_update_active(
        device, max_iterations=5, closing=1, tol=tol, rows=rows
    )
    test.assertTrue(np.all(threshold > 0.5))
    np.testing.assert_array_equal(active, [1, 0])
    np.testing.assert_array_equal(converged, [0, 1])
    test.assertEqual(count, 1)


def test_step_floor_stagnates_only_below_the_tolerance(test, device):
    """A step under `tol` converges; a floor-sized one may stagnate.

    Stagnation applies only when `tol` is below the float32 floor.

    The default row's scale is √2, so the floor is about 1.35e-6.
    """
    ulp = float(np.finfo(np.float32).eps)
    rows = [
        _row(step_norm_sq=(4.0 * ulp) ** 2),  # floor-sized step
        _row(step_norm_sq=1.0e-18),  # step under the tiny threshold
    ]
    _, _, active, converged, threshold, count, status = _launch_update_active(
        device,
        max_iterations=5,
        closing=1,
        tol=1.0e-8,
        rows=rows,
        return_status=True,
    )
    test.assertTrue(np.all(threshold < 8.0 * ulp))
    np.testing.assert_array_equal(active, [0, 0])
    np.testing.assert_array_equal(converged, [0, 1])
    np.testing.assert_array_equal(status, [-3, 0])
    test.assertEqual(count, 0)


def test_floor_step_after_a_small_decrement_converges_to_precision(
    test, device
):
    """With stationarity required, a floor-sized step can still converge.

    It converges to precision only along a Newton direction whose decrement
    was within θ²: the step leaves v at the iterate that decrement describes.
    `tol = 1e-2` gives θ = 1e-2 (√3 + √2) on the default row, so θ² ≈ 1e-3,
    and the floor is about 1.35e-6.
    """
    ulp = float(np.finfo(np.float32).eps)
    floor_step = (4.0 * ulp) ** 2
    rows = [
        _row(step_norm_sq=floor_step, dell0=-1.0e-6),  # 0: precision
        _row(step_norm_sq=floor_step, dell0=-1.0),  # 1: decrement too large
        _row(
            step_norm_sq=floor_step, dell0=-1.0e-6, direction_kind=0
        ),  # 2: diagonal fallback has no decrement
        _row(step_norm_sq=1.0e-4, dell0=-1.0e-6),  # 3: above the floor
    ]
    _, _, active, converged, _, count, status = _launch_update_active(
        device,
        max_iterations=5,
        closing=1,
        tol=1.0e-2,
        rows=rows,
        return_status=True,
        require_stationarity=True,
    )
    np.testing.assert_array_equal(active, [0, 0, 0, 1])
    np.testing.assert_array_equal(converged, [1, 0, 0, 0])
    np.testing.assert_array_equal(
        status,
        [
            SolveStatus.CONVERGED_TO_PRECISION,
            SolveStatus.STAGNATION,
            SolveStatus.STAGNATION,
            SolveStatus.CONVERGED,
        ],
    )
    test.assertEqual(count, 1)

    # Without the requirement, the decrease criterion converges row 0.
    _, _, _, converged, _, _, status = _launch_update_active(
        device,
        max_iterations=5,
        closing=1,
        tol=1.0e-2,
        rows=rows[:1],
        return_status=True,
    )
    np.testing.assert_array_equal(converged, [1])
    np.testing.assert_array_equal(status, [SolveStatus.CONVERGED])


def test_decrease_and_step_criteria_wait_for_a_first_iteration(test, device):
    """No env stops on decrease or step before its first iteration."""
    tol = 1.0e-2
    rows = [
        _row(k=0, dell0=-1.0e-8, step_norm_sq=0.0),  # both would fire at k > 0
        _row(
            k=0, grad=[1.0e-3, 0.0, 0.0]
        ),  # the gradient criterion needs no iteration
    ]
    iterations, ls_total, active, converged, _, count = _launch_update_active(
        device, max_iterations=5, closing=0, tol=tol, rows=rows
    )
    # Not closing an iteration: nothing is counted.
    np.testing.assert_array_equal(iterations, [0, 0])
    np.testing.assert_array_equal(ls_total, [10, 10])
    np.testing.assert_array_equal(active, [1, 0])
    np.testing.assert_array_equal(converged, [0, 1])
    test.assertEqual(count, 1)


def test_tolerance_follows_the_momentum_scale(test, device):
    """Scale the threshold by ‖D A 𝟙‖ + max(‖D r‖, ‖D A v‖, ‖D j‖).

    With D = I and three DOFs, ‖D A 𝟙‖ = √3. A zero problem with a zero
    gradient must pass, and so must a gradient far above ε times the momentum
    scale but within ε√3.
    """
    tol = 1.0e-2
    rows = [
        _row(grad=[0.5, 0.0, 0.0]),  # 0: scale sqrt(1.25): 0.5 > 1.1e-2
        _row(
            grad=[0.5, 0.0, 0.0], r=[0.0, 100.0, 0.0]
        ),  # 1: free-motion momentum 100: tol ~ 1
        _row(
            grad=[0.5, 0.0, 0.0], r=[0.0, 0.0, 0.0], j=[0.0, 100.0, 0.0]
        ),  # 2: constraint impulse 100: tol ~ 1
        _row(
            grad=[0.5, 0.0, 0.0], r=[0.0, 50.0, 0.0], j=[0.0, -100.0, 0.0]
        ),  # 3: |A v| = 50, |j| = 100: tol = 1
        _row(
            grad=[0.0, 0.0, 0.0], r=[0.0, 0.0, 0.0]
        ),  # 4: nothing to solve: zero scale, zero gradient
        _row(
            grad=[1.0e-2, 0.0, 0.0], r=[0.0, 0.0, 1.0e-2]
        ),  # 5: near rest: scale ~1.4e-2, tol ~1.75e-2
    ]
    _, _, active, converged, scaled_tolerance, count = _launch_update_active(
        device, max_iterations=5, closing=1, tol=tol, rows=rows
    )
    np.testing.assert_array_equal(active, [1, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(converged, [0, 1, 1, 1, 1, 1])
    test.assertEqual(count, 1)
    scale = np.array([np.sqrt(1.25), 100.0, 100.0, 100.0, 0.0, np.sqrt(2e-4)])
    np.testing.assert_allclose(
        scaled_tolerance, tol * (np.sqrt(3.0) + scale), rtol=1.0e-3
    )


def test_iteration_cap_is_exact(test, device):
    """Stop at iteration k = `max_iterations` and not one earlier."""
    rows = [_row(k=2), _row(k=3)]
    iterations, _, active, converged, _, count = _launch_update_active(
        device, max_iterations=4, closing=1, tol=1.0e-2, rows=rows
    )
    np.testing.assert_array_equal(iterations, [3, 4])
    np.testing.assert_array_equal(active, [1, 0])
    np.testing.assert_array_equal(converged, [0, 0])
    test.assertEqual(count, 1)


def test_rejected_steps_are_not_convergence(test, device):
    """A rejected or non-descent step needs residual convergence."""
    rows = [
        _row(alpha=0.0, dell0=1.0, step_norm_sq=0.0, status=-2),
        _row(alpha=0.0, dell0=-1.0, step_norm_sq=0.0, status=-5),
        _row(k=4),
        _row(
            alpha=0.0,
            dell0=1.0,
            step_norm_sq=0.0,
            status=-2,
            grad=[0.0, 0.0, 0.0],
        ),
    ]
    _, _, active, converged, thresholds, count, status = _launch_update_active(
        device,
        max_iterations=5,
        closing=1,
        tol=1e-2,
        rows=rows,
        return_status=True,
    )
    np.testing.assert_array_equal(active, [0, 0, 0, 0])
    np.testing.assert_array_equal(converged, [0, 0, 0, 1])
    np.testing.assert_array_equal(status, [-2, -5, -4, 0])
    test.assertEqual(count, 0)
    test.assertTrue(np.all(thresholds[:3] < 1.0))


# -- the loop, through the solver ---------------------------------------------


def _stacked_cubes(device, num_worlds=2):
    """Build `two_cubes` as a slightly interpenetrating, kicked stack."""
    rng = np.random.default_rng(0xC0DE)
    scene = fixtures.two_cubes(
        device=device,
        num_worlds=num_worlds,
        rigid_contact_max=MAX_CONTACT * num_worlds,
    )
    state = scene.newton_state
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(num_worlds):
        bq = env * 14
        joint_q[bq : bq + 7] = [0.0, 0.0, 0.019, 0.0, 0.0, 0.0, 1.0]
        joint_q[bq + 7 : bq + 14] = [0.0, 0.0, 0.058, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 12 : env * 12 + 12] = 0.2 * rng.standard_normal(12)
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    newton.eval_fk(scene.newton_model, state.joint_q, state.joint_qd, state)
    return scene


def _free_cubes(device, poses):
    """Build `free_cube` with one world per `(z, qd)` in `poses`.

    Each cube is at x = 0.35 over the ground.
    """
    num_worlds = len(poses)
    scene = fixtures.free_cube(
        device=device,
        num_worlds=num_worlds,
        rigid_contact_max=MAX_CONTACT * num_worlds,
    )
    state = scene.newton_state
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env, (z, qd) in enumerate(poses):
        joint_q[env * 7 : env * 7 + 7] = [0.35, 0.0, z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = qd
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)
    newton.eval_fk(scene.newton_model, state.joint_q, state.joint_qd, state)
    return scene


def _solver(scene, **config):
    """Build a `SolverDrake` and the collision pipeline for `scene`."""
    cfg = replace(DrakeParams(), max_rigid_contacts=MAX_CONTACT, **config)
    solver = SolverDrake(scene.newton_model, config=cfg)
    pipeline = scene.collision_pipeline()
    return solver, pipeline, pipeline.contacts()


def _step(scene, solver, pipeline, contacts, state_in, state_out):
    """Collide and step once; return the states swapped for the next."""
    state_in.clear_forces()
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, scene.newton_control, contacts, DT)
    return state_out, state_in


def _run(scene, steps, **config):
    """Step `scene` `steps` times. Returns the solver and the final state."""
    solver, pipeline, contacts = _solver(scene, **config)
    state_a, state_b = scene.newton_state, scene.newton_model.state()
    for _ in range(steps):
        state_a, state_b = _step(
            scene, solver, pipeline, contacts, state_a, state_b
        )
    wp.synchronize_device(scene.newton_model.device)
    return solver, state_a


def test_one_iteration_cap_leaves_a_finite_usable_state(test, device):
    """One Newton iteration per step keeps a contact stack finite.

    The stack also stays grounded.

    The cap fires on every step with live contact, so each prints the solver's
    warning; this test therefore runs without output checking.
    """
    scene = _stacked_cubes(device)
    solver, pipeline, contacts = _solver(scene, newton_max_iterations=1)
    state_a, state_b = scene.newton_state, scene.newton_model.state()
    capped_steps = 0
    for _ in range(40):
        state_a, state_b = _step(
            scene, solver, pipeline, contacts, state_a, state_b
        )
        result = solver.last_solve_result
        iterations = result.newton_iterations_env.numpy()
        test.assertTrue(np.all(iterations <= 1))
        if np.any(result.converged_env.numpy() == 0):
            capped_steps += 1
        q = state_a.joint_q.numpy()
        qd = state_a.joint_qd.numpy()
        test.assertTrue(np.all(np.isfinite(q)))
        test.assertTrue(np.all(np.isfinite(qd)))
    test.assertGreater(
        capped_steps,
        0,
        "the cap never bound, so the fixture is not contact-heavy",
    )

    q = state_a.joint_q.numpy().reshape(-1, 7)
    qd = state_a.joint_qd.numpy().reshape(-1, 6)
    # Usable: the cubes are still near the ground and not flying apart.
    test.assertTrue(np.all(q[:, 2] > -0.05))
    test.assertTrue(np.all(q[:, 2] < 0.3))
    test.assertTrue(np.all(np.abs(qd) < 5.0))
    # Quaternions are still unit length after 40 capped steps.
    np.testing.assert_allclose(
        np.linalg.norm(q[:, 3:7], axis=1), 1.0, rtol=0, atol=1.0e-4
    )


def test_capped_contact_step_does_not_converge(test, device):
    scene = _stacked_cubes(device, 1)
    solver, _ = _run(
        scene, 1, contact_stiffness=1.0e6, line_search_alpha_max=1.0e-7
    )
    solve = solver.convex_solve
    residual = np.linalg.norm(solve.d_scale.numpy() * solve.grad.numpy())
    test.assertGreater(residual, solve.scaled_tolerance.numpy()[0])
    test.assertEqual(solve.converged_env.numpy()[0], 0)
    test.assertEqual(solve.ls_status.numpy()[0], SolveStatus.STAGNATION)


def test_tightening_newton_tolerance_never_raises_the_residual(test, device):
    """Never raise the final cost by tightening `newton_tolerance`.

    While the gradient criterion decides, ‖D ∇ℓ‖ must not grow either.
    """
    # 1e-5 is the tightest these f32 stacks converge to; below it a world may
    # stagnate at the step floor, which is not convergence.
    tolerances = (1.0e-2, 1.0e-4, 1.0e-5)
    residuals, thresholds, costs, iterations = [], [], [], []
    for tol in tolerances:
        scene = _stacked_cubes(device)
        solver, _ = _run(scene, 1, newton_tolerance=tol)
        result = solver.last_solve_result
        grad = result.grad.numpy().astype(np.float64)
        d_scale = solver.convex_solve.d_scale.numpy().astype(np.float64)
        residuals.append(np.linalg.norm(d_scale * grad, axis=1))
        thresholds.append(
            solver.convex_solve.scaled_tolerance.numpy().astype(np.float64)
        )
        costs.append(
            result.momentum_cost.numpy().astype(np.float64)
            + result.cost_c.numpy()
        )
        iterations.append(result.newton_iterations_env.numpy())
        test.assertTrue(
            np.all(result.converged_env.numpy() == 1),
            f"tol {tol}: did not converge",
        )
    for i in range(1, len(tolerances)):
        # A tighter tolerance takes at least as many iterations, and the exact
        # line search makes the cost monotone in them. Equality is allowed: a
        # solve that already sits at the f32 floor cannot improve.
        test.assertTrue(
            np.all(iterations[i] >= iterations[i - 1]), f"{iterations}"
        )
        test.assertTrue(
            np.all(costs[i] <= costs[i - 1] + 1.0e-6 * np.abs(costs[i - 1])),
            f"{costs}",
        )
        # A run the gradient criterion stopped ends no worse than a looser one.
        # A run the f32 floor stopped leaves rounding noise in the gradient,
        # above its threshold, which is compared to nothing.
        on_gradient = residuals[i] <= thresholds[i]
        test.assertTrue(
            np.all(
                (residuals[i] <= residuals[i - 1] * (1.0 + 1.0e-4) + 1.0e-9)
                | ~on_gradient
            ),
            f"{residuals}",
        )
    test.assertTrue(np.any(iterations[-1] > iterations[0]))


def test_light_pendulum_at_a_small_step_swings(test, device):
    """Swing a 4 g pendulum at h = 3e-4 s under the default tolerance.

    The D-scaled free-motion momentum of this pendulum is about 1e-5 √J per
    step, so an absolute term in the tolerance that is not negligible against it
    would stop the solve at the warm start and freeze the pendulum. The analytic
    small-angle solution is θ(t) = θ₀ cos(√(g/L) t).
    """
    dt, g, theta0, duration = 3.0e-4, 10.0, 0.05, 0.25
    builder = newton.ModelBuilder(gravity=(0.0, -g, 0.0), up_axis=newton.Axis.Y)
    link = builder.add_link()
    builder.add_shape_sphere(link, radius=0.01)
    joint = builder.add_joint_revolute(
        parent=-1,
        child=link,
        axis=newton.Axis.Z,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(0.0, 1.0, 0.0), wp.quat_identity()),
    )
    builder.add_articulation([joint])
    model = builder.finalize(device=device)
    joint_q = model.joint_q.numpy()
    joint_q[0] = theta0
    model.joint_q.assign(joint_q)
    state_a, state_b = model.state(), model.state()
    state_a.joint_q.assign(model.joint_q)
    newton.eval_fk(model, state_a.joint_q, state_a.joint_qd, state_a)

    solver = SolverDrake(model)
    steps = round(duration / dt)
    for _ in range(steps):
        solver.step(state_a, state_b, None, None, dt)
        state_a, state_b = state_b, state_a
    theta = float(state_a.joint_q.numpy()[0])
    expected = theta0 * np.cos(np.sqrt(g) * steps * dt)
    test.assertAlmostEqual(theta, expected, delta=1.0e-3)


def test_converged_world_is_untouched_by_a_still_iterating_neighbour(
    test, device
):
    """A world that exits after one iteration matches itself alone.

    World 0 hangs at rest in free fall with no contact, so its plain quadratic
    converges on the first Newton iteration; world 1 lands with spin and keeps
    iterating. The early exit must leave world 0 identical to a one-world model.
    """
    high = (1.0, [0.0] * 6)
    landing = (0.0195, [0.3, 0.0, -1.0, 2.0, 1.0, 6.0])
    steps = 40

    pair_scene = _free_cubes(device, [high, landing])
    pair_solver, pair_pipeline, pair_contacts = _solver(pair_scene)
    state_a, state_b = pair_scene.newton_state, pair_scene.newton_model.state()
    state_a, state_b = _step(
        pair_scene, pair_solver, pair_pipeline, pair_contacts, state_a, state_b
    )
    first = pair_solver.last_solve_result
    iterations = first.newton_iterations_env.numpy()
    converged = first.converged_env.numpy()
    test.assertEqual(iterations[0], 1)
    test.assertEqual(converged[0], 1)
    test.assertGreater(
        iterations[1],
        1,
        "the landing world must keep iterating after world 0 exits",
    )
    for _ in range(steps - 1):
        state_a, state_b = _step(
            pair_scene,
            pair_solver,
            pair_pipeline,
            pair_contacts,
            state_a,
            state_b,
        )
    wp.synchronize_device(device)
    pair_q = state_a.joint_q.numpy().reshape(2, 7)
    pair_qd = state_a.joint_qd.numpy().reshape(2, 6)

    _, alone_high = _run(_free_cubes(device, [high]), steps)
    _, alone_landing = _run(_free_cubes(device, [landing]), steps)

    # The converged world took the same single-iteration path either way.
    np.testing.assert_allclose(
        pair_q[0], alone_high.joint_q.numpy(), rtol=0, atol=1.0e-6
    )
    np.testing.assert_allclose(
        pair_qd[0], alone_high.joint_qd.numpy(), rtol=0, atol=1.0e-6
    )
    # Free fall from rest: still at x = 0.35, upright, and falling.
    test.assertLess(pair_q[0, 2], high[0])
    np.testing.assert_allclose(pair_q[0, :2], [0.35, 0.0], rtol=0, atol=1.0e-6)
    np.testing.assert_allclose(
        pair_q[0, 3:7], [0.0, 0.0, 0.0, 1.0], rtol=0, atol=1.0e-6
    )
    # The iterating world is the same physics; its f32 reductions may reorder.
    np.testing.assert_allclose(
        pair_q[1], alone_landing.joint_q.numpy(), rtol=0, atol=1.0e-4
    )
    np.testing.assert_allclose(
        pair_qd[1], alone_landing.joint_qd.numpy(), rtol=0, atol=1.0e-3
    )


devices = get_test_devices()
add_function_test(
    TestDrakeNewtonLoop,
    "test_rejected_steps_are_not_convergence",
    test_rejected_steps_are_not_convergence,
    devices=devices,
    check_output=False,
)

add_function_test(
    TestDrakeNewtonLoop,
    "test_each_stop_criterion_fires_in_isolation",
    test_each_stop_criterion_fires_in_isolation,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_step_threshold_ignores_the_constraint_impulse",
    test_step_threshold_ignores_the_constraint_impulse,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_step_floor_stagnates_only_below_the_tolerance",
    test_step_floor_stagnates_only_below_the_tolerance,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_floor_step_after_a_small_decrement_converges_to_precision",
    test_floor_step_after_a_small_decrement_converges_to_precision,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_decrease_and_step_criteria_wait_for_a_first_iteration",
    test_decrease_and_step_criteria_wait_for_a_first_iteration,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_tolerance_follows_the_momentum_scale",
    test_tolerance_follows_the_momentum_scale,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_iteration_cap_is_exact",
    test_iteration_cap_is_exact,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_one_iteration_cap_leaves_a_finite_usable_state",
    test_one_iteration_cap_leaves_a_finite_usable_state,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_capped_contact_step_does_not_converge",
    test_capped_contact_step_does_not_converge,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_tightening_newton_tolerance_never_raises_the_residual",
    test_tightening_newton_tolerance_never_raises_the_residual,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_light_pendulum_at_a_small_step_swings",
    test_light_pendulum_at_a_small_step_swings,
    devices=devices,
)
add_function_test(
    TestDrakeNewtonLoop,
    "test_converged_world_is_untouched_by_a_still_iterating_neighbour",
    test_converged_world_is_untouched_by_a_still_iterating_neighbour,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_progress_uses_the_full_newton_direction(test, device):
    """Only a Newton direction can satisfy the decrement criterion."""
    rows = [
        # Large step: only the decrease criterion is probed here.
        _row(alpha=1e-12, dell0=-1.0, status=-5),
        _row(alpha=0.5, dell0=-1.0),
        _row(direction_kind=0, dell0=-1e-8),
        _row(direction_kind=1, dell0=-1e-8),
        _row(direction_kind=-1, alpha=0.0, dell0=0.0, step_norm_sq=0.0),
        _row(direction_kind=1, alpha=0.3, dell0=-1e-8),
    ]
    _, _, active, converged, threshold, _, status = _launch_update_active(
        device,
        max_iterations=5,
        closing=1,
        tol=1e-2,
        rows=rows,
        return_status=True,
    )
    test.assertTrue(
        np.all(threshold < 1.0)
    )  # Every residual exceeds tolerance.
    np.testing.assert_array_equal(converged, [0, 0, 0, 1, 0, 1])
    np.testing.assert_array_equal(active, [1, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(status, [-5, 0, 0, 0, -2, 0])


add_function_test(
    TestDrakeNewtonLoop,
    "test_progress_uses_the_full_newton_direction",
    test_progress_uses_the_full_newton_direction,
    devices=get_test_devices(),
    check_output=False,
)
