"""Newton mimic constraints, solved as DOF-space couplers.

A mimic states q_f = coef0 + coef1 · q_l for follower f and leader l, authored
with `set_joint_mimic`. It is a position constraint, so `MimicCoupler` is a
near-rigid row (`drake_warp/constraints/__init__.py`) with residual g = q_f -
coef0 - coef1 q_l and bias v̂ = -g/(h + τ_d), rather than only driving v_c = v_f
- coef1 v_l to zero.

The coupler contributes J_cᵀ γ_c with J_c = [1, -coef1], so the leader takes a
reaction impulse and the Hessian block is a symmetric 2x2 on the coupled pair.
Its regularization is R = ρ w with w = 1/A_ff + coef1²/A_ll, where ρ = R/w is
the near-rigid scale β² h_e² / (4π² h (h + τ_d)) (`EPS` below).

A typical case is the Franka hand, whose `panda_finger_joint2` has a zero-gain
actuator and is driven only by the mimic.
"""

from __future__ import annotations

import itertools
import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.maps import Layout
from drake_warp.intake.mimic import mimic_coupler_rows
from drake_warp.intake.support import _check_supported_mimic_constraints
from drake_warp.params import DrakeParams
from drake_warp.solve import DrakeConvexSolve
from unittest_utils import add_function_test, get_test_devices


class TestDrakeMimicConstraints(unittest.TestCase):
    """See the module docstring."""


PARAMS = DrakeParams(max_rigid_contacts=16)
DT = 1.0 / 240.0

# `DrakeParams.beta` sets both the bias denominator dt + tau_d and the
# near-rigid regularization eps; the closed forms below are the same two the
# kernel is built from.
BETA = PARAMS.beta
TAU_D = BETA * max(DT, 1e-4) / np.pi
EPS = BETA**2 * max(DT, 1e-4) ** 2 / (4 * np.pi**2 * DT * (DT + TAU_D))


def _roll(model, solver, steps, *, q=None, qd=None, target=None, dt=DT):
    """Step `solver` and return the per-step `joint_q`, `joint_qd` history."""
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    if q is not None:
        buf = state_0.joint_q.numpy()
        buf[: len(q)] = q
        state_0.joint_q.assign(buf)
    if qd is not None:
        buf = state_0.joint_qd.numpy()
        buf[: len(qd)] = qd
        state_0.joint_qd.assign(buf)
    if target is not None:
        buf = control.joint_target_q.numpy()
        buf[: len(target)] = target
        control.joint_target_q.assign(buf)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    history = []
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, dt)
        state_0, state_1 = state_1, state_0
        history.append(
            (state_0.joint_q.numpy().copy(), state_0.joint_qd.numpy().copy())
        )
    return history


# ---------------------------------------------------------------------------
# What the constraint does
# ---------------------------------------------------------------------------


def test_a_mimicked_joint_tracks_its_leader(test, device):
    """A zero-gain follower joint tracks its leader through the mimic alone.

    The same model is built with and without the mimic; without it nothing
    drives the follower and it stays at its initial position.
    """
    coupled = fixtures.mimic_gripper(leader_gain=500.0, device=device)
    q = _roll(
        coupled.newton_model,
        SolverDrake(coupled.newton_model, config=PARAMS),
        400,
        q=[0.02, 0.02],
        target=[-0.01, 0.0],
    )[-1][0]
    np.testing.assert_allclose(
        q[0],
        -0.01,
        rtol=1e-06,
        atol=0.0001,
        err_msg="leader should reach its target",
    )
    np.testing.assert_allclose(
        q[1],
        q[0],
        rtol=1e-06,
        atol=1e-06,
        err_msg="follower should track the leader",
    )

    free = fixtures.mimic_gripper(mimic=False, leader_gain=500.0, device=device)
    q_free = _roll(
        free.newton_model,
        SolverDrake(free.newton_model, config=PARAMS),
        400,
        q=[0.02, 0.02],
        target=[-0.01, 0.0],
    )[-1][0]
    np.testing.assert_allclose(q_free[0], -0.01, rtol=1e-06, atol=0.0001)
    np.testing.assert_allclose(
        q_free[1],
        0.02,
        rtol=1e-06,
        atol=1e-09,
        err_msg="no mimic, nothing to move the follower",
    )


def test_the_coupler_drives_out_a_position_error(test, device):
    """A position violation decays at the closed-form near-rigid rate.

    One step from rest reaches v_c = v̂/(1 + ρ), so the first step multiplies
    the violation by 1 - h/((h + τ_d)(1 + ρ)). A velocity-only coupler would
    leave the ratio at exactly 1.
    """
    scene = fixtures.mimic_gripper(device=device)
    g0 = 0.05
    history = _roll(
        scene.newton_model,
        SolverDrake(scene.newton_model, config=PARAMS),
        6,
        q=[0.0, g0],
    )
    violations = [q[1] - q[0] for q, _ in history]

    expected_ratio = 1.0 - DT / ((DT + TAU_D) * (1.0 + EPS))
    np.testing.assert_allclose(
        violations[0] / g0, expected_ratio, rtol=0.005, atol=1e-12
    )

    # Later ratios depart from the closed form once the leader is moving too,
    # so only continued decay is checked.
    for before, after in itertools.pairwise(violations):
        assert abs(after) <= 0.25 * abs(before)


def _mimic_solve(device, leader_limit=None):
    """A converged solve over a coupler that starts with a position error."""
    scene = fixtures.mimic_gripper(device=device, leader_limit=leader_limit)
    model, state = scene.newton_model, scene.newton_state
    # A softer `beta` than the default, so float32 cancellation in a central
    # difference of the cost stays small.
    config = replace(PARAMS, beta=0.5)
    state.joint_q.assign(np.array([0.0, 0.05], dtype=np.float32))
    state.joint_qd.assign(np.array([0.03, -0.02], dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    control = model.control()
    pairs = fixtures.build_patches(model, config)
    _contact, dyn = fixtures.compute_patches(
        pairs, state, None, control=control, dt=DT
    )
    solve = DrakeConvexSolve(pairs.dynamics, pairs, config=config)
    solve.solve(
        dyn,
        pairs.dynamics.free_motion.free_motion_joint_r,
        DT,
        state=state,
        joint_target_q=None,
        joint_target_vel=None,
    )
    wp.synchronize_device(device)
    return dyn, solve


def test_the_coupler_gradient_is_the_derivative_of_its_cost(test, device):
    """The reported cost is the integral of the gradient the coupler produces.

    Cost and gradient are evaluated at velocities away from the solution, where
    the coupler row carries a residual, and a central difference of the cost
    must give back the gradient. A coupler cost with the wrong sign would not.
    """
    dyn, solve = _mimic_solve(device)
    E, N = solve.num_envs, solve.dof_per_env

    def evaluate(v):
        solve.v_flat.assign(np.asarray(v, dtype=np.float32))
        solve._eval_state(dyn, DT, solve._ones_envs)
        wp.synchronize_device(device)
        cost = solve.momentum_cost.numpy() + solve.cost_c.numpy()
        return cost.astype(np.float64), solve.grad.numpy().astype(np.float64)

    v0 = np.array([0.04, -0.03] * E)
    _cost, grad = evaluate(v0)
    assert np.all(solve.cost_c.numpy() > 0.0)
    h = 3.0e-4
    grad_fd = np.zeros((E, N))
    for i in range(E * N):
        step = np.zeros(E * N)
        step[i] = h
        cost_p, _ = evaluate(v0 + step)
        cost_m, _ = evaluate(v0 - step)
        grad_fd[i // N, i % N] = (cost_p[i // N] - cost_m[i // N]) / (2.0 * h)
    np.testing.assert_allclose(
        grad, grad_fd, rtol=2e-3, atol=1e-4 * np.abs(grad).max()
    )


def test_gear_ratio_and_offset_are_honored(test, device):
    """The follower settles at `coef0 + coef1 * q_leader`."""
    scene = fixtures.mimic_gripper(
        coef0=0.03, coef1=2.0, leader_gain=500.0, device=device
    )
    q = _roll(
        scene.newton_model,
        SolverDrake(scene.newton_model, config=PARAMS),
        600,
        q=[0.0, 0.0],
        target=[-0.01, 0.0],
    )[-1][0]
    np.testing.assert_allclose(q[0], -0.01, rtol=1e-06, atol=0.0001)
    np.testing.assert_allclose(q[1], 0.03 + 2.0 * q[0], rtol=1e-06, atol=1e-06)


def test_the_leader_takes_the_reaction(test, device):
    """The coupler impulse J_cᵀ γ_c reaches both dofs.

    Two fingers of equal inertia with no actuation and a unit-ratio coupler
    start with only the leader moving. The coupler is internal, so the
    generalized momentum `A(v_l + v_f)` is conserved and both dofs end at the
    mean velocity.
    """
    scene = fixtures.mimic_gripper(device=device)
    history = _roll(
        scene.newton_model,
        SolverDrake(scene.newton_model, config=PARAMS),
        4,
        qd=[1.0, 0.0],
    )
    _, qd = history[0]
    np.testing.assert_allclose(qd[0], 0.5, rtol=1e-06, atol=0.002)
    np.testing.assert_allclose(qd[1], 0.5, rtol=1e-06, atol=0.002)
    # Nothing else acts on either dof, so the velocity holds.
    np.testing.assert_allclose(history[-1][1][0], 0.5, rtol=1e-06, atol=0.002)


# ---------------------------------------------------------------------------
# How it enters the solve
# ---------------------------------------------------------------------------


def test_hessian_carries_the_coupler_block(test, device, block_size, path):
    """H - A equals J_cᵀ R⁻¹ J_c on the coupled pair, zero elsewhere.

    The diagonal of the block comes from `dof_hdiag`; the off-diagonal entries
    are placed by the thread-per-entry assembly inside its contraction and by
    the tiled assembly with an atomic after `tile_store`. The Cholesky block
    size selects the assembly, since a block size below the dof count routes
    the solve off the tiled path.

    The fixture has no joint limits or gains, so the coupler is the only
    contribution to `dof_hdiag`.
    """
    coef1 = 2.0
    scene = fixtures.mimic_gripper(coef1=coef1, device=device)
    model = scene.newton_model
    solver = SolverDrake(
        model,
        config=DrakeParams(
            max_rigid_contacts=16, cholesky_block_size=block_size
        ),
    )
    solve = solver.convex_solve
    assert (solve._tiled_solve is not None) == (path == "tiled")

    _roll(model, solver, 1, q=[0.01, 0.03])

    hessian = solver.last_solve_result.hessian.numpy()[0]
    a_env = solver.last_dynamics_result.dynamics_matrix_env.numpy()[0]
    follower = int(solve.constraints["couplers"].data.dof_follower.numpy()[0])
    leader = int(solve.constraints["couplers"].data.dof_leader.numpy()[0])
    r_inv = float(solve.constraints["couplers"].data.Rinv.numpy()[0, 0])
    assert (
        float(solve.constraints["couplers"].data.coef1.numpy()[0, 0]) == coef1
    )

    block = np.zeros_like(hessian)
    jacobian = np.zeros(hessian.shape[0])
    jacobian[follower] = 1.0
    jacobian[leader] = -coef1
    block = r_inv * np.outer(jacobian, jacobian)
    np.testing.assert_allclose(hessian - a_env, block, rtol=1e-5, atol=1e-4)


def _three_followers(device, ratios):
    """A fixed palm with one leader finger and three follower fingers.

    Each follower mimics the leader at its own ratio and has its own mass, so
    the three couplers have different weights. Dof 0 is the leader, dofs 1-3
    the followers.
    """
    w = newton.ModelBuilder()
    palm = w.add_link()
    joints = [
        w.add_joint_fixed(
            -1,
            palm,
            parent_xform=wp.transform(
                wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()
            ),
        )
    ]
    w.add_shape_box(
        palm,
        hx=0.05,
        hy=0.02,
        hz=0.02,
        cfg=fixtures.ShapeConfig(density=0.0, has_shape_collision=False),
    )
    for k in range(4):
        finger = w.add_link()
        joints.append(
            w.add_joint_prismatic(
                palm,
                finger,
                axis=(1.0, 0.0, 0.0),
                parent_xform=wp.transform(
                    wp.vec3(0.05 * k, 0.0, 0.0), wp.quat_identity()
                ),
            )
        )
        w.add_shape_box(
            finger,
            hx=0.01,
            hy=0.01,
            hz=0.03,
            cfg=fixtures.ShapeConfig(
                density=500.0 * (k + 1), has_shape_collision=False
            ),
        )
    w.add_articulation(joints)
    for k, ratio in enumerate(ratios):
        w.set_joint_mimic(joints[2 + k], joints[1], coeffs=(0.0, ratio))
    return w.finalize(device=device)


def test_each_of_three_couplers_keeps_its_own_weight_in_the_hessian(
    test, device, block_size, path
):
    """H - A is the sum of J_cᵀ R_c⁻¹ J_c over three couplers of one leader.

    The couplers differ in ratio and in the mass of their follower, so their
    weights differ and an off-diagonal entry that read another coupler's
    weight would show. One coupler cannot tell: its row is the only one.
    """
    ratios = (0.5, 2.0, -1.5)
    model = _three_followers(device, ratios)
    solver = SolverDrake(
        model,
        config=DrakeParams(
            max_rigid_contacts=16, cholesky_block_size=block_size
        ),
    )
    solve = solver.convex_solve
    assert (solve._tiled_solve is not None) == (path == "tiled")
    _roll(model, solver, 1, q=[0.01, 0.02, 0.03, 0.04])

    data = solve.constraints["couplers"].data
    followers = data.dof_follower.numpy()
    leaders = data.dof_leader.numpy()
    r_inv = data.Rinv.numpy()[0]
    coef1 = data.coef1.numpy()[0]
    assert len(followers) == 3 and len(set(r_inv.tolist())) == 3, r_inv

    hessian = solve.hessian.numpy()[0]
    a_env = solver.last_dynamics_result.dynamics_matrix_env.numpy()[0]
    expected = np.zeros_like(hessian)
    for k in range(3):
        jacobian = np.zeros(hessian.shape[0])
        jacobian[int(followers[k])] = 1.0
        jacobian[int(leaders[k])] = -float(coef1[k])
        expected += float(r_inv[k]) * np.outer(jacobian, jacobian)
    np.testing.assert_allclose(hessian - a_env, expected, rtol=1e-5, atol=1e-4)


def test_the_line_search_lands_where_the_cost_stops_falling(test, device):
    """Along the Newton direction the step has a zero slope of the true cost.

    From a point away from the solution the cost, momentum plus coupler, is
    quadratic along the Newton direction, so the exact line search must return
    the full step and the central difference of the cost at that step must
    vanish against the slope at the start. The search evaluates the coupler row
    at the trial velocity v + α Δv, so a wrong sign on α Δv lands elsewhere.
    The step limit is above one so that a wrong step is not clamped to it.
    """
    dyn, solve = _mimic_solve(device)
    E = solve.num_envs

    def cost_at(v):
        solve.v_flat.assign(np.asarray(v, dtype=np.float32))
        solve._eval_state(dyn, DT, solve._ones_envs)
        wp.synchronize_device(device)
        total = solve.momentum_cost.numpy() + solve.cost_c.numpy()
        return total.astype(np.float64)

    v0 = np.array([0.3, -0.3] * E)
    cost_at(v0)
    solve.newton_active.fill_(1)
    solve._solve_newton_direction(dyn)
    dv = solve.dv_flat.numpy().astype(np.float64)
    assert np.abs(dv).max() > 1.0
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

    h = 0.02

    def slope_at(a):
        return (cost_at(v0 + (a + h) * dv) - cost_at(v0 + (a - h) * dv)) / (
            2.0 * h
        )

    initial = slope_at(0.0)
    final = slope_at(float(alpha[0]))
    assert np.all(initial < 0.0)
    np.testing.assert_allclose(alpha, 1.0, atol=1e-3)
    # The cubic initial guess is exact for a quadratic, so one trial suffices.
    np.testing.assert_array_equal(solve.ls_iterations.numpy(), 1)
    # The cost is float32, so the difference quotient carries rounding noise of
    # about eps · cost / h; the slope at the step must vanish to within that
    # noise or a thousandth of the starting slope, whichever is larger.
    noise = 8.0 * np.finfo(np.float32).eps * cost_at(v0) / h
    limit = np.maximum(1e-3 * np.abs(initial), noise)
    assert np.all(np.abs(final) < limit), (final, initial, noise)


def test_the_line_search_finds_the_kink_with_newton_steps(test, device):
    """Across a joint limit the search converges in a few Newton steps.

    A limit on the leader makes the cost piecewise quadratic along the Newton
    direction, so the cubic guess is no longer exact. The slope and curvature
    that the trial evaluates, coupler included, are then what Newton's method
    needs: with a wrong curvature the iteration still ends at the same step but
    only by bisection, in ten or more trips instead of two.
    """
    dyn, solve = _mimic_solve(device, leader_limit=0.02)
    E = solve.num_envs

    def cost_at(v):
        solve.v_flat.assign(np.asarray(v, dtype=np.float32))
        solve._eval_state(dyn, DT, solve._ones_envs)
        wp.synchronize_device(device)
        total = solve.momentum_cost.numpy() + solve.cost_c.numpy()
        return total.astype(np.float64)

    v0 = np.array([0.3, -0.3] * E)
    cost_at(v0)
    solve.newton_active.fill_(1)
    solve._solve_newton_direction(dyn)
    dv = solve.dv_flat.numpy().astype(np.float64)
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

    h = 0.005

    def slope_at(a):
        return (cost_at(v0 + (a + h) * dv) - cost_at(v0 + (a - h) * dv)) / (
            2.0 * h
        )

    initial = slope_at(0.0)
    final = slope_at(float(alpha[0]))
    assert np.all(initial < 0.0)
    # The step stops short of the unconstrained one because the limit bites.
    assert np.all(alpha < 0.99) and np.all(alpha > 0.5), alpha
    noise = 8.0 * np.finfo(np.float32).eps * cost_at(v0) / h
    limit = np.maximum(1e-2 * np.abs(initial), noise)
    assert np.all(np.abs(final) < limit), (final, initial, noise)
    assert np.all(solve.ls_iterations.numpy() <= 4), solve.ls_iterations.numpy()


def test_the_regularization_is_the_couplers_own_delassus_weight(test, device):
    """The coupler regularization is R = ρ (1/A_ff + coef1²/A_ll).

    Weighting the Delassus estimate by the gear ratio gives ρ the same meaning
    regardless of the two dofs' inertias and ratio.
    """
    coef1 = 3.0
    scene = fixtures.mimic_gripper(coef1=coef1, device=device)
    solver = SolverDrake(scene.newton_model, config=PARAMS)
    _roll(scene.newton_model, solver, 1, q=[0.01, 0.02])
    solve = solver.convex_solve

    a_inv = solve.a_inv_diag.numpy()[0]
    follower = int(solve.constraints["couplers"].data.dof_follower.numpy()[0])
    leader = int(solve.constraints["couplers"].data.dof_leader.numpy()[0])
    expected = 1.0 / (EPS * (a_inv[follower] + coef1**2 * a_inv[leader]))
    np.testing.assert_allclose(
        float(solve.constraints["couplers"].data.Rinv.numpy()[0, 0]),
        expected,
        rtol=1e-05,
        atol=0,
    )


def test_joint_owned_coefficients_and_leader_are_read_live(test, device):
    """In-place edits of the mimic coefficients and leader take effect.

    `joint_mimic_coeffs` and `joint_mimic_joint` need no rebuild.
    """
    scene = fixtures.mimic_gripper(leader_gain=500.0, device=device)
    model = scene.newton_model
    solver = SolverDrake(model, config=PARAMS)

    def settle(q):
        return _roll(model, solver, 400, q=q, target=[-0.01, 0.0])[-1][0]

    q = settle([0.02, 0.02])
    np.testing.assert_allclose(q[1], q[0], rtol=1e-06, atol=1e-06)

    coeffs = model.joint_mimic_coeffs.numpy().copy()
    follower = int(np.flatnonzero(model.joint_mimic_joint.numpy() >= 0)[0])
    coeffs[follower] = (0.0, 2.0)
    model.joint_mimic_coeffs.assign(coeffs)
    q = settle([0.02, 0.02])
    np.testing.assert_allclose(
        q[1],
        2.0 * q[0],
        rtol=1e-06,
        atol=1e-06,
        err_msg="new gear ratio should be picked up",
    )

    leader = model.joint_mimic_joint.numpy().copy()
    leader[follower] = -1
    model.joint_mimic_joint.assign(leader)
    q = settle([0.02, 0.05])
    np.testing.assert_allclose(
        q[1],
        0.05,
        rtol=1e-06,
        atol=1e-09,
        err_msg="a cleared leader must do nothing",
    )


def test_graph_capture_matches_eager(test, device):
    """A graph-captured step with couplers reproduces the eager step exactly.

    The launch dimension is the constraint count fixed at construction and
    `enabled` is read on the device, so no per-step host branching occurs.
    """
    model = fixtures.mimic_chain(device=device)
    eager = _roll(model, SolverDrake(model, config=PARAMS), 40, q=[0.2, -0.1])[
        -1
    ][0]

    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    buf = state_0.joint_q.numpy()
    buf[:2] = [0.2, -0.1]
    state_0.joint_q.assign(buf)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    with wp.ScopedCapture(device=device) as capture:
        state_0.clear_forces()
        solver.step(state_0, state_1, control, None, DT)
    for _ in range(40):
        wp.capture_launch(capture.graph)
        state_0.joint_q.assign(state_1.joint_q)
        state_0.joint_qd.assign(state_1.joint_qd)

    np.testing.assert_array_equal(state_1.joint_q.numpy()[:2], eager[:2])


def test_every_world_gets_its_own_coupler(test, device):
    """Each world's coupler uses that world's `coef0` and `coef1`."""
    scene = fixtures.mimic_gripper(
        leader_gain=500.0, num_worlds=3, device=device
    )
    model = scene.newton_model
    followers = np.flatnonzero(model.joint_mimic_joint.numpy() >= 0)
    assert followers.size == 3
    solver = SolverDrake(model, config=PARAMS)
    assert (
        solver.convex_solve.constraints["couplers"].rows() == 1
    )  # one coupler *per world*

    # World 1 alone gets a gear ratio of two.
    coeffs = model.joint_mimic_coeffs.numpy().copy()
    world = model.joint_world.numpy()
    coeffs[followers[world[followers] == 1], 1] = 2.0
    model.joint_mimic_coeffs.assign(coeffs)

    q = _roll(model, solver, 400, q=[0.02, 0.02] * 3, target=[-0.01, 0.0] * 3)[
        -1
    ][0]
    for env, ratio in enumerate((1.0, 2.0, 1.0)):
        leader, follower = q[2 * env], q[2 * env + 1]
        np.testing.assert_allclose(leader, -0.01, rtol=1e-06, atol=0.0001)
        np.testing.assert_allclose(
            follower,
            ratio * leader,
            rtol=1e-06,
            atol=1e-06,
            err_msg=f"world {env}",
        )


def test_a_model_without_mimics_allocates_no_couplers(test, device):
    """A model without mimics has no coupler constraint set."""
    scene = fixtures.mimic_gripper(mimic=False, device=device)
    solver = SolverDrake(scene.newton_model, config=PARAMS)
    # Absent from the constraint set, so also absent from the payload struct
    # and the compiled kernels.
    with test.assertRaises(KeyError):
        solver.convex_solve.constraints["couplers"]
    assert solver.convex_solve.constraints.clique_rows == 0


# ---------------------------------------------------------------------------
# Mimics DrakeWarp refuses rather than drops
# ---------------------------------------------------------------------------


def test_mimic_on_multi_coordinate_joints_is_refused(test, device):
    """A mimic on ball joints is refused with every offending dof listed.

    A ball joint's coordinate is a quaternion, so the residual g is not a scalar
    difference of two coordinates. `set_joint_mimic` refuses this pair itself,
    so the mimic is written into the finalized model directly.
    """
    w = newton.ModelBuilder()
    link_a = w.add_link()
    j0 = w.add_joint_ball(-1, link_a)
    w.add_shape_sphere(
        link_a, radius=0.1, cfg=fixtures.ShapeConfig(density=100.0)
    )
    link_b = w.add_link()
    j1 = w.add_joint_ball(link_a, link_b)
    w.add_shape_sphere(
        link_b, radius=0.1, cfg=fixtures.ShapeConfig(density=100.0)
    )
    w.add_articulation([j0, j1])
    scene = newton.ModelBuilder()
    scene.add_world(w)
    model = scene.finalize(device=device)
    _write_mimic(model, follower=j1, leader=j0)

    with test.assertRaisesRegex(
        NotImplementedError, "cannot represent these mimic constraints"
    ) as e:
        SolverDrake(model, config=PARAMS)
    message = str(e.exception)
    assert "scalar coordinate" in message
    for dof in range(6):
        assert str(dof) in message


def test_mismatched_dof_counts_are_refused(test, device):
    """A mimic between joints with different dof counts is refused.

    `set_joint_mimic` refuses this pair itself, so the mimic is written into the
    finalized model directly.
    """
    w = newton.ModelBuilder()
    link_a = w.add_link()
    j0 = w.add_joint_revolute(-1, link_a, axis=(0.0, 0.0, 1.0))
    w.add_shape_box(
        link_a, hx=0.1, hy=0.1, hz=0.1, cfg=fixtures.ShapeConfig(density=100.0)
    )
    link_b = w.add_link()
    j1 = w.add_joint_d6(
        link_a,
        link_b,
        linear_axes=[
            newton.ModelBuilder.JointDofConfig(axis=(1.0, 0.0, 0.0)),
            newton.ModelBuilder.JointDofConfig(axis=(0.0, 1.0, 0.0)),
        ],
    )
    w.add_shape_box(
        link_b, hx=0.1, hy=0.1, hz=0.1, cfg=fixtures.ShapeConfig(density=100.0)
    )
    w.add_articulation([j0, j1])
    scene = newton.ModelBuilder()
    scene.add_world(w)
    model = scene.finalize(device=device)
    _write_mimic(model, follower=j1, leader=j0)

    with test.assertRaises(NotImplementedError) as excinfo:
        SolverDrake(model, config=PARAMS)
    message = str(excinfo.exception)
    assert "matching dof counts" in message
    assert f"joint {j1}" in message


def _write_mimic(model: newton.Model, *, follower: int, leader: int) -> None:
    """Point `follower` at `leader` in the finalized model.

    This bypasses `set_joint_mimic`'s own checks.
    """
    leader_of = model.joint_mimic_joint.numpy().copy()
    leader_of[follower] = leader
    model.joint_mimic_joint.assign(leader_of)


def test_a_deprecated_constraint_mimic_is_refused(test, device):
    """A mimic from `add_constraint_mimic` is refused, not ignored.

    The coupler reads only `joint_mimic_*`, so a `constraint_mimic_*` entry
    would otherwise be dropped with no error.
    """
    model = _one_world_gripper(mimic=False).finalize(device=device)
    model.constraint_mimic_count = 1

    with test.assertRaisesRegex(NotImplementedError, "set_joint_mimic"):
        SolverDrake(model, config=PARAMS)


def test_worlds_must_agree_on_their_couplers(test, device):
    """Worlds with different mimics are refused.

    The constraint table is batched across worlds.
    """
    with_mimic = _one_world_gripper(mimic=True)
    without = _one_world_gripper(mimic=False)
    scene = newton.ModelBuilder()
    scene.add_world(with_mimic)
    scene.add_world(without)
    model = scene.finalize(device=device)

    with test.assertRaisesRegex(NotImplementedError, "replicas of each other"):
        _check_supported_mimic_constraints(model)


def _one_world_gripper(*, mimic: bool) -> newton.ModelBuilder:
    """Build one unreplicated world of `fixtures.mimic_gripper`."""
    w = newton.ModelBuilder()
    palm = w.add_link()
    joints = [w.add_joint_fixed(-1, palm)]
    w.add_shape_box(
        palm,
        hx=0.05,
        hy=0.02,
        hz=0.02,
        cfg=fixtures.ShapeConfig(density=0.0, has_shape_collision=False),
    )
    for sign in (1.0, -1.0):
        finger = w.add_link()
        joints.append(
            w.add_joint_prismatic(palm, finger, axis=(sign, 0.0, 0.0))
        )
        w.add_shape_box(
            finger,
            hx=0.01,
            hy=0.01,
            hz=0.03,
            cfg=fixtures.ShapeConfig(density=1000.0, has_shape_collision=False),
        )
    w.add_articulation(joints)
    if mimic:
        w.set_joint_mimic(joints[2], joints[1])
    return w


def test_a_representable_mimic_reports_no_rejects(test, device):
    """A representable mimic parses with no rejects."""
    scene = fixtures.mimic_gripper(num_worlds=2, device=device)
    rows, rejects = mimic_coupler_rows(
        scene.newton_model, Layout.of(scene.newton_model)
    )
    assert rejects == []
    assert len(rows) == 2  # one coupler per world


devices = get_test_devices()

add_function_test(
    TestDrakeMimicConstraints,
    "test_a_mimicked_joint_tracks_its_leader",
    test_a_mimicked_joint_tracks_its_leader,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_the_coupler_drives_out_a_position_error",
    test_the_coupler_drives_out_a_position_error,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_the_coupler_gradient_is_the_derivative_of_its_cost",
    test_the_coupler_gradient_is_the_derivative_of_its_cost,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_gear_ratio_and_offset_are_honored",
    test_gear_ratio_and_offset_are_honored,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_the_leader_takes_the_reaction",
    test_the_leader_takes_the_reaction,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_hessian_carries_the_coupler_block_tiled",
    test_hessian_carries_the_coupler_block,
    devices=devices,
    block_size=None,
    path="tiled",
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_hessian_carries_the_coupler_block_per_entry",
    test_hessian_carries_the_coupler_block,
    devices=devices,
    block_size=4,
    path="thread-per-entry",
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_each_of_three_couplers_keeps_its_own_weight_in_the_hessian_tiled",
    test_each_of_three_couplers_keeps_its_own_weight_in_the_hessian,
    devices=devices,
    block_size=None,
    path="tiled",
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_each_of_three_couplers_keeps_its_own_weight_in_the_hessian_per_entry",
    test_each_of_three_couplers_keeps_its_own_weight_in_the_hessian,
    devices=devices,
    block_size=8,
    path="thread-per-entry",
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_the_line_search_lands_where_the_cost_stops_falling",
    test_the_line_search_lands_where_the_cost_stops_falling,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_the_line_search_finds_the_kink_with_newton_steps",
    test_the_line_search_finds_the_kink_with_newton_steps,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_the_regularization_is_the_couplers_own_delassus_weight",
    test_the_regularization_is_the_couplers_own_delassus_weight,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_joint_owned_coefficients_and_leader_are_read_live",
    test_joint_owned_coefficients_and_leader_are_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_graph_capture_matches_eager",
    test_graph_capture_matches_eager,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_every_world_gets_its_own_coupler",
    test_every_world_gets_its_own_coupler,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_a_model_without_mimics_allocates_no_couplers",
    test_a_model_without_mimics_allocates_no_couplers,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_mimic_on_multi_coordinate_joints_is_refused",
    test_mimic_on_multi_coordinate_joints_is_refused,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_mismatched_dof_counts_are_refused",
    test_mismatched_dof_counts_are_refused,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_a_deprecated_constraint_mimic_is_refused",
    test_a_deprecated_constraint_mimic_is_refused,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_worlds_must_agree_on_their_couplers",
    test_worlds_must_agree_on_their_couplers,
    devices=devices,
)
add_function_test(
    TestDrakeMimicConstraints,
    "test_a_representable_mimic_reports_no_rejects",
    test_a_representable_mimic_reports_no_rejects,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
