"""Holonomic constraints: a residual between two body-fixed frames.

Weld, hinge, ball, universal and distance share the body-pair machinery in
`constraints/holonomic/`, which `test_drake_math.py` and
`test_constraint_contract.py` cover. These tests cover what is specific to
each member:

* the constraint each one enforces, against a closed-form answer where there
  is one (a welded bar against a whole bar, a hinge or universal closure
  against the same joint as a tree edge);
* momentum conservation, which fails if the impulse is shifted about the
  wrong point;
* the derivative relationships the Newton loop assumes, by finite differences
  of the kernel output with all members active;
* the model reading (one row per loop-closing joint of each type, frames and
  bounds read from the model every step) and what it refuses.

Tolerances allow for the near-rigid regularization set by `DrakeParams.beta`
(see `drake_warp/constraints/__init__.py`).
"""

from __future__ import annotations

import functools
import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.intake.field_readers import resolve_joint_targets
from drake_warp.intake.tree import loop_closure_joints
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


class TestDrakeHolonomicConstraints(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 240.0
RNG = np.random.default_rng(0x5EED)


def _run(scene, steps, *, config=None, dt=DT):
    """Step `scene` with `SolverDrake`; return the solver and state."""
    model = scene.newton_model
    solver = SolverDrake(model, config=config or DrakeParams())
    state_0, state_1 = scene.newton_state, model.state()
    for _ in range(steps):
        state_0.clear_forces()
        solver.step(state_0, state_1, scene.newton_control, None, float(dt))
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(model.device)
    return solver, state_0


def _pose_from(row):
    return wp.transform(wp.vec3(*row[:3]), wp.quat(*row[3:]))


def _pose(state, body):
    return _pose_from(state.body_q.numpy()[body])


def _relative_pose(state, a, b):
    """Return `X_AB`, body b in body a, as (translation, quaternion)."""
    X = wp.transform_inverse(_pose(state, a)) * _pose(state, b)
    return np.array(wp.transform_get_translation(X)), np.array(
        wp.transform_get_rotation(X)
    )


def _anchor_gap(model, state, joint, *, world=0):
    """Return the distance [m] between a closure's two frame origins.

    Computed from `body_q` and the joint frames, independent of anything the
    solver reports about the constraint.
    """
    bodies_per_world = int(model.body_count) // int(model.world_count)
    joints_per_world = int(model.joint_count) // int(model.world_count)
    joint = joint % joints_per_world + world * joints_per_world
    base = world * bodies_per_world
    child = int(model.joint_child.numpy()[joint])
    parent = int(model.joint_parent.numpy()[joint])
    X_c = wp.transform(*model.joint_X_c.numpy()[joint])
    X_p = wp.transform(*model.joint_X_p.numpy()[joint])
    Q = _pose(state, child) * X_c
    P = _pose(state, parent) * X_p if parent >= 0 else X_p
    return float(
        np.linalg.norm(
            np.array(wp.transform_get_translation(Q))
            - np.array(wp.transform_get_translation(P))
        )
    ), base


def _momentum(model, state):
    """Return total linear and angular momentum about the world origin."""
    body_q = state.body_q.numpy()
    body_qd = state.body_qd.numpy()
    mass = model.body_mass.numpy()
    inertia = model.body_inertia.numpy()
    com = model.body_com.numpy()
    p_total = np.zeros(3)
    l_total = np.zeros(3)
    for b in range(len(mass)):
        X = _pose_from(body_q[b])
        v, w = np.array(body_qd[b][:3]), np.array(body_qd[b][3:])
        x = np.array(wp.transform_point(X, wp.vec3(*com[b])))
        R = np.array(wp.quat_to_matrix(wp.transform_get_rotation(X))).reshape(
            3, 3
        )
        I_w = R @ np.asarray(inertia[b]).reshape(3, 3) @ R.T
        p_total += mass[b] * v
        l_total += np.cross(x, mass[b] * v) + I_w @ w
    return p_total, l_total


def _spun_in_free_space(scene, spin, *, bodies=2):
    """Zero gravity, give every free body one twist, return momentum.

    The returned momentum is the initial one.

    Only the leading `6*bodies` dofs are written; a BALL or DISTANCE closure
    carries its own dofs at the tail of `joint_qd` that belong to no tree.
    """
    model = scene.newton_model
    model.gravity.zero_()
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = 0.0
    qd[: 6 * bodies] = np.tile(spin, bodies)
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )
    wp.synchronize_device(model.device)
    return _momentum(model, scene.newton_state)


def _kinetic_energy(model, state):
    """Return the total kinetic energy of every body [J]."""
    body_q, body_qd = state.body_q.numpy(), state.body_qd.numpy()
    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy()
    total = 0.0
    for b in range(int(model.body_count)):
        R = np.array(wp.quat_to_matrix(wp.quat(*body_q[b][3:]))).reshape(3, 3)
        v, w = body_qd[b][:3], body_qd[b][3:]
        total += (
            0.5 * mass[b] * v @ v
            + 0.5 * w @ (R @ inertia[b].reshape(3, 3) @ R.T) @ w
        )
    return float(total)


def _hinge_axis(state, body=0):
    """Return the fixture's hinge axis, +Y of body A, in world axes."""
    R = np.array(
        wp.quat_to_matrix(wp.quat(*state.body_q.numpy()[body][3:]))
    ).reshape(3, 3)
    return R @ np.array([0.0, 1.0, 0.0])


def _universal_twist(model, state, joint, *, world=0):
    """Return the universal's twist residual, a_A · a_B minus authored.

    Computed from `body_q` and the joint's two axes, independent of anything
    the solver reports about the constraint.
    """
    body_q = state.body_q.numpy()
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    axis = model.joint_axis.numpy()
    dof = int(model.joint_qd_start.numpy()[joint])
    P = wp.transform(*body_q[int(joint_parent[joint])]) * wp.transform(
        *model.joint_X_p.numpy()[joint]
    )
    Q = wp.transform(*body_q[int(joint_child[joint])]) * wp.transform(
        *model.joint_X_c.numpy()[joint]
    )
    a0, a1 = axis[dof], axis[dof + 1]
    a_A = np.array(wp.quat_rotate(wp.transform_get_rotation(P), wp.vec3(*a0)))
    a_B = np.array(wp.quat_rotate(wp.transform_get_rotation(Q), wp.vec3(*a1)))
    return float(np.dot(a_A, a_B) - np.dot(a0, a1))


def _relative_spin(state):
    """Return body 1's angular velocity relative to body 0 [rad/s].

    Expressed in world axes.
    """
    body_qd = state.body_qd.numpy()
    return body_qd[1][3:] - body_qd[0][3:]


def _spun_rigidly(scene, spin):
    """Zero gravity and set a rigid tumble of both bodies.

    One twist about body 0, evaluated at each body.

    The pair starts moving as one piece, so the closure has no initial velocity
    violation to correct.
    """
    model = scene.newton_model
    model.gravity.zero_()
    body_q = scene.newton_state.body_q.numpy()
    origin = body_q[0][:3]
    v0, w0 = np.array(spin[:3]), np.array(spin[3:])
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = 0.0
    if int(model.joint_type.numpy()[1]) == int(newton.JointType.FREE):
        # Loop-closed build with two free joints: one twist written per body.
        for b in range(2):
            qd[6 * b : 6 * b + 3] = v0 + np.cross(w0, body_q[b][:3] - origin)
            qd[6 * b + 3 : 6 * b + 6] = w0
    else:
        # Tree build: one free joint, and the hinge coordinate starts at rest.
        qd[0:3], qd[3:6] = v0, w0
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )
    wp.synchronize_device(model.device)


# --- the weld ---------------------------------------------------------------


def test_welded_bodies_keep_their_relative_pose(test, device):
    """Two free boxes welded together fall as one rigid assembly."""
    scene = fixtures.closed_boxes(device=device)
    before = _relative_pose(scene.newton_state, 0, 1)
    _solver, state = _run(scene, 200)
    after = _relative_pose(state, 0, 1)

    np.testing.assert_allclose(after[0], before[0], atol=1.0e-5)
    np.testing.assert_allclose(after[1], before[1], atol=1.0e-5)
    # The pair must have fallen; a frozen scene would pass the check above.
    assert state.body_q.numpy()[0][2] < 0.0


def test_weld_reproduces_a_single_rigid_link(test, device):
    """A bar cut in half and welded back together tracks the whole bar.

    A compliant loop closure integrated semi-implicitly agrees with the rigid
    link only in the limit, so the second assertion is that halving the step
    shrinks the gap.
    """
    whole = fixtures.pendulum_one_bar(device=device)
    _s1, whole_state = _run(whole, 240)
    theta_whole = float(whole_state.joint_q.numpy()[0])
    assert abs(theta_whole) > 0.8, "the reference pendulum did not swing"

    # Compare the far tip, where a weld error is largest.
    split = fixtures.pendulum_welded_halves(device=device)
    _s2, split_state = _run(split, 240)
    tip_whole = wp.transform_point(
        _pose(whole_state, 0), wp.vec3(0.4, 0.0, 0.0)
    )
    tip_split = wp.transform_point(
        _pose(split_state, 1), wp.vec3(0.2, 0.0, 0.0)
    )
    np.testing.assert_allclose(
        np.array(tip_split), np.array(tip_whole), atol=3.0e-3
    )

    errors = []
    for dt, steps in ((DT, 240), (0.5 * DT, 480)):
        reference = _run(
            fixtures.pendulum_one_bar(device=device), steps, dt=dt
        )[1]
        welded = _run(
            fixtures.pendulum_welded_halves(device=device), steps, dt=dt
        )[1]
        errors.append(
            abs(
                float(welded.joint_q.numpy()[0])
                - float(reference.joint_q.numpy()[0])
            )
        )

    assert errors[0] < 5.0e-3, f"welded halves diverged by {errors[0]:.3e} rad"
    assert errors[1] < 0.6 * errors[0], (
        f"halving the step did not converge on the rigid answer: {errors}"
    )


def test_joint_frames_are_read_live(test, device):
    """The closure reads `joint_X_p` from the model every step.

    Moving the frame moves where the weld holds, with no notify and no rebuild.
    """
    scene = fixtures.closed_boxes(device=device)
    model = scene.newton_model
    loop = fixtures.loop_joint_index(model)

    joint_X_p = model.joint_X_p.numpy()
    joint_X_p[loop][0] = (
        0.9  # fixture default 0.4; hold the second box further out
    )
    model.joint_X_p.assign(joint_X_p)

    _solver, state = _run(scene, 200)
    p, _q = _relative_pose(state, 0, 1)
    np.testing.assert_allclose(p, [0.9, 0.0, 0.0], atol=1.0e-4)


def test_every_world_of_a_looped_model_steps_alike(test, device):
    """Every world of a replicated looped model moves identically.

    The articulation has a depth chain whose joints follow a loop closure in
    the joint array, so joint indices differ from child body indices; any code
    that conflates the two gets world 0 right and later worlds wrong.
    """
    tilt = 0.3
    scene = fixtures.welded_branches(device=device, num_worlds=3, tilt=tilt)
    solver, state = _run(scene, 150)
    assert solver.weld.rows() == 1

    joint_q = state.joint_q.numpy().reshape(3, -1)
    np.testing.assert_allclose(joint_q[1], joint_q[0], rtol=1e-3, atol=1.0e-3)
    np.testing.assert_allclose(joint_q[2], joint_q[0], rtol=1e-3, atol=1.0e-3)
    assert abs(float(joint_q[0][0]) - tilt) > 0.2, "the linkage never swung"

    # The closure must hold in every world.
    loop = fixtures.loop_joint_index(scene.newton_model)
    for world in range(3):
        gap, _base = _anchor_gap(scene.newton_model, state, loop, world=world)
        assert gap < 1.0e-4


def test_loop_joints_leave_the_articulation_level_lists(test, device):
    """No loop closure appears in the articulation level lists of any world.

    `articulation_level_joint_index` drives forward kinematics and inverse
    dynamics; a loop joint listed there would be integrated as a tree edge.
    """
    scene = fixtures.welded_branches(device=device, num_worlds=3)
    solver = SolverDrake(
        scene.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    fm = solver.free_motion

    listed = set(fm.articulation_level_joint_index.numpy().tolist()) - {-1}
    closures = {c.joint for c in loop_closure_joints(scene.newton_model)}
    assert closures, "fixture no longer closes a loop"
    assert listed.isdisjoint(closures)
    # Every tree joint is listed, so nothing is dropped.
    tree = set(np.flatnonzero(fm.joint_is_tree.numpy()).tolist())
    assert listed == tree


# --- the hinge --------------------------------------------------------------


def test_hinge_holds_the_anchor_points_together(test, device):
    """A REVOLUTE closure keeps two free boxes' anchors coincident."""
    scene = fixtures.closed_boxes(device=device, closure="revolute")
    solver, state = _run(scene, 200)
    assert solver.hinge.rows() == 1

    loop = fixtures.loop_joint_index(scene.newton_model)
    gap, _base = _anchor_gap(scene.newton_model, state, loop)
    assert gap < 1.0e-4, f"the hinge let its anchors drift {gap:.3e} m apart"
    assert state.body_q.numpy()[0][2] < 0.0, "the pair did not fall"


def test_hinge_leaves_its_own_axis_free_and_no_other(
    test, device, spin_axis, free
):
    """A hinge closure frees rotation about its axis only.

    The closure hinges about Y and frame Q sits at the second box's COM, so
    spinning that box does not move the anchor. About Y the relative rotation
    winds up freely; about Z the pair co-rotates.
    """
    scene = fixtures.closed_boxes(device=device, closure="revolute")
    model = scene.newton_model
    model.gravity.zero_()
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = 0.0
    qd[9:12] = spin_axis  # the second box, about its own COM
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )

    steps = 200
    _solver, state = _run(scene, steps)

    _p, q = _relative_pose(state, 0, 1)
    angle = 2.0 * np.arccos(min(abs(float(q[3])), 1.0))
    if free:
        # Nothing is transmitted about the hinge axis, so the box keeps its
        # initial spin and the relative rotation integrates it.
        np.testing.assert_allclose(
            state.body_qd.numpy()[1][3:], spin_axis, atol=1.0e-4
        )
        expected = 2.0 * steps * DT
        assert abs(angle - expected) < 0.05, (
            f"the hinge disturbed the spin about its own axis ({angle:.3f} rad)"
        )
    else:
        assert angle < 0.05, (
            f"the hinge let the pair twist {angle:.3f} rad off its axis"
        )

    loop = fixtures.loop_joint_index(model)
    gap, _base = _anchor_gap(model, state, loop)
    assert gap < 1.0e-4, f"the hinge let its anchors drift {gap:.3e} m apart"


def test_hinge_reproduces_the_same_joint_as_a_tree_edge(test, device):
    """A hinge closure reproduces the same hinge modelled as a tree joint.

    `hinged_boxes_tree` is the same two boxes and hinge in minimal coordinates.
    From a rigid tumble the unbalanced gyroscopic torque spins the hinge up, so
    the free rate is compared against the tree and kinetic energy is checked
    for spurious pumping of the free direction.
    """
    spin = [0.3, -0.2, 0.1, 1.5, -0.8, 0.6]
    steps, dt = 800, 1.0 / 960.0

    tree = fixtures.hinged_boxes_tree(device=device)
    _spun_rigidly(tree, spin)
    _s, tree_state = _run(tree, steps, dt=dt)
    reference = float(tree_state.joint_qd.numpy()[6])
    assert abs(reference) > 0.5, "the reference hinge did not spin up"

    closed = fixtures.closed_boxes(device=device, closure="revolute")
    _spun_rigidly(closed, spin)
    e0 = _kinetic_energy(closed.newton_model, closed.newton_state)
    _solver, state = _run(closed, steps, dt=dt)
    body_qd = state.body_qd.numpy()
    rate = float(np.dot(body_qd[1][3:] - body_qd[0][3:], _hinge_axis(state)))

    assert abs(rate - reference) < 0.1 * abs(reference), (
        f"the closure spun its free axis to {rate:.3f} rad/s against the tree's {reference:.3f}"
    )
    e1 = _kinetic_energy(closed.newton_model, state)
    assert e1 < 1.1 * e0, (
        f"the hinge pumped its free direction: {e0:.3f} -> {e1:.3f} J"
    )


# --- the ball ---------------------------------------------------------------


def test_ball_holds_the_anchor_points_together(test, device):
    """Two free boxes tied by a BALL closure keep their anchors coincident."""
    scene = fixtures.closed_boxes(device=device, closure="ball")
    solver, state = _run(scene, 200)
    assert solver.ball.rows() == 1

    loop = fixtures.loop_joint_index(scene.newton_model)
    gap, _base = _anchor_gap(scene.newton_model, state, loop)
    assert gap < 1.0e-4, f"the ball let its anchors drift {gap:.3e} m apart"
    assert state.body_q.numpy()[0][2] < 0.0, "the pair did not fall"


def test_ball_leaves_the_relative_rotation_free(test, device):
    """A ball closure leaves the relative rotation free.

    Frame Q sits at the second box's COM, so spinning that box does not move
    the anchor and the ball applies nothing.
    """
    scene = fixtures.closed_boxes(device=device, closure="ball")
    model = scene.newton_model
    model.gravity.zero_()
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = 0.0
    qd[9:12] = [0.0, 0.0, 2.0]  # spin the second box about its own COM
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )

    steps = 200
    _solver, state = _run(scene, steps)
    spin = state.body_qd.numpy()[1][3:]
    np.testing.assert_allclose(spin, [0.0, 0.0, 2.0], atol=1.0e-4)

    _p, q = _relative_pose(state, 0, 1)
    angle = 2.0 * np.arccos(min(abs(float(q[3])), 1.0))
    expected = 2.0 * steps * DT
    assert abs(angle - expected) < 0.05, (
        f"the ball disturbed the free spin ({angle:.3f} rad)"
    )

    loop = fixtures.loop_joint_index(model)
    gap, _base = _anchor_gap(model, state, loop)
    assert gap < 1.0e-4, f"the ball let its anchors drift {gap:.3e} m apart"


# --- the universal --------------------------------------------------------


def test_universal_holds_the_anchor_points_together(test, device):
    """A universal closure keeps two free boxes' anchors coincident."""
    scene = fixtures.closed_boxes(device=device, closure="universal")
    solver, state = _run(scene, 200)
    assert solver.universal.rows() == 1

    loop = fixtures.loop_joint_index(scene.newton_model)
    gap, _base = _anchor_gap(scene.newton_model, state, loop)
    assert gap < 1.0e-4, (
        f"the universal let its anchors drift {gap:.3e} m apart"
    )
    assert state.body_q.numpy()[0][2] < 0.0, "the pair did not fall"


def test_universal_leaves_its_two_axes_free_and_the_twist_locked(
    test, device, spin_axis, free
):
    """A universal closure leaves its two bending axes free and locks the twist.

    The closure bends about X and Y and frame Q sits at the second box's COM,
    so spinning that box does not move the anchor. About X or Y the relative
    rotation winds up freely; about Z the pair co-rotates.
    """
    scene = fixtures.closed_boxes(device=device, closure="universal")
    model = scene.newton_model
    model.gravity.zero_()
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = 0.0
    qd[9:12] = spin_axis  # the second box, about its own COM
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )

    steps = 200
    _solver, state = _run(scene, steps)

    _p, q = _relative_pose(state, 0, 1)
    angle = 2.0 * np.arccos(min(abs(float(q[3])), 1.0))
    if free:
        np.testing.assert_allclose(
            state.body_qd.numpy()[1][3:], spin_axis, atol=1.0e-4
        )
        expected = 2.0 * steps * DT
        assert abs(angle - expected) < 0.05, (
            f"the universal disturbed a spin about one of its own axes ({angle:.3f} rad)"
        )
    else:
        assert angle < 0.05, (
            f"the universal let the pair twist {angle:.3f} rad about the axis it holds"
        )

    loop = fixtures.loop_joint_index(model)
    gap, _base = _anchor_gap(model, state, loop)
    assert gap < 1.0e-4, (
        f"the universal let its anchors drift {gap:.3e} m apart"
    )
    twist = _universal_twist(model, state, loop)
    assert abs(twist) < 1.0e-4, f"the twist residual reached {twist:.3e}"


def test_universal_reproduces_the_same_joint_as_a_tree_edge(test, device):
    """A universal closure reproduces the same joint modelled as a tree edge.

    `universal_boxes_tree` is the same two boxes and joint in minimal
    coordinates. From a rigid tumble the unbalanced gyroscopic torque
    articulates the joint, so the relative spin and bend angle are compared
    against the tree and kinetic energy is checked for spurious pumping.
    """
    spin = [0.3, -0.2, 0.1, 1.5, -0.8, 0.6]
    steps, dt = 800, 1.0 / 960.0

    tree = fixtures.universal_boxes_tree(device=device)
    _spun_rigidly(tree, spin)
    _s, tree_state = _run(tree, steps, dt=dt)
    reference = _relative_spin(tree_state)
    assert np.linalg.norm(reference) > 0.5, (
        "the reference joint did not articulate"
    )

    closed = fixtures.closed_boxes(device=device, closure="universal")
    _spun_rigidly(closed, spin)
    e0 = _kinetic_energy(closed.newton_model, closed.newton_state)
    _solver, state = _run(closed, steps, dt=dt)

    np.testing.assert_allclose(_relative_spin(state), reference, atol=0.02)
    _p, q = _relative_pose(state, 0, 1)
    _p, q_tree = _relative_pose(tree_state, 0, 1)
    angle = 2.0 * np.arccos(min(abs(float(q[3])), 1.0))
    angle_tree = 2.0 * np.arccos(min(abs(float(q_tree[3])), 1.0))
    assert abs(angle - angle_tree) < 0.01, (
        f"the closure bent to {angle:.4f} rad against the tree's {angle_tree:.4f}"
    )
    e1 = _kinetic_energy(closed.newton_model, state)
    assert e1 < 1.05 * e0, (
        f"the universal pumped a free direction: {e0:.3f} -> {e1:.3f} J"
    )


def test_a_bilateral_closure_conserves_momentum(test, device, closure):
    """A spinning tied pair conserves momentum with gravity off.

    The impulse is +Γ and -Γ at the same point, so an impulse shifted about the
    wrong point creates angular momentum.
    """
    scene = fixtures.closed_boxes(device=device, closure=closure)
    p0, l0 = _spun_in_free_space(scene, [0.3, -0.2, 0.1, 1.5, -0.8, 0.6])
    _solver, state = _run(scene, 200)
    p1, l1 = _momentum(scene.newton_model, state)

    np.testing.assert_allclose(p1, p0, atol=1.0e-3 * max(np.abs(p0).max(), 1.0))
    np.testing.assert_allclose(l1, l0, atol=2.0e-3 * max(np.abs(l0).max(), 1.0))


# --- the distance row -------------------------------------------------------


def test_distance_holds_a_rigid_rod(test, device):
    """A distance row with `min == max` holds a falling pair's spacing."""
    scene = fixtures.closed_boxes(
        device=device, closure="distance", limits=(0.4, 0.4)
    )
    solver, state = _run(scene, 200)
    assert solver.distance.rows() == 1

    body_q = state.body_q.numpy()
    separation = np.linalg.norm(body_q[1][:3] - body_q[0][:3])
    assert abs(separation - 0.4) < 1.0e-3, f"the rod became {separation:.4f} m"
    assert body_q[0][2] < 0.0, "the pair did not fall"


def test_distance_catches_at_its_upper_bound(test, device):
    """A distance row is inert inside its interval, catches at the max.

    The pair starts inside the interval and is thrown apart, exercising the
    active-set switch.
    """
    scene = fixtures.closed_boxes(
        device=device, closure="distance", offset=0.4, limits=(-1.0, 0.6)
    )
    model = scene.newton_model
    model.gravity.zero_()
    qd = scene.newton_state.joint_qd.numpy()
    qd[:] = 0.0
    qd[6] = 2.0  # drive the second box along +x, away from the first
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )

    _solver, state = _run(scene, 200)
    body_q = state.body_q.numpy()
    separation = np.linalg.norm(body_q[1][:3] - body_q[0][:3])
    assert separation > 0.5, "the row held the pair inside its own interval"
    assert separation < 0.6 + 5.0e-3, (
        f"the rope stretched to {separation:.4f} m"
    )


def test_distance_is_inert_inside_its_interval(test, device):
    """A slack distance row applies nothing.

    Compared against the same model with no closure.
    """

    def separation_after(closure, **kw):
        scene = fixtures.closed_boxes(device=device, closure=closure, **kw)
        model = scene.newton_model
        model.gravity.zero_()
        qd = scene.newton_state.joint_qd.numpy()
        qd[:] = 0.0
        qd[6] = 0.5  # drive the second box apart, staying inside the interval
        scene.newton_state.joint_qd.assign(qd)
        newton.eval_fk(
            model,
            scene.newton_state.joint_q,
            scene.newton_state.joint_qd,
            scene.newton_state,
        )
        _solver, state = _run(scene, 60)
        body_q = state.body_q.numpy()
        return body_q[1][:3] - body_q[0][:3]

    slack = separation_after("distance", limits=(0.1, 1.0))
    unconstrained = separation_after("none")
    assert 0.4 < float(slack[0]) < 1.0, (
        "the reference never moved inside the interval"
    )
    np.testing.assert_allclose(slack, unconstrained, atol=1.0e-6)


def test_distance_bounds_are_read_live(test, device):
    """Distance bounds are read from `joint_limit_lower/upper` live."""
    scene = fixtures.closed_boxes(
        device=device, closure="distance", limits=(0.4, 0.4)
    )
    model = scene.newton_model
    loop = fixtures.loop_joint_index(model)
    dof = int(model.joint_qd_start.numpy()[loop])

    lower = model.joint_limit_lower.numpy()
    upper = model.joint_limit_upper.numpy()
    lower[dof] = upper[dof] = 0.25
    model.joint_limit_lower.assign(lower)
    model.joint_limit_upper.assign(upper)

    _solver, state = _run(scene, 300)
    body_q = state.body_q.numpy()
    separation = np.linalg.norm(body_q[1][:3] - body_q[0][:3])
    assert abs(separation - 0.25) < 5.0e-3, f"the rod became {separation:.4f} m"


def test_a_negative_distance_pair_constrains_nothing(test, device):
    """A distance row with both bounds negative constrains nothing.

    Newton reads a negative bound as no limit; the row is allocated but never
    active.
    """
    scene = fixtures.closed_boxes(
        device=device, closure="distance", limits=(-1.0, -1.0)
    )
    solver, state = _run(scene, 60)
    assert solver.distance.rows() == 1
    assert solver.distance.lower_active.numpy().tolist() == [[0]]
    assert solver.distance.upper_active.numpy().tolist() == [[0]]
    slot = solver.distance.slot_base
    assert solver.body_pair_constraints.slot_active.numpy()[0][slot] == 0
    # Both boxes fall together as free bodies.
    body_q = state.body_q.numpy()
    assert body_q[0][2] < 0.9
    np.testing.assert_allclose(
        body_q[1][:3] - body_q[0][:3], [0.4, 0.0, 0.0], atol=1e-6
    )


# --- anchored rows ----------------------------------------------------------


def test_an_anchored_closure_holds_its_bodies(test, device):
    """A chain pinned to the world by loop closures stays in place.

    One closure's parent is the world, so its body A is anchored, with no
    `p_AcmBcm_W` and no A-side Jacobian. Two closures per world also cover a
    constraint holding more than one row.
    """
    scene = fixtures.anchored_closures(device=device)
    before = scene.newton_state.body_q.numpy()[:, :3].copy()
    solver, state = _run(scene, 200)
    assert solver.weld.rows() == 2

    np.testing.assert_allclose(state.body_q.numpy()[:, :3], before, atol=2.0e-3)


def test_an_anchored_closure_reports_body_a_as_the_world(test, device):
    """A closure whose parent is the world carries `body_a_local == -1`."""
    scene = fixtures.anchored_closures(device=device)
    solver = SolverDrake(
        scene.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    assert solver.weld.rows() == 2
    assert solver.weld.body_a_local.numpy()[0].tolist() == [-1, 0]


# --- the derivatives the Newton loop assumes --------------------------------


@_cache_per_device
def _mixed_solve(device):
    """Build a solve over weld, hinge, ball, universal, distance rows."""
    scene = fixtures.mixed_closures(device=device, num_worlds=2)
    model, state, control = (
        scene.newton_model,
        scene.newton_state,
        scene.newton_control,
    )
    # A softer `beta` than the default: at the default the near-rigid `Rinv`
    # is large enough that float32 cancellation dominates a central difference.
    config = replace(DrakeParams(), max_rigid_contacts=8, beta=0.5)

    joint_qd = state.joint_qd.numpy()
    joint_qd[:] = 0.05 * RNG.standard_normal(joint_qd.size)
    state.joint_qd.assign(joint_qd)

    pairs = fixtures.build_patches(model, config)
    _contact, dyn = fixtures.compute_patches(
        pairs, state, None, control=control, dt=DT
    )
    solve = DrakeConvexSolve(pairs.dynamics, pairs, config=config)
    target_q, target_qd = resolve_joint_targets(control)
    solve.solve(
        dyn,
        pairs.dynamics.free_motion.free_motion_joint_r,
        DT,
        state=state,
        joint_target_q=target_q,
        joint_target_vel=target_qd,
    )
    wp.synchronize_device(device)
    return device, pairs, dyn, solve


def _eval_at(device, dyn, solve, v):
    """Return ℓ(v) and ∇ℓ(v) of the DrakeWarp objective."""
    solve.v_flat.assign(np.asarray(v, dtype=np.float32))
    solve._eval_state(dyn, DT, solve._ones_envs)
    wp.synchronize_device(device)
    return (
        solve.momentum_cost.numpy() + solve.cost_c.numpy()
    ).copy(), solve.grad.numpy().copy()


def _dense_hessian(device, pairs, dyn, solve):
    """H = A + Σ_s J_sᵀ G_s J_s + diag(dof_hdiag), accumulated entry by entry.

    s runs over body-pair slots, J_s is a slot's 6 x n Jacobian, G_s its 6x6
    curvature and `dof_hdiag` the diagonal curvature of the DOF constraints.
    """
    E, N = solve.num_envs, solve.dof_per_env
    Hc = wp.zeros((E, N, N), dtype=wp.float32, device=device)
    wp.launch(
        solve.k.accumulate_pair_hessian_dense,
        dim=(E, N, N),
        inputs=[
            pairs.slots,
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
    for e in range(E):
        H[e] += np.diag(solve.dof_hdiag.numpy()[e])
    return H


def test_the_gradient_is_the_derivative_of_the_cost(test, device):
    """The kernel gradient is a finite difference of the cost.

    Every holonomic member is active.

    The scene is `mixed_closures`: a weld, hinge, ball, universal and both
    sides of a distance interval are live in the same objective.
    """
    device, _pairs, dyn, solve = _mixed_solve(device)
    E, N = solve.num_envs, solve.dof_per_env

    v0 = 0.05 * RNG.standard_normal(E * N)
    _cost, grad = _eval_at(device, dyn, solve, v0)

    h = 3.0e-4
    grad_fd = np.zeros((E, N))
    for i in range(E * N):
        step = np.zeros(E * N)
        step[i] = h
        cost_p, _ = _eval_at(device, dyn, solve, v0 + step)
        cost_m, _ = _eval_at(device, dyn, solve, v0 - step)
        grad_fd[i // N, i % N] = (cost_p[i // N] - cost_m[i // N]) / (2.0 * h)

    np.testing.assert_allclose(
        grad, grad_fd, rtol=2e-3, atol=2e-4 * np.abs(grad).max()
    )


def test_the_hessian_is_the_derivative_of_the_gradient(test, device):
    """The dense Hessian is a finite difference of the gradient, SPD."""
    device, pairs, dyn, solve = _mixed_solve(device)
    E, N = solve.num_envs, solve.dof_per_env

    v0 = 0.05 * RNG.standard_normal(E * N)
    _eval_at(device, dyn, solve, v0)
    H = _dense_hessian(device, pairs, dyn, solve)

    h = 3.0e-4
    H_fd = np.zeros((E, N, N))
    for j in range(E * N):
        step = np.zeros(E * N)
        step[j] = h
        _, grad_p = _eval_at(device, dyn, solve, v0 + step)
        _, grad_m = _eval_at(device, dyn, solve, v0 - step)
        H_fd[j // N, :, j % N] = (grad_p[j // N] - grad_m[j // N]) / (2.0 * h)

    scale = np.abs(H).max()
    np.testing.assert_allclose(H, H_fd, rtol=2e-3, atol=2e-4 * scale)
    for e in range(E):
        np.testing.assert_allclose(H[e], H[e].T, rtol=1e-5, atol=1e-7 * scale)
        assert np.linalg.eigvalsh(H[e]).min() > 0.0


def test_the_packed_contraction_matches_the_dense_accumulation(test, device):
    """The packed contraction `J_packᵀ·GJ_pack` equals the dense H.

    The packed path contracts only `env_active_count` slots, so this also checks
    that the holonomic members' always-active slots lie inside that prefix.
    """
    device, pairs, dyn, solve = _mixed_solve(device)
    E, N = solve.num_envs, solve.dof_per_env
    _eval_at(device, dyn, solve, 0.05 * RNG.standard_normal(E * N))
    H_dense = _dense_hessian(device, pairs, dyn, solve)

    solve.newton_active.fill_(1)
    solve._solve_newton_direction(dyn)
    # The dense system leaves the closure placeholders out; copy its H into
    # DOF order, as `DrakeSolveResult.hessian` does on access.
    test.assertTrue(solve.compact)
    solve._fill_hessian()
    wp.synchronize_device(device)

    scale = np.abs(H_dense).max()
    np.testing.assert_allclose(
        solve.hessian.numpy(), H_dense, rtol=1e-4, atol=1e-5 * scale
    )


def test_dummy_dofs_solved_apart_match_a_fully_dense_solve(test, device, scene):
    """Leaving the dummy DOFs out of the dense system changes nothing.

    A loop-closing joint's dummy DOFs have diagonal rows of H, so the solver
    factors only the other DOFs and solves the dummy rows one at a time.
    The same scene stepped by a solver whose dense system holds every DOF
    must reach the same state and Hessian, with zero dummy velocities. The
    `mixed` scene interleaves the dummy DOFs with tree DOFs.
    """
    from drake_warp.solve import loop as loop_module

    def scene_model():
        if scene == "mixed":
            return fixtures.mixed_closures(
                num_worlds=2, device=device
            ).newton_model
        return fixtures.closed_boxes(
            num_worlds=2, device=device, closure=scene
        ).newton_model

    def step(solver, model, steps):
        state_0, state_1 = model.state(), model.state()
        control = model.control()
        newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
        for _ in range(steps):
            state_0.clear_forces()
            solver.step(state_0, state_1, control, None, 1.0 / 240.0)
            state_0, state_1 = state_1, state_0
        return state_0

    model = scene_model()
    split = SolverDrake(model)
    solve = split.convex_solve
    test.assertTrue(solve.compact)
    dummies = np.flatnonzero(solve.dof_dense.numpy() < 0)
    test.assertEqual(dummies.size, solve.dof_per_env - solve.dense_dof)
    if scene == "mixed":
        # Some dummy DOF precedes a DOF of the dense system.
        test.assertLess(dummies.min(), solve.dense_dofs.numpy().max())
    split_state = step(split, model, 30)

    dense_model = scene_model()
    original = loop_module._dense_dofs
    loop_module._dense_dofs = lambda off_tree, maps: np.arange(
        len(off_tree), dtype=np.int32
    )
    try:
        dense = SolverDrake(dense_model)
    finally:
        loop_module._dense_dofs = original
    test.assertFalse(dense.convex_solve.compact)
    dense_state = step(dense, dense_model, 30)

    np.testing.assert_allclose(
        split_state.body_q.numpy(),
        dense_state.body_q.numpy(),
        rtol=0.0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        split_state.body_qd.numpy(),
        dense_state.body_qd.numpy(),
        rtol=0.0,
        atol=1e-4,
    )
    # The split solve keeps H in its own order and fills the DOF-ordered
    # result on access.
    H_split = split.last_solve_result.hessian.numpy()
    H_dense = dense.last_solve_result.hessian.numpy()
    np.testing.assert_allclose(
        H_split, H_dense, rtol=1e-4, atol=1e-5 * np.abs(H_dense).max()
    )
    np.testing.assert_array_equal(solve.v_env.numpy()[:, dummies], 0.0)


def test_the_dense_system_keeps_every_dof_a_mimic_names(test, device):
    """The dense system holds every tree DOF and every mimic DOF.

    A dummy DOF has a diagonal row of H unless a mimic coupler names it,
    which adds an off-diagonal entry.
    """
    from drake_warp.intake.mimic import MimicIndexMaps
    from drake_warp.solve.loop import _dense_dofs

    off_tree = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])

    def maps(follower, leader):
        def ints(values):
            return wp.array(values, dtype=int, device=device)

        return MimicIndexMaps(
            count=len(follower),
            dof_follower=ints(follower),
            dof_leader=ints(leader),
            follower_joint=wp.zeros((1, len(follower)), dtype=int),
        )

    test.assertEqual(_dense_dofs(off_tree, None).tolist(), [0, 2, 5])
    test.assertEqual(_dense_dofs(off_tree, maps([2], [0])).tolist(), [0, 2, 5])
    test.assertEqual(
        _dense_dofs(off_tree, maps([4], [0])).tolist(), [0, 2, 4, 5]
    )
    test.assertEqual(_dense_dofs(np.ones(4), None).tolist(), [0])


# --- what the solver builds from the model ----------------------------------


def test_a_model_without_closures_carries_no_holonomic_rows(test, device):
    """Without closures there are no holonomic rows.

    Contact's slot range then starts at zero.
    """
    scene = fixtures.two_cubes(device=device, num_worlds=2)
    solver = SolverDrake(
        scene.newton_model, config=replace(DrakeParams(), max_rigid_contacts=16)
    )
    for member in (
        solver.weld,
        solver.hinge,
        solver.ball,
        solver.universal,
        solver.distance,
    ):
        assert member.rows() == 0
    assert solver.contact.slot_base == 0
    assert solver.body_pair_constraints.num_slots == solver.contact.rows()


def test_holonomic_slots_lead_the_shared_range(test, device):
    """Holonomic rows lead the slot range and contact compacts behind them.

    This ordering keeps `env_active_count` a single prefix.
    """
    scene = fixtures.mixed_closures(device=device, num_worlds=2)
    solver = SolverDrake(
        scene.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    pairs = solver.body_pair_constraints

    assert (
        solver.weld.rows(),
        solver.hinge.rows(),
        solver.ball.rows(),
        solver.universal.rows(),
        solver.distance.rows(),
    ) == (1, 1, 1, 1, 2)
    base = 0
    for member in (
        solver.weld,
        solver.hinge,
        solver.ball,
        solver.universal,
        solver.distance,
        solver.contact,
    ):
        assert member.slot_base == base
        base += member.rows()
    assert pairs.num_slots == base
    # Contact is the last member and the only compacting one.
    assert pairs.constraints[-1] is solver.contact


def test_rows_are_resolved_per_world(test, device):
    """Every world gets its own row mapped to that world's local bodies."""
    scene = fixtures.closed_boxes(device=device, num_worlds=3)
    solver = SolverDrake(
        scene.newton_model, config=replace(DrakeParams(), max_rigid_contacts=8)
    )
    weld = solver.weld

    assert weld.joint.numpy().tolist() == [[2], [5], [8]]
    # Bodies are world-local, so every world reads the same pair.
    assert weld.body_b_local.numpy().tolist() == [[1], [1], [1]]
    assert weld.body_a_local.numpy().tolist() == [[0], [0], [0]]


def test_uneven_closures_per_world_are_refused(test, device):
    """Worlds with different closure counts are refused.

    Per-world buffers are sized alike.

    The extra closure joint makes the worlds' joint counts differ, so the
    world-layout check refuses the model before any constraint is built.
    """
    looped = newton.ModelBuilder()
    a = fixtures._box(
        looped, pos=(0.0, 0.0, 1.0), half_extents=(0.1,) * 3, collide=False
    )
    b = fixtures._box(
        looped, pos=(0.4, 0.0, 1.0), half_extents=(0.1,) * 3, collide=False
    )
    looped.add_joint_fixed(
        parent=a,
        child=b,
        parent_xform=wp.transform(wp.vec3(0.4, 0.0, 0.0), wp.quat_identity()),
    )
    plain = newton.ModelBuilder()
    fixtures._box(
        plain, pos=(0.0, 0.0, 1.0), half_extents=(0.1,) * 3, collide=False
    )
    fixtures._box(
        plain, pos=(0.4, 0.0, 1.0), half_extents=(0.1,) * 3, collide=False
    )

    w = newton.ModelBuilder()
    w.add_world(looped)
    w.add_world(plain)
    model = w.finalize(device=device)

    with test.assertRaisesRegex(
        NotImplementedError, "joint counts differ between worlds"
    ):
        SolverDrake(model, config=replace(DrakeParams(), max_rigid_contacts=8))


def test_a_loop_closures_own_dofs_do_not_break_the_dynamics_matrix(
    test, device
):
    """The dofs of a BALL or DISTANCE closure keep `A` SPD and solve to zero.

    No articulation owns those dofs, so `A` gives them a unit diagonal instead
    of a zero row and column.
    """
    scene = fixtures.closed_boxes(
        device=device, closure="distance", limits=(0.4, 0.4)
    )
    model = scene.newton_model
    loop = fixtures.loop_joint_index(model)
    qd_start = model.joint_qd_start.numpy()
    loop_dofs = list(range(int(qd_start[loop]), int(qd_start[loop + 1])))
    assert len(loop_dofs) == 6, "a DISTANCE joint should carry six dofs"

    solver, state = _run(scene, 20)
    A = solver.dynamics.dense_matrix().numpy()
    for e in range(A.shape[0]):
        assert np.linalg.eigvalsh(A[e]).min() > 0.0
    np.testing.assert_allclose(
        state.joint_qd.numpy()[loop_dofs], 0.0, atol=1e-9
    )


def _offset_anchor_boxes(device, *, welded):
    """Two free boxes whose weld frames sit off both centers of mass.

    The anchors are (0.2, 0.07, 0.05) in the first box and (-0.2, 0.07, 0.05)
    in the second, which coincide in the world. `welded=False` builds the same
    bodies with no closure, leaving the dynamics matrix alone.
    """
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=1000.0, has_shape_collision=False
    )
    for x in (0.0, 0.4):
        body = w.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        w.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    if welded:
        w.add_joint_fixed(
            label="pair",
            parent=0,
            child=1,
            parent_xform=wp.transform(
                wp.vec3(0.2, 0.07, 0.05), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(-0.2, 0.07, 0.05), wp.quat_identity()
            ),
        )
    return w.finalize(device=device)


def _first_hessian(model):
    """The Newton Hessian of one step from rest, as float64 [N, N]."""
    state, output = model.state(), model.state()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver = SolverDrake(model)
    solver.step(state, output, model.control(), None, DT)
    result = solver.last_solve_result
    assert int(result.hessian_iteration.numpy()[0]) >= 0
    return result.hessian.numpy()[0].astype(np.float64)


def test_weld_curvature_is_the_rigid_frame_jacobian_gram_matrix(test, device):
    """The weld adds s JᵀJ to the Hessian, J the relative-frame Jacobian.

    With the closure removed the Hessian is the dynamics matrix, so the weld's
    own curvature is the difference of the two Hessians. It must be a positive
    multiple of JᵀJ, J mapping the two free-joint velocities (linear then
    angular, world axes, COM at the body origin) to the weld frames' relative
    linear and angular velocity. Both anchors are off their centers of mass, so
    the angular-angular block depends on the shift as I - [p][p].
    """
    welded = _first_hessian(_offset_anchor_boxes(device, welded=True))
    free = _first_hessian(_offset_anchor_boxes(device, welded=False))
    curvature = welded - free

    def skew(p):
        return np.array(
            [[0.0, -p[2], p[1]], [p[2], 0.0, -p[0]], [-p[1], p[0], 0.0]]
        )

    eye, zero = np.eye(3), np.zeros((3, 3))
    p_a = np.array([0.2, 0.07, 0.05])
    p_b = np.array([-0.2, 0.07, 0.05])
    jac = np.block(
        [
            [-eye, skew(p_a), eye, -skew(p_b)],
            [zero, -eye, zero, eye],
        ]
    )
    gram = jac.T @ jac
    scale = float((curvature * gram).sum() / (gram * gram).sum())
    assert scale > 0.0
    np.testing.assert_allclose(
        curvature,
        scale * gram,
        rtol=0.0,
        atol=2.0e-4 * scale * np.abs(gram).max(),
    )


def test_three_balls_in_one_world_each_hold_their_anchors(test, device):
    """A chain of four free boxes tied by three BALL closures keeps all joints.

    The ends are pulled apart and down, so each closure carries a load. Every
    row of one world must be seated in its own slot. Three rows, because a
    two-row world cannot tell slot `base - 1` from `base + 1` when the slots
    wrap around.
    """
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=1000.0, has_shape_collision=False
    )
    for x in (0.0, 0.4, 0.8, 1.2):
        body = w.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        w.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    closures = [
        w.add_joint_ball(
            label=f"ball{i}",
            parent=i,
            child=i + 1,
            parent_xform=wp.transform(
                wp.vec3(0.2, 0.0, 0.0), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(-0.2, 0.0, 0.0), wp.quat_identity()
            ),
        )
        for i in range(3)
    ]
    model = w.finalize(device=device)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    body_f = np.zeros((4, 6), dtype=np.float32)
    body_f[0, :3] = [-40.0, 0.0, 60.0]
    body_f[3, :3] = [40.0, 0.0, -60.0]

    solver = SolverDrake(model)
    assert solver.ball.rows() == 3
    for _ in range(200):
        state_0.body_f.assign(body_f)
        solver.step(state_0, state_1, model.control(), None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    for joint in closures:
        gap, _base = _anchor_gap(model, state_0, joint)
        assert gap < 1.0e-3, (
            f"closure {joint} let its anchors drift {gap:.3e} m"
        )


def _weld_chain(device):
    """Four free boxes in a row joined by three WELD closures, frames off COM."""
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=1000.0, has_shape_collision=False
    )
    for x in (0.0, 0.4, 0.8, 1.2):
        body = w.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        w.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    closures = [
        w.add_joint_fixed(
            label=f"weld{i}",
            parent=i,
            child=i + 1,
            parent_xform=wp.transform(
                wp.vec3(0.2, 0.07, 0.05), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(-0.2, 0.07, 0.05), wp.quat_identity()
            ),
        )
        for i in range(3)
    ]
    model = w.finalize(device=device)
    return model, closures


def test_three_welds_in_one_world_each_hold_their_frames(test, device):
    """A chain of four free boxes joined by three WELD closures stays rigid.

    Every weld frame sits off both centers of mass, and the ends are pushed and
    twisted against each other so each closure carries a load. The rows of one
    world must each be seated in their own slot: three rows, because a
    two-row world cannot tell slot `base - 1` from `base + 1` when the slots
    wrap around.
    """
    model, closures = _weld_chain(device)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    body_f = np.zeros((4, 6), dtype=np.float32)
    body_f[0, :] = [-40.0, 0.0, 60.0, 0.0, 3.0, 0.0]
    body_f[3, :] = [40.0, 0.0, -60.0, 0.0, -3.0, 0.0]

    solver = SolverDrake(model)
    assert solver.weld.rows() == 3
    for _ in range(200):
        state_0.body_f.assign(body_f)
        solver.step(state_0, state_1, model.control(), None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    for joint in closures:
        gap, _base = _anchor_gap(model, state_0, joint)
        assert gap < 1.0e-3, f"weld {joint} let its anchors drift {gap:.3e} m"
        X_p = wp.transform(*model.joint_X_p.numpy()[joint])
        X_c = wp.transform(*model.joint_X_c.numpy()[joint])
        P = _pose(state_0, int(joint_parent[joint])) * X_p
        Q = _pose(state_0, int(joint_child[joint])) * X_c
        q = wp.transform_get_rotation(wp.transform_inverse(P) * Q)
        twist = 2.0 * np.arctan2(np.linalg.norm([q[0], q[1], q[2]]), abs(q[3]))
        assert twist < 1.0e-3, f"weld {joint} let its frames twist {twist:.3e}"


def test_the_line_search_ends_where_the_weld_slope_vanishes(test, device):
    """With three welds the search ends where the gradient has no slope left.

    The search finds the root of the slope of ℓ along the Newton direction from
    the trial terms of each weld, read from the weld's own slot. The gradient
    is assembled separately, so ∇ℓ·Δv at the returned step is an independent
    measure of that slope. A weld that reads another's slot, or a wrong term for
    the rotational part, ends the search at a step where the slope is still a
    sizable fraction of its start, not within the search tolerance.
    """
    model, _closures = _weld_chain(device)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    config = replace(DrakeParams(), max_rigid_contacts=8)
    pairs = fixtures.build_patches(model, config)
    control = model.control()
    _contact, dyn = fixtures.compute_patches(
        pairs, state, None, control=control, dt=DT
    )
    solve = DrakeConvexSolve(pairs.dynamics, pairs, config=config)
    target_q, target_qd = resolve_joint_targets(control)
    solve.solve(
        dyn,
        pairs.dynamics.free_motion.free_motion_joint_r,
        DT,
        state=state,
        joint_target_q=target_q,
        joint_target_vel=target_qd,
    )
    E, N = solve.num_envs, solve.dof_per_env

    def gradient_at(v):
        _cost, grad = _eval_at(device, dyn, solve, v)
        return grad.astype(np.float64).reshape(E, N)

    for scale in (0.1, 0.3):
        v0 = scale * np.random.default_rng(5).standard_normal(E * N)
        grad0 = gradient_at(v0)
        solve.newton_active.fill_(1)
        solve._solve_newton_direction(dyn)
        dv = solve.dv_flat.numpy().astype(np.float64).reshape(E, N)
        solve._run_exact_line_search(
            dyn,
            DT,
            alpha_max=4.0,
            ls_tolerance=float(config.line_search_tolerance),
            max_ls_iterations=int(config.line_search_max_iterations),
        )
        wp.synchronize_device(device)
        alpha = solve.alpha.numpy().astype(np.float64)
        slope0 = (grad0 * dv).sum(axis=1)
        grad = gradient_at((v0.reshape(E, N) + alpha[:, None] * dv).ravel())
        slope = (grad * dv).sum(axis=1)
        assert np.all(slope0 < 0.0)
        ratio = np.abs(slope / slope0)
        assert np.all(ratio < 1e-4), (scale, ratio)


def _offset_anchor_universal_boxes(device, *, closed):
    """Two free boxes tied by a universal whose frames sit off both COMs.

    The anchors match `_offset_anchor_boxes`. The first axis is X in the first
    box and the second is Y in the second, so the twist direction is along Z.
    `closed=False` builds the same bodies with no closure.
    """
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=1000.0, has_shape_collision=False
    )
    for x in (0.0, 0.4):
        body = w.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        w.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    if closed:
        w.add_joint_d6(
            label="pair",
            parent=0,
            child=1,
            parent_xform=wp.transform(
                wp.vec3(0.2, 0.07, 0.05), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(-0.2, 0.07, 0.05), wp.quat_identity()
            ),
            angular_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
            ],
        )
    return w.finalize(device=device)


def test_universal_curvature_is_the_anchor_and_twist_gram_matrix(test, device):
    """The universal adds a position block and a twist block to the Hessian.

    With the closure removed the Hessian is the dynamics matrix, so the
    closure's curvature is the difference of the two Hessians. It must be
    s_pos JpᵀJp + s_ang ttᵀ with s_pos and s_ang positive. Jp maps the two
    free-joint velocities (linear then angular, world axes, COM at the body
    origin) to the relative linear velocity of the anchors, which sit off both
    centers of mass so the angular block depends on the shift as -[p]². t picks
    out the twist rate u · (ω_B − ω_A), u = a_B × a_A = -Z. The two scales also
    have a known ratio, the position weight over the angular weight.
    """
    closed = _first_hessian(_offset_anchor_universal_boxes(device, closed=True))
    free_model = _offset_anchor_universal_boxes(device, closed=False)
    free = _first_hessian(free_model)
    # The closure's own two DOFs follow the 12 free-joint DOFs.
    curvature = closed[:12, :12] - free

    def skew(p):
        return np.array(
            [[0.0, -p[2], p[1]], [p[2], 0.0, -p[0]], [-p[1], p[0], 0.0]]
        )

    eye, zero = np.eye(3), np.zeros((3, 3))
    p_a = np.array([0.2, 0.07, 0.05])
    p_b = np.array([-0.2, 0.07, 0.05])
    jp = np.block([[-eye, skew(p_a), eye, -skew(p_b)]])
    u = np.array([0.0, 0.0, -1.0])
    t = np.concatenate([zero[0], -u, zero[0], u])[None, :]
    position, twist = jp.T @ jp, t.T @ t
    basis = np.stack([position.ravel(), twist.ravel()], axis=1)
    scales, *_ = np.linalg.lstsq(basis, curvature.ravel(), rcond=None)
    assert scales.min() > 0.0, scales
    fit = scales[0] * position + scales[1] * twist
    np.testing.assert_allclose(
        curvature, fit, rtol=0.0, atol=2.0e-4 * np.abs(fit).max()
    )

    mass = free_model.body_mass.numpy().astype(np.float64)
    trace = np.trace(free_model.body_inertia.numpy(), axis1=1, axis2=2)
    position_weight = (1.0 / mass).sum()
    angular_weight = (3.0 / trace).sum()
    np.testing.assert_allclose(
        scales[1] / scales[0], position_weight / angular_weight, rtol=2.0e-3
    )


def test_three_universals_in_one_world_each_hold_their_joint(test, device):
    """A chain of four free boxes joined by three universals keeps them all.

    Every frame sits off both centers of mass. The ends are pulled apart and
    twisted against each other about Z, the direction each universal locks, so
    every closure carries a load. The rows of one world must each be seated in
    their own slot: three rows, because a two-row world cannot tell slot
    `base - 1` from `base + 1` when the slots wrap around.
    """
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(
        density=1000.0, has_shape_collision=False
    )
    for x in (0.0, 0.4, 0.8, 1.2):
        body = w.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, 1.0), wp.quat_identity())
        )
        w.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=cfg)
    closures = [
        w.add_joint_d6(
            label=f"universal{i}",
            parent=i,
            child=i + 1,
            parent_xform=wp.transform(
                wp.vec3(0.2, 0.07, 0.05), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(-0.2, 0.07, 0.05), wp.quat_identity()
            ),
            angular_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
            ],
        )
        for i in range(3)
    ]
    model = w.finalize(device=device)
    state_0, state_1 = model.state(), model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    body_f = np.zeros((4, 6), dtype=np.float32)
    body_f[0, :] = [-40.0, 0.0, 60.0, 0.0, 0.0, 3.0]
    body_f[3, :] = [40.0, 0.0, -60.0, 0.0, 0.0, -3.0]

    solver = SolverDrake(model)
    assert solver.universal.rows() == 3
    for _ in range(200):
        state_0.body_f.assign(body_f)
        solver.step(state_0, state_1, model.control(), None, DT)
        state_0, state_1 = state_1, state_0
    wp.synchronize_device(device)

    for joint in closures:
        gap, _base = _anchor_gap(model, state_0, joint)
        assert gap < 1.0e-3, (
            f"universal {joint} let its anchors drift {gap:.3e} m"
        )
        twist = _universal_twist(model, state_0, joint)
        assert abs(twist) < 4.0e-3, (
            f"universal {joint} let the pair twist {twist:.3e}"
        )


devices = get_test_devices()


def test_degenerate_closures(test, device):
    scene = fixtures.closed_boxes(
        device=device, closure="distance", offset=0.0, limits=(0.4, 0.4)
    )
    scene.newton_model.gravity.zero_()
    _, state = _run(scene, 10)
    x = state.body_q.numpy()[:, 0]
    test.assertAlmostEqual(x[1] - x[0], 0.4, places=4)

    scene = fixtures.closed_boxes(device=device, closure="revolute")
    model, state = scene.newton_model, scene.newton_state
    model.gravity.zero_()
    q = state.joint_q.numpy()
    q[10:14] = [1, 0, 0, 0]
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    _, state = _run(scene, 10)
    test.assertGreater(np.dot(_hinge_axis(state), _hinge_axis(state, 1)), 0.99)


add_function_test(
    TestDrakeHolonomicConstraints,
    "test_degenerate_closures",
    test_degenerate_closures,
    devices=get_test_devices(),
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_welded_bodies_keep_their_relative_pose",
    test_welded_bodies_keep_their_relative_pose,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_weld_reproduces_a_single_rigid_link",
    test_weld_reproduces_a_single_rigid_link,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_joint_frames_are_read_live",
    test_joint_frames_are_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_every_world_of_a_looped_model_steps_alike",
    test_every_world_of_a_looped_model_steps_alike,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_loop_joints_leave_the_articulation_level_lists",
    test_loop_joints_leave_the_articulation_level_lists,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_hinge_holds_the_anchor_points_together",
    test_hinge_holds_the_anchor_points_together,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_hinge_leaves_its_own_axis_free_and_no_other_0_0_2_0_0_0_true",
    test_hinge_leaves_its_own_axis_free_and_no_other,
    devices=devices,
    spin_axis=(0.0, 2.0, 0.0),
    free=True,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_hinge_leaves_its_own_axis_free_and_no_other_0_0_0_0_2_0_false",
    test_hinge_leaves_its_own_axis_free_and_no_other,
    devices=devices,
    spin_axis=(0.0, 0.0, 2.0),
    free=False,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_hinge_reproduces_the_same_joint_as_a_tree_edge",
    test_hinge_reproduces_the_same_joint_as_a_tree_edge,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_ball_holds_the_anchor_points_together",
    test_ball_holds_the_anchor_points_together,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_ball_leaves_the_relative_rotation_free",
    test_ball_leaves_the_relative_rotation_free,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_universal_holds_the_anchor_points_together",
    test_universal_holds_the_anchor_points_together,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_universal_leaves_its_two_axes_free_and_the_twist_locked_2_0_0_0_0_0_true",
    test_universal_leaves_its_two_axes_free_and_the_twist_locked,
    devices=devices,
    spin_axis=(2.0, 0.0, 0.0),
    free=True,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_universal_leaves_its_two_axes_free_and_the_twist_locked_0_0_2_0_0_0_true",
    test_universal_leaves_its_two_axes_free_and_the_twist_locked,
    devices=devices,
    spin_axis=(0.0, 2.0, 0.0),
    free=True,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_universal_leaves_its_two_axes_free_and_the_twist_locked_0_0_0_0_2_0_false",
    test_universal_leaves_its_two_axes_free_and_the_twist_locked,
    devices=devices,
    spin_axis=(0.0, 0.0, 2.0),
    free=False,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_universal_reproduces_the_same_joint_as_a_tree_edge",
    test_universal_reproduces_the_same_joint_as_a_tree_edge,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_bilateral_closure_conserves_momentum_fixed",
    test_a_bilateral_closure_conserves_momentum,
    devices=devices,
    closure="fixed",
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_bilateral_closure_conserves_momentum_revolute",
    test_a_bilateral_closure_conserves_momentum,
    devices=devices,
    closure="revolute",
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_bilateral_closure_conserves_momentum_ball",
    test_a_bilateral_closure_conserves_momentum,
    devices=devices,
    closure="ball",
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_bilateral_closure_conserves_momentum_universal",
    test_a_bilateral_closure_conserves_momentum,
    devices=devices,
    closure="universal",
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_distance_holds_a_rigid_rod",
    test_distance_holds_a_rigid_rod,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_distance_catches_at_its_upper_bound",
    test_distance_catches_at_its_upper_bound,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_distance_is_inert_inside_its_interval",
    test_distance_is_inert_inside_its_interval,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_distance_bounds_are_read_live",
    test_distance_bounds_are_read_live,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_negative_distance_pair_constrains_nothing",
    test_a_negative_distance_pair_constrains_nothing,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_an_anchored_closure_holds_its_bodies",
    test_an_anchored_closure_holds_its_bodies,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_an_anchored_closure_reports_body_a_as_the_world",
    test_an_anchored_closure_reports_body_a_as_the_world,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_the_gradient_is_the_derivative_of_the_cost",
    test_the_gradient_is_the_derivative_of_the_cost,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_the_hessian_is_the_derivative_of_the_gradient",
    test_the_hessian_is_the_derivative_of_the_gradient,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_the_packed_contraction_matches_the_dense_accumulation",
    test_the_packed_contraction_matches_the_dense_accumulation,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_model_without_closures_carries_no_holonomic_rows",
    test_a_model_without_closures_carries_no_holonomic_rows,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_holonomic_slots_lead_the_shared_range",
    test_holonomic_slots_lead_the_shared_range,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_rows_are_resolved_per_world",
    test_rows_are_resolved_per_world,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_uneven_closures_per_world_are_refused",
    test_uneven_closures_per_world_are_refused,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_a_loop_closures_own_dofs_do_not_break_the_dynamics_matrix",
    test_a_loop_closures_own_dofs_do_not_break_the_dynamics_matrix,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_weld_curvature_is_the_rigid_frame_jacobian_gram_matrix",
    test_weld_curvature_is_the_rigid_frame_jacobian_gram_matrix,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_the_dense_system_keeps_every_dof_a_mimic_names",
    test_the_dense_system_keeps_every_dof_a_mimic_names,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_three_balls_in_one_world_each_hold_their_anchors",
    test_three_balls_in_one_world_each_hold_their_anchors,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_three_welds_in_one_world_each_hold_their_frames",
    test_three_welds_in_one_world_each_hold_their_frames,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_the_line_search_ends_where_the_weld_slope_vanishes",
    test_the_line_search_ends_where_the_weld_slope_vanishes,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_universal_curvature_is_the_anchor_and_twist_gram_matrix",
    test_universal_curvature_is_the_anchor_and_twist_gram_matrix,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_three_universals_in_one_world_each_hold_their_joint",
    test_three_universals_in_one_world_each_hold_their_joint,
    devices=devices,
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_dummy_dofs_solved_apart_match_a_fully_dense_solve_ball",
    test_dummy_dofs_solved_apart_match_a_fully_dense_solve,
    devices=devices,
    scene="ball",
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_dummy_dofs_solved_apart_match_a_fully_dense_solve_revolute",
    test_dummy_dofs_solved_apart_match_a_fully_dense_solve,
    devices=devices,
    scene="revolute",
)
add_function_test(
    TestDrakeHolonomicConstraints,
    "test_dummy_dofs_solved_apart_match_a_fully_dense_solve_mixed",
    test_dummy_dofs_solved_apart_match_a_fully_dense_solve,
    devices=devices,
    scene="mixed",
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
