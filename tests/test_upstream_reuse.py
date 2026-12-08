"""Parity between `SolverDrake` and the Newton helpers it reuses.

The helpers live under `newton._src`, so the module-scope imports fail with
an `ImportError` if one is moved or renamed. The tests compare the solver's
own Jacobian, mass matrix, spatial inertia and forward kinematics against
`newton.eval_fk`, `eval_jacobian` and `eval_mass_matrix`.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp
from newton._src.geometry.broad_phase_common import (
    test_group_pair as _test_group_pair,
)
from newton._src.sim.articulation import (
    com_twist_to_origin_twist,
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    compute_body_spatial_inertia,
    eval_jacobian,
    eval_mass_matrix,
    origin_twist_to_com_twist,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
    write_free_distance_motion_subspace,
)

import fixtures
from drake_warp import SolverDrake
from drake_warp.dynamics.free_motion import FreeMotion
from drake_warp.intake.tree import loop_closure_joints
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeUpstreamParity(unittest.TestCase):
    """See the module docstring."""


DT = 0.005


def test_group_pair_semantics(test, _device):
    """The collision-group sign cases the patch table relies on.

    `test_group_pair(0, 1) -> False`: zero never collides with anything.
    `test_group_pair(1, 1) -> True`: matching positive groups collide.
    `test_group_pair(1, 2) -> False`: distinct positive groups do not.
    `test_group_pair(-1, -1) -> False`: a negative group excludes its own
    mirror. `test_group_pair(-1, 2) -> True`: a negative group collides with
    everything else.
    """
    assert _test_group_pair(0, 1) is False
    assert _test_group_pair(1, 1) is True
    assert _test_group_pair(1, 2) is False
    assert _test_group_pair(-1, -1) is False
    assert _test_group_pair(-1, 2) is True


@wp.kernel
def _eval_compute_3d_rotational_dofs_kernel(
    axes: wp.array[wp.vec3],
    coords: wp.array[wp.float32],
    vels: wp.array[wp.float32],
    out_rot: wp.array[wp.quat],
    out_vel: wp.array[wp.vec3],
):
    rot, vel = compute_3d_rotational_dofs(
        axes[0],
        axes[1],
        axes[2],
        coords[0],
        coords[1],
        coords[2],
        vels[0],
        vels[1],
        vels[2],
    )
    out_rot[0] = rot
    out_vel[0] = vel


def _eval_3d_rotational_dofs(axis_0, axis_1, axis_2, q0, q1, q2, qd0, qd1, qd2):
    wp.init()
    device = wp.get_device()
    axes = wp.array([axis_0, axis_1, axis_2], dtype=wp.vec3, device=device)
    coords = wp.array([q0, q1, q2], dtype=wp.float32, device=device)
    vels = wp.array([qd0, qd1, qd2], dtype=wp.float32, device=device)
    out_rot = wp.zeros(1, dtype=wp.quat, device=device)
    out_vel = wp.zeros(1, dtype=wp.vec3, device=device)
    wp.launch(
        _eval_compute_3d_rotational_dofs_kernel,
        dim=1,
        inputs=[axes, coords, vels],
        outputs=[out_rot, out_vel],
        device=device,
    )
    wp.synchronize_device(device)
    return out_rot.numpy()[0], out_vel.numpy()[0]


def test_3d_rotational_dofs_handles_left_handed_axis_triples(test, _device):
    """`compute_3d_rotational_dofs` handles a left-handed axis triple.

    On (X, Z, Y) it gives Newton's angular velocity.

    Humanoid hip joints (for example `nv_humanoid.xml`) use this triple, and a
    `q_off`-canonicalized construction gives a different velocity there.
    """
    axis_0 = (1.0, 0.0, 0.0)
    axis_1 = (0.0, 0.0, 1.0)
    axis_2 = (0.0, 1.0, 0.0)
    rot, vel = _eval_3d_rotational_dofs(
        axis_0,
        axis_1,
        axis_2,
        0.3,
        0.4,
        0.5,
        1.0,
        2.0,
        3.0,
    )
    np.testing.assert_allclose(
        vel, [-0.16825509, 2.0487292, 2.7272494], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(np.linalg.norm(rot), 1.0, rtol=0, atol=1e-6)


def test_3d_rotational_dofs_agrees_with_right_handed_axes_regardless(
    test, _device
):
    """`compute_3d_rotational_dofs` is sane on right-handed axes.

    It returns a finite velocity and a unit quaternion.
    """
    axis_0 = (1.0, 0.0, 0.0)
    axis_1 = (0.0, 1.0, 0.0)
    axis_2 = (0.0, 0.0, 1.0)
    rot, vel = _eval_3d_rotational_dofs(
        axis_0,
        axis_1,
        axis_2,
        0.3,
        0.4,
        0.5,
        1.0,
        2.0,
        3.0,
    )
    assert np.all(np.isfinite(vel))
    np.testing.assert_allclose(np.linalg.norm(rot), 1.0, rtol=0, atol=1e-6)


def test_2d_and_transport_helpers_import_and_run(test, device):
    """Newton's 2D and transport helpers take the solver's signatures.

    Covers `compute_2d_rotational_dofs`, `transform_2d_rotational_axes` and
    `transform_3d_rotational_axes`.
    """

    @wp.kernel
    def k(out: wp.array[wp.float32]):
        a0 = wp.vec3(1.0, 0.0, 0.0)
        a1 = wp.vec3(0.0, 1.0, 0.0)
        rot, vel = compute_2d_rotational_dofs(a0, a1, 0.2, 0.3, 1.0, 2.0)
        t0, t1 = transform_2d_rotational_axes(a0, a1, 0.2)
        u0, _u1, u2 = transform_3d_rotational_axes(
            a0, a1, wp.vec3(0.0, 0.0, 1.0), 0.2, 0.3
        )
        out[0] = rot.w
        out[1] = vel[0]
        out[2] = t0[0]
        out[3] = t1[1]
        out[4] = u0[0]
        out[5] = u2[2]

    out = wp.zeros(6, dtype=wp.float32, device=device)
    wp.launch(k, dim=1, inputs=[], outputs=[out], device=device)
    wp.synchronize_device(device)
    assert np.all(np.isfinite(out.numpy()))


def test_solver_drake_output_matches_direct_eval_fk(test, device):
    """`SolverDrake.step()` writes the body state `eval_fk` gives.

    Both `body_q` and `body_qd` must match `newton.eval_fk` on the same
    `joint_q` and `joint_qd`.

    The scene is a branching articulation with an offset `child_xform` on
    every revolute joint, where sampling parent motion at the joint anchor
    instead of the child body origin changes `body_qd`.
    """
    scene = fixtures.branching_tree(
        depth=3, branch=4, num_worlds=2, device=device
    )
    model = scene.newton_model

    solver = SolverDrake(
        model, config=DrakeParams(max_rigid_contacts=scene.rigid_contact_max)
    )
    pipeline = scene.collision_pipeline()
    contacts = pipeline.contacts()

    state_0 = scene.newton_state
    state_1 = model.state()
    state_0.clear_forces()
    pipeline.collide(state_0, contacts)
    solver.step(state_0, state_1, scene.newton_control, contacts, DT)
    wp.synchronize_device(device)

    direct = model.state()
    newton.eval_fk(model, state_1.joint_q, state_1.joint_qd, direct)
    wp.synchronize_device(device)

    np.testing.assert_allclose(
        state_1.body_q.numpy(), direct.body_q.numpy(), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        state_1.body_qd.numpy(), direct.body_qd.numpy(), rtol=0, atol=1e-6
    )


def test_drake_kinematics_match_eval_fk_past_a_loop_closure(test, device):
    """Kinematics match `eval_fk` for a body past a loop closure.

    Compares `FreeMotion.forward_kinematics` with `newton.eval_fk`.

    Newton's `joint_ancestor` is resolved through the parent body, which a
    loop closure's child body is claimed by twice; the joint hanging off that
    body must not take the trimmed closure as its parent. Two worlds are used
    because the ancestor is an index into the joint array and a single world
    cannot distinguish a per-world offset from an absolute one.
    """
    scene = fixtures.closure_onto_a_branching_body(num_worlds=2, device=device)
    model = scene.newton_model
    state = scene.newton_state
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    assert loop_closure_joints(model), "fixture no longer closes a loop"
    solver = SolverDrake(
        model, config=DrakeParams(max_rigid_contacts=scene.rigid_contact_max)
    )
    solver.dynamics.compute(state, scene.newton_control, DT)
    wp.synchronize_device(device)

    np.testing.assert_allclose(
        solver.dynamics.free_motion.body_q.numpy(),
        state.body_q.numpy(),
        rtol=0,
        atol=1e-6,
    )


def test_mass_matrix_matches_newton(test, _device):
    """`FreeMotion.M` equals Newton's `eval_mass_matrix` entry for entry.

    Both form M = Jᵀ blockdiag(M_BBcm_W) J in COM/world coordinates, so no
    permutation or shift is needed. Free motion keeps its own
    composite-rigid-body pass because it produces a packed column-major J with
    per-body support spans and `body_active` masking, while upstream's J is
    padded to `max_links * 6` by `max_dofs` and its mass matrix uses a dense
    contraction.
    """
    device = wp.get_device()
    scene = fixtures.multi_joints(device=device)
    model, state = scene.newton_model, scene.newton_state
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    free_motion = FreeMotion(model)
    free_motion.compute(scene.newton_state, scene.newton_control, DT)
    upstream = eval_mass_matrix(model, state)
    wp.synchronize_device(device)

    assert upstream is not None, (
        "newton.eval_mass_matrix returned no mass matrix"
    )
    ours_flat = free_motion.M.numpy()
    m_start = free_motion.articulation_M_start.numpy()
    m_rows = free_motion.articulation_M_rows.numpy()
    theirs = upstream.numpy()

    for art in range(int(model.articulation_count)):
        n, start = int(m_rows[art]), int(m_start[art])
        ours = ours_flat[start : start + n * n].reshape(n, n)
        np.testing.assert_allclose(
            ours, theirs[art][:n, :n], rtol=1e-5, atol=1e-6
        )


def test_jacobian_matches_newton_eval_jacobian(test, _device):
    """`FreeMotion.J` equals Newton's `eval_jacobian` block for block.

    Upstream's J satisfies `J_link @ joint_qd == state.body_qd[link]` under
    Newton's COM/world twist convention. The two differ only in storage:
    upstream pads to `(art, max_links*6, max_dofs)`. The solver stores
    only the supporting columns of each body.
    """
    device = wp.get_device()
    scene = fixtures.multi_joints(device=device)
    model, state = scene.newton_model, scene.newton_state
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)

    free_motion = FreeMotion(model)
    free_motion.compute(scene.newton_state, scene.newton_control, DT)
    upstream = eval_jacobian(model, state)
    wp.synchronize_device(device)

    assert upstream is not None, "newton.eval_jacobian returned no J"
    theirs = upstream.numpy()
    for art, ours in enumerate(
        fixtures.dense_articulation_jacobians(free_motion)
    ):
        rows, cols = ours.shape
        np.testing.assert_allclose(
            ours, theirs[art][:rows, :cols], rtol=1e-5, atol=1e-6
        )


def test_spatial_inertia_matches_newtons_com_referenced_one(test, _device):
    """Per-body spatial inertia matches Newton's.

    Newton's is `compute_body_spatial_inertia`.

    Free motion builds each body's 6x6 in its own `wp.func` so the
    inverse-dynamics sweep can fuse it with the bias and gravity terms; it
    must use the same COM reference, world frame and linear-first block order.
    """
    device = wp.get_device()
    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model, state = scene.newton_model, scene.newton_state

    free_motion = FreeMotion(model)
    free_motion.compute(state, scene.newton_control, DT)

    theirs = wp.zeros(model.body_count, dtype=wp.spatial_matrix, device=device)
    wp.launch(
        compute_body_spatial_inertia,
        dim=model.body_count,
        inputs=[model.body_inertia, model.body_mass, state.body_q],
        outputs=[theirs],
        device=device,
    )
    wp.synchronize_device(device)

    ours = free_motion.body_I_s.numpy()
    np.testing.assert_allclose(ours, theirs.numpy(), rtol=1e-5, atol=1e-6)


def test_free_joint_subspace_matches_newtons(test, _device):
    """The FREE-joint motion subspace matches Newton's at the COM.

    `write_free_distance_motion_subspace` writes the six columns referenced at
    the world origin and `eval_articulation_jacobian` shifts them to the COM
    with `velocity_at_point`; the solver writes the COM-referenced columns
    directly (linear DOFs at the child COM, angular DOFs about axes through
    it). The comparison goes through `eval_jacobian`, which applies the shift.
    """
    device = wp.get_device()
    assert callable(write_free_distance_motion_subspace)
    assert callable(origin_twist_to_com_twist) and callable(
        com_twist_to_origin_twist
    )

    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model, state = scene.newton_model, scene.newton_state

    free_motion = FreeMotion(model)
    free_motion.compute(state, scene.newton_control, DT)
    upstream = eval_jacobian(model, state)
    wp.synchronize_device(device)

    ours = (
        free_motion.J.numpy().reshape(6, 6).T
    )  # 1 joint, 6 dofs, column major.
    np.testing.assert_allclose(
        ours, upstream.numpy()[0][:6, :6], rtol=1e-5, atol=1e-6
    )


devices = get_test_devices()

add_function_test(
    TestDrakeUpstreamParity,
    "test_group_pair_semantics",
    test_group_pair_semantics,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_3d_rotational_dofs_handles_left_handed_axis_triples",
    test_3d_rotational_dofs_handles_left_handed_axis_triples,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_3d_rotational_dofs_agrees_with_right_handed_axes_regardless",
    test_3d_rotational_dofs_agrees_with_right_handed_axes_regardless,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_2d_and_transport_helpers_import_and_run",
    test_2d_and_transport_helpers_import_and_run,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_solver_drake_output_matches_direct_eval_fk",
    test_solver_drake_output_matches_direct_eval_fk,
    devices=devices,
    # The test may provoke a SolverDrake warning, so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_drake_kinematics_match_eval_fk_past_a_loop_closure",
    test_drake_kinematics_match_eval_fk_past_a_loop_closure,
    devices=devices,
    # The test may provoke a SolverDrake warning, so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_mass_matrix_matches_newton",
    test_mass_matrix_matches_newton,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_jacobian_matches_newton_eval_jacobian",
    test_jacobian_matches_newton_eval_jacobian,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_spatial_inertia_matches_newtons_com_referenced_one",
    test_spatial_inertia_matches_newtons_com_referenced_one,
    devices=devices,
)
add_function_test(
    TestDrakeUpstreamParity,
    "test_free_joint_subspace_matches_newtons",
    test_free_joint_subspace_matches_newtons,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
