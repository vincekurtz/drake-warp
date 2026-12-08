"""The generalized mass matrix M = Jᵀ blockdiag(M_BBcm_W) J.

J stacks the COM Jacobians J_B (v ↦ V_WBcm_W) and M_BBcm_W is body B's 6x6
spatial inertia about Bcm, expressed in W, in [linear; angular] order
(`body_I_s` in code). The spatial inertias are block diagonal, so the
contraction reads `body_I_s` directly. M couples DOFs on the same tree path and
depends on q. Tests compare the contraction with NumPy and with independent
free-body and planar two-link mechanics, including kinetic energy and offset
COMs.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeDynamicsMatrix(unittest.TestCase):
    """See the module docstring."""


def _compute(scene, *, max_rigid_contacts=64):
    """Run one free-motion pass and return the solver plus its patch result."""
    patches = fixtures.build_patches(
        scene.newton_model,
        replace(DrakeParams(), max_rigid_contacts=max_rigid_contacts),
    )
    fixtures.compute_patches(
        patches,
        scene.newton_state,
        None,
        control=scene.newton_control,
        dt=0.005,
    )
    _assemble_full_jacobian(patches)
    wp.synchronize_device(scene.newton_model.device)
    return patches


def _assemble_full_jacobian(patches):
    """Fill `free_motion.J` for every body, not only the contacting ones.

    A step assembles the Jacobian only for bodies an active body-pair constraint
    touches (`body_active`); these tests read every body's block.
    """
    patches.dynamics.free_motion.assemble_jacobian()


def _articulation_blocks(fm, model):
    """Return `(J, blockdiag(M_BBcm_W), M)` per articulation as NumPy arrays."""
    blocks = fixtures.dense_articulation_jacobians(fm)
    mass_blocks = fixtures.dense_mass_blocks(fm)
    I_s = fm.body_I_s.numpy()
    # J and M are laid out over the trimmed joint range: a loop closure is
    # inside Newton's `articulation_start` range but is no tree edge and owns
    # no row of either. See `intake.tree.tree_articulation_joints`.
    art_first = fm.tree_articulation_first.numpy()
    joint_child = model.joint_child.numpy()

    out = []
    for art in range(int(model.articulation_count)):
        J_art = blocks[art]
        rows = J_art.shape[0]
        M_art = mass_blocks[art]
        spatial_inertia_art = np.zeros((rows, rows), dtype=np.float64)
        for slot in range(rows // 6):
            body = int(joint_child[int(art_first[art]) + slot])
            if body < 0:
                continue
            blk = np.asarray(I_s[body], dtype=np.float64).reshape(6, 6)
            spatial_inertia_art[
                slot * 6 : slot * 6 + 6, slot * 6 : slot * 6 + 6
            ] = blk
        out.append((J_art, spatial_inertia_art, M_art))
    return out


def test_mass_matrix_equals_Jt_blockdiag_J(test, device, scene_name):
    """Match M against Jᵀ blockdiag(M_BBcm_W) J for every articulation.

    J and M are built by two different walks. `closure_onto_a_branching_body`
    places a tree joint past a loop closure, where Newton's `joint_ancestor`
    names the closure as its parent; the CRB ancestor walk must skip the
    closure's dofs, which lie outside the articulation's range, or M loses
    symmetry.
    """
    scene = getattr(fixtures, scene_name)(device=device, num_worlds=1)
    patches = _compute(scene)
    fm = patches.dynamics.free_motion

    blocks = _articulation_blocks(fm, scene.newton_model)
    assert blocks, "model has no articulations"
    for art, (J_art, spatial_inertia_art, M_art) in enumerate(blocks):
        expected = J_art.T @ spatial_inertia_art @ J_art
        # f32 accumulation over `rows` terms; scale the bound by the magnitude.
        scale = max(np.abs(expected).max(), 1.0)
        np.testing.assert_allclose(
            M_art,
            expected,
            rtol=2e-5,
            atol=2e-5 * scale,
            err_msg=f"articulation {art} of {scene_name}",
        )


def test_mass_matrix_is_block_diagonal(test, device):
    """Each joint slot maps to exactly one body.

    The spatial inertia is then block diagonal, and reading `body_I_s` in place
    of a dense spatial inertia is valid only if no two slots share a block.
    """
    scene = fixtures.multi_joints(device=device, num_worlds=1)
    model = scene.newton_model
    art_start = model.articulation_start.numpy()
    joint_child = model.joint_child.numpy()
    for art in range(int(model.articulation_count)):
        bodies = [
            int(joint_child[j])
            for j in range(int(art_start[art]), int(art_start[art + 1]))
        ]
        assert len(bodies) == len(set(bodies)), (
            "two joint slots share a body: spatial_inertia would not be block diagonal"
        )


def test_free_body_mass_matrix_is_its_spatial_inertia(test, device):
    """Recover the body's spatial inertia as M for a single free body.

    This fixture has a world-aligned parent anchor. Its COM velocity
    coordinates therefore give J = I and M equal to the body spatial inertia.
    """
    scene = fixtures.free_cube(device=device, num_worlds=1)
    patches = _compute(scene)
    fm = patches.dynamics.free_motion

    (J_art, _, M_art) = _articulation_blocks(fm, scene.newton_model)[0]
    assert J_art.shape == (6, 6)
    np.testing.assert_allclose(J_art, np.eye(6), rtol=0, atol=1e-6)

    I_s = np.asarray(fm.body_I_s.numpy()[0], dtype=np.float64).reshape(6, 6)
    np.testing.assert_allclose(
        M_art, I_s, rtol=1e-5, atol=1e-5 * max(np.abs(I_s).max(), 1.0)
    )
    # Linear-first order: the upper-left block is mass * identity.
    mass = float(fm.model.body_mass.numpy()[0])
    np.testing.assert_allclose(
        M_art[:3, :3], mass * np.eye(3), rtol=1e-5, atol=1e-6
    )
    # Referenced at the COM the first moment m*c vanishes, so the coupling
    # blocks are exactly zero; a body-origin reference would give m*[c]x.
    np.testing.assert_allclose(
        M_art[:3, 3:], np.zeros((3, 3)), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        M_art[3:, :3], np.zeros((3, 3)), rtol=0, atol=1e-6
    )


# ---------------------------------------------------------------------------
# The joint-space mass matrix `M = Jt spatial_inertia J` is dense and configuration
# dependent; all of that dependence lives in J.
# ---------------------------------------------------------------------------


def _double_pendulum(device, l1=0.5, l2=0.4):
    """Build a planar double pendulum: hinges about y, links along -z."""
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=1000.0, mu=0.5)
    a = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity())
    )
    w.add_shape_capsule(a, radius=0.02, half_height=l1 / 2, cfg=cfg)
    j1 = w.add_joint_revolute(
        parent=-1,
        child=a,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(
            wp.vec3(0.0, 0.0, 1.0 + l1 / 2), wp.quat_identity()
        ),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, l1 / 2), wp.quat_identity()),
    )
    b = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0 - l1), wp.quat_identity())
    )
    w.add_shape_capsule(b, radius=0.02, half_height=l2 / 2, cfg=cfg)
    j2 = w.add_joint_revolute(
        parent=a,
        child=b,
        axis=wp.vec3(0.0, 1.0, 0.0),
        parent_xform=wp.transform(
            wp.vec3(0.0, 0.0, -l1 / 2), wp.quat_identity()
        ),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, l2 / 2), wp.quat_identity()),
    )
    w.add_articulation([j1, j2], label="double_pendulum")
    scene = newton.ModelBuilder()
    scene.replicate(w, 1)
    return scene.finalize(device=device)


def _mass_matrix_at(patches, scene_state, control, q):
    scene_state.joint_q.assign(np.asarray(q, dtype=np.float32))
    fixtures.compute_patches(
        patches, scene_state, None, control=control, dt=0.005
    )
    wp.synchronize_device(patches.dynamics.device)
    return fixtures.dense_mass_blocks(patches.dynamics.free_motion)[0]


def test_double_pendulum_mass_matrix_is_coupled(test, device):
    """M is dense, SPD, and its coupling varies as cos(q₂).

    The closed form for two uniform links is

        M₀₁(q₂) = I₂ + m₂ (l₂/2)² + m₂ l₁ (l₂/2) cos(q₂)
                = M₁₁ + C cos(q₂),

    with M₁₁ constant in q₂. C is fitted at one configuration and the others
    must follow, which checks the q dependence without hard-coding Newton's
    inertia conventions.
    """
    model = _double_pendulum(device)
    assert int(model.joint_dof_count) == 2, "expected minimal coordinates"

    state = model.state()
    control = model.control()
    patches = fixtures.build_patches(
        model, replace(DrakeParams(), max_rigid_contacts=8)
    )

    angles = [0.0, 0.5, 1.2, 2.0, -0.9]
    matrices_by_angle = {
        q2: _mass_matrix_at(patches, state, control, [0.3, q2]) for q2 in angles
    }

    for q2, M in matrices_by_angle.items():
        np.testing.assert_allclose(
            M[0, 1],
            M[1, 0],
            rtol=1e-06,
            atol=1e-12,
            err_msg=f"M not symmetric at q2={q2}",
        )
        assert np.linalg.eigvalsh(M).min() > 0.0, (
            f"M not positive definite at q2={q2}"
        )

    # The distal inertia does not depend on the joint between the links.
    m11 = [M[1, 1] for M in matrices_by_angle.values()]
    assert np.allclose(m11, m11[0], rtol=1e-5), "M11 should be constant in q2"

    # The coupling term is not incidentally zero.
    assert (
        abs(matrices_by_angle[0.0][0, 1]) > 0.5 * matrices_by_angle[0.0][1, 1]
    ), "coupling term suspiciously small"

    # The coupling follows cos(q2) with one fitted constant.
    C = (matrices_by_angle[0.0][0, 1] - m11[0]) / np.cos(0.0)
    for q2, M in matrices_by_angle.items():
        np.testing.assert_allclose(
            M[0, 1],
            m11[0] + C * np.cos(q2),
            rtol=2e-4,
            err_msg=f"off-diagonal does not follow cos(q2) at q2={q2}",
        )

    # M changes with configuration.
    assert not np.allclose(
        matrices_by_angle[0.0], matrices_by_angle[2.0], rtol=1e-3
    ), "M is configuration independent"


def test_kinetic_energy_matches_joint_space_mass_matrix(test, device):
    """Match ½ vᵀ M v to the summed spatial kinetic energy of the bodies.

    The body spatial velocities come from J v, the inertias from `body_I_s`, and
    the two energies must agree for arbitrary v.
    """
    model = _double_pendulum(device)
    state = model.state()
    control = model.control()
    patches = fixtures.build_patches(
        model, replace(DrakeParams(), max_rigid_contacts=8)
    )
    fm = patches.dynamics.free_motion

    rng = np.random.default_rng(3)
    for _ in range(5):
        q = rng.uniform(-2.0, 2.0, size=2).astype(np.float32)
        qd = rng.uniform(-1.5, 1.5, size=2).astype(np.float32)
        state.joint_q.assign(q)
        state.joint_qd.assign(qd)
        fixtures.compute_patches(
            patches, state, None, control=control, dt=0.005
        )
        _assemble_full_jacobian(patches)
        wp.synchronize_device(device)

        M = fixtures.dense_mass_blocks(fm)[0]
        qd64 = qd.astype(np.float64)
        t_joint = 0.5 * qd64 @ M @ qd64

        # Same energy from J: V = J qd, then 0.5 * V' spatial_inertia V with spatial_inertia block diagonal.
        J = fixtures.dense_articulation_jacobians(fm)[0]
        V = J @ qd64
        I_s = fm.body_I_s.numpy()
        t_spatial = 0.0
        for b in range(2):
            blk = np.asarray(I_s[b], dtype=np.float64).reshape(6, 6)
            v = V[6 * b : 6 * b + 6]
            t_spatial += 0.5 * v @ blk @ v

        np.testing.assert_allclose(
            t_joint,
            t_spatial,
            rtol=0.0001,
            atol=0,
            err_msg=f"kinetic energy mismatch at q={q}, qd={qd}",
        )


def test_offset_com_free_body_jacobian_is_the_identity(test, device):
    """A free body with an offset COM has an identity Jacobian.

    Newton defines a FREE joint's linear DOFs at the child COM
    (`write_free_distance_motion_subspace` in Newton's articulation.py), so
    `V_WBcm_W` about the COM equals `joint_qd` and J is the identity regardless
    of the COM offset. A body-origin reference would add -[c]× to the linear
    block. The `J @ joint_qd == state.body_qd` check states the same contract.
    """
    scene = fixtures.offset_com_body(device=device, num_worlds=1)
    model = scene.newton_model

    com = model.body_com.numpy()[0]
    assert np.linalg.norm(com) > 0.05, (
        "fixture must have a genuinely offset COM"
    )

    patches = _compute(scene)
    (J_art, _, M_art) = _articulation_blocks(
        patches.dynamics.free_motion, model
    )[0]
    assert J_art.shape == (6, 6)
    np.testing.assert_allclose(J_art, np.eye(6), rtol=0, atol=1e-6)

    # Newton's contract: J @ joint_qd is the COM-referenced body twist.
    qd = scene.newton_state.joint_qd.numpy()
    np.testing.assert_allclose(
        J_art @ qd, scene.newton_state.body_qd.numpy()[0], rtol=1e-5, atol=1e-6
    )

    # M is the COM spatial inertia: block diagonal, mass block first.
    mass = float(model.body_mass.numpy()[0])
    np.testing.assert_allclose(
        M_art[:3, :3], mass * np.eye(3), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        M_art[:3, 3:], np.zeros((3, 3)), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        M_art[3:, :3], np.zeros((3, 3)), rtol=0, atol=1e-6
    )
    # A two-box body has a non-diagonal inertia, so the check is not satisfied
    # by symmetry alone.
    assert np.abs(M_art[3:, 3:] - np.diag(np.diag(M_art[3:, 3:]))).max() > 1e-6


def test_packed_mass_on_two_branching_worlds(test, device):
    """M and A match independent dense dynamics at two distinct poses."""
    scene = fixtures.branching_tree(depth=2, branch=2, device=device)
    model, state = scene.newton_model, scene.newton_state
    rng = np.random.default_rng(47)
    q = state.joint_q.numpy()
    revolute = model.joint_type.numpy() == newton.JointType.REVOLUTE
    coords = model.joint_q_start.numpy()[:-1][revolute]
    q[coords] = rng.uniform(-1, 1, len(coords))
    state.joint_q.assign(q)
    v = rng.uniform(-1, 1, model.joint_dof_count).astype(np.float32)
    state.joint_qd.assign(v)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    # Take the independent rigid-body reference with zero armature, then
    # exercise distinct live diagonal additions in both replicas.
    model.joint_armature.zero_()
    ref = newton.eval_mass_matrix(model, state).numpy().astype(np.float64)
    armature = rng.uniform(0.01, 0.1, v.size).astype(np.float32)
    damping = rng.uniform(1.0, 5.0, v.size).astype(np.float32)
    model.joint_armature.assign(armature)
    model.joint_damping.assign(damping)
    patches = _compute(scene)
    dyn = patches.dynamics
    fm = dyn.free_motion
    # Six root DOFs give 21 triangular entries. Each branch adds 7 + 8.
    test.assertEqual(fm.M.shape, (2, 51))
    np.testing.assert_allclose(
        fixtures.dense_mass_blocks(fm), ref, atol=1e-6, rtol=1e-5
    )
    n = 10
    diagonal = (armature + 0.005 * damping).reshape(2, n)
    A = ref.copy()
    A[:, np.arange(n), np.arange(n)] += diagonal
    np.testing.assert_allclose(
        dyn.dense_matrix().numpy(), A, atol=1e-6, rtol=1e-5
    )
    velocity = v.reshape(2, n)
    momentum = (ref @ velocity[:, :, None])[:, :, 0]
    momentum += armature.reshape(2, n) * velocity
    momentum += 0.005 * fm.joint_tau.numpy().reshape(2, n)
    np.testing.assert_allclose(
        dyn.r.numpy().reshape(2, n), momentum, atol=1e-6, rtol=1e-5
    )


devices = get_test_devices()

add_function_test(
    TestDrakeDynamicsMatrix,
    "test_packed_mass_on_two_branching_worlds",
    test_packed_mass_on_two_branching_worlds,
    devices=devices,
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_mass_matrix_equals_Jt_blockdiag_J_free_cube",
    test_mass_matrix_equals_Jt_blockdiag_J,
    devices=devices,
    scene_name="free_cube",
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_mass_matrix_equals_Jt_blockdiag_J_pendulum_pd",
    test_mass_matrix_equals_Jt_blockdiag_J,
    devices=devices,
    scene_name="pendulum_pd",
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_mass_matrix_equals_Jt_blockdiag_J_multi_joints",
    test_mass_matrix_equals_Jt_blockdiag_J,
    devices=devices,
    scene_name="multi_joints",
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_mass_matrix_equals_Jt_blockdiag_J_two_cubes",
    test_mass_matrix_equals_Jt_blockdiag_J,
    devices=devices,
    scene_name="two_cubes",
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_mass_matrix_equals_Jt_blockdiag_J_closure_onto_a_branching_body",
    test_mass_matrix_equals_Jt_blockdiag_J,
    devices=devices,
    scene_name="closure_onto_a_branching_body",
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_mass_matrix_is_block_diagonal",
    test_mass_matrix_is_block_diagonal,
    devices=devices,
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_free_body_mass_matrix_is_its_spatial_inertia",
    test_free_body_mass_matrix_is_its_spatial_inertia,
    devices=devices,
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_double_pendulum_mass_matrix_is_coupled",
    test_double_pendulum_mass_matrix_is_coupled,
    devices=devices,
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_kinetic_energy_matches_joint_space_mass_matrix",
    test_kinetic_energy_matches_joint_space_mass_matrix,
    devices=devices,
)
add_function_test(
    TestDrakeDynamicsMatrix,
    "test_offset_com_free_body_jacobian_is_the_identity",
    test_offset_com_free_body_jacobian_is_the_identity,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
