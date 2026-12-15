"""Hydroelastic contacts through `SolverDrake`.

A compliant box settles on a compliant slab, and a sphere on a rigid
half-space, with the resting penetration predicted by the face stiffness
k = A_e g and the normal forces summing to the weight. Per-contact
dissipation reaches the patch arrays, friction holds a box on an incline,
replicated worlds stay identical, and a captured collide-and-step graph
reproduces eager stepping.
"""

from __future__ import annotations

import math
import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import (
    DrakeParams,
    HydroelasticPipeline,
    SolverDrake,
)
from unittest_utils import (
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
)


class TestHydroelasticSolver(unittest.TestCase):
    """See the module docstring."""


E = 1.0e6  # hydroelastic modulus [Pa]
DT = 1.0 / 240.0
GRAVITY = 9.81
DENSITY = 1000.0


def _hydro(modulus: float = E, hint: float | None = None, **extra):
    attrs = {"drake:hydroelastic_modulus": float(modulus)}
    if hint is not None:
        attrs["drake:hydroelastic_resolution_hint"] = float(hint)
    attrs.update(extra)
    return attrs


def _builder() -> newton.ModelBuilder:
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    builder.default_shape_cfg.density = DENSITY
    return builder


def _rollout(model, pipeline, solver, device, steps: int):
    """Step with hydroelastic contacts; return `(state, contacts, heights)`."""
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    heights = []
    for _ in range(steps):
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        state_0, state_1 = state_1, state_0
        heights.append(state_0.body_q.numpy()[:, 2].copy())
    wp.synchronize_device(device)
    np.testing.assert_array_equal(np.isfinite(state_0.joint_q.numpy()), True)
    np.testing.assert_array_equal(np.isfinite(state_0.joint_qd.numpy()), True)
    return state_0, contacts, np.asarray(heights)


def _active_pairs(solver, env: int = 0) -> np.ndarray:
    start = solver.contact.patch_pair_start.numpy()[env]
    count = solver.contact.patch_pair_count_eff.numpy()[env]
    return np.concatenate(
        [
            np.arange(s, s + c)
            for s, c in zip(start, count, strict=True)
            if c > 0
        ]
        or [np.zeros(0, dtype=int)]
    )


def _normal_force(solver, pairs: np.ndarray, env: int = 0) -> float:
    gamma = solver.last_solve_result.pair_gamma_W.numpy()[env, pairs].astype(
        np.float64
    )
    normal = solver.contact.pair_nhat_AB_W.numpy()[env, pairs].astype(
        np.float64
    )
    return float((gamma * normal).sum() / DT)


def test_box_settles_on_compliant_slab(test, device):
    """Rest penetration d = m g/(A g_eff) and Σ f_N = m g."""
    half = 0.05
    hz = 0.05
    builder = _builder()
    builder.add_shape_box(
        -1,
        hx=0.3,
        hy=0.3,
        hz=hz,
        xform=wp.transform(wp.vec3(0.0, 0.0, hz), wp.quat_identity()),
        custom_attributes=_hydro(),
    )
    top = 2.0 * hz
    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, top + half + 0.005), wp.quat_identity()
        )
    )
    builder.add_shape_box(
        body, hx=half, hy=half, hz=half, custom_attributes=_hydro()
    )
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(model)
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    state, _contacts, heights = _rollout(model, pipeline, solver, device, 480)
    mass = float(model.body_mass.numpy()[0])
    test.assertAlmostEqual(mass, DENSITY * (2 * half) ** 3, places=6)

    # Both gradients are E/0.05, so g = E/0.1 and the face area is the full
    # bottom face.
    g = 1.0 / (0.05 / E + hz / E)
    area = (2.0 * half) ** 2
    predicted = mass * GRAVITY / (area * g)
    z = float(state.body_q.numpy()[0, 2])
    penetration = top + half - z
    test.assertAlmostEqual(penetration, predicted, delta=0.05 * predicted)
    # At rest: no drift over the last 100 steps and the forces carry the weight.
    test.assertLess(float(np.ptp(heights[-100:, 0])), 1e-6)
    pairs = _active_pairs(solver)
    test.assertGreater(pairs.size, 0)
    test.assertAlmostEqual(
        _normal_force(solver, pairs),
        mass * GRAVITY,
        delta=0.02 * mass * GRAVITY,
    )
    # The hydroelastic stiffness and dissipation reached the patch arrays.
    k = solver.contact.pair_stiffness.numpy()[0, pairs]
    test.assertTrue(np.all(k > 0.0))
    np.testing.assert_allclose(
        solver.contact.pair_dissipation.numpy()[0, pairs], 10.0
    )


def test_sphere_rests_on_half_space(test, device):
    """A sphere on the ground plane: forces balance the weight and the
    penetration matches the face stiffness."""
    R = 0.05
    builder = _builder()
    builder.add_ground_plane()
    body = builder.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, R + 0.002), wp.quat_identity())
    )
    builder.add_shape_sphere(
        body, radius=R, custom_attributes=_hydro(modulus=2.0e5, hint=0.01)
    )
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(model)
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    state, contacts, heights = _rollout(model, pipeline, solver, device, 600)
    mass = float(model.body_mass.numpy()[0])
    pairs = _active_pairs(solver)
    test.assertGreater(pairs.size, 4)
    test.assertAlmostEqual(
        _normal_force(solver, pairs),
        mass * GRAVITY,
        delta=0.02 * mass * GRAVITY,
    )
    test.assertLess(float(np.ptp(heights[-100:, 0])), 5e-6)
    # Rigid half-space: each face has k = A_e E/R. The sum of k_i d_i over the
    # faces equals the weight with the per-face signed distances.
    k = solver.contact.pair_stiffness.numpy()[0, pairs].astype(np.float64)
    depth = -solver.contact.pair_phi0.numpy()[0, pairs].astype(np.float64)
    test.assertTrue(np.all(depth > 0.0))
    np.testing.assert_allclose((k * depth).sum(), mass * GRAVITY, rtol=0.02)
    # The sphere sank less than 1 cm and more than nothing.
    penetration = R - float(state.body_q.numpy()[0, 2])
    test.assertGreater(penetration, 1e-5)
    test.assertLess(penetration, 0.01)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), pairs.size)


def test_authored_dissipation_is_combined_per_pair(test, device):
    """`drake:contact_dissipation` is mixed with Drake's modulus weights and
    reaches the contact constraint."""
    builder = _builder()
    builder.add_shape_box(
        -1,
        hx=0.3,
        hy=0.3,
        hz=0.05,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
        custom_attributes=_hydro(
            modulus=E, **{"drake:contact_dissipation": 2.0}
        ),
    )
    body = builder.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, 0.1 + 0.05 - 0.001), wp.quat_identity()
        )
    )
    builder.add_shape_box(
        body,
        hx=0.05,
        hy=0.05,
        hz=0.05,
        custom_attributes=_hydro(
            modulus=3.0 * E, **{"drake:contact_dissipation": 6.0}
        ),
    )
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(model)
    # d = (E_N d_M + E_M d_N)/(E_M + E_N) with M the slab.
    expected = (3.0 * E * 2.0 + E * 6.0) / (4.0 * E)
    np.testing.assert_allclose(
        pipeline.pair_data.pair_dissipation.numpy(), expected
    )
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    _rollout(model, pipeline, solver, device, 2)
    pairs = _active_pairs(solver)
    test.assertGreater(pairs.size, 0)
    np.testing.assert_allclose(
        solver.contact.pair_dissipation.numpy()[0, pairs], expected, rtol=1e-6
    )


def test_friction_holds_a_box_on_an_incline(test, device):
    """With μ = 1 a box on a 20° compliant incline stays; with μ = 0.05 it
    slides."""
    angle = math.radians(20.0)
    results = {}
    for mu in (1.0, 0.05):
        builder = _builder()
        builder.default_shape_cfg.mu = mu
        tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), angle)
        builder.add_shape_box(
            -1,
            hx=0.4,
            hy=0.4,
            hz=0.05,
            xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), tilt),
            custom_attributes=_hydro(),
        )
        # Place the box on the incline's top face, 0.5 mm into it.
        up = np.array([0.0, -math.sin(angle), math.cos(angle)])
        center = up * (0.05 + 0.04 - 0.0005)
        body = builder.add_body(xform=wp.transform(wp.vec3(*center), tilt))
        builder.add_shape_box(
            body, hx=0.04, hy=0.04, hz=0.04, custom_attributes=_hydro()
        )
        model = builder.finalize(device=device)
        pipeline = HydroelasticPipeline(model)
        solver = SolverDrake(
            model,
            config=DrakeParams(
                max_rigid_contacts=pipeline.max_contacts_per_world
            ),
        )
        state, _contacts, _heights = _rollout(
            model, pipeline, solver, device, 240
        )
        p = state.body_q.numpy()[0, :3].astype(np.float64)
        along = np.array([0.0, math.cos(angle), math.sin(angle)])
        results[mu] = float((p - center) @ along)
    test.assertLess(abs(results[1.0]), 1.0e-3)
    test.assertGreater(abs(results[0.05]), 0.05)


def test_replicated_worlds_stay_identical(test, device):
    world = _builder()
    world.add_shape_box(
        -1,
        hx=0.3,
        hy=0.3,
        hz=0.05,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.05), wp.quat_identity()),
        custom_attributes=_hydro(),
    )
    body = world.add_body(
        xform=wp.transform(
            wp.vec3(0.0, 0.0, 0.1 + 0.05 + 0.01),
            wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.3),
        )
    )
    world.add_shape_sphere(
        body, radius=0.05, custom_attributes=_hydro(hint=0.02)
    )
    builder = _builder()
    builder.add_ground_plane()
    builder.replicate(world, 4)
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(model)
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    state, _contacts, heights = _rollout(model, pipeline, solver, device, 300)
    # Worlds agree to float32 summation order: contacts are appended by
    # atomics, so each world's patch sums its faces in a different order.
    q = state.body_q.numpy()
    for w in range(1, 4):
        np.testing.assert_allclose(q[w], q[0], atol=1e-4)
    test.assertLess(float(np.ptp(heights[-50:, 0])), 1e-5)
    for w in range(4):
        pairs = _active_pairs(solver, env=w)
        test.assertGreater(pairs.size, 0)


def test_graph_capture_matches_eager_stepping(test, device):
    """Collide and step captured in one graph reproduce eager stepping."""

    def scene():
        builder = _builder()
        builder.add_ground_plane()
        body = builder.add_body(
            xform=wp.transform(
                wp.vec3(0.0, 0.0, 0.05 + 0.02), wp.quat_identity()
            )
        )
        builder.add_shape_box(
            body, hx=0.05, hy=0.05, hz=0.05, custom_attributes=_hydro()
        )
        model = builder.finalize(device=device)
        pipeline = HydroelasticPipeline(model)
        solver = SolverDrake(
            model,
            config=DrakeParams(
                max_rigid_contacts=pipeline.max_contacts_per_world
            ),
        )
        return model, pipeline, solver

    model, pipeline, solver = scene()
    _state, _contacts, eager = _rollout(model, pipeline, solver, device, 120)

    model, pipeline, solver = scene()
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    contacts = pipeline.contacts()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    def substep():
        state_0.clear_forces()
        pipeline.collide(state_0, contacts)
        solver.step(state_0, state_1, control, contacts, DT)
        wp.copy(state_0.joint_q, state_1.joint_q)
        wp.copy(state_0.joint_qd, state_1.joint_qd)
        wp.copy(state_0.body_q, state_1.body_q)
        wp.copy(state_0.body_qd, state_1.body_qd)

    with wp.ScopedCapture(device=device) as capture:
        substep()
    solver.reset_runtime_state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)
    captured = []
    for _ in range(120):
        wp.capture_launch(capture.graph)
        captured.append(state_0.body_q.numpy()[:, 2].copy())
    wp.synchronize_device(device)
    np.testing.assert_allclose(np.asarray(captured), eager, atol=1e-5)


devices = get_test_devices()
for _name, _fn in (
    ("test_box_settles_on_compliant_slab", test_box_settles_on_compliant_slab),
    ("test_sphere_rests_on_half_space", test_sphere_rests_on_half_space),
    (
        "test_authored_dissipation_is_combined_per_pair",
        test_authored_dissipation_is_combined_per_pair,
    ),
    (
        "test_friction_holds_a_box_on_an_incline",
        test_friction_holds_a_box_on_an_incline,
    ),
    (
        "test_replicated_worlds_stay_identical",
        test_replicated_worlds_stay_identical,
    ),
):
    add_function_test(TestHydroelasticSolver, _name, _fn, devices=devices)
add_function_test(
    TestHydroelasticSolver,
    "test_graph_capture_matches_eager_stepping",
    test_graph_capture_matches_eager_stepping,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
