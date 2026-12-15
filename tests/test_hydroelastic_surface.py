"""Hydroelastic contact surfaces from `HydroelasticPipeline`.

Every device face is matched to the float64 reference in
`hydroelastic_reference.py` (Drake's algorithm over all tetrahedron pairs)
by its tetrahedron pair, and compared in area, centroid pressure, stiffness,
centroid, normal, and signed distance. Analytic cases check the magnitudes:
a box pressed into a half-space, equal and unequal moduli splitting the
penetration, and margins. Replicated worlds, collision filtering, graph
capture, overflow reporting, and rejections are covered as well.
"""

from __future__ import annotations

import math
import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import HydroelasticConfig, HydroelasticPipeline, SolverDrake
from drake_warp.hydroelastic.kernels import PAIR_KIND_COMPLIANT
from hydroelastic_reference import (
    Pose,
    intersect_compliant,
    intersect_half_space,
)
from unittest_utils import (
    StreamCapture,
    add_function_test,
    get_cuda_test_devices,
    get_test_devices,
)


class TestHydroelasticSurface(unittest.TestCase):
    """See the module docstring."""


E = 1.0e6  # hydroelastic modulus [Pa]


def _axis_angle(axis, angle: float) -> wp.quat:
    return wp.quat_from_axis_angle(wp.normalize(wp.vec3(*axis)), float(angle))


def _hydro(modulus: float = E, hint: float | None = None, margin: float = 0.0):
    attrs = {
        "drake:hydroelastic_modulus": float(modulus),
        "drake:hydroelastic_margin": float(margin),
    }
    if hint is not None:
        attrs["drake:hydroelastic_resolution_hint"] = float(hint)
    return attrs


def _builder() -> newton.ModelBuilder:
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    return builder


def _add_body(builder, position, rotation=None):
    q = wp.quat_identity() if rotation is None else rotation
    return builder.add_body(xform=wp.transform(wp.vec3(*position), q))


def _slab(builder, hz: float = 0.05, half: float = 0.3, modulus: float = E):
    """A static compliant slab whose top face is at z = 2 hz."""
    builder.add_shape_box(
        -1,
        hx=half,
        hy=half,
        hz=hz,
        xform=wp.transform(wp.vec3(0.0, 0.0, hz), wp.quat_identity()),
        custom_attributes=_hydro(modulus),
    )
    return 2.0 * hz


def _collide(model, config=None):
    """Build a pipeline and collide at the model's default pose.

    Returns `(pipeline, contacts, state, count)`.
    """
    if config is None:
        config = HydroelasticConfig(output_contact_surface=True)
    pipeline = HydroelasticPipeline(model, config)
    contacts = pipeline.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline.collide(state, contacts)
    wp.synchronize_device(model.device)
    count = int(contacts.rigid_contact_count.numpy()[0])
    return pipeline, contacts, state, count


def _quat_from_matrix(R: np.ndarray) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array(
            [
                (R[2, 1] - R[1, 2]) / s,
                (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s,
                0.25 * s,
            ]
        )
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


def _shape_pose(model, state, shape: int) -> Pose:
    X_BS = Pose.from_transform(model.shape_transform.numpy()[shape])
    body = int(model.shape_body.numpy()[shape])
    if body < 0:
        return X_BS
    return Pose.from_transform(state.body_q.numpy()[body]) @ X_BS


def _world_point(model, state, shape: int, p_local: np.ndarray) -> np.ndarray:
    body = int(model.shape_body.numpy()[shape])
    if body < 0:
        return p_local
    return Pose.from_transform(state.body_q.numpy()[body]).point(p_local)


def _compare_with_reference(test, pipeline, contacts, state, count):
    """Match every device face to a reference face and compare them.

    Returns the number of faces compared.
    """
    model = pipeline.model
    s0 = contacts.rigid_contact_shape0.numpy()[:count]
    s1 = contacts.rigid_contact_shape1.numpy()[:count]
    tets = pipeline.surface_tets.numpy()[:count]
    area = pipeline.surface_area.numpy()[:count].astype(np.float64)
    p0 = pipeline.surface_pressure.numpy()[:count].astype(np.float64)
    k = contacts.rigid_contact_stiffness.numpy()[:count].astype(np.float64)
    normal = contacts.rigid_contact_normal.numpy()[:count].astype(np.float64)
    pt0 = contacts.rigid_contact_point0.numpy()[:count].astype(np.float64)
    pt1 = contacts.rigid_contact_point1.numpy()[:count].astype(np.float64)
    tet_start = pipeline.geometry.geom_tet_start.numpy()
    compared = 0
    for (m, n), kind in zip(
        pipeline.candidate_pairs, pipeline.pair_kinds, strict=True
    ):
        m, n = int(m), int(n)
        X_WM = _shape_pose(model, state, m)
        X_WN = _shape_pose(model, state, n)
        geom_M = pipeline.geometries[pipeline.shape_geometry[m]]
        xform_M = (*X_WM.p, *_quat_from_matrix(X_WM.R))
        xform_N = (*X_WN.p, *_quat_from_matrix(X_WN.R))
        if kind == PAIR_KIND_COMPLIANT:
            geom_N = pipeline.geometries[pipeline.shape_geometry[n]]
            reference = intersect_compliant(geom_M, xform_M, geom_N, xform_N)
            off_N = int(tet_start[pipeline.shape_geometry[n]])
        else:
            reference = intersect_half_space(geom_M, xform_M, xform_N)
            off_N = 0
        off_M = int(tet_start[pipeline.shape_geometry[m]])
        mask = (s0 == m) & (s1 == n)
        device_faces = {}
        for i in np.flatnonzero(mask):
            t_M = int(tets[i, 0]) - off_M
            t_N = int(tets[i, 1]) - off_N if tets[i, 1] >= 0 else -1
            test.assertNotIn((t_M, t_N), device_faces, "one face per tet pair")
            device_faces[(t_M, t_N)] = int(i)
        reference_faces = {(f.tet_M, f.tet_N): f for f in reference}
        test.assertEqual(
            sorted(device_faces), sorted(reference_faces), f"pair {(m, n)}"
        )
        for key, i in device_faces.items():
            f = reference_faces[key]
            compared += 1
            # Slivers amplify float32 rounding in relative terms; weight the
            # tolerance by the face's share of the pair's area.
            share = f.area / max(sum(r.area for r in reference), 1e-30)
            rel = 2.0e-3 if share > 1e-3 else 5.0e-2
            test.assertAlmostEqual(area[i], f.area, delta=rel * f.area + 1e-12)
            test.assertAlmostEqual(p0[i], f.p0, delta=rel * abs(f.p0) + 1.0e-2)
            test.assertAlmostEqual(
                k[i], f.stiffness, delta=rel * f.stiffness + 1e-9
            )
            c_W = X_WM.point(f.centroid_M)
            x0 = _world_point(model, state, m, pt0[i])
            x1 = _world_point(model, state, n, pt1[i])
            np.testing.assert_allclose(0.5 * (x0 + x1), c_W, atol=2.0e-6)
            np.testing.assert_allclose(
                normal[i], -X_WM.vector(f.nhat_M), atol=1e-4
            )
            test.assertAlmostEqual(
                float((x1 - x0) @ normal[i]),
                f.phi0,
                delta=rel * abs(f.phi0) + 2.0e-6,
            )
            test.assertAlmostEqual(np.linalg.norm(normal[i]), 1.0, places=5)
        # Totals.
        if reference:
            np.testing.assert_allclose(
                (area[mask] * p0[mask]).sum(),
                sum(f.fn0 for f in reference),
                rtol=1e-4,
                atol=1e-6,
            )
    return compared


# --- Reference comparison ----------------------------------------------------


def _mixed_scene(device):
    """Compliant sphere, capsule, and boxes on a slab and a plane, plus a
    stiffer sphere on the first sphere; rotated and offset poses."""
    builder = _builder()
    builder.add_ground_plane()
    top = _slab(builder)
    b = _add_body(builder, (0.0, 0.0, top + 0.05 - 0.002))
    builder.add_shape_sphere(
        b, radius=0.05, custom_attributes=_hydro(hint=0.02)
    )
    b = _add_body(
        builder, (0.2, 0.05, top + 0.03 - 0.001), _axis_angle((1, 0.2, 0), 1.5)
    )
    builder.add_shape_capsule(
        b, radius=0.03, half_height=0.05, custom_attributes=_hydro(hint=0.02)
    )
    b = _add_body(
        builder, (-0.2, 0.0, top + 0.04 - 0.001), _axis_angle((0, 0, 1), 0.2)
    )
    builder.add_shape_box(
        b, hx=0.04, hy=0.04, hz=0.04, custom_attributes=_hydro()
    )
    b = _add_body(
        builder, (0.8, 0.0, 0.04 - 0.001), _axis_angle((1, 1, 0), 0.4)
    )
    builder.add_shape_box(
        b, hx=0.04, hy=0.03, hz=0.02, custom_attributes=_hydro()
    )
    b = _add_body(builder, (0.0, 0.01, top + 0.05 + 0.1 - 0.003))
    builder.add_shape_sphere(
        b, radius=0.05, custom_attributes=_hydro(modulus=3.0 * E, hint=0.03)
    )
    return builder.finalize(device=device)


def test_faces_match_float64_reference(test, device):
    """Every device face matches Drake's algorithm in float64."""
    model = _mixed_scene(device)
    pipeline, contacts, state, count = _collide(model)
    test.assertGreater(count, 40)
    test.assertGreaterEqual(int(pipeline.pair_data.active_count.numpy()[0]), 5)
    compared = _compare_with_reference(test, pipeline, contacts, state, count)
    test.assertEqual(compared, count)


def test_dense_sphere_and_random_poses_match_reference(test, device):
    """Dense-interior spheres and random relative poses against a box."""
    rng = np.random.default_rng(3)
    builder = _builder()
    b = _add_body(
        builder, (0.0, 0.0, 0.0), _axis_angle(rng.normal(size=3), 0.7)
    )
    builder.add_shape_box(
        b, hx=0.06, hy=0.04, hz=0.05, custom_attributes=_hydro()
    )
    for i in range(3):
        center = 0.07 * np.array([math.cos(2.1 * i), math.sin(2.1 * i), 0.4])
        b = _add_body(builder, center, _axis_angle(rng.normal(size=3), 1.0 * i))
        attrs = _hydro(modulus=(1.0 + i) * E, hint=0.015)
        attrs["drake:hydroelastic_tessellation_strategy"] = i % 2
        builder.add_shape_sphere(b, radius=0.03, custom_attributes=attrs)
    model = builder.finalize(device=device)
    pipeline, contacts, state, count = _collide(model)
    test.assertGreater(count, 20)
    compared = _compare_with_reference(test, pipeline, contacts, state, count)
    test.assertEqual(compared, count)


# --- Analytic cases ------------------------------------------------------------


def test_box_on_half_space_matches_analytic_force(test, device):
    """A box pressed depth d into a plane: p₀ = E d/H, k = Σ A_e E/H, and
    the normal and witness points follow the contact convention."""
    H = 0.04
    d = 0.001
    builder = _builder()
    builder.add_ground_plane()
    b = _add_body(builder, (0.3, -0.2, H - d))
    builder.add_shape_box(b, hx=H, hy=H, hz=H, custom_attributes=_hydro())
    model = builder.finalize(device=device)
    pipeline, contacts, state, count = _collide(model)
    test.assertEqual(count, 4)  # the four bottom-face tetrahedra
    area = pipeline.surface_area.numpy()[:count].astype(np.float64)
    p0 = pipeline.surface_pressure.numpy()[:count]
    k = contacts.rigid_contact_stiffness.numpy()[:count].astype(np.float64)
    # The cut lies d above the bottom face, inside the bottom pyramid.
    side = 2.0 * H * (1.0 - d / H)
    test.assertAlmostEqual(area.sum(), side * side, delta=1e-9)
    np.testing.assert_allclose(p0, E * d / H, rtol=1e-5)
    np.testing.assert_allclose(k, area * E / H, rtol=1e-5)
    np.testing.assert_allclose(
        (area * p0).sum(), side * side * E * d / H, rtol=1e-5
    )
    # Shape 0 is the box, shape 1 the plane; n̂ points from the box into the
    # plane, φ = -d, and the witness points straddle the centroid.
    np.testing.assert_array_equal(
        contacts.rigid_contact_shape0.numpy()[:count], 1
    )
    np.testing.assert_array_equal(
        contacts.rigid_contact_shape1.numpy()[:count], 0
    )
    normal = contacts.rigid_contact_normal.numpy()[:count]
    np.testing.assert_allclose(normal, [[0.0, 0.0, -1.0]] * count, atol=1e-6)
    x0 = np.array(
        [
            _world_point(model, state, 1, p)
            for p in contacts.rigid_contact_point0.numpy()[:count]
        ]
    )
    x1 = contacts.rigid_contact_point1.numpy()[:count].astype(np.float64)
    np.testing.assert_allclose(((x1 - x0) * normal).sum(axis=1), -d, atol=1e-7)
    np.testing.assert_allclose(0.5 * (x0 + x1)[:, 2], 0.0, atol=1e-7)
    # Dissipation is the pipeline default when no shape authored one.
    np.testing.assert_allclose(
        contacts.rigid_contact_dissipation.numpy()[:count], 10.0
    )


def test_moduli_split_the_penetration(test, device):
    """The surface sits where the pressures agree: a box of gradient g_b on
    a slab of gradient g_s splits the penetration d as d_s g_s = d_b g_b.
    Planar faces make the box case exact."""
    H = 0.04  # box half size, gradient E_b/H
    hz = 0.05  # slab half height, gradient E/hz
    depth = 0.002
    for ratio in (1.0, 3.0):
        g_s = E / hz
        g_b = ratio * E / H
        d_s = depth * g_b / (g_s + g_b)
        builder = _builder()
        top = _slab(builder, hz=hz)
        b = _add_body(builder, (0.0, 0.0, top + H - depth))
        builder.add_shape_box(
            b, hx=H, hy=H, hz=H, custom_attributes=_hydro(modulus=ratio * E)
        )
        model = builder.finalize(device=device)
        pipeline, contacts, state, count = _collide(model)
        test.assertGreater(count, 4)
        pt0 = contacts.rigid_contact_point0.numpy()[:count].astype(np.float64)
        pt1 = np.array(
            [
                _world_point(model, state, 1, p)
                for p in contacts.rigid_contact_point1.numpy()[:count]
            ]
        )
        area = pipeline.surface_area.numpy()[:count].astype(np.float64)
        p0 = pipeline.surface_pressure.numpy()[:count].astype(np.float64)
        centroid_z = 0.5 * (pt0 + pt1)[:, 2]
        # The bottom-face polygons (gradient along z on both sides) lie in
        # the plane z = top − d_s with pressure g_s d_s. The box's side
        # tetrahedra, whose gradient is horizontal, add Drake's tilted
        # skirt of thin faces around the bottom edge, excluded here.
        normal = contacts.rigid_contact_normal.numpy()[:count]
        main = normal[:, 2] > 0.999
        test.assertEqual(int(main.sum()), 12)
        np.testing.assert_allclose(centroid_z[main], top - d_s, atol=2e-6)
        np.testing.assert_allclose(p0[main], g_s * d_s, rtol=1e-4)
        # The box's bottom pyramid (apex at its center) is cut d_b above the
        # bottom face, so the planar faces cover a square of side
        # 2H(1 − d_b/H); the skirt faces fill the rest of the overlap.
        d_b = depth - d_s
        side = 2.0 * H * (1.0 - d_b / H)
        test.assertAlmostEqual(area[main].sum(), side * side, delta=1e-6)
        test.assertLess(area[~main].sum(), 0.1 * area[main].sum())
        g = 1.0 / (1.0 / g_s + 1.0 / g_b)
        k = contacts.rigid_contact_stiffness.numpy()[:count].astype(np.float64)
        np.testing.assert_allclose(k[main], area[main] * g, rtol=1e-4)
        # The normal points from the slab (shape 0) into the box (shape 1).
        np.testing.assert_array_equal(
            contacts.rigid_contact_shape0.numpy()[:count], 0
        )


def test_margin_adds_negative_pressure_faces(test, device):
    """With a margin δ, a box hovering δ/2 above the plane reports faces with
    negative pressure, and a penetrating box keeps the gradient E/H."""
    H = 0.04
    delta = 0.004
    builder = _builder()
    builder.add_ground_plane()
    b = _add_body(builder, (0.0, 0.0, H + 0.5 * delta))
    builder.add_shape_box(
        b, hx=H, hy=H, hz=H, custom_attributes=_hydro(margin=delta)
    )
    b = _add_body(builder, (0.5, 0.0, H - 0.001))
    builder.add_shape_box(
        b, hx=H, hy=H, hz=H, custom_attributes=_hydro(margin=delta)
    )
    model = builder.finalize(device=device)
    pipeline, contacts, state, count = _collide(model)
    s0 = contacts.rigid_contact_shape0.numpy()[:count]
    p0 = pipeline.surface_pressure.numpy()[:count]
    hovering = s0 == 1
    pressed = s0 == 2
    test.assertEqual(int(hovering.sum()), 4)
    test.assertEqual(int(pressed.sum()), 4)
    # Drake inflates the box by δ and divides the extent by (H + δ) − δ, so
    # the gradient stays E/H and only the zero level set's offset changes.
    g = E / H
    np.testing.assert_allclose(p0[hovering], -g * 0.5 * delta, rtol=1e-4)
    np.testing.assert_allclose(p0[pressed], g * 0.001, rtol=1e-4)
    # The hovering faces report a positive signed distance.
    normal = contacts.rigid_contact_normal.numpy()[:count]
    x0 = np.array(
        [
            _world_point(model, state, int(s), p)
            for s, p in zip(
                s0, contacts.rigid_contact_point0.numpy()[:count], strict=True
            )
        ]
    )
    x1 = contacts.rigid_contact_point1.numpy()[:count].astype(np.float64)
    phi = ((x1 - x0) * normal).sum(axis=1)
    np.testing.assert_allclose(phi[hovering], 0.5 * delta, atol=1e-7)
    np.testing.assert_allclose(phi[pressed], -0.001, atol=1e-7)
    _compare_with_reference(test, pipeline, contacts, state, count)


def test_separated_shapes_produce_nothing(test, device):
    builder = _builder()
    builder.add_ground_plane()
    b = _add_body(builder, (0.0, 0.0, 0.5))
    builder.add_shape_sphere(b, radius=0.05, custom_attributes=_hydro())
    b = _add_body(builder, (0.3, 0.0, 0.5))
    builder.add_shape_box(
        b, hx=0.05, hy=0.05, hz=0.05, custom_attributes=_hydro()
    )
    model = builder.finalize(device=device)
    pipeline, _contacts, _state, count = _collide(model)
    test.assertEqual(count, 0)
    test.assertEqual(int(pipeline.pair_data.active_count.numpy()[0]), 0)


# --- Filtering, worlds, capture ---------------------------------------------


def test_filtering_and_same_body_pairs(test, device):
    """Filter pairs, collision groups, and shapes on one body produce no
    candidate pairs; eligible pairs do."""
    builder = _builder()
    b0 = _add_body(builder, (0.0, 0.0, 0.0))
    s_a = builder.add_shape_sphere(b0, radius=0.05, custom_attributes=_hydro())
    s_same = builder.add_shape_box(
        b0, hx=0.02, hy=0.02, hz=0.02, custom_attributes=_hydro()
    )
    b1 = _add_body(builder, (0.08, 0.0, 0.0))
    s_filtered = builder.add_shape_sphere(
        b1, radius=0.05, custom_attributes=_hydro()
    )
    builder.add_shape_collision_filter_pair(s_a, s_filtered)
    b2 = _add_body(builder, (0.0, 0.08, 0.0))
    s_ok = builder.add_shape_sphere(b2, radius=0.05, custom_attributes=_hydro())
    # Newton groups: a positive group collides only with itself and with
    # negative groups; a negative group collides with everything but its
    # positive counterpart.
    cfg = newton.ModelBuilder.ShapeConfig(collision_group=2)
    b3 = _add_body(builder, (0.0, -0.08, 0.0))
    s_group = builder.add_shape_sphere(
        b3, radius=0.05, cfg=cfg, custom_attributes=_hydro()
    )
    cfg_negative = newton.ModelBuilder.ShapeConfig(collision_group=-2)
    b4 = _add_body(builder, (0.0, -0.16, 0.0))
    s_negative = builder.add_shape_sphere(
        b4, radius=0.05, cfg=cfg_negative, custom_attributes=_hydro()
    )
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(model)
    pairs = {tuple(int(x) for x in p) for p in pipeline.candidate_pairs}
    test.assertNotIn((s_a, s_same), pairs)
    test.assertNotIn((s_a, s_filtered), pairs)
    test.assertIn((s_a, s_ok), pairs)
    test.assertIn((s_same, s_ok), pairs)
    test.assertNotIn((s_a, s_group), pairs)
    test.assertIn((s_group, s_negative), pairs)
    test.assertIn((s_a, s_negative), pairs)
    test.assertTrue(all(k == PAIR_KIND_COMPLIANT for k in pipeline.pair_kinds))


def test_replicated_worlds_do_not_interact(test, device):
    """Three overlapping worlds give identical, independent surfaces, and a
    global plane touches every world."""
    world = _builder()
    _slab(world, half=0.2)
    b = _add_body(world, (0.0, 0.0, 0.1 + 0.05 - 0.002))
    world.add_shape_sphere(b, radius=0.05, custom_attributes=_hydro(hint=0.02))
    b = _add_body(world, (0.5, 0.0, 0.04 - 0.001))
    world.add_shape_box(
        b, hx=0.04, hy=0.04, hz=0.04, custom_attributes=_hydro()
    )
    builder = _builder()
    builder.add_ground_plane()
    builder.replicate(world, 3)
    model = builder.finalize(device=device)
    pipeline, contacts, state, count = _collide(model)
    shape_world = model.shape_world.numpy()
    s0 = contacts.rigid_contact_shape0.numpy()[:count]
    s1 = contacts.rigid_contact_shape1.numpy()[:count]
    area = pipeline.surface_area.numpy()[:count].astype(np.float64)
    p0 = pipeline.surface_pressure.numpy()[:count].astype(np.float64)
    # No pair crosses worlds.
    for a, b in zip(s0, s1, strict=True):
        wa, wb = int(shape_world[a]), int(shape_world[b])
        test.assertTrue(wa == wb or wa < 0 or wb < 0)
    forces = []
    for w in range(3):
        mask = np.array([shape_world[a] == w for a in s0])
        forces.append(((area * p0)[mask].sum(), int(mask.sum())))
    for w in (1, 2):
        test.assertEqual(forces[w][1], forces[0][1])
        test.assertAlmostEqual(
            forces[w][0], forces[0][0], delta=1e-4 * forces[0][0]
        )
    plane_faces = int((s1 == 0).sum())
    test.assertEqual(plane_faces, 3 * 4)
    test.assertEqual(
        pipeline.max_contacts_per_world * 3, pipeline.contact_capacity
    )
    _compare_with_reference(test, pipeline, contacts, state, count)


def test_graph_capture_replays_collide(test, device):
    """A captured collide reproduces the eager result and follows the state."""
    model = _mixed_scene(device)
    pipeline = HydroelasticPipeline(
        model, HydroelasticConfig(output_contact_surface=True)
    )
    contacts = pipeline.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    pipeline.collide(state, contacts)
    wp.synchronize_device(device)
    count = int(contacts.rigid_contact_count.numpy()[0])
    eager = np.sort(pipeline.surface_area.numpy()[:count])
    with wp.ScopedCapture(device=device) as capture:
        pipeline.collide(state, contacts)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), count)
    np.testing.assert_allclose(
        np.sort(pipeline.surface_area.numpy()[:count]), eager, rtol=1e-6
    )
    # Lift every body clear of everything: the replay sees the new poses.
    q = state.body_q.numpy()
    q[:, 2] += 5.0
    state.body_q.assign(q)
    wp.capture_launch(capture.graph)
    wp.synchronize_device(device)
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 0)


def test_overflow_is_reported_on_device(test, device):
    """Contacts past the buffer are dropped and counted, with a warning."""
    H = 0.04
    builder = _builder()
    builder.add_ground_plane()
    b = _add_body(builder, (0.0, 0.0, H - 0.001))
    builder.add_shape_box(b, hx=H, hy=H, hz=H, custom_attributes=_hydro())
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(
        model, HydroelasticConfig(max_contacts_per_world=2)
    )
    contacts = pipeline.contacts()
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    capture = StreamCapture("stdout")
    capture.begin()
    try:
        pipeline.collide(state, contacts)
        wp.synchronize_device(device)
    finally:
        output = capture.end()
    test.assertEqual(int(contacts.rigid_contact_count.numpy()[0]), 4)
    test.assertEqual(len(contacts.rigid_contact_shape0), 2)
    test.assertIn("[WARNING] HydroelasticPipeline", output)
    test.assertIn("contact faces", output)


def test_mixed_pipelines_share_one_buffer(test, device):
    """Newton's explicit pipeline on `remaining_shape_pairs` and an appended
    hydroelastic collide give each pair exactly one kind of contact."""
    builder = _builder()
    builder.add_ground_plane()
    top = _slab(builder)
    b = _add_body(builder, (0.0, 0.0, top + 0.04 - 0.001))
    builder.add_shape_box(
        b, hx=0.04, hy=0.04, hz=0.04, custom_attributes=_hydro()
    )
    b = _add_body(builder, (0.3, 0.0, top + 0.05 - 0.001))
    plain = builder.add_shape_sphere(b, radius=0.05)  # point contacts only
    model = builder.finalize(device=device)
    hydro = HydroelasticPipeline(model)
    remaining = hydro.remaining_shape_pairs().numpy()
    hydro_pairs = {tuple(int(x) for x in p) for p in hydro.candidate_pairs}
    for a, c in remaining:
        test.assertNotIn((int(a), int(c)), hydro_pairs)
        test.assertNotIn((int(c), int(a)), hydro_pairs)
    # The plain sphere pairs with the slab, the plane, and the box.
    test.assertEqual(int((remaining == plain).any(axis=1).sum()), 3)
    pipeline = newton.CollisionPipeline(
        model,
        broad_phase="explicit",
        shape_pairs_filtered=hydro.remaining_shape_pairs(),
    )
    contacts = hydro.contacts(rigid_contact_max=pipeline.rigid_contact_max)
    state = model.state()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    for _ in range(2):  # the second pass resets stale materials
        pipeline.collide(state, contacts)
        wp.synchronize_device(device)
        point_count = int(contacts.rigid_contact_count.numpy()[0])
        hydro.collide(state, contacts, append=True)
        wp.synchronize_device(device)
        count = int(contacts.rigid_contact_count.numpy()[0])
    test.assertGreater(point_count, 0)
    test.assertGreater(count, point_count)
    k = contacts.rigid_contact_stiffness.numpy()[:count]
    d = contacts.rigid_contact_dissipation.numpy()[:count]
    s0 = contacts.rigid_contact_shape0.numpy()[:count]
    s1 = contacts.rigid_contact_shape1.numpy()[:count]
    np.testing.assert_array_equal(k[:point_count], 0.0)
    np.testing.assert_array_equal(d[:point_count], -1.0)
    test.assertTrue(np.all(k[point_count:] > 0.0))
    for i in range(count):
        pair = (int(s0[i]), int(s1[i]))
        is_hydro = pair in hydro_pairs or pair[::-1] in hydro_pairs
        test.assertEqual(is_hydro, i >= point_count, pair)
    # The sphere touches the slab through point contacts only.
    test.assertTrue(
        any(plain in (int(a), int(c)) for a, c in zip(s0, s1, strict=True))
    )


# --- Rejections -------------------------------------------------------------


def test_rejections(test, device):
    builder = _builder()
    builder.add_ground_plane()
    b = _add_body(builder, (0.0, 0.0, 0.5))
    builder.add_shape_sphere(b, radius=0.05)
    model = builder.finalize(device=device)
    with test.assertRaises(ValueError):
        HydroelasticPipeline(model)  # nothing is hydroelastic

    builder = _builder()
    builder.add_shape_plane(custom_attributes=_hydro())
    b = _add_body(builder, (0.0, 0.0, 0.5))
    builder.add_shape_sphere(b, radius=0.05, custom_attributes=_hydro())
    model = builder.finalize(device=device)
    with test.assertRaises(NotImplementedError):
        HydroelasticPipeline(model)  # compliant half-space

    builder = _builder()
    b = _add_body(builder, (0.0, 0.0, 0.5))
    builder.add_shape_cylinder(
        b, radius=0.05, half_height=0.1, custom_attributes=_hydro()
    )
    model = builder.finalize(device=device)
    with test.assertRaises(NotImplementedError):
        HydroelasticPipeline(model)  # unsupported primitive

    builder = _builder()
    b = _add_body(builder, (0.0, 0.0, 0.5))
    builder.add_shape_sphere(
        b, radius=0.05, custom_attributes=_hydro(margin=-0.01)
    )
    model = builder.finalize(device=device)
    with test.assertRaises(ValueError):
        HydroelasticPipeline(model)  # negative margin

    # Only -1 means unset; a zero modulus or hint is rejected, not ignored.
    for attrs in (_hydro(modulus=0.0), _hydro(hint=0.0), _hydro(hint=-0.01)):
        builder = _builder()
        b = _add_body(builder, (0.0, 0.0, 0.5))
        builder.add_shape_sphere(b, radius=0.05, custom_attributes=attrs)
        builder.add_shape_sphere(b, radius=0.05, custom_attributes=_hydro())
        model = builder.finalize(device=device)
        with test.assertRaises(ValueError):
            HydroelasticPipeline(model)

    with test.assertRaises(ValueError):
        HydroelasticConfig(default_dissipation=-1.0)
    with test.assertRaises(ValueError):
        HydroelasticConfig(max_contacts_per_world=0)

    builder = _builder()
    b = _add_body(builder, (0.0, 0.0, 0.5))
    builder.add_shape_sphere(b, radius=0.05, custom_attributes=_hydro())
    model = builder.finalize(device=device)
    pipeline = HydroelasticPipeline(model)
    with test.assertRaises(TypeError):
        HydroelasticPipeline(model, config=object())
    plain = newton.Contacts(8, 0, device=device)
    state = model.state()
    with test.assertRaises(ValueError):
        pipeline.collide(state, plain)  # no per-contact stiffness
    with test.assertRaises(RuntimeError):
        pipeline.contact_surface_mesh()  # surface output disabled


devices = get_test_devices()
for _name, _fn in (
    ("test_faces_match_float64_reference", test_faces_match_float64_reference),
    (
        "test_dense_sphere_and_random_poses_match_reference",
        test_dense_sphere_and_random_poses_match_reference,
    ),
    (
        "test_box_on_half_space_matches_analytic_force",
        test_box_on_half_space_matches_analytic_force,
    ),
    ("test_moduli_split_the_penetration", test_moduli_split_the_penetration),
    (
        "test_margin_adds_negative_pressure_faces",
        test_margin_adds_negative_pressure_faces,
    ),
    (
        "test_separated_shapes_produce_nothing",
        test_separated_shapes_produce_nothing,
    ),
    ("test_filtering_and_same_body_pairs", test_filtering_and_same_body_pairs),
    (
        "test_replicated_worlds_do_not_interact",
        test_replicated_worlds_do_not_interact,
    ),
    ("test_rejections", test_rejections),
    (
        "test_mixed_pipelines_share_one_buffer",
        test_mixed_pipelines_share_one_buffer,
    ),
):
    add_function_test(TestHydroelasticSurface, _name, _fn, devices=devices)
add_function_test(
    TestHydroelasticSurface,
    "test_overflow_is_reported_on_device",
    test_overflow_is_reported_on_device,
    devices=devices,
    check_output=False,
)
add_function_test(
    TestHydroelasticSurface,
    "test_graph_capture_replays_collide",
    test_graph_capture_replays_collide,
    devices=get_cuda_test_devices(),
)


if __name__ == "__main__":
    unittest.main(verbosity=2)
