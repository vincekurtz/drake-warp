"""Derivatives of hydroelastic faces and the implicit step consuming them."""

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import (
    DrakeParams,
    HydroelasticConfig,
    HydroelasticPipeline,
    SolverDrake,
)
from unittest_utils import add_function_test, get_test_devices


class TestHydroelasticGradients(unittest.TestCase):
    """See the module docstring."""


_SEPARATION = 0.177  # Horizontal center separation [m].


def _model(device, *, half_space=False, margin=0.0):
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverDrake.register_custom_attributes(builder)
    builder.default_shape_cfg.mu = 0.0
    # Rotate the meshes away from alignment. A margin on B separates the
    # otherwise coincident clipping edges at p_M = p_N = 0 when comparing
    # individual polygons.
    poses = (
        ((0.0, 0.0, 0.082 if half_space else 0.0), (1.0, 2.0, 3.0), 0.34),
        (
            (0.0 if half_space else _SEPARATION, 0.0, 0.0),
            (-2.0, 1.0, 3.0),
            -0.22,
        ),
    )
    for i, (center, axis, angle) in enumerate(poses):
        rotation = wp.quat_from_axis_angle(wp.normalize(wp.vec3(*axis)), angle)
        body = builder.add_body(xform=wp.transform(wp.vec3(*center), rotation))
        if half_space and i == 1:
            builder.add_shape_plane(body=body)
        else:
            builder.add_shape_sphere(
                body,
                radius=0.1,
                custom_attributes={
                    "drake:hydroelastic_modulus": 2.0e5,
                    "drake:hydroelastic_resolution_hint": 0.05,
                    "drake:contact_dissipation": 0.0,
                    "drake:hydroelastic_margin": margin if i else 0.0,
                },
            )
    return builder.finalize(device=device)


def _face_order(pipeline, contacts, prefix):
    """Match faces by tetrahedron pair regardless of atomic append order."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    tets = pipeline.surface_tets.numpy()[prefix:n]
    order = np.lexsort(tets.T)
    counts = pipeline.surface_vertex_count.numpy()[prefix:n]
    return order + prefix, np.column_stack((tets, counts))[order]


def _check_faces(test, model, *, shapes=False):
    pipeline = HydroelasticPipeline(
        model, HydroelasticConfig(output_contact_surface=True)
    )
    state = model.state(requires_grad=not shapes)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    contacts = pipeline.contacts(requires_grad=True)
    fields = (
        contacts.rigid_contact_point0,
        contacts.rigid_contact_point1,
        contacts.rigid_contact_normal,
        contacts.rigid_contact_stiffness,
    )
    # For shape poses, append after a point contact. Its cotangent must
    # not contribute to the derivative of the hydroelastic faces.
    prefix = int(shapes)
    poses = model.shape_transform if shapes else state.body_q
    poses.requires_grad = True

    def collide():
        if shapes:
            contacts.rigid_contact_count.fill_(prefix)
        pipeline.collide(state, contacts, append=shapes)

    # Pose tangent combining translations [m] and quaternion changes [-].
    pose = poses.numpy().astype(float)
    direction = np.array(
        [
            [0.02, 0.03, -0.05, 0.3, 0.2, 0.1, 0.0],
            [-0.03, -0.04, 0.02, 0.2, -0.3, -0.2, 0.0],
        ]
    )
    q = pose[:, 3:]
    direction[:, 3:] -= q * np.sum(q * direction[:, 3:], axis=1, keepdims=True)
    eps = 1.0e-3
    samples = []
    for sign in (-1, 1):
        perturbed = pose + sign * eps * direction
        perturbed[:, 3:] /= np.linalg.norm(
            perturbed[:, 3:], axis=1, keepdims=True
        )
        poses.assign(perturbed.astype(np.float32))
        collide()
        order, topology = _face_order(pipeline, contacts, prefix)
        samples.append(
            (topology, [a.numpy()[order].astype(float) for a in fields])
        )

    poses.assign(pose.astype(np.float32))
    with wp.Tape() as tape:
        collide()
    order, topology = _face_order(pipeline, contacts, prefix)
    test.assertGreater(len(order), 1)
    for keys, _ in samples:
        np.testing.assert_array_equal(keys, topology)
    # Seed each field separately along its measured change so a signed
    # sum across faces cannot hide a zero gradient by cancellation.
    for field, minus, plus in zip(
        fields, samples[0][1], samples[1][1], strict=True
    ):
        diff = (plus - minus) / (2 * eps)
        expected = np.linalg.norm(diff)
        test.assertGreater(expected, 0.1)
        seed = np.zeros_like(field.numpy())
        seed[:prefix] = 1.0
        seed[order] = diff / expected
        tape.zero()
        tape.backward(
            grads={
                field: wp.array(seed, dtype=field.dtype, device=model.device)
            }
        )
        actual = np.sum(poses.grad.numpy() * direction)
        np.testing.assert_allclose(actual, expected, rtol=0.004)


def test_compliant_faces(test, device):
    _check_faces(test, _model(device, margin=0.001))


def test_shape_poses_with_appended_faces(test, device):
    _check_faces(test, _model(device, margin=0.001), shapes=True)


def test_half_space_faces(test, device):
    _check_faces(test, _model(device, half_space=True))


def test_vertical_motion_of_side_by_side_spheres(test, device):
    """Raising B rotates the resultant normal upward and increases v_Bz.

    With linear pressure fields each individual face normal is constant
    under translation. The areas and pressures redistribute the load among
    faces, rotating the resultant as the patch moves. Holding the contacts
    fixed instead predicts the opposite sign.
    """
    model = _model(device)
    pipeline = HydroelasticPipeline(model)
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    x, y = model.state(requires_grad=True), model.state(requires_grad=True)
    velocities = np.zeros(12, dtype=np.float32)
    velocities[2], velocities[8] = -0.1, 0.1
    x.joint_qd.assign(velocities)
    contacts = pipeline.contacts(requires_grad=True)
    h = 0.002
    with wp.Tape() as tape:
        newton.eval_fk(model, x.joint_q, x.joint_qd, x)
        pipeline.collide(x, contacts)
        solver.step(x, y, None, contacts, h)
    seed = np.zeros_like(velocities)
    seed[8] = 1.0
    tape.backward(grads={y.joint_qd: wp.array(seed, device=device)})
    slope = x.joint_q.grad.numpy()[[2, 9]]
    # For smooth spheres the resultant points along the line of centers,
    # so the slope at equal heights is Δv_Bx divided by the separation.
    smooth = float(y.joint_qd.numpy()[6]) / _SEPARATION
    test.assertGreater(smooth, 0.05)
    np.testing.assert_allclose(slope[1], smooth, rtol=0.05)

    eps = 2.0e-4
    q = x.joint_q.numpy().copy()

    def velocity(dz, *, frozen):
        q[9] = dz
        x.joint_q.assign(q)
        solver.reset_runtime_state()
        newton.eval_fk(model, x.joint_q, x.joint_qd, x)
        if not frozen:
            pipeline.collide(x, contacts)
        solver.step(x, y, None, contacts, h)
        return float(y.joint_qd.numpy()[8])

    test.assertLess(velocity(eps, frozen=True), velocity(-eps, frozen=True))
    expected = (velocity(eps, frozen=False) - velocity(-eps, frozen=False)) / (
        2 * eps
    )
    np.testing.assert_allclose(slope, [-expected, expected], rtol=0.005)


def test_contact_rollout(test, device):
    """A terminal velocity seed reaches the first pose through three patches."""
    model = _model(device)
    pipeline = HydroelasticPipeline(model)
    solver = SolverDrake(
        model,
        config=DrakeParams(max_rigid_contacts=pipeline.max_contacts_per_world),
    )
    states = [model.state(requires_grad=True) for _ in range(4)]
    contacts = [pipeline.contacts(requires_grad=True) for _ in states[1:]]
    initial = states[0]
    terminal = states[-1].joint_qd
    weights = np.zeros(12, dtype=np.float32)
    weights[8] = 1
    seed = wp.array(weights, device=device)

    def forward():
        solver.reset_runtime_state()
        newton.eval_fk(model, initial.joint_q, initial.joint_qd, initial)
        for i, buffer in enumerate(contacts):
            pipeline.collide(states[i], buffer)
            solver.step(states[i], states[i + 1], None, buffer, 0.002)

    def differentiate():
        with wp.Tape() as tape:
            forward()
        tape.zero()
        tape.backward(grads={terminal: seed})

    differentiate()
    q = initial.joint_q.numpy().copy()
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            differentiate()

    # Replay across contact creation and loss, including a return to the
    # original patch after the buffer was used for a different active set.
    for height in (0.0, 0.12, 0.004, 0.0):
        q[9] = height
        initial.joint_q.assign(q)
        if device.is_cuda:
            wp.capture_launch(capture.graph)
        else:
            differentiate()
        slope = float(initial.joint_q.grad.numpy()[9])
        eps = 1.0e-4
        samples = []
        for sign in (-1, 1):
            q[9] = height + sign * eps
            initial.joint_q.assign(q)
            forward()
            samples.append(float(terminal.numpy()[8]))
        expected = (samples[1] - samples[0]) / (2 * eps)
        if height == 0.12:
            test.assertEqual(slope, 0.0)
        else:
            test.assertGreater(slope, 0.1)
        np.testing.assert_allclose(slope, expected, rtol=0.005)


for _test in (
    test_contact_rollout,
    test_compliant_faces,
    test_half_space_faces,
    test_shape_poses_with_appended_faces,
    test_vertical_motion_of_side_by_side_spheres,
):
    add_function_test(
        TestHydroelasticGradients,
        _test.__name__,
        _test,
        devices=get_test_devices(),
    )
