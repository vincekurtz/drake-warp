"""Implicit gradients through `SolverDrake.step` and captured rollouts."""

import unittest
from unittest.mock import patch

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, GradientStatus, SolverDrake, SolveStatus
from drake_warp.constraints.contact.material import (
    _combine_mu,
    point_material_pair,
)
from test_shape_materials import _model as material_model
from test_tendon_drive import _model as tendon_model
from test_tendon_drive import _reference as tendon_reference
from unittest_utils import add_function_test, get_test_devices


class TestImplicitGradients(unittest.TestCase):
    pass


def test_forced_mass(test, device):
    """Two worlds: one at rest, whose ∇ℓ = 0 forces a fresh factor, and one
    reusing the forward factor."""
    m = fixtures.vertical_slider(num_worlds=2, device=device).newton_model
    m.gravity.zero_()
    m.body_mass.requires_grad = True
    m.joint_armature.requires_grad = True
    m.joint_damping.requires_grad = True
    m.joint_damping.fill_(2)
    u = m.control(requires_grad=True)
    u.joint_f.assign([0.0, 3.0])
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    solver = SolverDrake(m)
    h = 0.02
    with wp.Tape() as tape:
        solver.step(x, y, u, None, h)
    seed = wp.ones_like(y.joint_qd, requires_grad=False)
    for expected_status in ([3, 0], [0, 0]):
        tape.zero()
        tape.backward(grads={y.joint_qd: seed})
        np.testing.assert_array_equal(
            solver.last_gradient_status.numpy(), expected_status
        )
        mass = m.body_mass.numpy()
        A = mass + m.joint_armature.numpy() + h * m.joint_damping.numpy()
        np.testing.assert_allclose(u.joint_f.grad.numpy(), h / A, rtol=3e-6)
        np.testing.assert_allclose(
            x.joint_qd.grad.numpy(),
            (mass + m.joint_armature.numpy()) / A,
            rtol=3e-6,
        )
        for field in (m.body_mass, m.joint_armature):
            np.testing.assert_allclose(
                field.grad.numpy(), -y.joint_qd.numpy() / A, rtol=3e-6
            )
        np.testing.assert_allclose(
            m.joint_damping.grad.numpy(), -h * y.joint_qd.numpy() / A, rtol=3e-6
        )
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            with wp.Tape() as recorded:
                solver.step(x, y, u, None, h)
            u.joint_f.grad.zero_()
            recorded.backward(grads={y.joint_qd: seed})
        status = solver.last_gradient_status
        # One graph must take the fresh-factor branch for either world and
        # skip it when both pass. Never predicate a batch on its first world.
        for force, expected in (
            ([0.0, 3.0], [3, 0]),
            ([3.0, 0.0], [0, 3]),
            ([3.0, 3.0], [0, 0]),
        ):
            u.joint_f.assign(force)
            solver.reset_runtime_state()
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(status.numpy(), expected)
            np.testing.assert_allclose(u.joint_f.grad.numpy(), h / A, rtol=3e-6)
    with test.assertRaisesRegex(ValueError, "distinct"):
        with wp.Tape():
            solver.step(x, x, u, None, h)


def test_sliding_spring_parameters(test, device):
    m = fixtures.vertical_slider(num_worlds=2, device=device).newton_model
    m.joint_stiffness.fill_(3.0)
    m.joint_friction.fill_(0.2)
    m.joint_rest_q.fill_(0.4)
    for a in (m.joint_stiffness, m.joint_friction, m.joint_rest_q, m.gravity):
        a.requires_grad = True
    solver = SolverDrake(m)
    x, y = m.state(), m.state(requires_grad=True)
    x.joint_qd.fill_(1.0)
    h = 0.01
    with wp.Tape() as tape:
        solver.step(x, y, None, None, h)
    tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
    # Positive slip: (m + h²k)v = m v_n + h(mg + k(q_rest - q_n) - friction).
    mass = m.body_mass.numpy()
    A = mass + h * h * 3.0
    v = (
        mass + h * (mass * (-9.81) + 3.0 * (0.4 - x.joint_q.numpy()) - 0.2)
    ) / A
    np.testing.assert_allclose(
        m.joint_stiffness.grad.numpy(),
        h * (0.4 - x.joint_q.numpy() - h * v) / A,
        rtol=2e-5,
    )
    np.testing.assert_allclose(
        m.joint_rest_q.grad.numpy(), h * 3.0 / A, rtol=2e-5
    )
    np.testing.assert_allclose(m.joint_friction.grad.numpy(), -h / A, rtol=2e-5)
    np.testing.assert_allclose(
        m.gravity.grad.numpy()[:-1, 2], h * mass / A, rtol=2e-5
    )
    np.testing.assert_array_equal(m.gravity.grad.numpy()[-1], 0.0)


def _check_direction(
    array,
    direction,
    evaluate,
    eps,
    *,
    rtol=0.006,
    atol=0.0,
    project=None,
    grad=None,
):
    """Compare the pullback of `array` along `direction` with a central
    difference of `evaluate()`, then restore `array`.

    `project` maps a perturbed value back onto its manifold, and `grad`
    replaces `array.grad` when that buffer has since been overwritten. The
    difference must exceed both 1e-6 and 10·`atol`, so the check can fail.
    """
    value = array.numpy().copy()
    samples = []
    for sign in (-1, 1):
        perturbed = value + sign * eps * direction
        if project is not None:
            perturbed = project(perturbed)
        array.assign(perturbed.astype(value.dtype))
        samples.append(evaluate())
    array.assign(value)
    expected = (samples[1] - samples[0]) / (2 * eps)
    grad = array.grad.numpy() if grad is None else grad
    if not abs(expected) > max(1e-6, 10 * atol):
        raise AssertionError(f"Difference {expected} too small to check.")
    np.testing.assert_allclose(
        np.sum(grad * direction), expected, rtol=rtol, atol=atol
    )


def _check_step_derivative(array, index, evaluate, eps, *, rtol=0.006):
    """Check one component of the pullback of `array`."""
    direction = np.zeros(array.numpy().shape)
    direction[index] = 1.0
    _check_direction(array, direction, evaluate, eps, rtol=rtol)


def test_time_step(test, device):
    m = fixtures.vertical_slider(num_worlds=2, device=device).newton_model
    x, y = m.state(), m.state(requires_grad=True)
    x.joint_qd.assign([0.3, 0.5])
    h = wp.array([0.02], dtype=float, device=device, requires_grad=True)
    solver = SolverDrake(m)
    seed = wp.ones_like(y.joint_q)

    def record():
        with wp.Tape() as tape:
            solver.step(x, y, None, None, h)
        h.grad.zero_()
        tape.backward(grads={y.joint_q: seed})

    record()
    # Sum q_next across both worlds. Each contributes v_n + 2 h g.
    np.testing.assert_allclose(
        h.grad.numpy(), [0.8 - 4 * 0.02 * 9.81], atol=1e-6
    )
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            record()
        for value in (0.01, 0.03):
            h.fill_(value)
            solver.reset_runtime_state()
            wp.capture_launch(capture.graph)
            np.testing.assert_allclose(
                h.grad.numpy(), [0.8 - 4 * value * 9.81], atol=1e-6
            )
    for invalid in (wp.zeros(2, device=device), wp.zeros(1, dtype=int)):
        with test.assertRaisesRegex(ValueError, "dt"):
            solver.step(x, y, None, None, invalid)


def test_global_parameters(test, device):
    beta = wp.array([1.0], dtype=wp.float32, device=device, requires_grad=True)
    m = fixtures.pendulum_pd(device=device).newton_model
    _check_velocity_inputs(
        m, [(beta, 0, 0.005)], [1.35], config=DrakeParams(beta=beta)
    )
    sigma = wp.array([0.2], dtype=wp.float32, device=device, requires_grad=True)
    m = fixtures.vertical_slider(device=device).newton_model
    m.joint_friction.fill_(100)
    _check_velocity_inputs(
        m,
        [(sigma, 0, 0.002)],
        [0],
        config=DrakeParams(joint_friction_sigma=sigma),
    )

    m = fixtures.free_cube(device=device).newton_model
    _, shapes = fixtures.find_shapes(m)
    c = fixtures.make_contacts(
        device, 1, [(-1, shapes[0], (0, 0, 0), (0, 0, -0.02), (0, 0, 1))]
    )
    x, y = m.state(), m.state(requires_grad=True)
    q = x.joint_q.numpy()
    q[:3] = (0, 0, 0.018)
    x.joint_q.assign(q)
    x.joint_qd.assign([0.2, 0, -0.3, 0, 0, 0])
    for regularization in (0.001, 20.0):
        values = {
            "contact_stiffness": 1000.0,
            "contact_dissipation": 1.0,
            "contact_mu_dynamic_ratio": 0.6,
            "contact_friction_fallback": 0.4,
            "contact_stiction_tolerance": 0.08,
            "contact_sigma": regularization,
        }
        arrays = {
            k: wp.array(
                [v], dtype=wp.float32, device=device, requires_grad=True
            )
            for k, v in values.items()
        }
        # Resolve the default for the missing ground material at construction.
        m.shape_material_mu.zero_()
        solver = SolverDrake(m, config=DrakeParams(**arrays))
        m.shape_material_mu.fill_(0.5)
        obs = solver.observables(
            kinds={"contact_f"}, contacts=c, requires_grad=True
        )
        seed = wp.ones_like(obs.contact_f)

        def evaluate(solver=solver, obs=obs):
            solver.reset_runtime_state()
            solver.step(x, y, None, c, 0.005, observables=obs)
            return obs.contact_f.numpy().sum(dtype=float)

        with wp.Tape() as tape:
            solver.step(x, y, None, c, 0.005, observables=obs)
        tape.backward(grads={obs.contact_f: seed})
        test.assertGreaterEqual(solver.last_gradient_status.numpy()[0], 0)
        # With small σ the stiction tolerance sets the friction scale and
        # σ has no effect; with large σ, σ dominates the other settings.
        names = (
            [name for name in values if name != "contact_sigma"]
            if regularization < 1
            else ["contact_sigma"]
        )
        for name in names:
            _check_step_derivative(
                arrays[name], 0, evaluate, 0.007 * values[name], rtol=0.02
            )


def test_anchor_history(test, device):
    m = fixtures.pendulum_pd(device=device).newton_model
    m.joint_X_p.requires_grad = True
    anchors = [wp.clone(m.joint_X_p) for _ in range(2)]
    x, y, z = (m.state(requires_grad=True) for _ in range(3))
    solver = SolverDrake(m)
    h = 0.01
    # The root body's x velocity and angular z velocity depend on both
    # samples, including the rotation-logarithm derivative at zero angle.
    weights = np.zeros((m.body_count, 6), dtype=np.float32)
    weights[0, [0, 5]] = 1
    with wp.Tape() as tape:
        wp.copy(m.joint_X_p, anchors[0])
        solver.step(x, y, None, None, h)
        wp.copy(m.joint_X_p, anchors[1])
        solver.step(y, z, None, None, h)
    for _ in range(2):
        tape.zero()
        tape.backward(
            grads={
                z.body_qd: wp.array(
                    weights, dtype=wp.spatial_vector, device=device
                )
            }
        )
        for sign, anchor in zip((-1, 1), anchors, strict=True):
            np.testing.assert_allclose(
                anchor.grad.numpy()[0, [0, 5]],
                [sign / h, 2 * sign / h],
                rtol=1e-5,
            )


def test_recorded_restart(test, device):
    """Both coupled trials difference the root against the same anchor."""
    m = fixtures.pendulum_pd(device=device).newton_model
    m.joint_X_p.requires_grad = True
    solver = SolverDrake(m)
    solver.coupling_notify_iteration_restarts(True)
    x, y, trial, accepted = (m.state(requires_grad=True) for _ in range(4))
    h = 0.01
    solver.step(x, y, None, None, h)
    poses = m.joint_X_p.numpy().copy()
    poses[0, 0] += h
    m.joint_X_p.assign(poses)
    with wp.Tape() as tape:
        solver.step(y, trial, None, None, h)
        solver.coupling_notify_input_state_update(
            y, newton.StateFlags.JOINT_QD, iteration_restart=True, dt=h
        )
        solver.step(y, accepted, None, None, h)
    np.testing.assert_allclose(accepted.body_qd.numpy(), trial.body_qd.numpy())
    seed = np.zeros((m.body_count, 6), dtype=np.float32)
    seed[0, 0] = 1
    tape.backward(
        grads={
            accepted.body_qd: wp.array(
                seed, dtype=wp.spatial_vector, device=device
            )
        }
    )
    np.testing.assert_allclose(m.joint_X_p.grad.numpy()[0, 0], 1 / h, rtol=1e-5)


def test_joint_geometry(test, device):
    m = fixtures.pendulum_pd(device=device).newton_model
    x, y = m.state(), m.state(requires_grad=True)
    x.joint_q.fill_(0.3)
    x.joint_qd.fill_(0.2)
    # An identity child frame takes the optimized revolute forward path.
    m.joint_X_c.fill_(wp.transform_identity())
    for field in (m.joint_axis, m.joint_X_c):
        field.requires_grad = True
    solver = SolverDrake(m)
    weights = np.arange(1, 1 + 7 * m.body_count, dtype=np.float32).reshape(
        -1, 7
    )

    def evaluate():
        solver.reset_runtime_state()
        solver.step(x, y, None, None, 0.01)
        return np.sum(weights * y.body_q.numpy(), dtype=float)

    for sign in (1.0, -1.0):
        m.joint_X_c.fill_(wp.transform(wp.vec3(), wp.quat(0.0, 0.0, 0.0, sign)))
        solver.reset_runtime_state()
        with wp.Tape() as tape:
            solver.step(x, y, None, None, 0.01)
        tape.zero()
        tape.backward(
            grads={
                y.body_q: wp.array(weights, dtype=wp.transform, device=device)
            }
        )
        for field, index in ((m.joint_X_c, (1, 1)), (m.joint_axis, (0, 1))):
            _check_step_derivative(field, index, evaluate, 0.001)


def test_constraint_inputs(test, device):
    m = fixtures.pendulum_pd(device=device).newton_model
    m.joint_target_ke.zero_()
    m.joint_target_kd.zero_()
    for sign in (-1, 1):
        bound = m.joint_limit_lower if sign < 0 else m.joint_limit_upper
        _check_velocity_inputs(m, [(bound, 0, 0.001)], [sign * 1.25])
    m.joint_velocity_limit.fill_(0.45)
    _check_velocity_inputs(m, [(m.joint_velocity_limit, 0, 0.003)], [0], [1])
    m = fixtures.mimic_gripper(device=device).newton_model
    coeff = m.joint_mimic_coeffs
    _check_velocity_inputs(
        m, [(coeff, (2, 0), 0.001), (coeff, (2, 1), 0.003)], [0.02, 0.03]
    )
    m, _ = tendon_model(device, {"effort": 0.4})
    coef = m.drake.fixed_tendon_joint_coef
    cap = m.drake.fixed_tendon_effort_limit
    _check_velocity_inputs(
        m, [(coef, 0, 0.003), (coef, 1, 0.003), (cap, 0, 0.003)], [0.2, 0.1]
    )
    m = fixtures.gravity_compensated_cube(
        fraction=0.3, device=device
    ).newton_model
    _check_velocity_inputs(m, [(m.mujoco.gravcomp, 0, 0.01)], m.joint_q.numpy())


def _check_velocity_inputs(m, components, q, qd=None, config=None):
    for field, _, _ in components:
        field.requires_grad = True
    solver = SolverDrake(m, config=config or DrakeParams(beta=1.0))
    x, y = m.state(), m.state(requires_grad=True)
    x.joint_q.assign(q)
    if qd is not None:
        x.joint_qd.assign(qd)
    weights = np.arange(1, y.joint_qd.size + 1, dtype=np.float32)

    def evaluate():
        solver.reset_runtime_state()
        solver.step(x, y, None, None, 0.01)
        return np.dot(weights, y.joint_qd.numpy())

    with wp.Tape() as tape:
        solver.step(x, y, None, None, 0.01)
    tape.backward(grads={y.joint_qd: wp.array(weights, device=m.device)})
    np.testing.assert_array_less(-1, solver.last_gradient_status.numpy())
    for field, index, eps in components:
        _check_step_derivative(field, index, evaluate, eps)


def test_rollout(test, device):
    """Terminal position gradients reach the first control and shared gains."""
    m = fixtures.pendulum_pd(device=device).newton_model
    m.joint_target_ke.requires_grad = True
    solver = SolverDrake(m)
    states = [m.state(requires_grad=True) for _ in range(5)]
    controls = [m.control(requires_grad=True) for _ in states[1:]]
    for i, u in enumerate(controls):
        u.joint_target_q.fill_(0.3 + i * 0.03)

    def forward():
        for i, u in enumerate(controls):
            solver.step(states[i], states[i + 1], u, None, 0.01)

    seed = wp.ones_like(states[-1].joint_q, requires_grad=False)

    def record():
        with wp.Tape() as tape:
            forward()
        tape.zero()
        tape.backward(grads={states[-1].joint_q: seed})

    def evaluate():
        solver.reset_runtime_state()
        forward()
        return states[-1].joint_q.numpy().sum(dtype=float)

    record()
    for arr, eps in [
        (controls[0].joint_target_q, 0.002),
        (m.joint_target_ke, 0.1),
    ]:
        _check_direction(
            arr, np.ones(arr.shape), evaluate, eps, rtol=6e-4, atol=2e-6
        )
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            record()
        for target in [0.4, 0.55]:
            controls[0].joint_target_q.fill_(target)
            solver.reset_runtime_state()
            wp.capture_launch(capture.graph)
            captured = [
                a.grad.numpy().copy()
                for a in (controls[0].joint_target_q, m.joint_target_ke)
            ]
            solver.reset_runtime_state()
            record()
            for a, expected in zip(
                (controls[0].joint_target_q, m.joint_target_ke),
                captured,
                strict=True,
            ):
                np.testing.assert_allclose(a.grad.numpy(), expected, rtol=1e-5)


def test_repeated_articulation_pullback(test, device):
    """Replaying inverse dynamics must preserve its saved subtree wrenches."""
    m = fixtures.parent_force_two_link(device=device)
    s = SolverDrake(m)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    q = np.array([0.3, -0.2], dtype=np.float32)
    x.joint_q.assign(q)
    x.joint_qd.assign([0.2, 0.5])
    with wp.Tape() as tape:
        s.step(x, y, None, None, 0.01)
    seed = wp.ones_like(y.joint_qd, requires_grad=False)

    def evaluate():
        s.reset_runtime_state()
        s.step(x, y, None, None, 0.01)
        return y.joint_qd.numpy().sum(dtype=float)

    direction = np.array([0.7, -0.4])
    for _ in range(2):
        tape.zero()
        tape.backward(grads={y.joint_qd: seed})
        _check_direction(x.joint_q, direction, evaluate, 0.002, atol=2e-4)


def test_interleaved_branching_pullbacks(test, device):
    """Two live tapes share a solver; each keeps its own dynamics and inputs."""
    model = fixtures.branching_tree(device=device).newton_model
    solver = SolverDrake(model)
    x, y = (model.state(requires_grad=True) for _ in range(2))
    rng = np.random.default_rng(31)
    direction = rng.normal(size=model.joint_dof_count).astype(np.float32)
    direction /= np.linalg.norm(direction)
    seed = wp.array(
        rng.normal(size=(model.body_count, 6)),
        dtype=wp.spatial_vector,
        device=device,
    )
    saved = []
    for speed in (0.1, 0.35):
        v = (speed * rng.normal(size=model.joint_dof_count)).astype(np.float32)
        samples = []
        for sign in (-1, 1):
            x.joint_qd.assign(v + sign * 0.016 * direction)
            solver.reset_runtime_state()
            solver.step(x, y, None, None, 0.01)
            samples.append(
                np.sum(y.body_qd.numpy() * seed.numpy(), dtype=float)
            )
        x.joint_qd.assign(v)
        solver.reset_runtime_state()
        with wp.Tape() as tape:
            solver.step(x, y, None, None, 0.01)
        saved.append((tape, (samples[1] - samples[0]) / 0.032))
    x.joint_qd.fill_(2.0)
    for tape, derivative in (saved[0], saved[1], saved[0]):
        tape.zero()
        tape.backward(grads={y.body_qd: seed})
        np.testing.assert_allclose(
            x.joint_qd.grad.numpy() @ direction,
            derivative,
            rtol=0.001,
            atol=0.0005,
        )


def test_force_observations(test, device):
    m = fixtures.pendulum_pd(device=device).newton_model
    s = SolverDrake(m)
    m.body_mass.requires_grad = True
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    u = m.control(requires_grad=True)
    u.joint_target_q.fill_(0.65)
    obs = s.observables(
        kinds={"body_qdd", "body_parent_f", "joint_external_f"},
        requires_grad=True,
    )
    with wp.Tape() as tape:
        s.step(x, y, u, None, 0.005, observables=obs)
    for out in (obs.body_qdd, obs.body_parent_f, obs.joint_external_f):
        weights = (
            np.random.default_rng(42)
            .normal(size=out.numpy().shape)
            .astype(np.float32)
        )
        tape.zero()
        tape.backward(
            grads={out: wp.array(weights, dtype=out.dtype, device=device)}
        )

        def evaluate(out=out, weights=weights):
            s.reset_runtime_state()
            s.step(x, y, u, None, 0.005, observables=obs)
            return np.sum(out.numpy() * weights, dtype=float)

        for field in (u.joint_target_q, m.body_mass):
            if out is obs.joint_external_f:
                # The pendulum hangs at q = 0, where gravity has no torque
                # about the hinge for any mass or target.
                np.testing.assert_allclose(field.grad.numpy(), 0, atol=1e-4)
                continue
            direction = np.zeros(field.shape)
            direction[-1] = 1.0
            _check_direction(field, direction, evaluate, 0.002, rtol=8e-4)


def test_contact(test, device):
    """Hold contact samples fixed on both Cholesky paths and face stiffness."""
    scene = fixtures.free_cube(device=device)
    m = scene.newton_model
    m.body_mass.requires_grad = True
    m.joint_X_p.requires_grad = True
    m.shape_material_mu.requires_grad = True
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    u = m.control(requires_grad=True)
    q = x.joint_q.numpy()
    q[2] = 0.019
    x.joint_q.assign(q)
    x.joint_qd.assign([0.9, 0.2, -0.3, 0.0, 0.0, 0.0])
    shapes = m.shape_body.numpy()
    body = int(np.flatnonzero(shapes == 0)[0])
    floor = int(np.flatnonzero(shapes == -1)[0])
    dt = wp.array([0.005], dtype=float, device=device, requires_grad=True)
    for block, stiffness in [(6, None), (2, 1000.0)]:
        c = fixtures.make_contacts(
            device,
            4,
            [(floor, body, (q[0], q[1], 0), (0, 0, -0.02), (0, 0, 1))],
            stiffness,
        )
        samples = [
            (c.rigid_contact_point0, (0, 2), 0.00002),
            (c.rigid_contact_point1, (0, 2), 0.00002),
            (c.rigid_contact_normal, (0, 0), 0.001),
            (c.rigid_contact_margin0, 0, 0.00002),
            (c.rigid_contact_margin1, 0, 0.00002),
        ]
        if stiffness is not None:
            samples.append((c.rigid_contact_stiffness, 0, 5.0))
            c.rigid_contact_dissipation = wp.full(
                4, 0.1, dtype=float, device=device
            )
            samples.append((c.rigid_contact_dissipation, 0, 0.005))
        for field, _, _ in samples:
            field.requires_grad = True
        s = SolverDrake(
            m,
            config=DrakeParams(
                max_rigid_contacts=4,
                cholesky_block_size=block,
                contact_stiffness=1000,
                contact_dissipation=0.1,
            ),
        )
        obs = s.observables(kinds={"contact_f"}, contacts=c, requires_grad=True)
        with wp.Tape() as tape:
            s.step(x, y, u, c, dt, observables=obs)
        # Assemble H(v*) with the dense reference kernel, not the adjoint's,
        # and solve for the seed in float64.
        solve = s.convex_solve
        dyn = s.last_dynamics_result
        pairs = wp.empty_like(solve.hessian)
        wp.launch(
            solve.k.accumulate_pair_hessian_dense,
            dim=pairs.shape,
            inputs=[
                solve.slots,
                dyn,
                6,
                solve.pool["G_ww"],
                solve.pool["G_wv"],
                solve.pool["G_vv"],
                pairs,
            ],
            device=device,
        )
        H = pairs.numpy()[0].astype(float) + dyn.dynamics_matrix_env.numpy()[0]
        seed = np.arange(1, 7, dtype=np.float32)
        tape.zero()
        tape.backward(grads={y.joint_qd: wp.array(seed, device=device)})
        np.testing.assert_allclose(
            u.joint_f.grad.numpy(),
            0.005 * np.linalg.solve(H, seed),
            rtol=8.0e-5,
            atol=1.0e-6,
        )
        # Horizontal force varies with the material and normal force with mass.
        out = obs.contact_f
        w = np.zeros_like(out.numpy())
        w[0, :3] = [0.7, 0.1, 0.9]
        test.assertGreater(np.linalg.norm(out.numpy()[0]), 0.01)
        tape.zero()
        tape.backward(grads={out: wp.array(w, dtype=out.dtype, device=device)})
        test.assertGreaterEqual(s.last_gradient_status.numpy()[0], 0)

        def contact_loss(s=s, c=c, obs=obs, out=out, w=w):
            s.reset_runtime_state()
            s.step(x, y, u, c, dt, observables=obs)
            return np.sum(out.numpy() * w, dtype=float)

        _check_step_derivative(m.joint_X_p, (0, 4), contact_loss, 0.0002)
        _check_step_derivative(dt, 0, contact_loss, 0.00002)
        for field, index, eps in samples:
            _check_step_derivative(field, index, contact_loss, eps)
            np.testing.assert_array_equal(field.grad.numpy()[1:], 0)
        for a, index, eps in [
            (m.body_mass, 0, 0.0002),
            (m.shape_material_mu, body, 0.005),
            (x.joint_qd, 0, 0.002),
        ]:
            _check_step_derivative(a, index, contact_loss, eps, rtol=0.003)


def test_patch_moment_arm(test, device):
    """Translating the lower cube in x changes the patch's moment arm.

    Both impulses act at the same point. A vertical impulse γ on the upper
    cube gives the pair a total spin impulse −Δx γ about y, where Δx is
    the lower cube's x coordinate relative to the upper cube. At Δx = 0
    its derivative is −γ, independent of the derivative of γ itself.
    """
    m = fixtures.two_cubes(device=device, num_worlds=1).newton_model
    m.gravity.zero_()
    m.shape_material_mu.zero_()
    _, shapes = fixtures.find_shapes(m)
    contacts = fixtures.make_contacts(
        device,
        2,
        [
            (shapes[0], shapes[1], (0, y, 0.02), (0, y, -0.02), (0, 0, 1))
            for y in (-0.01, 0.01)
        ],
        stiffness=1000.0,
    )
    solver = SolverDrake(
        m, config=DrakeParams(require_stationarity=True, newton_tolerance=1e-7)
    )
    x, y = (m.state(requires_grad=True) for _ in range(2))
    q = x.joint_q.numpy().copy()
    q[9] -= 0.002
    x.joint_q.assign(q)
    seed = np.zeros(12, dtype=np.float32)
    seed[[4, 10]] = m.body_inertia.numpy()[:, 1, 1]

    def spin():
        solver.reset_runtime_state()
        solver.step(x, y, None, contacts, 0.005)
        return float(seed @ y.joint_qd.numpy())

    with wp.Tape() as tape:
        solver.step(x, y, None, contacts, 0.005)
    tape.backward(grads={y.joint_qd: wp.array(seed, device=device)})
    impulse = m.body_mass.numpy()[1] * y.joint_qd.numpy()[8]
    test.assertGreater(impulse, 0.0)
    np.testing.assert_allclose(x.joint_q.grad.numpy()[0], -impulse, rtol=1e-5)
    _check_step_derivative(x.joint_q, 0, spin, 0.0001)


def test_contact_force_mirror(test, device):
    """A smaller contact buffer can receive and seed the mirrored force."""
    m = fixtures.free_cube(device=device).newton_model
    s = SolverDrake(m)
    x, y = m.state(), m.state()
    m.body_mass.requires_grad = True
    floor, bodies = fixtures.find_shapes(m)
    entries = [(floor, bodies[0], (0, 0, 0), (0, 0, -0.02), (0, 0, 1))]
    c = fixtures.make_contacts(device, 1, entries)
    c.force = wp.zeros(
        1, dtype=wp.spatial_vector, device=device, requires_grad=True
    )
    large = fixtures.make_contacts(device, 4, entries)
    q = x.joint_q.numpy()
    q[2] = 0.019
    x.joint_q.assign(q)
    obs = s.observables(kinds={"contact_f"}, contacts=large, requires_grad=True)
    with wp.Tape() as tape:
        s.step(x, y, None, c, 0.005, observables=obs)
    status = s.last_gradient_status
    np.testing.assert_equal(c.force.numpy(), obs.contact_f.numpy()[:1])
    seed = wp.ones_like(c.force, requires_grad=False)
    tape.backward(grads={c.force: seed})
    grad = m.body_mass.grad.numpy().copy()
    test.assertGreater(abs(grad[0]), 0)
    tape.zero()
    c.force.grad = wp.empty_like(c.force, requires_grad=False)
    tape.backward(grads={c.force: seed})
    np.testing.assert_allclose(m.body_mass.grad.numpy(), grad)
    tape.zero()
    wp.copy(obs.contact_f.grad, seed)
    tape.backward()
    np.testing.assert_allclose(m.body_mass.grad.numpy(), grad)
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as captured:
            tape.zero()
            tape.backward(grads={c.force: seed})
        for scale in (0.0, 1.0, 0.0):
            seed.fill_(wp.spatial_vector(*([scale] * 6)))
            wp.capture_launch(captured.graph)
            np.testing.assert_allclose(m.body_mass.grad.numpy(), scale * grad)
        seed.fill_(wp.spatial_vector(*([1.0] * 6)))
    s.step(x, y, None, c, 0.005, observables=obs)
    test.assertIsNone(s.last_gradient_status)
    test.assertGreaterEqual(status.numpy()[0], 0)

    # The `Contacts.force` mirror can also be the only gradient-enabled
    # output.
    tape.zero()
    obs.contact_f.requires_grad = False
    s.reset_runtime_state()
    with wp.Tape() as tape:
        s.step(x, y, None, c, 0.005, observables=obs)
    tape.backward(grads={c.force: seed})
    np.testing.assert_allclose(m.body_mass.grad.numpy(), grad)


def test_failures(test, device):
    m = fixtures.vertical_slider(num_worlds=2, device=device).newton_model
    m.gravity.zero_()
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    u = m.control(requires_grad=True)
    u.joint_f.assign([0.0, 8.0])
    s = SolverDrake(
        m,
        config=DrakeParams(newton_max_iterations=1, line_search_alpha_max=0.5),
    )
    with wp.Tape() as tape:
        s.step(x, y, u, None, 0.01)
    tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
    np.testing.assert_array_equal(
        s.last_gradient_status.numpy(),
        [GradientStatus.REFACTORED, GradientStatus.FORWARD_SOLVE_FAILED],
    )
    g = u.joint_f.grad.numpy()
    test.assertAlmostEqual(g[0], 0.005)
    test.assertTrue(np.isnan(g[1]))

    m = fixtures.kinematic_slider(device=device).newton_model
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    s = SolverDrake(m)
    obs = s.observables(kinds={"body_parent_f"}, requires_grad=True)
    with wp.Tape() as tape:
        s.step(x, y, None, None, 0.005, observables=obs)
    seed = np.zeros(y.joint_qd.size, dtype=np.float32)
    seed[0] = 1
    tape.backward(grads={y.joint_qd: wp.array(seed, device=device)})
    np.testing.assert_allclose(x.joint_qd.grad.numpy(), seed, atol=1e-7)
    tape.zero()
    tape.backward(grads={obs.body_parent_f: wp.ones_like(obs.body_parent_f)})
    test.assertEqual(
        s.last_gradient_status.numpy()[0], GradientStatus.UNSUPPORTED_REACTION
    )

    # A non-finite incoming seed is reported as such, by every step it
    # reaches, instead of as a failed adjoint solve.
    m = fixtures.vertical_slider(num_worlds=2, device=device).newton_model
    m.gravity.zero_()
    x, y, z = (m.state(requires_grad=True) for _ in range(3))
    s = SolverDrake(m)
    status = []
    with wp.Tape() as tape:
        for a, b in ((x, y), (y, z)):
            s.step(a, b, None, None, 0.01)
            status.append(s.last_gradient_status)
    seed = wp.array([1.0, np.nan], dtype=float, device=device)
    tape.backward(grads={z.joint_qd: seed})
    for codes in status:
        codes = codes.numpy()
        test.assertGreaterEqual(codes[0], 0)
        test.assertEqual(codes[1], GradientStatus.NONFINITE_SEED)
    g = x.joint_qd.grad.numpy()
    test.assertTrue(np.isfinite(g[0]))
    test.assertTrue(np.isnan(g[1]))


# Bottom-face depth [m] and joint velocity [m/s; rad/s] of a spinning 4 cm
# cube landing on its four bottom corners. With `require_stationarity=True`
# and default contact parameters, each solve ends with its step at the float32
# floor while ‖D ∇ℓ‖ is still above θ: rounding in the stiff contact terms
# keeps the gradient criterion out of reach.
_FLOOR_LIMITED_LANDINGS = [
    (0.00062, [-2.49, 0.49, -0.96, -5.84, 9.82, 19.21]),
    (0.000397, [-1.55, 1.39, -0.05, -8.47, -6.82, -5.52]),
    (0.000881, [-2.55, -2.94, -0.71, -7.77, 1.94, -8.61]),
    (0.001059, [1.0, -1.68, -0.49, 29.01, -15.45, -0.39]),
    (0.000298, [-0.01, -1.81, -0.42, 1.52, -11.03, -25.19]),
    (0.001862, [2.13, -2.2, -0.26, 24.46, -13.12, 16.78]),
    (0.000861, [-2.18, 1.49, -0.34, -27.95, -27.23, -3.1]),
    (0.000518, [-1.07, -2.07, -0.34, -11.66, 15.82, 11.03]),
]


def _cube_landings(device, cases):
    """4 cm cubes landing on their four bottom corners, one per world.

    Each case is a bottom-face depth [m] and a joint velocity [m/s; rad/s].
    Returns the model, input and output states, control, and contacts.
    """
    half, n = 0.02, len(cases)
    scene = fixtures.free_cube(
        device=device, num_worlds=n, rigid_contact_max=4 * n
    )
    m = scene.newton_model
    ground, cubes = fixtures.find_shapes(m)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    u = m.control(requires_grad=True)
    q, qd, entries = [], [], []
    for e, (depth, v) in enumerate(cases):
        q += [0.35, 0.0, half - depth, 0.0, 0.0, 0.0, 1.0]
        qd += v
        entries += [
            (
                ground,
                cubes[e],
                (0.35 + sx * half, sy * half, 0.0),
                (sx * half, sy * half, -half),
                (0.0, 0.0, 1.0),
            )
            for sx in (-1, 1)
            for sy in (-1, 1)
        ]
    x.joint_q.assign(q)
    x.joint_qd.assign(qd)
    return m, x, y, u, fixtures.make_contacts(device, 4 * n, entries)


def _check_cube_pullback(s, u, seed, h, shift=0.0, refined=True):
    """Match each cube's `joint_f` pullback with h S (S H(v) S + ε I)⁻¹ S seed.

    H is assembled at the accepted velocity v by the dense reference kernel
    and solved in float64, with S = diag(H)^(-1/2) and diagonal shift ε =
    `shift` (0 for the exact h H(v)⁻¹ seed). A `refined` pullback is checked
    elementwise; an unrefined single solve against the float32 bound.
    """
    solve = s.convex_solve
    dyn = s.last_dynamics_result
    pairs = wp.empty_like(solve.hessian)
    wp.launch(
        solve.k.accumulate_pair_hessian_dense,
        dim=pairs.shape,
        inputs=[
            solve.slots,
            dyn,
            6,
            solve.pool["G_ww"],
            solve.pool["G_wv"],
            solve.pool["G_vv"],
            pairs,
        ],
        device=solve.device,
    )
    H = pairs.numpy().astype(float) + dyn.dynamics_matrix_env.numpy()
    g = u.joint_f.grad.numpy().reshape(-1, 6)
    for e in range(len(g)):
        S = np.diag(1.0 / np.sqrt(np.diag(H[e])))
        K = S @ H[e] @ S + shift * np.eye(6)
        expected = h * S @ np.linalg.solve(K, S @ seed[6 * e : 6 * e + 6])
        if not refined:
            # One float32 Cholesky solve: normwise error O(n κ(K) eps32).
            bound = 6 * np.linalg.cond(K) * np.finfo(np.float32).eps
            error = np.linalg.norm(g[e] - expected) / np.linalg.norm(expected)
            np.testing.assert_array_less(error, bound, err_msg=f"world {e}")
        else:
            np.testing.assert_allclose(g[e], expected, rtol=8.0e-5, atol=1.0e-6)


def test_converged_to_precision(test, device):
    """Differentiate stiff contact solves that converge to float32 precision.

    Each world's solve must converge, at least one through
    `CONVERGED_TO_PRECISION`, and every gradient must be valid. The `joint_f` pullback must match
    h H(v*)⁻¹ seed with H assembled by the dense reference kernel and solved
    in float64, and each world's `joint_qd` pullback a central difference.
    """
    h, n = 0.005, len(_FLOOR_LIMITED_LANDINGS)
    m, x, y, u, c = _cube_landings(device, _FLOOR_LIMITED_LANDINGS)
    s = SolverDrake(m, config=DrakeParams(require_stationarity=True))
    # Bound packed slot products to three worlds, including a short tail.
    budget = 3 * 48 * s.convex_solve.num_slots * s.dof_per_env
    with (
        patch("drake_warp.solve.buffers._PACKED_JACOBIAN_BYTES", budget),
        wp.Tape() as tape,
    ):
        s.step(x, y, u, c, h)

    result = s.last_solve_result
    status = result.ls_status.numpy()
    np.testing.assert_array_equal(result.converged_env.numpy(), 1)
    test.assertTrue(
        np.all(
            (status == SolveStatus.CONVERGED)
            | (status == SolveStatus.CONVERGED_TO_PRECISION)
        )
    )
    test.assertGreater(
        np.count_nonzero(status == SolveStatus.CONVERGED_TO_PRECISION), 0
    )

    rng = np.random.default_rng(7)
    seed = rng.standard_normal(6 * n).astype(np.float32)
    tape.backward(grads={y.joint_qd: wp.array(seed, device=device)})
    test.assertTrue(np.all(s.last_gradient_status.numpy() >= 0))
    _check_cube_pullback(s, u, seed, h)

    def loss():
        s.reset_runtime_state()
        s.step(x, y, u, c, h)
        return float(np.dot(seed, y.joint_qd.numpy()))

    # One central difference per world along its own `joint_qd` pullback,
    # where the signal is largest.
    grad = x.joint_qd.grad.numpy().copy()
    for e in np.flatnonzero(status == SolveStatus.CONVERGED_TO_PRECISION):
        direction = np.zeros_like(grad)
        direction[6 * e : 6 * e + 6] = grad[6 * e : 6 * e + 6]
        direction /= np.linalg.norm(direction)
        _check_direction(x.joint_qd, direction, loss, 0.003, grad=grad)


# Sliding, spinning cube landings whose default solves converge through the
# decrement or step test with ‖D ∇ℓ‖ still above θ.
_DECREMENT_CONVERGED_LANDINGS = [
    (0.001347, [-1.38, -2.75, -0.98, 18.8, 24.77, 6.4]),
    (0.001513, [-1.95, 2.18, -0.46, -12.02, -4.64, -28.3]),
    (0.001991, [2.69, -0.24, -0.24, -0.15, 1.76, 17.15]),
    (0.000974, [-0.07, 2.86, -0.22, -11.47, -13.81, 21.79]),
    (0.001332, [2.56, -0.36, -0.05, -0.01, -4.49, 7.21]),
    (0.00117, [-0.34, 2.59, -0.96, 13.92, 6.86, -28.3]),
]


def test_default_convergence(test, device):
    """Without `require_stationarity`, differentiate any converged solve.

    Backward does not test ‖D ∇ℓ‖ ≤ θ. The recorded step factors
    S H S + ε_H I at the accepted velocity, and backward solves once with
    that factor, without a residual check.
    """
    h, n = 0.005, len(_DECREMENT_CONVERGED_LANDINGS)
    m, x, y, u, c = _cube_landings(device, _DECREMENT_CONVERGED_LANDINGS)
    s = SolverDrake(m)
    with wp.Tape() as tape:
        s.step(x, y, u, c, h)
    result = s.last_solve_result
    np.testing.assert_array_equal(result.converged_env.numpy(), 1)
    np.testing.assert_array_equal(
        result.hessian_iteration.numpy(), result.newton_iterations_env.numpy()
    )
    seed = np.random.default_rng(3).standard_normal(6 * n).astype(np.float32)
    tape.backward(grads={y.joint_qd: wp.array(seed, device=device)})
    np.testing.assert_array_equal(
        s.last_gradient_status.numpy(), GradientStatus.REUSED
    )
    shift = DrakeParams().hessian_jacobi_shift
    _check_cube_pullback(s, u, seed, h, shift=shift, refined=False)


def _sliding_chains(device, num_worlds, seed):
    """Three-link revolute chains on a free base, lying on the ground.

    Each 8 cm cube link touches the ground at its four bottom corners and
    starts sliding and spinning, with random penetration and joint rates.
    Returns the model, input and output states, control, and contacts.
    """
    links, half = 3, 0.04
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.8)
    joints, parent = [], -1
    for i in range(links):
        link = w.add_link(
            xform=wp.transform(wp.vec3(0.1 * i, 0.0, half), wp.quat_identity())
        )
        w.add_shape_box(link, hx=half, hy=half, hz=half, cfg=cfg)
        if parent < 0:
            joints.append(w.add_joint_free(child=link))
        else:
            joints.append(
                w.add_joint_revolute(
                    parent=parent,
                    child=link,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(
                        wp.vec3(0.05, 0.0, 0.0), wp.quat_identity()
                    ),
                    child_xform=wp.transform(
                        wp.vec3(-0.05, 0.0, 0.0), wp.quat_identity()
                    ),
                )
            )
        parent = link
    w.add_articulation(joints)
    scene = newton.ModelBuilder()
    scene.replicate(w, num_worlds)
    scene.add_ground_plane()
    m = scene.finalize(device=device, requires_grad=True)
    ground, shapes = fixtures.find_shapes(m)
    rng = np.random.default_rng(seed)
    q = m.joint_q.numpy().reshape(num_worlds, -1)
    q[:, 2] = half - rng.uniform(0.0002, 0.002, num_worlds)
    qd = np.zeros((num_worlds, 6 + links - 1))
    qd[:, :2] = rng.uniform(-2.0, 2.0, (num_worlds, 2))
    qd[:, 2] = rng.uniform(-0.5, 0.0, num_worlds)
    qd[:, 3:6] = rng.uniform(-3.0, 3.0, (num_worlds, 3)) * [1.0, 1.0, 5.0]
    qd[:, 6:] = rng.uniform(-3.0, 3.0, (num_worlds, links - 1))
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    u = m.control(requires_grad=True)
    x.joint_q.assign(q.ravel())
    x.joint_qd.assign(qd.ravel())
    entries = [
        (
            ground,
            shapes[e * links + i],
            (0.1 * i + sx * half, sy * half, 0.0),
            (sx * half, sy * half, -half),
            (0.0, 0.0, 1.0),
        )
        for e in range(num_worlds)
        for i in range(links)
        for sx in (-1, 1)
        for sy in (-1, 1)
    ]
    c = fixtures.make_contacts(device, len(entries), entries)
    return m, x, y, u, c


def test_articulated_stationarity(test, device):
    """The Newton loop's ∇ℓ is the stationarity residual backward checks.

    Sliding multi-contact chains have non-identity body Jacobians and stiff
    friction, so ∇ℓ must be evaluated from body velocities J v recomputed at
    each iterate: the converged ∇ℓ must equal a fresh evaluation at the same
    v, and every recorded step with `require_stationarity` must have a valid
    gradient.
    """
    h, n = 0.005, 64
    m, x, y, u, c = _sliding_chains(device, n, seed=0)
    s = SolverDrake(m, config=DrakeParams(require_stationarity=True))
    s.step(x, y, u, c, h)
    solve = s.convex_solve
    converged = solve.grad.numpy().copy()
    solve._eval_stationarity(s.last_dynamics_result, h, solve._ones_envs)
    np.testing.assert_array_equal(solve.grad.numpy(), converged)

    s.reset_runtime_state()
    with wp.Tape() as tape:
        s.step(x, y, u, c, h)
    np.testing.assert_array_equal(s.last_solve_result.converged_env.numpy(), 1)
    seed = np.random.default_rng(5).standard_normal(y.joint_qd.size)
    tape.backward(
        grads={y.joint_qd: wp.array(seed.astype(np.float32), device=device)}
    )
    test.assertTrue(np.all(s.last_gradient_status.numpy() >= 0))
    test.assertTrue(np.all(np.isfinite(x.joint_qd.grad.numpy())))


def test_refinement_and_saturation(test, device):
    """Refine the shifted forward factor, or, by default, solve with it once.

    With `require_stationarity`, corrections remove the diagonal shift
    ε_H = 0.001 from the pullback. By default the single solve keeps it:
    with one DOF, S H S + ε_H I = 1 + ε_H.
    """
    m = fixtures.pendulum_pd(device=device).newton_model
    m.gravity.zero_()
    shift = 0.001
    s = SolverDrake(
        m,
        config=DrakeParams(
            hessian_jacobi_shift=shift, require_stationarity=True
        ),
    )
    u = m.control(requires_grad=True)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    h = 0.005
    u.joint_target_q.fill_(0.25)
    m.joint_effort_limit.requires_grad = True
    for limit in [1e5, 0.1]:
        m.joint_effort_limit.fill_(limit)
        s.reset_runtime_state()
        with wp.Tape() as tape:
            s.step(x, y, u, None, h)
        tape.zero()
        tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
        test.assertIn(
            s.last_gradient_status.numpy()[0],
            [GradientStatus.REFINED_ONCE, GradientStatus.REFINED_TWICE],
        )
        H = s.last_solve_result.hessian.numpy()[0, 0, 0]
        expected = h * m.joint_target_ke.numpy()[0] / H if limit > 1 else 0.0
        np.testing.assert_allclose(
            u.joint_target_q.grad.numpy(), [expected], rtol=3e-6
        )
        np.testing.assert_allclose(u.joint_f.grad.numpy(), [h / H], rtol=3e-6)
        np.testing.assert_allclose(
            m.joint_effort_limit.grad.numpy(),
            [0 if limit > 1 else h / H],
            rtol=3e-6,
        )

    m.joint_effort_limit.fill_(1e5)
    s = SolverDrake(m, config=DrakeParams(hessian_jacobi_shift=shift))
    with wp.Tape() as tape:
        s.step(x, y, u, None, h)
    tape.zero()
    tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
    test.assertEqual(s.last_gradient_status.numpy()[0], GradientStatus.REUSED)
    H = s.last_solve_result.hessian.numpy()[0, 0, 0]
    np.testing.assert_allclose(
        u.joint_f.grad.numpy(), [h / (H * (1.0 + shift))], rtol=3e-6
    )


def test_zero_effort_limit(test, device):
    for tendon in (False, True):
        if tendon:
            m, _ = tendon_model(device, {"effort": 0.0})
        else:
            m = fixtures.pendulum_pd(device=device).newton_model
            m.joint_effort_limit.zero_()
        m.gravity.zero_()
        solver = SolverDrake(m)
        u = m.control(requires_grad=True)
        target = u.drake.fixed_tendon_target_pos if tendon else u.joint_target_q
        x, y = m.state(requires_grad=True), m.state(requires_grad=True)
        with wp.Tape() as tape:
            solver.step(x, y, u, None, 0.01)
        tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
        np.testing.assert_array_equal(target.grad.numpy(), 0.0)
        if not tendon:
            A = solver.last_dynamics_result.dynamics_matrix_env.numpy()[0, 0, 0]
            np.testing.assert_allclose(
                u.joint_f.grad.numpy(), 0.01 / A, rtol=2e-6
            )


def test_zero_effort(test, device):
    m = fixtures.pendulum_pd(device=device).newton_model
    m.joint_target_ke.zero_()
    m.joint_target_kd.zero_()
    m.joint_target_ke.requires_grad = True
    s = SolverDrake(m)
    u = m.control(requires_grad=True)
    u.joint_target_q.fill_(0.6)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    with wp.Tape() as tape:
        s.step(x, y, u, None, 0.01)
    tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
    response = (
        0.01 / s.last_dynamics_result.dynamics_matrix_env.numpy()[0, 0, 0]
    )
    np.testing.assert_allclose(
        u.joint_act.grad.numpy(), [response], rtol=2.0e-6
    )
    np.testing.assert_allclose(
        m.joint_target_ke.grad.numpy(), [0.6 * response], rtol=2.0e-6
    )


def test_tendon(test, device):
    m, p = tendon_model(device, {"effort": float("inf")})
    s = SolverDrake(m)
    u = m.control(requires_grad=True)
    parameters = {
        "ke": m.drake.fixed_tendon_target_ke,
        "kd": m.drake.fixed_tendon_target_kd,
        "damping": m.drake.fixed_tendon_damping,
    }
    for a in parameters.values():
        a.requires_grad = True
    pos = u.drake.fixed_tendon_target_pos
    pos.requires_grad = True
    pos.fill_(0.4)
    vel = u.drake.fixed_tendon_target_vel
    vel.requires_grad = True
    vel.fill_(0.2)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    x.joint_q.assign([0.1, 0.3])
    with wp.Tape() as tape:
        s.step(x, y, u, None, 0.01)
    w = np.array([1.0, -0.6], dtype=np.float32)
    tape.backward(grads={y.joint_qd: wp.array(w, device=device)})
    plus = tendon_reference(p, 0.401, 0.2)[0]
    minus = tendon_reference(p, 0.399, 0.2)[0]
    np.testing.assert_allclose(
        pos.grad.numpy(), [w @ (plus - minus) / 0.002], rtol=3e-6
    )
    plus = tendon_reference(p, 0.4, 0.201)[0]
    minus = tendon_reference(p, 0.4, 0.199)[0]
    np.testing.assert_allclose(
        vel.grad.numpy(), [w @ (plus - minus) / 0.002], rtol=3e-6
    )
    for name, a in parameters.items():
        plus = tendon_reference(dict(p, **{name: p[name] + 0.0001}), 0.4, 0.2)
        minus = tendon_reference(dict(p, **{name: p[name] - 0.0001}), 0.4, 0.2)
        plus, minus = plus[0], minus[0]
        np.testing.assert_allclose(
            a.grad.numpy(), [w @ (plus - minus) / 0.0002], rtol=1e-5
        )


def test_quaternion(test, device):
    scene = fixtures.offset_com_body(device=device)
    m = scene.newton_model
    m.body_inertia.requires_grad = True
    m.body_com.requires_grad = True
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    x.joint_qd.assign(scene.newton_state.joint_qd)
    x.body_f.assign([[0.2, -0.3, 1.0, 0.01, 0.02, -0.01]])
    q = x.joint_q.numpy().copy()
    quat = q[3:7]
    raw = np.array([0.2, -0.4, 0.1, 0.3])
    tangent = raw - quat * (quat @ raw)
    d = np.zeros_like(q)
    d[3:7] = tangent
    s = SolverDrake(m)
    with wp.Tape() as tape:
        s.step(x, y, None, None, 0.005)
    # The origin position depends on the COM offset; the COM velocity does not.
    w = np.array([[0.3, 0.7, 0.2, 0.1, -0.2, 0.5]], dtype=np.float32)
    w_q = np.array([[0.4, -0.3, 0.5, 0, 0, 0, 0]], dtype=np.float32)
    tape.backward(
        grads={
            y.body_qd: wp.array(w, dtype=wp.spatial_vector, device=device),
            y.body_q: wp.array(w_q, dtype=wp.transform, device=device),
        }
    )

    def evaluate():
        s.reset_runtime_state()
        s.step(x, y, None, None, 0.005)
        return np.sum(w * y.body_qd.numpy(), dtype=float) + np.sum(
            w_q * y.body_q.numpy(), dtype=float
        )

    def normalize(q):
        q = q.copy()
        q[3:7] /= np.linalg.norm(q[3:7])
        return q

    for arr, direction, eps, project in [
        (x.joint_q, d, 0.002, normalize),
        (m.body_com, np.array([[0.1, -0.2, 0.1]]), 0.05, None),
        (m.body_inertia, np.eye(3)[None, :, :] * 0.00001, 0.01, None),
    ]:
        _check_direction(
            arr, direction, evaluate, eps, rtol=0.003, project=project
        )


@wp.kernel
def _mix(values: wp.array[float], result: wp.array[float]):
    a, b = values[0], values[1]
    result[0] = _combine_mu(a, b)
    result[1] = point_material_pair(a, b, 1.0, 1.0)[0]


def test_material_symmetry(test, device):
    for a, b in [(2.0, 2.0), (2.0, 3.0), (3.0, 2.0)]:
        z = wp.array([a, b], dtype=float, device=device, requires_grad=True)
        y = wp.zeros(2, device=device, requires_grad=True)
        with wp.Tape() as tape:
            wp.launch(_mix, 1, inputs=[z, y], device=device)
        for seed, scale in [([1.0, 0.0], 2), ([0.0, 1.0], 1)]:
            tape.zero()
            tape.backward(grads={y: wp.array(seed, dtype=float, device=device)})
            expected = scale * np.square([b, a]) / (a + b) ** 2
            np.testing.assert_allclose(z.grad.numpy(), expected, rtol=1e-6)


def test_materials(test, device):
    m = material_model(device)
    fields = [
        (m.shape_material_ke, 2.0),
        (m.drake.contact_dissipation, 0.01),
        (m.drake.friction_dynamic, 0.002),
    ]
    for a, _ in fields:
        a.requires_grad = True
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    x.joint_qd.assign([1.2, 0.0, 0.2, 0.0, 0.0, 0.0])
    c = fixtures.make_contacts(
        device, 1, [(0, 1, (0.0, 0.0, 0.0), (0.0, 0.0, -0.02), (0.0, 0.0, 1.0))]
    )
    s = SolverDrake(
        m, config=DrakeParams(use_shape_materials=True, max_rigid_contacts=1)
    )
    obs = s.observables(kinds={"contact_f"}, contacts=c, requires_grad=True)
    with wp.Tape() as tape:
        s.step(x, y, None, c, 0.005, observables=obs)
    w = np.array([[0.7, 0.3, 0.2, 0.0, 0.0, 0.0]], dtype=np.float32)
    tape.backward(
        grads={
            obs.contact_f: wp.array(w, dtype=wp.spatial_vector, device=device)
        }
    )

    def evaluate():
        s.reset_runtime_state()
        s.step(x, y, None, c, 0.005, observables=obs)
        return np.sum(obs.contact_f.numpy() * w, dtype=float)

    for a, eps in fields:
        _check_step_derivative(a, 0, evaluate, eps, rtol=0.003)


def test_limit_and_closure(test, device):
    for scene in [
        fixtures.pendulum_pd(device=device),
        fixtures.closed_boxes(device=device),
    ]:
        m = scene.newton_model
        x, y = m.state(requires_grad=True), m.state(requires_grad=True)
        z = x.joint_q.numpy().copy()
        index = 0 if len(z) == 1 else 7
        z[index] += 1.22 if len(z) == 1 else 0.0003
        x.joint_q.assign(z)
        s = SolverDrake(m)
        with wp.Tape() as tape:
            s.step(x, y, None, None, 0.01)
        w = np.arange(1, y.joint_qd.size + 1, dtype=np.float32)
        tape.backward(grads={y.joint_qd: wp.array(w, device=device)})
        test.assertGreaterEqual(s.last_gradient_status.numpy()[0], 0)

        def evaluate(s=s, w=w, x=x, y=y):
            s.reset_runtime_state()
            s.step(x, y, None, None, 0.01)
            return np.sum(w * y.joint_qd.numpy(), dtype=float)

        _check_step_derivative(x.joint_q, index, evaluate, 0.0001, rtol=0.004)


def test_reused_observation(test, device):
    """Only the final write to a shared sensor buffer belongs to this loss."""
    m = fixtures.pendulum_pd(device=device).newton_model
    m.body_mass.requires_grad = True
    states = [m.state(requires_grad=True) for _ in range(3)]
    u = [m.control(requires_grad=True) for _ in range(2)]
    u[0].joint_target_q.fill_(0.4)
    u[1].joint_target_q.fill_(0.1)
    s = SolverDrake(m)
    obs = s.observables(kinds={"body_parent_f"}, requires_grad=True)

    def run():
        s.reset_runtime_state()
        for i, control in enumerate(u):
            s.step(
                states[i], states[i + 1], control, None, 0.005, observables=obs
            )

    with wp.Tape() as tape:
        run()
    mass = m.body_mass.numpy().copy()
    target = u[0].joint_target_q.numpy().copy()
    weight = np.ones_like(obs.body_parent_f.numpy())
    reference = obs.body_parent_f.numpy().copy()
    m.body_mass.assign(1.5 * mass)
    u[0].joint_target_q.fill_(1.0)
    run()
    test.assertFalse(np.allclose(reference, obs.body_parent_f.numpy()))
    tape.backward(
        grads={
            obs.body_parent_f: wp.array(
                weight, dtype=wp.spatial_vector, device=device
            )
        }
    )
    m.body_mass.assign(mass)
    u[0].joint_target_q.assign(target)

    def evaluate():
        run()
        return np.sum(weight * obs.body_parent_f.numpy(), dtype=float)

    _check_step_derivative(u[0].joint_target_q, 0, evaluate, 0.001, rtol=0.002)


for case in [
    test_forced_mass,
    test_constraint_inputs,
    test_joint_geometry,
    test_global_parameters,
    test_time_step,
    test_anchor_history,
    test_recorded_restart,
    test_sliding_spring_parameters,
    test_rollout,
    test_repeated_articulation_pullback,
    test_interleaved_branching_pullbacks,
    test_force_observations,
    test_reused_observation,
    test_contact,
    test_patch_moment_arm,
    test_contact_force_mirror,
    test_failures,
    test_converged_to_precision,
    test_default_convergence,
    test_articulated_stationarity,
    test_refinement_and_saturation,
    test_tendon,
    test_zero_effort_limit,
    test_zero_effort,
    test_quaternion,
    test_material_symmetry,
    test_materials,
    test_limit_and_closure,
]:
    add_function_test(
        TestImplicitGradients,
        case.__name__,
        case,
        devices=get_test_devices(),
        check_output=False,
    )
