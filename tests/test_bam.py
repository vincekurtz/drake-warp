"""Implicit motor and gearbox regressions."""

import unittest

import newton
import numpy as np
import warp as wp

from drake_warp import BamActuator, DrakeParams, SolverDrake
from test_joint_external_force import ARM, DT, KIND, MASS, G, _pendulum
from unittest_utils import add_function_test, get_test_devices


class TestBam(unittest.TestCase):
    pass


def test_motor(test, device):
    model = _pendulum(drive=True, num_worlds=2, device=device)
    solver = SolverDrake(
        model,
        config=DrakeParams(
            bam=tuple(
                BamActuator(dof=i, time_constant=2 * DT, kv=1.0)
                for i in range(2)
            )
        ),
    )
    obs = solver.observables({KIND})
    x, y = model.state(), model.state()
    control = model.control()
    inertia = MASS * (ARM**2 + 0.04**2 / 6)
    load = -MASS * G * ARM
    q = v = z = 0.0
    for _ in range(3):
        solver.step(x, y, control, None, DT, observables=obs)
        v, z = np.linalg.solve(
            [[inertia + DT, -DT], [500 + DT * 50000, 3]],
            [inertia * v + DT * load, 2 * z - 50000 * q],
        )
        q += DT * v
        np.testing.assert_allclose(y.joint_qd.numpy(), v, atol=2e-6)
        np.testing.assert_allclose(solver.bam_motor_state.numpy(), z, atol=2e-4)
        np.testing.assert_allclose(
            obs.joint_external_f.numpy(), load, atol=2e-4
        )
        x, y = y, x
    solver.reset(
        x,
        world_mask=wp.array([True, False, False], dtype=wp.bool, device=device),
    )
    np.testing.assert_allclose(
        solver.bam_motor_state.numpy(), [0, z], atol=2e-4
    )


add_function_test(TestBam, "test_motor", test_motor, devices=get_test_devices())


def test_gearbox(test, device):
    """Both M6 branches, load history without observables, and replay."""
    model = _pendulum(drive=True, num_worlds=2, device=device)
    model.joint_target_ke.zero_()
    model.joint_target_kd.zero_()
    solver = SolverDrake(
        model,
        config=DrakeParams(
            bam=tuple(
                BamActuator(
                    dof=i,
                    kc=0.1,
                    kcs=0.2,
                    km=0.03,
                    ke=0.04,
                    kms=0.05,
                    kes=0.06,
                    kmq=0.07,
                    keq=0.08,
                    time_constant=DT,
                )
                for i in range(2)
            )
        ),
    )
    control = model.control()
    control.joint_act.assign(np.array([1.0, 4.0], dtype=np.float32))
    x, y = model.state(), model.state()
    x.joint_qd.fill_(-1.0)

    def step():
        solver.step(x, y, control, None, DT)

    solver.coupling_notify_iteration_restarts(True)
    step()
    first_velocity = y.joint_qd.numpy().copy()
    solver.coupling_notify_input_state_update(
        x, newton.StateFlags.JOINT_QD, iteration_restart=True, dt=DT
    )
    step()
    np.testing.assert_allclose(y.joint_qd.numpy(), first_velocity, atol=2e-6)
    solver.coupling_notify_iteration_restarts(False)
    solver.reset_runtime_state()
    if wp.get_device(device).is_cuda:
        with wp.ScopedCapture(device=device) as capture:
            step()

        def step():
            wp.capture_launch(capture.graph)

    inertia = MASS * (ARM**2 + 0.04**2 / 6)
    gravity = MASS * G * ARM
    for iteration in range(2):
        step()
        m = np.array([1.0, 4.0]) * (1 - 0.5 ** (iteration + 1))
        load = gravity * iteration
        quadratic = np.where(m > load, 0.08 * load**2, 0.07 * m**2)
        budget = (
            0.1
            + 0.03 * m
            + 0.04 * load
            + np.exp(-1) * (0.2 + 0.05 * m + 0.06 * load + quadratic)
        )
        # Sliding at negative velocity, so the gearbox adds positive effort.
        expected = -1 + DT * (m - gravity + budget) / inertia
        np.testing.assert_allclose(y.joint_qd.numpy(), expected, atol=2e-6)


add_function_test(
    TestBam, "test_gearbox", test_gearbox, devices=get_test_devices()
)


def test_mixed(test, device):
    """Saturated motor in stiction beside a regular PD drive."""
    model = _pendulum(drive=True, num_worlds=2, device=device)
    model.joint_effort_limit.fill_(1.0)
    with test.assertRaises(ValueError):
        SolverDrake(model, config=DrakeParams(bam=(BamActuator(dof=2),)))
    with test.assertRaises(ValueError):
        BamActuator(dof=0, velocity_scale=0.0)
    solver = SolverDrake(
        model,
        config=DrakeParams(
            bam=(BamActuator(dof=0, kc=10.0, time_constant=DT),)
        ),
    )
    x, y = model.state(), model.state()
    control = model.control()
    control.joint_act.fill_(5.0)
    solver.step(x, y, control, None, DT)
    inertia = MASS * (ARM**2 + 0.04**2 / 6)
    free = DT * (1.0 - MASS * G * ARM) / inertia
    stuck = free / (1 + 1 / DrakeParams().joint_friction_sigma)
    np.testing.assert_allclose(y.joint_qd.numpy(), [stuck, free], atol=2e-6)
    np.testing.assert_allclose(
        solver.bam_motor_state.numpy(), [(5.0 - 750 * stuck) / 2, 0], atol=2e-4
    )


add_function_test(TestBam, "test_mixed", test_mixed, devices=get_test_devices())
