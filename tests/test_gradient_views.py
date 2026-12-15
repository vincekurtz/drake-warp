"""Storage and layout of differentiable state and control views."""

import unittest

import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from unittest_utils import add_function_test, get_test_devices


class TestGradientViews(unittest.TestCase):
    pass


def test_shared_control(test, device):
    m = fixtures.pendulum_pd(device=device).newton_model
    m.gravity.zero_()
    solver = SolverDrake(m)
    u = m.control(requires_grad=True)
    a = u.joint_f
    u.joint_act = a.reshape(a.shape)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    with wp.Tape() as tape:
        solver.step(x, y, u, None, 0.01)
    tape.backward(grads={y.joint_qd: wp.ones_like(y.joint_qd)})
    samples = []
    for sign in (-1, 1):
        a.fill_(sign * 0.01)
        solver.reset_runtime_state()
        solver.step(x, y, u, None, 0.01)
        samples.append(y.joint_qd.numpy().copy())
    np.testing.assert_allclose(
        a.grad.numpy(), (samples[1] - samples[0]) / 0.02, rtol=2e-5
    )


def test_strided_wrench(test, device):
    m = fixtures.parent_force_two_link(device=device)
    solver = SolverDrake(m)
    x, y = m.state(requires_grad=True), m.state(requires_grad=True)
    backing = wp.zeros(
        2 * m.body_count,
        dtype=wp.spatial_vector,
        device=device,
        requires_grad=True,
    )
    x.body_f = backing[::2]
    with wp.Tape() as tape:
        solver.step(x, y, None, None, 0.01)
    tape.backward(grads={y.body_f: wp.ones_like(y.body_f)})
    np.testing.assert_array_equal(backing.grad.numpy()[::2], 1.0)
    np.testing.assert_array_equal(backing.grad.numpy()[1::2], 0.0)


for case in [test_shared_control, test_strided_wrench]:
    add_function_test(
        TestGradientViews,
        case.__name__,
        case,
        devices=get_test_devices(),
        check_output=False,
    )
