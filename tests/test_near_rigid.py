"""Independent scalar checks of near-rigid compliance and position bias."""

import unittest

import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, SolverDrake
from drake_warp.constraints.dof.base import DofBuildContext, DofConstraintSet
from drake_warp.constraints.dof.couplers import MimicCoupler
from drake_warp.constraints.dof.limits import JointLimit
from drake_warp.constraints.regularization import near_rigid_parameters
from drake_warp.intake.maps import Layout, dof_index_maps
from drake_warp.intake.mimic import mimic_index_maps
from unittest_utils import add_function_test, get_test_devices


@wp.kernel
def _parameters(h: float, beta: float, output: wp.array[wp.vec2]):
    output[0] = near_rigid_parameters(h, beta)


def reference(h, beta):
    """Float64 `(τ_d, R/w)` from the ICF near-rigid formulas.

    τ_d = β h_e/π and R/w = β² h_e² / (4π² h (h + τ_d)) with h_e = max(h, 10⁻⁴
    s); see `drake_warp/constraints/__init__.py`.
    """
    h_eff = max(h, 1e-4)
    tau_d = beta * h_eff / np.pi
    stiffness_scale = 4 * np.pi**2 / (beta * h_eff) ** 2
    return tau_d, 1 / (stiffness_scale * h * (h + tau_d))


class TestNearRigid(unittest.TestCase):
    pass


def test_parameters(test, device):
    output = wp.empty(1, dtype=wp.vec2, device=device)
    for h in (0.01, 1e-4, 1e-6):
        for beta in (0.01, 0.1, 1.0):
            wp.launch(_parameters, 1, [h, beta, output], device=device)
            np.testing.assert_allclose(
                output.numpy()[0], reference(h, beta), rtol=3e-7
            )


def test_dof_rows(test, device):
    model = fixtures.mimic_gripper(device=device).newton_model
    model.joint_limit_ke.fill_(1.0)
    model.joint_limit_lower.fill_(-0.1)
    model.joint_limit_upper.fill_(0.1)
    model.joint_q.assign(np.array([0.02, 0.05], dtype=np.float32))
    layout = Layout.of(model)
    maps = dof_index_maps(model, model.device)
    limits = JointLimit(model, maps.limit_supported)
    couplers = MimicCoupler(model, mimic_index_maps(model, layout))
    constraints = DofConstraintSet([limits, couplers], layout)
    kernel = constraints.build_kernel
    ctx = DofBuildContext()
    ctx.dof_per_env = 2
    ctx.dof_coord_index = maps.dof_coord_index
    ctx.dof_kinematic = wp.zeros(2, dtype=int, device=device)
    ctx.limit_supported = maps.limit_supported
    ctx.joint_q = model.joint_q
    ctx.a_inv_diag = wp.array([[2.0, 3.0]], dtype=float, device=device)
    for name in (
        "joint_limit_ke",
        "joint_limit_lower",
        "joint_limit_upper",
        "joint_velocity_limit",
        "joint_mimic_joint",
        "joint_mimic_coeffs",
    ):
        setattr(ctx, name, getattr(model, name))
    for h in (0.01, 1e-4, 1e-6):
        for beta in (0.01, 0.1, 1.0):
            ctx.dt.constant, ctx.beta.constant = h, beta
            constraints.build(ctx)
            test.assertIs(constraints.build_kernel, kernel)
            tau_d, r_scale = reference(h, beta)
            np.testing.assert_allclose(
                limits.data.Rinv.numpy()[0],
                1 / (r_scale * np.array([2.0, 3.0])),
                rtol=4e-7,
            )
            q = model.joint_q.numpy()
            np.testing.assert_allclose(
                limits.data.vhat_lower.numpy()[0],
                (-0.1 - q) / (h + tau_d),
                rtol=4e-7,
            )
            np.testing.assert_allclose(
                limits.data.vhat_upper.numpy()[0],
                (q - 0.1) / (h + tau_d),
                rtol=4e-7,
            )
            np.testing.assert_allclose(
                couplers.data.Rinv.numpy(), 1 / (r_scale * 5), rtol=4e-7
            )
            np.testing.assert_allclose(
                couplers.data.vhat.numpy(), -0.03 / (h + tau_d), rtol=4e-7
            )


def test_holonomic_rows(test, device):
    families = (
        ("fixed", "weld"),
        ("revolute", "hinge"),
        ("ball", "ball"),
        ("universal", "universal"),
        ("distance", "distance"),
    )
    for closure, family in families:
        scene = fixtures.closed_boxes(
            device=device, closure=closure, limits=(0.3, 0.5)
        )
        model = scene.newton_model
        if family != "distance":
            anchors = model.joint_X_p.numpy()
            anchors[-1, 0] -= 0.03
            model.joint_X_p.assign(anchors)
        solver = SolverDrake(model)
        pairs = solver.body_pair_constraints
        member = pairs[family]
        w = np.sum(1 / model.body_mass.numpy().astype(np.float64))
        for h in (0.01, 1e-4, 1e-6):
            for beta in (0.01, 0.1, 1.0):
                member.config = DrakeParams(beta=beta)
                fixtures.compute_patches(pairs, model.state(), None, dt=h)
                tau_d, r_scale = reference(h, beta)
                np.testing.assert_allclose(
                    member.data.Rinv.numpy(), 1 / (r_scale * w), rtol=5e-7
                )
                if family == "distance":
                    np.testing.assert_allclose(
                        member.data.vhat_lower.numpy(),
                        -0.1 / (h + tau_d),
                        rtol=1e-6,
                    )
                    np.testing.assert_allclose(
                        member.data.vhat_upper.numpy(),
                        -0.1 / (h + tau_d),
                        rtol=1e-6,
                    )
                else:
                    vhat = member.data.vhat.numpy()[0, 0]
                    np.testing.assert_allclose(
                        vhat[:3], [-0.03 / (h + tau_d), 0, 0], rtol=2e-6
                    )
                if family in ("hinge", "universal"):
                    inertia = model.body_inertia.numpy().astype(np.float64)
                    w_ang = np.sum(3 / np.trace(inertia, axis1=1, axis2=2))
                    np.testing.assert_allclose(
                        member.data.Rinv_ang.numpy(),
                        1 / (r_scale * w_ang),
                        rtol=5e-7,
                    )


for function in (test_parameters, test_dof_rows, test_holonomic_rows):
    add_function_test(
        TestNearRigid,
        function.__name__,
        function,
        devices=get_test_devices(),
        check_output=False,
    )
