"""Keep cached DOF payload gates live after model notifications."""

import copy
import itertools
import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.constraints.dof.base import DofBuildContext, DofConstraintSet
from drake_warp.constraints.dof.drives import JointDrive
from drake_warp.constraints.dof.limits import JointLimit
from drake_warp.intake.maps import Layout, dof_index_maps
from unittest_utils import add_function_test, get_test_devices


class TestLiveDofGates(unittest.TestCase):
    def test_cached_payload_updates(self):
        """Activate and deactivate rows through an unchanged kernel payload."""
        model = fixtures.pendulum_pd(device="cpu").newton_model
        model.joint_target_ke.zero_()
        model.joint_target_kd.zero_()
        model.joint_limit_ke.zero_()
        model.joint_velocity_limit.fill_(1.0e6)
        layout = Layout.of(model)
        maps = dof_index_maps(model, model.device)
        drives = JointDrive(model)
        limits = JointLimit(model, maps.limit_supported)
        constraints = DofConstraintSet([drives, limits], layout)
        ctx = DofBuildContext()
        ctx.dof_per_env = 1
        ctx.dt.constant = 0.005
        ctx.beta.constant = 0.1
        ctx.targets_present = 1
        ctx.mode_none = 0
        ctx.dof_coord_index = maps.dof_coord_index
        ctx.limit_supported = maps.limit_supported
        ctx.dof_kinematic = wp.zeros(1, dtype=int, device="cpu")
        ctx.joint_q = model.joint_q
        ctx.a_inv_diag = wp.ones((1, 1), dtype=float, device="cpu")
        ctx.joint_target_q = model.joint_target_q
        ctx.joint_target_vel = model.joint_target_qd
        ctx.joint_act = model.joint_act
        for name in (
            "joint_target_mode",
            "joint_target_ke",
            "joint_target_kd",
            "joint_effort_limit",
            "joint_limit_lower",
            "joint_limit_upper",
            "joint_limit_ke",
            "joint_velocity_limit",
        ):
            setattr(ctx, name, getattr(model, name))
        constraints.build(ctx)
        # This struct has the same scalar-by-value semantics as captured launch
        # arguments. Retain it while notifications update the constraint owners.
        payload = constraints.Payload()
        payload.drives = copy.copy(drives.data)
        payload.limits = copy.copy(limits.data)
        # Unrecorded steps fuse clearing and building; recorded steps split
        # them. Both must clear a row deactivated since the last build.
        split = (constraints.clear_kernel, constraints.build_kernel)
        fused = (constraints.clear_build_kernel,)
        for active, kernels in itertools.product(
            (True, False, True), (split, fused)
        ):
            model.joint_target_ke.fill_(10.0 if active else 0.0)
            model.joint_limit_ke.fill_(10.0 if active else 0.0)
            model.joint_limit_lower.fill_(-0.1)
            model.joint_limit_upper.fill_(0.1)
            model.joint_velocity_limit.fill_(1.0 if active else 1.0e6)
            drives.refresh_gates()
            limits.refresh_gates()
            for kernel in kernels:
                wp.launch(kernel, (1, 1), inputs=[ctx, payload], device="cpu")
            # A zero-gain drive row stays active with zero coefficients.
            self.assertEqual(drives.data.K.numpy()[0, 0] > 0.0, active)
            self.assertEqual(
                int(limits.data.lower_active.numpy()[0, 0]), int(active)
            )
            self.assertEqual(
                int(limits.data.upper_active.numpy()[0, 0]), int(active)
            )


def test_graph_replay_matches_eager(test, device):
    """Apply live gains, both limit types, and joint friction during replay."""
    for kind in (
        "drive",
        "damping",
        "mode",
        "position",
        "velocity",
        "friction",
    ):
        for initially_active in (False, True):
            scene = fixtures.pendulum_pd(device=device)
            model = scene.newton_model
            model.gravity.zero_()
            model.joint_target_ke.zero_()
            model.joint_target_kd.zero_()
            model.joint_limit_ke.zero_()
            model.joint_velocity_limit.fill_(1.0e6)
            model.joint_limit_lower.fill_(-0.1)
            model.joint_limit_upper.fill_(0.1)
            control = model.control()
            control.joint_target_q.fill_(0.6)
            state, output = model.state(), model.state()
            state.joint_q.fill_(0.3)
            state.joint_qd.fill_(2.0)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

            def set_active(active, *, kind=kind, model=model):
                if kind == "drive":
                    model.joint_target_ke.fill_(100.0 if active else 0.0)
                elif kind == "damping":
                    model.joint_target_kd.fill_(10.0 if active else 0.0)
                elif kind == "mode":
                    model.joint_target_ke.fill_(100.0)
                    model.joint_target_mode.fill_(
                        int(newton.JointTargetMode.POSITION) if active else 0
                    )
                elif kind == "position":
                    model.joint_limit_ke.fill_(100.0 if active else 0.0)
                elif kind == "friction":
                    model.joint_friction.fill_(0.05 if active else 0.0)
                else:
                    model.joint_velocity_limit.fill_(0.1 if active else 1.0e6)

            set_active(initially_active)
            solver = SolverDrake(
                model, config=SolverDrake.Config(max_rigid_contacts=8)
            )
            solver.step(state, output, control, None, 0.005)
            solver.reset_runtime_state()
            with wp.ScopedCapture(device=device) as capture:
                solver.step(state, output, control, None, 0.005)
            for active in (not initially_active, initially_active):
                set_active(active)
                solver.notify_model_changed(
                    newton.ModelFlags.JOINT_DOF_PROPERTIES
                )
                solver.reset_runtime_state()
                wp.capture_launch(capture.graph)
                actual = output.joint_qd.numpy().copy()
                solver.reset_runtime_state()
                solver.step(state, output, control, None, 0.005)
                np.testing.assert_allclose(
                    actual, output.joint_qd.numpy(), rtol=1.0e-5, atol=1.0e-6
                )


add_function_test(
    TestLiveDofGates,
    "test_graph_replay_matches_eager",
    test_graph_replay_matches_eager,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()
