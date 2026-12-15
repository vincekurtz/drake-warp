"""Joint dry friction: the regularized Coulomb law on one scalar DOF.

The scalar law is checked in isolation against the closed forms in
`constraints/dof/friction.py`: friction bound τ_c, impulse bound γ_max = h τ_c,
regularization R = σ/A, and the stiction/sliding transition at |v_c| = R γ_max
(`LAW_VS` below). Solver tests compare stepped velocities with an independent
float64 minimizer of the one-DOF objective

    ℓ(v) = ½ A v² - r v + ℓ_c(v),   r = I v_n + h τ_a,   A = I + h·damping,

where I is the joint inertia including armature and τ_a the applied joint force,
and with the analytic spin-down, breakaway and steady-creep velocities.
"""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams, SolverDrake
from drake_warp.constraints.dof.base import DofBuildContext, DofConstraintSet
from drake_warp.constraints.dof.friction import JointFriction
from drake_warp.intake.maps import Layout, friction_supported_dofs
from drake_warp.intake.support import check_supported_drive_parameters
from unittest_utils import add_function_test, get_test_devices

SIGMA = DrakeParams().joint_friction_sigma
GRAVITY = 9.81


def _scalar_step(inertia, v0, tau_a, tau_c, h, *, damping=0.0, sigma=SIGMA):
    """Return the float64 minimizer of the one-DOF friction objective.

    The stationarity condition is A v - r = γ(v). It is solved in the stiction
    branch first, then in the sliding branch, whose impulse is γ = -sign(r) h
    τ_c.
    """
    a = inertia + h * damping
    r = inertia * v0 + h * tau_a
    if tau_c == 0.0:
        return r / a
    regularization = sigma / a
    gamma_max = h * tau_c
    v = r / (a + 1.0 / regularization)
    if abs(v) / regularization <= gamma_max:
        return v
    return (r - np.sign(r) * gamma_max) / a


def _free_hinge(device):
    """The PD pendulum hinge with gravity, limits, and drives removed."""
    model = fixtures.pendulum_pd(device=device).newton_model
    model.gravity.zero_()
    model.joint_limit_ke.zero_()
    model.joint_limit_kd.zero_()
    model.joint_target_mode.fill_(int(newton.JointTargetMode.NONE))
    model.joint_target_ke.zero_()
    model.joint_target_kd.zero_()
    return model


def _hinge_inertia(model) -> float:
    """Rotational inertia [kg*m²] about the hinge's x axis, with armature.

    The arm's COM is 0.25 m from the joint.
    """
    return (
        float(model.body_inertia.numpy()[-1, 0, 0])
        + float(model.body_mass.numpy()[-1]) * 0.25**2
        + float(model.joint_armature.numpy()[0])
    )


def _set_state(model, state, joint_qd):
    state.joint_qd.assign(np.asarray(joint_qd, dtype=np.float32))
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)


# --- Host validation and support ---------------------------------------------


class TestJointFriction(unittest.TestCase):
    def test_friction_must_be_finite_and_nonnegative(self):
        model = fixtures.pendulum_pd(device="cpu").newton_model
        for value in (-1.0, np.inf, np.nan):
            with self.subTest(value=value):
                model.joint_friction.fill_(value)
                with self.assertRaisesRegex(ValueError, "joint_friction"):
                    check_supported_drive_parameters(model)
        model.joint_friction.fill_(0.5)
        check_supported_drive_parameters(model)

    def test_sigma_must_be_positive(self):
        for value in (0.0, -1.0e-3, np.inf):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "joint_friction_sigma"):
                    DrakeParams(joint_friction_sigma=value)

    def test_supported_dofs(self):
        """Scalar tree axes carry friction; spatial and loop DOFs do not."""
        cases = (
            # REVOLUTE, then a D6 with two angular axes.
            (fixtures.d6_pendulums(device="cpu").newton_model, [1, 1, 1]),
            # FREE base (DOFs 0-5), then a REVOLUTE hinge.
            (
                fixtures.floating_base_pd(device="cpu").newton_model,
                [0] * 6 + [1],
            ),
            (fixtures.ball_joint_model(device="cpu"), [0, 0, 0]),
            # Two FREE bodies and a REVOLUTE loop closure (DOF 12).
            (
                fixtures.loop_closure_model(closure="revolute", device="cpu"),
                [0] * 13,
            ),
        )
        for model, expected in cases:
            np.testing.assert_array_equal(
                friction_supported_dofs(model), expected
            )

    def test_unsupported_dofs_reject_nonzero_friction(self):
        for model in (
            fixtures.ball_joint_model(device="cpu"),
            fixtures.distance_joint_model(device="cpu"),
            fixtures.loop_closure_model(closure="revolute", device="cpu"),
        ):
            supported = friction_supported_dofs(model)
            for dof in np.flatnonzero(supported == 0):
                friction = np.zeros(model.joint_dof_count, dtype=np.float32)
                friction[dof] = 0.1
                model.joint_friction.assign(friction)
                with self.assertRaisesRegex(
                    NotImplementedError, rf"DOFs \[{dof}\]"
                ):
                    check_supported_drive_parameters(model)
            model.joint_friction.zero_()
            check_supported_drive_parameters(model)

    def test_member_absent_without_supported_dofs(self):
        """A model with no scalar joint axis compiles no friction code."""
        model = fixtures.free_cube(device="cpu").newton_model
        self.assertEqual(JointFriction(model).rows(), 0)
        hinge = fixtures.pendulum_pd(device="cpu").newton_model
        self.assertEqual(JointFriction(hinge).rows(), 1)


# --- The scalar law, built and evaluated through the generated functions -----

# A_ii [kg*m²], sigma [-], h [s], tau_c [N*m]. R = sigma/A_ii = 0.25,
# gamma_max = h*tau_c = 5e-3, and the stiction velocity R*gamma_max = 1.25e-3.
LAW_A = 0.04
LAW_SIGMA = 1.0e-2
LAW_DT = 2.0e-3
LAW_TAU = 2.5
LAW_R = LAW_SIGMA / LAW_A
LAW_GAMMA_MAX = LAW_DT * LAW_TAU
LAW_VS = LAW_R * LAW_GAMMA_MAX


class _ScalarLaw:
    """One friction row on the CPU pendulum, built through the fused kernel."""

    def __init__(self, *, tau_c=LAW_TAU, kinematic=0):
        model = fixtures.pendulum_pd(device="cpu").newton_model
        model.joint_friction.fill_(tau_c)
        self.friction = JointFriction(model)
        self.constraints = DofConstraintSet([self.friction], Layout.of(model))
        ctx = DofBuildContext()
        ctx.dof_per_env = 1
        ctx.dt.constant = LAW_DT
        ctx.joint_friction_sigma.constant = LAW_SIGMA
        ctx.dof_kinematic = wp.array([kinematic], dtype=int, device="cpu")
        ctx.a_inv_diag = wp.full(
            (1, 1), 1.0 / LAW_A, dtype=wp.float32, device="cpu"
        )
        ctx.joint_friction = model.joint_friction
        self.constraints.build(ctx)

        Payload = self.constraints.Payload
        terms = self.constraints.terms

        @wp.kernel(module="unique")
        def evaluate(
            cs: Payload,
            vc: wp.array[wp.float32],
            out: wp.array[wp.vec3],
        ):
            k = wp.tid()
            out[k] = terms(cs, 0, 0, vc[k], wp.float32(LAW_DT))

        self._evaluate = evaluate

    def __call__(self, vc):
        """Return float64 `(γ, G, ℓ)` arrays at each `vc`."""
        vc = wp.array(np.asarray(vc, dtype=np.float32), device="cpu")
        out = wp.zeros(vc.shape[0], dtype=wp.vec3, device="cpu")
        wp.launch(
            self._evaluate,
            vc.shape[0],
            inputs=[self.constraints.payload, vc, out],
            device="cpu",
        )
        values = out.numpy().astype(np.float64)
        return values[:, 0], values[:, 1], values[:, 2]


def _vc32(values):
    """Velocities as evaluated in float32, for the float64 references."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


class TestJointFrictionLaw(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.law = _ScalarLaw()

    def test_build_sets_regularization_and_bound(self):
        data = self.law.friction.data
        np.testing.assert_allclose(data.Rinv.numpy()[0, 0], 1.0 / LAW_R, 1e-6)
        np.testing.assert_allclose(
            data.gamma_max.numpy()[0, 0], LAW_GAMMA_MAX, 1e-6
        )

    def test_stiction_regime(self):
        vc = _vc32([-0.7 * LAW_VS, 0.0, 0.3 * LAW_VS])
        gamma, G, cost = self.law(vc)
        np.testing.assert_allclose(cost, vc**2 / (2.0 * LAW_R), rtol=1e-6)
        np.testing.assert_allclose(gamma, -vc / LAW_R, rtol=1e-6)
        np.testing.assert_allclose(G, 1.0 / LAW_R, rtol=1e-6)
        self.assertTrue(np.all(np.abs(gamma) < LAW_GAMMA_MAX))

    def test_sliding_regime(self):
        vc = _vc32([-3.5 * LAW_VS, 1.2 * LAW_VS, 100.0 * LAW_VS])
        gamma, G, cost = self.law(vc)
        np.testing.assert_allclose(
            cost,
            LAW_GAMMA_MAX * np.abs(vc) - 0.5 * LAW_R * LAW_GAMMA_MAX**2,
            rtol=1e-6,
        )
        np.testing.assert_allclose(
            gamma, -np.sign(vc) * LAW_GAMMA_MAX, rtol=1e-6
        )
        np.testing.assert_array_equal(G, 0.0)

    def test_continuity_at_transition(self):
        """ℓ and γ are continuous at |v_c| = R γ_max; G jumps to zero."""
        delta = 1.0e-3 * LAW_VS
        for sign in (-1.0, 1.0):
            vc = _vc32(
                [
                    sign * (LAW_VS - delta),
                    sign * LAW_VS,
                    sign * (LAW_VS + delta),
                ]
            )
            gamma, G, cost = self.law(vc)
            # |dl/dvc| = gamma_max at the transition.
            np.testing.assert_allclose(
                cost[2] - cost[0],
                LAW_GAMMA_MAX * (abs(vc[2]) - abs(vc[0])),
                rtol=1e-3,
            )
            np.testing.assert_allclose(
                gamma, -sign * LAW_GAMMA_MAX, rtol=2.0 * delta / LAW_VS
            )
            # The transition itself takes the stiction branch.
            np.testing.assert_allclose(G[:2], 1.0 / LAW_R, rtol=1e-6)
            self.assertEqual(G[2], 0.0)

    def test_maximum_dissipation(self):
        """The impulse opposes the velocity and never exceeds its bound."""
        vc = _vc32(np.linspace(-5.0 * LAW_VS, 5.0 * LAW_VS, 41))
        gamma, _G, cost = self.law(vc)
        self.assertTrue(np.all(gamma * vc <= 0.0))
        self.assertTrue(np.all(np.abs(gamma) <= LAW_GAMMA_MAX * (1 + 1e-6)))
        self.assertTrue(np.all(cost >= 0.0))

    def test_derivatives_match_finite_differences(self):
        """γ = -dℓ/dv_c and G = d²ℓ/dv_c² away from the transition."""
        delta = 1.0e-2 * LAW_VS
        for v in (-3.0 * LAW_VS, -0.5 * LAW_VS, 0.4 * LAW_VS, 2.0 * LAW_VS):
            vc = _vc32([v - delta, v, v + delta])
            gamma, G, cost = self.law(vc)
            step = vc[2] - vc[0]
            np.testing.assert_allclose(
                -(cost[2] - cost[0]) / step, gamma[1], rtol=1e-3
            )
            np.testing.assert_allclose(
                -(gamma[2] - gamma[0]) / step, G[1], rtol=1e-3, atol=1e-6
            )

    def test_inactive_rows_contribute_nothing(self):
        for law in (_ScalarLaw(tau_c=0.0), _ScalarLaw(kinematic=1)):
            data = law.friction.data
            self.assertEqual(data.Rinv.numpy()[0, 0], 0.0)
            gamma, G, cost = law(_vc32([-1.0, 0.0, 1.0]))
            for values in (gamma, G, cost):
                np.testing.assert_array_equal(values, 0.0)


# --- Solver steps (CUDA) -------------------------------------------------------


def test_one_step_matches_scalar_minimizer(test, device):
    """One step of a loaded hinge, eagerly and through a captured graph.

    Covers held stiction, breakaway, sliding deceleration, stopping within a
    step, an opposing load, combined viscous damping, and zero friction. The
    graph is captured with friction off; notification enables it in place.
    """
    model = _free_hinge(device)
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    control = model.control()
    h = 0.01
    inertia = _hinge_inertia(model)
    _set_state(model, state, [0.0])
    solver.step(state, output, control, None, h)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state, output, control, None, h)

    # (v0 [rad/s], applied tau_a [N*m], tau_c [N*m], damping [N*m*s/rad])
    cases = (
        (0.0, 0.1, 0.3, 0.0),
        (0.0, 1.0, 0.3, 0.0),
        (2.0, 0.0, 0.3, 0.0),
        (0.01, 0.0, 0.3, 0.0),
        (-1.0, 0.2, 0.3, 0.0),
        (2.0, 0.0, 0.3, 0.5),
        (0.0, 0.1, 0.0, 0.0),
    )
    for captured in (False, True):
        for v0, tau_a, tau_c, damping in cases:
            model.joint_friction.fill_(tau_c)
            model.joint_damping.fill_(damping)
            solver.notify_model_changed(
                newton.ModelFlags.JOINT_DOF_FORCE_PROPERTIES
            )
            _set_state(model, state, [v0])
            control.joint_f.fill_(tau_a)
            if captured:
                wp.capture_launch(capture.graph)
            else:
                solver.step(state, output, control, None, h)
            expected = _scalar_step(
                inertia, v0, tau_a, tau_c, h, damping=damping
            )
            np.testing.assert_allclose(
                output.joint_qd.numpy()[0],
                expected,
                rtol=1e-4,
                atol=1e-7,
                err_msg=f"captured={captured}, case={(v0, tau_a, tau_c)}",
            )


def test_hinge_spins_down_and_holds(test, device):
    """A spinning hinge decelerates at τ_c/I, stops, and stays stopped."""
    model = _free_hinge(device)
    tau_c, v0, h = 0.3, 2.0, 0.005
    model.joint_friction.fill_(tau_c)
    solver = SolverDrake(model)
    inertia = _hinge_inertia(model)
    state, output = model.state(), model.state()
    control = model.control()
    _set_state(model, state, [v0])
    q0 = float(state.joint_q.numpy()[0])

    expected_v, expected_q = v0, q0
    stop_step = int(np.ceil(inertia * v0 / (h * tau_c)))
    for step in range(stop_step + 40):
        solver.step(state, output, control, None, h)
        state, output = output, state
        expected_v = _scalar_step(inertia, expected_v, 0.0, tau_c, h)
        expected_q += h * expected_v
        v = float(state.joint_qd.numpy()[0])
        np.testing.assert_allclose(v, expected_v, rtol=1e-4, atol=1e-6)
        if step < stop_step - 1:
            # Sliding: exactly tau_c/I of deceleration per unit time.
            np.testing.assert_allclose(
                v, v0 - (step + 1) * h * tau_c / inertia, rtol=1e-4, atol=1e-5
            )
    # Stopped: the residual creep is below the stiction bound.
    test.assertLessEqual(abs(v), SIGMA * h * tau_c / inertia)
    np.testing.assert_allclose(
        float(state.joint_q.numpy()[0]), expected_q, rtol=1e-4
    )


def test_sustained_load_creep_and_breakaway(test, device):
    """Below the bound the hinge creeps at σ h τ_a / A; above it slides.

    The creep velocity is the fixed point of A v = A v + h τ_a + γ with γ = -v/R
    and R = σ/A.
    """
    model = _free_hinge(device)
    tau_c, h = 0.3, 0.005
    model.joint_friction.fill_(tau_c)
    solver = SolverDrake(model)
    inertia = _hinge_inertia(model)
    control = model.control()
    for ratio in (0.5, -0.9, 1.5):
        tau_a = ratio * tau_c
        state, output = model.state(), model.state()
        _set_state(model, state, [0.0])
        solver.reset(state)
        control.joint_f.fill_(tau_a)
        steps = 20
        for _ in range(steps):
            solver.step(state, output, control, None, h)
            state, output = output, state
        v = float(state.joint_qd.numpy()[0])
        if abs(ratio) < 1.0:
            np.testing.assert_allclose(
                v, SIGMA * h * tau_a / inertia, rtol=1e-3
            )
        else:
            np.testing.assert_allclose(
                v, steps * h * (tau_a - tau_c) / inertia, rtol=1e-4
            )


def test_prismatic_slider_per_world_friction(test, device):
    """A vertical slider in three worlds: frictionless, sliding, and held.

    Friction is a force [N] here. World 1 has τ_c = m g / 2, so it falls at g/2.
    World 2 has τ_c = 2 m g; from rest it reaches its steady creep velocity σ h
    g within a step and drifts by about σ h g t.
    """
    mass, h, steps = 2.0, 0.005, 100
    scene = fixtures.vertical_slider(mass=mass, num_worlds=3, device=device)
    model = scene.newton_model
    weight = mass * GRAVITY
    model.joint_friction.assign(
        np.array([0.0, 0.5 * weight, 2.0 * weight], dtype=np.float32)
    )
    solver = SolverDrake(model)
    state, output = model.state(), model.state()
    control = model.control()
    q0 = state.joint_q.numpy().copy()
    for _ in range(steps):
        solver.step(state, output, control, None, h)
        state, output = output, state
    v = state.joint_qd.numpy()
    t = steps * h
    np.testing.assert_allclose(v[0], -GRAVITY * t, rtol=1e-4)
    np.testing.assert_allclose(v[1], -0.5 * GRAVITY * t, rtol=1e-4)
    np.testing.assert_allclose(v[2], -SIGMA * h * GRAVITY, rtol=1e-3)
    np.testing.assert_allclose(
        state.joint_q.numpy()[2] - q0[2], -t * SIGMA * h * GRAVITY, rtol=1e-2
    )


def test_d6_axes_match_revolute(test, device):
    """Friction on D6 axes matches the identical revolute pendulum.

    DOF 0 is a revolute and DOFs 1-2 a two-axis D6. Each body has the same
    isotropic inertia about a joint at its COM, so the three axes decouple and
    each decelerates at τ_c/I independently.
    """
    scene = fixtures.d6_pendulums(device=device)
    model = scene.newton_model
    model.joint_limit_ke.zero_()
    model.joint_limit_kd.zero_()
    tau_c, h, steps = 0.02, 0.005, 50
    model.joint_friction.fill_(tau_c)
    solver = SolverDrake(model)
    # The authored inertia plus the sphere shape's; both are isotropic.
    body_inertia = model.body_inertia.numpy()
    np.testing.assert_allclose(body_inertia[1], body_inertia[0])
    inertia = body_inertia[0, 2, 2] + model.joint_armature.numpy()
    v0 = np.array([2.0, 2.0, -1.5])
    state, output = model.state(), model.state()
    control = model.control()
    _set_state(model, state, v0)
    for _ in range(steps):
        solver.step(state, output, control, None, h)
        state, output = output, state
    v = state.joint_qd.numpy()
    expected = v0 - np.sign(v0) * steps * h * tau_c / inertia
    np.testing.assert_allclose(v, expected, rtol=1e-4)
    np.testing.assert_allclose(v[1], v[0], rtol=1e-5)


def test_kinematic_dof_ignores_friction(test, device):
    """A prescribed DOF keeps its velocity and builds no friction row."""
    speed = 0.25
    scene = fixtures.kinematic_slider(speed=speed, device=device)
    model = scene.newton_model
    friction = np.zeros(model.joint_dof_count, dtype=np.float32)
    friction[0] = 100.0
    model.joint_friction.assign(friction)
    solver = SolverDrake(model, config=DrakeParams(max_rigid_contacts=64))
    state, output = scene.newton_state, model.state()
    solver.step(state, output, scene.newton_control, None, 0.005)
    np.testing.assert_allclose(output.joint_qd.numpy()[0], speed, rtol=1e-6)
    rinv = solver.convex_solve.constraints["friction"].data.Rinv.numpy()
    test.assertEqual(rinv[0, 0], 0.0)


for _name in (
    "test_one_step_matches_scalar_minimizer",
    "test_hinge_spins_down_and_holds",
    "test_sustained_load_creep_and_breakaway",
    "test_prismatic_slider_per_world_friction",
    "test_d6_axes_match_revolute",
    "test_kinematic_dof_ignores_friction",
):
    add_function_test(
        TestJointFriction,
        _name,
        globals()[_name],
        devices=get_test_devices(),
    )


if __name__ == "__main__":
    unittest.main()
