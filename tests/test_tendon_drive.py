"""Fixed tendons authored with `drake:` attributes (`TendonDrive`).

The scene is two independent pendula hinged on world z axes, so gravity does
no work and A = diag(I₁, I₂) with no coupling except the tendon. The tendon
has length L = J₁ q₁ + J₂ q₂ with J_c = [J₁, J₂], passive damping d, and a
drive with stiffness k_p, damping k_d, effort limit e, and targets L*, v*.
One step solves

    A v = Jᵀ γ,   γ = h clamp(u - K s, -e, e) - h d s,
    s = J v,      u = k_p (L* - L_n) + k_d v*,   K = h k_p + k_d,

which has the closed forms used below, with w = J A⁻¹ Jᵀ and s₀ = J v_n:

    unsaturated   γ = h (u - K s₀ - d s₀) / (1 + h w (K + d)),
    saturated     γ = h (±e - d s₀) / (1 + h w d).

Each joint receives J_s γ, so with unit coefficients the two joints get the
same impulse and their velocities are free to differ (I₁ v₁ = I₂ v₂). A mimic
coupler would instead force v₁ = v₂.
"""

from __future__ import annotations

import unittest

import newton
import numpy as np
import warp as wp
from newton import ModelFlags

from drake_warp import SolverDrake
from drake_warp.constraints.dof.actuator import actuator_terms
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestTendonDrive(unittest.TestCase):
    """See the module docstring."""


PARAMS = DrakeParams(max_rigid_contacts=16)
DT = 0.01
I1, I2 = 0.2, 0.3
Q0 = (0.1, 0.3)

BASE = {
    "coef": (1.0, -0.5),
    "ke": 3.0,
    "kd": 0.4,
    "damping": 0.05,
    "effort": 2.0,
}


def _model(device, p=None, num_worlds=1, joint_type="revolute"):
    """Build the two-pendulum scene with one tendon, replicated."""
    p = dict(BASE, **(p or {}))
    world = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(world)
    joints = []
    for x, inertia in ((0.0, I1), (1.0, I2)):
        body = world.add_link(
            xform=wp.transform((x, 0.0, 1.0), wp.quat_identity()),
            mass=1.0,
            inertia=wp.mat33(0.2, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, inertia),
        )
        parent_xform = wp.transform((x, 0.0, 1.0), wp.quat_identity())
        if joint_type == "revolute":
            joint = world.add_joint_revolute(
                -1, body, parent_xform=parent_xform, axis=(0.0, 0.0, 1.0)
            )
        else:
            joint = world.add_joint_free(body, parent_xform=parent_xform)
        world.add_articulation([joint])
        joints.append(joint)
    tendon = world.add_custom_values(
        **{
            "drake:fixed_tendon_damping": p["damping"],
            "drake:fixed_tendon_target_ke": p["ke"],
            "drake:fixed_tendon_target_kd": p["kd"],
            "drake:fixed_tendon_effort_limit": p["effort"],
        }
    )["drake:fixed_tendon_damping"]
    for joint, coef in zip(joints, p["coef"], strict=True):
        world.add_custom_values(
            **{
                "drake:fixed_tendon_joint_tendon": tendon,
                "drake:fixed_tendon_joint": joint,
                "drake:fixed_tendon_joint_coef": coef,
            }
        )
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    builder.replicate(world, num_worlds)
    return builder.finalize(device=device), p


def _reference(p, target_pos, target_vel=0.0, q0=Q0, v0=(0.0, 0.0), dt=DT):
    """Float64 one-step solution of the module docstring's problem."""
    J = np.asarray(p["coef"], dtype=np.float64)
    Ainv = np.linalg.inv(np.diag([I1, I2]))
    w = J @ Ainv @ J
    h, d, e = dt, p["damping"], p["effort"]
    s0 = J @ np.asarray(v0, dtype=np.float64)
    L = J @ np.asarray(q0, dtype=np.float64)
    u = p["ke"] * (target_pos - L) + p["kd"] * target_vel
    K = h * p["ke"] + p["kd"]
    gamma = h * (u - K * s0 - d * s0) / (1.0 + h * w * (K + d))
    f = u - K * (s0 + w * gamma)
    if abs(f) > e:
        gamma = h * (np.sign(f) * e - d * s0) / (1.0 + h * w * d)
    return np.asarray(v0) + Ainv @ J * gamma, f


def _step(model, target_pos, target_vel=0.0, q0=Q0, v0=(0.0, 0.0)):
    """Step once from (q0, v0) with per-world tendon targets."""
    solver = SolverDrake(model, config=PARAMS)
    n = model.world_count
    state_0, state_1, control = model.state(), model.state(), model.control()
    state_0.joint_q.assign(np.tile(np.asarray(q0, dtype=np.float32), n))
    state_0.joint_qd.assign(np.tile(np.asarray(v0, dtype=np.float32), n))
    for name, value in (
        ("fixed_tendon_target_pos", target_pos),
        ("fixed_tendon_target_vel", target_vel),
    ):
        getattr(control.drake, name).assign(
            np.broadcast_to(np.asarray(value, dtype=np.float32), (n,)).copy()
        )
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, control, None, DT)
    converged = solver.last_solve_result.converged_env.numpy()
    assert np.all(converged == 1), f"solve did not converge: {converged}"
    return state_1.joint_qd.numpy().reshape(n, 2)


# ---------------------------------------------------------------------------
# What the constraint does
# ---------------------------------------------------------------------------


def test_an_unsaturated_drive_matches_the_closed_form(test, device):
    model, p = _model(device, {"effort": float("inf")})
    for target_pos, target_vel in ((0.4, 0.0), (-0.2, 0.7)):
        v, _ = _reference(p, target_pos, target_vel, v0=(0.3, -0.1))
        np.testing.assert_allclose(
            _step(model, target_pos, target_vel, v0=(0.3, -0.1))[0],
            v,
            rtol=1e-4,
            atol=1e-7,
        )


def test_the_effort_limit_saturates_in_both_directions(test, device):
    model, p = _model(device, {"ke": 50.0, "effort": 0.5})
    for target_pos in (3.0, -3.0):
        v, f = _reference(p, target_pos)
        test.assertGreater(abs(f), p["effort"])
        np.testing.assert_allclose(
            _step(model, target_pos)[0], v, rtol=1e-4, atol=1e-7
        )


def test_unit_coefficients_split_the_force_without_a_mimic(test, device):
    """Both joints receive the same impulse, so I₁ v₁ = I₂ v₂, v₁ ≠ v₂."""
    model, p = _model(device, {"coef": (1.0, 1.0)})
    v = _step(model, 1.0)[0]
    np.testing.assert_allclose(I1 * v[0], I2 * v[1], rtol=1e-4)
    test.assertGreater(abs(v[0] - v[1]), 1e-3)
    np.testing.assert_allclose(v, _reference(p, 1.0)[0], rtol=1e-4)


def test_damping_alone_resists_tendon_velocity(test, device):
    model, p = _model(device, {"ke": 0.0, "kd": 0.0, "damping": 2.0})
    v0 = (1.0, 0.5)
    v = _step(model, 5.0, v0=v0)[0]
    np.testing.assert_allclose(v, _reference(p, 5.0, v0=v0)[0], rtol=1e-4)
    J = np.asarray(p["coef"])
    test.assertLess(abs(J @ v), abs(J @ np.asarray(v0)))


def test_each_world_reads_its_own_targets(test, device):
    model, p = _model(device, num_worlds=3)
    targets = np.asarray([-0.5, 0.2, 0.9])
    v = _step(model, targets)
    for world, target in enumerate(targets):
        np.testing.assert_allclose(
            v[world], _reference(p, target)[0], rtol=1e-4, atol=1e-7
        )


def test_a_captured_step_observes_new_targets(test, device):
    """A replayed graph reads the control array's current contents."""
    if not wp.get_device(device).is_cuda:
        return
    model, p = _model(device)
    solver = SolverDrake(model, config=PARAMS)
    state_0, state_1, control = model.state(), model.state(), model.control()
    q0 = np.asarray(Q0, dtype=np.float32)

    def rewind(target):
        state_0.joint_q.assign(q0)
        state_0.joint_qd.zero_()
        control.drake.fixed_tendon_target_pos.assign(
            np.asarray([target], dtype=np.float32)
        )

    rewind(0.4)
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, control, None, DT)  # compile outside
    rewind(0.4)
    with wp.ScopedCapture(device=device) as capture:
        solver.step(state_0, state_1, control, None, DT)
    for target in (-0.8, 0.4, 0.9):
        rewind(target)
        wp.capture_launch(capture.graph)
        np.testing.assert_allclose(
            state_1.joint_qd.numpy(),
            _reference(p, target)[0],
            rtol=1e-4,
            atol=1e-7,
        )


def test_a_model_without_tendons_has_no_rows(test, device):
    world = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(world)
    body = world.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.1))
    world.add_articulation(
        [world.add_joint_revolute(-1, body, axis=(0.0, 0.0, 1.0))]
    )
    solver = SolverDrake(world.finalize(device=device), config=PARAMS)
    fields = [c.field for c in solver.convex_solve.constraints.constraints]
    test.assertNotIn("tendons", fields)


# ---------------------------------------------------------------------------
# Convexity and validation
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_actuator_terms(
    K: float,
    u: float,
    lo: float,
    hi: float,
    dt: float,
    x: wp.array[wp.float32],
    out: wp.array[wp.vec3],
):
    i = wp.tid()
    out[i] = actuator_terms(K, u, lo, hi, x[i], dt)


def test_the_drive_potential_is_convex_with_consistent_derivatives(
    test, device
):
    """ℓ_a is convex, γ_a = -dℓ_a/dx, and G_a = -dγ_a/dx, for every branch.

    Cases cover symmetric and asymmetric ranges, a range excluding zero, an
    unbounded range, and K = 0.
    """
    inf = float("inf")
    x = np.linspace(-3.0, 3.0, 2001).astype(np.float32)
    xd = wp.array(x, dtype=wp.float32, device=device)
    for K, u, lo, hi in (
        (0.43, 1.6, -2.0, 2.0),
        (0.43, 1.6, -0.5, 1.0),
        (2.0, -0.3, 0.2, 0.9),
        (1.0, 0.7, -inf, inf),
        (0.0, 0.7, -0.5, 1.0),
    ):
        out = wp.zeros(x.size, dtype=wp.vec3, device=device)
        wp.launch(
            _eval_actuator_terms,
            dim=x.size,
            inputs=[K, u, lo, hi, DT, xd, out],
            device=device,
        )
        gamma, G, cost = out.numpy().astype(np.float64).T
        case = f"K={K}, u={u}, range=[{lo}, {hi}]"
        assert np.all(G >= 0), case
        # Convex: the slope -γ is nondecreasing.
        assert np.all(np.diff(-gamma) >= -1e-7), case
        dx = np.diff(x.astype(np.float64))
        np.testing.assert_allclose(
            np.diff(cost),
            -0.5 * (gamma[1:] + gamma[:-1]) * dx,
            atol=1e-7,
            err_msg=case,
        )
        inside = (G[1:] > 0) & (G[:-1] > 0)
        np.testing.assert_allclose(
            (-np.diff(gamma) / dx)[inside],
            G[1:][inside],
            rtol=1e-3,
            err_msg=case,
        )


def test_negative_gains_are_rejected_at_construction(test, device):
    for key in ("ke", "kd", "damping", "effort"):
        model, _ = _model(device, {key: -1.0})
        with test.assertRaisesRegex(ValueError, "tendon"):
            SolverDrake(model, config=PARAMS)


def test_a_live_negative_edit_keeps_the_solve_convex(test, device):
    """The build clamps edited values at zero; notification rejects them."""
    model, _ = _model(device)
    solver = SolverDrake(model, config=PARAMS)
    model.drake.fixed_tendon_target_ke.fill_(-5.0)
    model.drake.fixed_tendon_target_kd.fill_(-5.0)
    model.drake.fixed_tendon_damping.fill_(-5.0)
    state_0, state_1 = model.state(), model.state()
    state_0.joint_q.assign(np.asarray(Q0, dtype=np.float32))
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    solver.step(state_0, state_1, model.control(), None, DT)
    test.assertTrue(np.all(solver.last_solve_result.converged_env.numpy()))
    np.testing.assert_allclose(state_1.joint_qd.numpy(), 0.0, atol=1e-7)
    with test.assertRaisesRegex(ValueError, "tendon"):
        solver.notify_model_changed(ModelFlags.TENDON_PROPERTIES)


def test_a_tendon_on_a_free_joint_is_rejected(test, device):
    model, _ = _model(device, joint_type="free")
    with test.assertRaisesRegex(NotImplementedError, "single-DOF"):
        SolverDrake(model, config=PARAMS)


devices = get_test_devices()
for _name, _fn in list(globals().items()):
    if _name.startswith("test_") and callable(_fn):
        add_function_test(TestTendonDrive, _name, _fn, devices=devices)


if __name__ == "__main__":
    unittest.main(verbosity=2)
