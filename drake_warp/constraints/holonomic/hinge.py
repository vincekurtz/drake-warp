"""Hinge closure: coincident origins and one free rotation axis.

The joint axis a (`joint_axis`) is carried by both frames, as a_A_W = R_WP a
on A and a_B_W = R_WQ a on B. With â = a_A_W/|a_A_W| and P⊥ = I - â âᵀ, the
five rows are Π = blockdiag(I, P⊥):

    g = [p_PoQo_W; g_ang_W],     v_c = [v_AmBm_W; P⊥ ω_AB_W].

The angular residual g_ang_W is the shortest rotation vector aligning
a_A_W with a_B_W. At π, frame P selects a perpendicular rotation axis. With
e = v̂ - V_ABm_W = [e_v; e_ω],

    ℓ_c = ½ R⁻¹ |e_v|² + ½ R_r⁻¹ |P⊥ e_ω|²,
    γ_c = [R⁻¹ e_v; R_r⁻¹ P⊥ e_ω],     G_c = blockdiag(R⁻¹ I, R_r⁻¹ P⊥).

The impulse has no couple along â. About Bcm the curvature blocks are

    G_vv = R⁻¹ I,     G_wv = R⁻¹ [p]×,     G_ww = R_r⁻¹ P⊥ - R⁻¹ [p]×².
"""

import warp as wp
from newton import JointType

from drake_warp.constraints.holonomic.base import HolonomicConstraint
from drake_warp.constraints.holonomic.frames import (
    anchor_frames,
    angular_delassus_weight,
    frame_trial_velocity,
    frame_velocity,
    seat_slot,
    shift_to_M,
    write_pair_impulse,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.constraints.regularization import near_rigid_parameters
from drake_warp.math.scalar import ScalarInput, scalar_value

wp.set_module_options({"enable_backward": False})


#: Floor on |a_A_W| before normalization. A shorter axis is an authoring
#: error, and the row is left inactive.
_MIN_AXIS = wp.constant(wp.float32(1.0e-9))


@wp.func
def _perp(v: wp.vec3, axis: wp.vec3) -> wp.vec3:
    """Return P⊥ v = (I - â âᵀ) v for a unit axis â."""
    return v - axis * wp.dot(axis, v)


@wp.struct
class HingeData:
    """Hinge rows; arrays have shape [E, R] for R hinges per environment.

    The body pair, p_AcmBcm_W and the active flag are in `BodyPairSlots`.
    """

    # Hinge k occupies slot `slot_base + k`.
    slot_base: int
    num_rows: int
    bodies_per_env: int

    # --- Structural, read once at construction, shape [E, H] ---
    joint: wp.array2d[int]  # global joint index; -1 marks an unused row.
    body_b_local: wp.array2d[int]  # env-local index of body B (child).
    body_a_local: wp.array2d[int]  # env-local index of body A (parent),
    #   or -1 for the world.

    # --- Per-step, built from `body_q`, shape [E, H] ---
    p_BcmM_W: wp.array2d[wp.vec3]  # p_BcmM_W.                         [m]
    axis_W: wp.array2d[wp.vec3]  # â, the free rotation axis in W.      [-]
    vhat: wp.array2d[wp.spatial_vector]  # v̂ = -g/(h + τ_d).  [m/s; rad/s]
    Rinv: wp.array2d[wp.float32]  # R⁻¹ from w, for the translational
    #   rows; 0 marks an inactive row.                                    [kg]
    Rinv_ang: wp.array2d[wp.float32]  # R_r⁻¹ from w_r, for the
    #   rotational rows.                                               [kg·m²]


@wp.kernel(module="unique", enable_backward=True)
def _build_hinge_rows(
    d: HingeData,
    pairs: BodyPairSlots,
    step_size: ScalarInput,
    beta: ScalarInput,
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    body_response_cols: wp.array[int],
    joint_axis: wp.array[wp.vec3],
    joint_qd_start: wp.array[int],
    body_inertia: wp.array[wp.mat33],
):
    """Build â, v̂, R⁻¹, R_r⁻¹ and the slot topology.

    One thread per (env, hinge). The angular residual is
    independent of the rotation about the axis, so v̂ never acts on the free
    direction.
    """
    dt = scalar_value(step_size)
    parameters = near_rigid_parameters(dt, scalar_value(beta))
    tau_d = parameters[0]
    eps = parameters[1]
    env, k = wp.tid()
    if k >= d.num_rows:
        return
    joint = d.joint[env, k]

    # An unused row leaves `Rinv` at zero and the slot inactive; the set clears
    # `pairs.active` beforehand, so nothing downstream reads the slot.
    d.Rinv[env, k] = wp.float32(0.0)
    if joint < 0:
        return

    lbB = d.body_b_local[env, k]
    lbA = d.body_a_local[env, k]
    f = anchor_frames(
        env,
        joint,
        lbB,
        lbA,
        d.bodies_per_env,
        joint_X_p,
        joint_X_c,
        body_q,
        body_com,
        body_mass,
        body_response_cols,
    )
    if f.w_delassus <= wp.float32(0.0):
        return

    # A revolute joint has one DOF, so its axis is the only entry of its block.
    # Body A carries it as `R_WP a` and body B as `R_WQ a = R_WP R_PQ a`.
    axis = joint_axis[joint_qd_start[joint]]
    axis_A_W = wp.quat_rotate(f.q_WP, axis)
    axis_len = wp.length(axis_A_W)
    if axis_len < _MIN_AXIS:
        return
    axis_W = axis_A_W / axis_len

    axis_B_W = wp.quat_rotate(f.q_WP, wp.quat_rotate(f.q_PQ, axis)) / axis_len
    cross = wp.cross(axis_W, axis_B_W)
    sine = wp.length(cross)
    cosine = wp.dot(axis_W, axis_B_W)
    g_ang_W = cross
    if sine > _MIN_AXIS:
        g_ang_W = cross * (wp.atan2(sine, cosine) / sine)
    elif cosine < 0.0:
        tangent = wp.vec3(1.0, 0.0, 0.0)
        if wp.abs(axis[0]) > 0.9 * axis_len:
            tangent = wp.vec3(0.0, 1.0, 0.0)
        g_ang_W = wp.pi * wp.quat_rotate(
            f.q_WP, wp.normalize(wp.cross(axis, tangent))
        )

    denom = dt + tau_d
    d.p_BcmM_W[env, k] = f.p_BcmM_W
    d.axis_W[env, k] = axis_W
    d.vhat[env, k] = wp.spatial_vector(-f.p_PoQo_W / denom, -g_ang_W / denom)
    d.Rinv[env, k] = wp.float32(1.0) / (eps * f.w_delassus)

    # The angular rows measure a relative angular velocity, so their Delassus
    # weight is an inverse inertia.
    w_ang = angular_delassus_weight(
        env, lbB, lbA, d.bodies_per_env, body_inertia, body_response_cols
    )
    d.Rinv_ang[env, k] = wp.float32(1.0) / (eps * w_ang)

    seat_slot(env, d.slot_base + k, lbB, lbA, f, pairs)


@wp.kernel(module="unique", enable_backward=True)
def _eval_hinge_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    d: HingeData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
):
    """Write ℓ_c, Γ_BBcm_W, -Γ_AAcm_W and G about Bcm at the iterate.

    One thread per (env, hinge). Equations are in the module docstring.
    """
    env, k = wp.tid()
    if k >= d.num_rows:
        return
    if active[env] == 0:
        return
    Rinv = d.Rinv[env, k]
    if Rinv == wp.float32(0.0):
        return
    Rinv_ang = d.Rinv_ang[env, k]

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]
    axis = d.axis_W[env, k]

    dv = d.vhat[env, k] - frame_velocity(env, slot, p_BcmM, pairs, V_WBcm_W)
    dv_lin = wp.spatial_top(dv)
    dv_ang = _perp(wp.spatial_bottom(dv), axis)

    # gamma = Rinv S (vhat - vc), the spatial impulse at M; its couple is
    # perpendicular to the axis.
    slot_cost[env, slot] = wp.float32(0.5) * (
        Rinv * wp.dot(dv_lin, dv_lin) + Rinv_ang * wp.dot(dv_ang, dv_ang)
    )
    write_pair_impulse(
        env,
        slot,
        p_BcmM,
        Rinv * dv_lin,
        Rinv_ang * dv_ang,
        pairs,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
    )

    px = wp.skew(p_BcmM)
    perp = wp.identity(n=3, dtype=wp.float32) - wp.outer(axis, axis)
    G_vv[env, slot] = Rinv * wp.identity(n=3, dtype=wp.float32)
    G_wv[env, slot] = Rinv * px
    G_ww[env, slot] = Rinv_ang * perp - Rinv * (px * px)


@wp.func
def _hinge_trial_terms(
    alpha: wp.float32,
    env: int,
    k: int,
    pairs: BodyPairSlots,
    d: HingeData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
) -> wp.vec3:
    """Return (dℓ_c/dα, d²ℓ_c/dα², ℓ_c) for one hinge at v + αΔv.

    P⊥ is a symmetric projector, so both e_ω and the angular part of
    Φ(p_BcmM_W) ΔV_ABcm_W are projected once before their dot product.
    """
    Rinv = d.Rinv[env, k]
    if Rinv == wp.float32(0.0):
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    Rinv_ang = d.Rinv_ang[env, k]

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]
    axis = d.axis_W[env, k]

    dv = d.vhat[env, k] - frame_trial_velocity(
        alpha, env, slot, p_BcmM, pairs, V_WBcm_W, delta_V_WBcm_W
    )
    uc = shift_to_M(delta_V_ABcm_W[env, slot], p_BcmM)

    dv_lin = wp.spatial_top(dv)
    dv_ang = _perp(wp.spatial_bottom(dv), axis)
    uc_lin = wp.spatial_top(uc)
    uc_ang = _perp(wp.spatial_bottom(uc), axis)
    return wp.vec3(
        -(Rinv * wp.dot(dv_lin, uc_lin) + Rinv_ang * wp.dot(dv_ang, uc_ang)),
        Rinv * wp.dot(uc_lin, uc_lin) + Rinv_ang * wp.dot(uc_ang, uc_ang),
        wp.float32(0.5)
        * (Rinv * wp.dot(dv_lin, dv_lin) + Rinv_ang * wp.dot(dv_ang, dv_ang)),
    )


class HingeConstraint(HolonomicConstraint):
    """Hinge closures: one 5-row constraint per REVOLUTE loop-closing joint.

    The joint's `joint_axis` is the free direction. There is no per-joint
    stiffness; R⁻¹ and R_r⁻¹ depend only on β, h, w and w_r.
    """

    field = "hinge"
    Data = HingeData
    NAME = "hinge"
    JOINT_TYPE = JointType.REVOLUTE
    build_kernel = _build_hinge_rows
    eval_kernel = _eval_hinge_quantities

    def allocate_state(self, d) -> None:
        self.seat(d, "p_BcmM_W", wp.vec3)
        self.seat(d, "axis_W", wp.vec3)
        self.seat(d, "vhat", wp.spatial_vector)
        self.seat(d, "Rinv", wp.float32)
        self.seat(d, "Rinv_ang", wp.float32)

    def build_extra_inputs(self) -> list:
        """Return `joint_axis`, `joint_qd_start` and `body_inertia`."""
        return [
            self.model.joint_axis,
            self.model.joint_qd_start,
            self.model.body_inertia,
        ]

    def make_ls_terms(self, Payload):
        """Return the line-search link; each thread strides over hinges."""

        @wp.func
        def terms(
            pairs: BodyPairSlots,
            cp: Payload,
            env: int,
            tid: int,
            stride: int,
            alpha: wp.float32,
            dt: wp.float32,
            V_WBcm_W: wp.array[wp.spatial_vector],
            delta_V_WBcm_W: wp.array[wp.spatial_vector],
            delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
        ) -> wp.vec3:
            d = cp.hinge
            acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            for k in range(tid, d.num_rows, stride):
                acc += _hinge_trial_terms(
                    alpha,
                    env,
                    k,
                    pairs,
                    d,
                    V_WBcm_W,
                    delta_V_WBcm_W,
                    delta_V_ABcm_W,
                )
            return acc

        return terms


__all__ = ["HingeConstraint", "HingeData"]
