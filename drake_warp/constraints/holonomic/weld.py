"""Weld closure: frames P and Q held coincident in position and orientation.

Six rows, Π = I:

    g = [p_PoQo_W; θk_W],     v_c = V_ABm_W,
    ℓ_c = ½ R⁻¹ |v̂ - v_c|²,     γ_c = R⁻¹ (v̂ - v_c),     G_c = R⁻¹ I₆,

where θk_W is the Euler vector (angle θ times unit axis k) of R_PQ,
expressed in W. All six rows use the single R⁻¹ built from the inverse-mass
weight w; unlike the hinge and universal, the rotational rows do not use w_r.
About Bcm the curvature blocks are

    G_vv = R⁻¹ I,     G_wv = R⁻¹ [p]×,     G_ww = R⁻¹ (I - [p]×²).
"""

import warp as wp
from newton import JointType

from drake_warp.constraints.holonomic.base import HolonomicConstraint
from drake_warp.constraints.holonomic.frames import (
    anchor_frames,
    frame_trial_velocity,
    frame_velocity,
    seat_slot,
    shift_to_M,
    write_pair_impulse,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.constraints.regularization import near_rigid_parameters
from drake_warp.math.scalar import ScalarInput, scalar_value
from drake_warp.math.spatial import euler_vector

wp.set_module_options({"enable_backward": False})


@wp.struct
class WeldData:
    """Weld rows; arrays have shape [E, R] for R welds per environment.

    The body pair, p_AcmBcm_W and the active flag are in `BodyPairSlots`.
    """

    # Weld k occupies slot `slot_base + k`.
    slot_base: int
    num_rows: int
    bodies_per_env: int

    # --- Structural, read once at construction, shape [E, W] ---
    joint: wp.array2d[int]  # global joint index; -1 marks an unused row.
    body_b_local: wp.array2d[int]  # env-local index of body B (child).
    body_a_local: wp.array2d[int]  # env-local index of body A (parent),
    #   or -1 for the world.

    # --- Per-step, built from `body_q`, shape [E, W] ---
    p_BcmM_W: wp.array2d[wp.vec3]  # p_BcmM_W.                         [m]
    vhat: wp.array2d[wp.spatial_vector]  # v̂ = -g/(h + τ_d).  [m/s; rad/s]
    Rinv: wp.array2d[wp.float32]  # R⁻¹ from w, used on all six rows;
    #   0 marks an inactive row.                                          [kg]


@wp.kernel(module="unique", enable_backward=True)
def _build_weld_rows(
    d: WeldData,
    pairs: BodyPairSlots,
    step_size: ScalarInput,
    beta: ScalarInput,
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    body_response_cols: wp.array[int],
):
    """Build v̂, R⁻¹ and the slot topology. One thread per (env, weld)."""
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
    a_PQ_W = wp.quat_rotate(f.q_WP, euler_vector(f.q_PQ))

    denom = dt + tau_d
    d.p_BcmM_W[env, k] = f.p_BcmM_W
    d.vhat[env, k] = wp.spatial_vector(-f.p_PoQo_W / denom, -a_PQ_W / denom)
    d.Rinv[env, k] = wp.float32(1.0) / (eps * f.w_delassus)

    seat_slot(env, d.slot_base + k, lbB, lbA, f, pairs)


@wp.kernel(module="unique", enable_backward=True)
def _eval_weld_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    d: WeldData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
):
    """Write ℓ_c, Γ_BBcm_W, -Γ_AAcm_W and G about Bcm at the iterate.

    One thread per (env, weld). Equations are in the module docstring.
    """
    env, k = wp.tid()
    if k >= d.num_rows:
        return
    if active[env] == 0:
        return
    Rinv = d.Rinv[env, k]
    if Rinv == wp.float32(0.0):
        return

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]

    dv = d.vhat[env, k] - frame_velocity(env, slot, p_BcmM, pairs, V_WBcm_W)
    dv_lin = wp.spatial_top(dv)
    dv_ang = wp.spatial_bottom(dv)

    # gamma = Rinv (vhat - vc), the spatial impulse applied at M.
    slot_cost[env, slot] = (
        wp.float32(0.5)
        * Rinv
        * (wp.dot(dv_lin, dv_lin) + wp.dot(dv_ang, dv_ang))
    )
    write_pair_impulse(
        env,
        slot,
        p_BcmM,
        Rinv * dv_lin,
        Rinv * dv_ang,
        pairs,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
    )

    px = wp.skew(p_BcmM)
    eye = wp.identity(n=3, dtype=wp.float32)
    G_vv[env, slot] = Rinv * eye
    G_wv[env, slot] = Rinv * px
    G_ww[env, slot] = Rinv * (eye - px * px)


@wp.func
def _weld_trial_terms(
    alpha: wp.float32,
    env: int,
    k: int,
    pairs: BodyPairSlots,
    d: WeldData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
) -> wp.vec3:
    """Return (dℓ_c/dα, d²ℓ_c/dα², ℓ_c) for one weld at v + αΔv.

    dℓ_c/dα = -R⁻¹ (v̂ - v_c)ᵀ Δv_c and d²ℓ_c/dα² = R⁻¹ |Δv_c|².
    """
    Rinv = d.Rinv[env, k]
    if Rinv == wp.float32(0.0):
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]

    dv = d.vhat[env, k] - frame_trial_velocity(
        alpha, env, slot, p_BcmM, pairs, V_WBcm_W, delta_V_WBcm_W
    )
    uc = shift_to_M(delta_V_ABcm_W[env, slot], p_BcmM)

    dv_lin = wp.spatial_top(dv)
    dv_ang = wp.spatial_bottom(dv)
    uc_lin = wp.spatial_top(uc)
    uc_ang = wp.spatial_bottom(uc)
    dot_dv_uc = wp.dot(dv_lin, uc_lin) + wp.dot(dv_ang, uc_ang)
    return wp.vec3(
        -Rinv * dot_dv_uc,
        Rinv * (wp.dot(uc_lin, uc_lin) + wp.dot(uc_ang, uc_ang)),
        wp.float32(0.5)
        * Rinv
        * (wp.dot(dv_lin, dv_lin) + wp.dot(dv_ang, dv_ang)),
    )


class WeldConstraint(HolonomicConstraint):
    """Weld closures: one 6-row constraint per FIXED loop-closing joint.

    As in Drake's `SapWeldConstraint`, there is no per-weld stiffness; R⁻¹
    depends only on β, h and w.
    """

    field = "weld"
    Data = WeldData
    NAME = "weld"
    JOINT_TYPE = JointType.FIXED
    build_kernel = _build_weld_rows
    eval_kernel = _eval_weld_quantities

    def allocate_state(self, d) -> None:
        self.seat(d, "p_BcmM_W", wp.vec3)
        self.seat(d, "vhat", wp.spatial_vector)
        self.seat(d, "Rinv", wp.float32)

    def make_ls_terms(self, Payload):
        """Return the line-search link; each thread strides over welds."""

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
            d = cp.weld
            acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            for k in range(tid, d.num_rows, stride):
                acc += _weld_trial_terms(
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


__all__ = ["WeldConstraint", "WeldData"]
