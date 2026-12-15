"""Ball closure: frame origins Po and Qo held coincident.

Three translational rows, Π = [I, 0]:

    g = p_PoQo_W,     v_c = v_AmBm_W,
    ℓ_c = ½ R⁻¹ |v̂ - v_c|²,     γ_c = R⁻¹ (v̂ - v_c),     G_c = R⁻¹ I.

The impulse is a pure force at M. About Bcm the curvature blocks are

    G_vv = R⁻¹ I,     G_wv = R⁻¹ [p]×,     G_ww = R⁻¹ (|p|² I - p pᵀ),

and G_ww is singular along p, so rotation about any axis through M is free.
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

wp.set_module_options({"enable_backward": False})


#: The angular half of a pure-force impulse.
_NO_COUPLE = wp.constant(wp.vec3(0.0, 0.0, 0.0))


@wp.struct
class BallData:
    """Ball rows; arrays have shape [E, R] for R balls per environment.

    The body pair, p_AcmBcm_W and the active flag are in `BodyPairSlots`.
    """

    slot_base: int
    num_rows: int
    bodies_per_env: int

    # --- Structural, read once at construction, shape [E, B] ---
    joint: wp.array2d[int]  # global joint index; -1 marks an unused row.
    body_b_local: wp.array2d[int]  # env-local index of body B.
    body_a_local: wp.array2d[int]  # env-local index of body A, or -1
    #   for the world.

    # --- Per-step, built from `body_q`, shape [E, B] ---
    p_BcmM_W: wp.array2d[wp.vec3]  # p_BcmM_W.                         [m]
    vhat: wp.array2d[wp.vec3]  # v̂ = -p_PoQo_W/(h + τ_d).              [m/s]
    Rinv: wp.array2d[wp.float32]  # R⁻¹ from w; 0 marks an inactive row. [kg]


@wp.kernel(module="unique", enable_backward=True)
def _build_ball_rows(
    d: BallData,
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
    """Build v̂, R⁻¹ and the slot topology. One thread per (env, ball)."""
    dt = scalar_value(step_size)
    parameters = near_rigid_parameters(dt, scalar_value(beta))
    tau_d = parameters[0]
    eps = parameters[1]
    env, k = wp.tid()
    if k >= d.num_rows:
        return
    joint = d.joint[env, k]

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

    d.p_BcmM_W[env, k] = f.p_BcmM_W
    d.vhat[env, k] = -f.p_PoQo_W / (dt + tau_d)
    d.Rinv[env, k] = wp.float32(1.0) / (eps * f.w_delassus)

    seat_slot(env, d.slot_base + k, lbB, lbA, f, pairs)


@wp.kernel(module="unique", enable_backward=True)
def _eval_ball_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    d: BallData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
):
    """Write ℓ_c, Γ_BBcm_W, -Γ_AAcm_W and G about Bcm at the iterate.

    One thread per (env, ball). Equations are in the module docstring.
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

    dv = d.vhat[env, k] - wp.spatial_top(
        frame_velocity(env, slot, p_BcmM, pairs, V_WBcm_W)
    )

    slot_cost[env, slot] = wp.float32(0.5) * Rinv * wp.dot(dv, dv)
    write_pair_impulse(
        env,
        slot,
        p_BcmM,
        Rinv * dv,
        _NO_COUPLE,
        pairs,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
    )

    px = wp.skew(p_BcmM)
    G_vv[env, slot] = Rinv * wp.identity(n=3, dtype=wp.float32)
    G_wv[env, slot] = Rinv * px
    G_ww[env, slot] = -Rinv * (px * px)


@wp.func
def _ball_trial_terms(
    alpha: wp.float32,
    env: int,
    k: int,
    pairs: BodyPairSlots,
    d: BallData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
) -> wp.vec3:
    """Return (dℓ_c/dα, d²ℓ_c/dα², ℓ_c) for one ball at v + αΔv."""
    Rinv = d.Rinv[env, k]
    if Rinv == wp.float32(0.0):
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]

    dv = d.vhat[env, k] - wp.spatial_top(
        frame_trial_velocity(
            alpha, env, slot, p_BcmM, pairs, V_WBcm_W, delta_V_WBcm_W
        )
    )
    uc = wp.spatial_top(shift_to_M(delta_V_ABcm_W[env, slot], p_BcmM))
    return wp.vec3(
        -Rinv * wp.dot(dv, uc),
        Rinv * wp.dot(uc, uc),
        wp.float32(0.5) * Rinv * wp.dot(dv, dv),
    )


class BallConstraint(HolonomicConstraint):
    """Ball closures: one 3-row constraint per BALL loop-closing joint.

    Only the origins of `joint_X_p` and `joint_X_c` are used.
    """

    field = "ball"
    Data = BallData
    NAME = "ball"
    JOINT_TYPE = JointType.BALL
    build_kernel = _build_ball_rows
    eval_kernel = _eval_ball_quantities

    def allocate_state(self, d) -> None:
        self.seat(d, "p_BcmM_W", wp.vec3)
        self.seat(d, "vhat", wp.vec3)
        self.seat(d, "Rinv", wp.float32)

    def make_ls_terms(self, Payload):
        """Return the line-search link; each thread strides over balls."""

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
            d = cp.ball
            acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            for k in range(tid, d.num_rows, stride):
                acc += _ball_trial_terms(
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


__all__ = ["BallConstraint", "BallData"]
