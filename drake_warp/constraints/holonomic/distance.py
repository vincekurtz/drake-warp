"""Distance closure: the separation of Po and Qo kept within [s_min, s_max].

Newton's DISTANCE joint stores s_min and s_max as the limits of its first
DOF; a negative bound means no bound. s_min = s_max is a rigid rod, and
s_max alone is a rope. Let s = |p_PoQo_W| and n̂ = p_PoQo_W / s. The
separation rate is exactly ṡ = n̂ᵀ v_AmBm_W, since shifting from M to either
origin adds a term ±½ s (ω × n̂) orthogonal to n̂. So Π = [n̂ᵀ, 0], and the
row about Bcm is [n̂; p × n̂].

Each bound is a one-sided near-rigid row, as for joint limits:

    lower:  v_c =  ṡ ≥ v̂_l = (s_min - s)/(h + τ_d),
    upper:  v_c = -ṡ ≥ v̂_u = (s - s_max)/(h + τ_d),

each contributing ½ R⁻¹ (v_c - v̂)² only while v_c < v̂. The result is a
force γ n̂ at M (γ > 0 pushes Po and Qo apart) with scalar curvature
G = R⁻¹ per violated side. About Bcm, with r = p × n̂,

    G_vv = G n̂ n̂ᵀ,     G_wv = G r n̂ᵀ,     G_ww = G r rᵀ.

At coincidence, a violated lower bound separates the anchors along P’s x axis.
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
class DistanceData:
    """Distance rows; arrays have shape [E, R] for R per environment.

    The body pair, p_AcmBcm_W and the active flag are in `BodyPairSlots`.
    """

    slot_base: int
    num_rows: int
    bodies_per_env: int

    # --- Structural, read once at construction, shape [E, D] ---
    joint: wp.array2d[int]  # global joint index; -1 marks an unused row.
    body_b_local: wp.array2d[int]  # env-local index of body B.
    body_a_local: wp.array2d[int]  # env-local index of body A, or -1
    #   for the world.

    # --- Per-step, built from `body_q` and the joint's limits, shape [E, D] ---
    p_BcmM_W: wp.array2d[wp.vec3]  # p_BcmM_W.                         [m]
    n_W: wp.array2d[wp.vec3]  # n̂ = p_PoQo_W / s.                        [-]
    lower_active: wp.array2d[int]  # 1 iff s_min ≥ 0.
    upper_active: wp.array2d[int]  # 1 iff s_max ≥ 0.
    vhat_lower: wp.array2d[wp.float32]  # v̂_l.                      [m/s]
    vhat_upper: wp.array2d[wp.float32]  # v̂_u.                      [m/s]
    Rinv: wp.array2d[wp.float32]  # R⁻¹ from w; 0 marks an inactive row. [kg]


@wp.kernel(module="unique", enable_backward=True)
def _build_distance_rows(
    d: DistanceData,
    pairs: BodyPairSlots,
    step_size: ScalarInput,
    beta: ScalarInput,
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    body_response_cols: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_limit_lower: wp.array[wp.float32],
    joint_limit_upper: wp.array[wp.float32],
):
    """Build n̂, v̂_l, v̂_u, R⁻¹ and the slot topology.

    One thread per (env, row). s_min and s_max are read each step from
    `joint_limit_lower` and `joint_limit_upper` at the joint's first DOF.
    """
    dt = scalar_value(step_size)
    parameters = near_rigid_parameters(dt, scalar_value(beta))
    tau_d = parameters[0]
    eps = parameters[1]
    env, k = wp.tid()
    if k >= d.num_rows:
        return
    joint = d.joint[env, k]

    d.Rinv[env, k] = wp.float32(0.0)
    d.lower_active[env, k] = 0
    d.upper_active[env, k] = 0
    if joint < 0:
        return

    # Newton encodes no limit on a distance joint as a negative bound, not the
    # +/-MAXVAL sentinel of other limits (`add_joint_distance`); its default
    # (-1, 1) is a 1 m ceiling with no floor. See `intake/support.py`.
    dof = joint_qd_start[joint]
    lower = joint_limit_lower[dof]
    upper = joint_limit_upper[dof]
    l_active = int(0)
    u_active = int(0)
    if lower >= wp.float32(0.0):
        l_active = 1
    if upper >= wp.float32(0.0):
        u_active = 1
    if l_active == 0 and u_active == 0:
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

    s = wp.length(f.p_PoQo_W)
    if s > 0.0:
        n_W = f.p_PoQo_W / s
    elif lower > 0.0:
        n_W = wp.quat_rotate(f.q_WP, wp.vec3(1.0, 0.0, 0.0))
    else:
        return

    denom = dt + tau_d
    d.p_BcmM_W[env, k] = f.p_BcmM_W
    d.n_W[env, k] = n_W
    d.lower_active[env, k] = l_active
    d.upper_active[env, k] = u_active
    d.vhat_lower[env, k] = (lower - s) / denom
    d.vhat_upper[env, k] = (s - upper) / denom
    d.Rinv[env, k] = wp.float32(1.0) / (eps * f.w_delassus)

    seat_slot(env, d.slot_base + k, lbB, lbA, f, pairs)


@wp.func
def _distance_terms(
    d: DistanceData, env: int, k: int, vc: wp.float32
) -> wp.vec3:
    """Return (γ, G, ℓ_c) for one row at separation rate `vc` = ṡ.

    γ [N·s] is the impulse along n̂, positive pushing Po and Qo apart, and G
    [kg] is the scalar curvature; both sum the two bounds.
    """
    Rinv = d.Rinv[env, k]
    gamma = wp.float32(0.0)
    hdiag = wp.float32(0.0)
    cost = wp.float32(0.0)

    if d.lower_active[env, k] == 1 and vc < d.vhat_lower[env, k]:
        dv = vc - d.vhat_lower[env, k]
        cost += wp.float32(0.5) * dv * dv * Rinv
        gamma += -dv * Rinv
        hdiag += Rinv
    if d.upper_active[env, k] == 1:
        # The upper bound's constraint velocity is `-sdot`, so its impulse
        # enters with a minus sign.
        vu = -vc
        if vu < d.vhat_upper[env, k]:
            dv = vu - d.vhat_upper[env, k]
            cost += wp.float32(0.5) * dv * dv * Rinv
            gamma -= -dv * Rinv
            hdiag += Rinv

    return wp.vec3(gamma, hdiag, cost)


@wp.kernel(module="unique", enable_backward=True)
def _eval_distance_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    d: DistanceData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
):
    """Write ℓ_c, Γ_BBcm_W, -Γ_AAcm_W and G about Bcm at the iterate.

    One thread per (env, row). Equations are in the module docstring; all
    outputs are zero when neither bound is violated.
    """
    env, k = wp.tid()
    if k >= d.num_rows:
        return
    if active[env] == 0:
        return
    if d.Rinv[env, k] == wp.float32(0.0):
        return

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]
    n = d.n_W[env, k]

    vc = wp.dot(
        n, wp.spatial_top(frame_velocity(env, slot, p_BcmM, pairs, V_WBcm_W))
    )
    t = _distance_terms(d, env, k, vc)

    slot_cost[env, slot] = t[2]
    write_pair_impulse(
        env,
        slot,
        p_BcmM,
        t[0] * n,
        _NO_COUPLE,
        pairs,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
    )

    hdiag = t[1]
    r = wp.cross(p_BcmM, n)
    G_vv[env, slot] = hdiag * wp.outer(n, n)
    G_wv[env, slot] = hdiag * wp.outer(r, n)
    G_ww[env, slot] = hdiag * wp.outer(r, r)


@wp.func
def _distance_trial_terms(
    alpha: wp.float32,
    env: int,
    k: int,
    pairs: BodyPairSlots,
    d: DistanceData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
) -> wp.vec3:
    """Return (dℓ_c/dα, d²ℓ_c/dα², ℓ_c) for one row at v + αΔv.

    ṡ is affine in α with slope Δṡ = Δv_c, so dℓ_c/dα = -γ Δṡ and
    d²ℓ_c/dα² = G Δṡ².
    """
    if d.Rinv[env, k] == wp.float32(0.0):
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]
    n = d.n_W[env, k]

    vc = wp.dot(
        n,
        wp.spatial_top(
            frame_trial_velocity(
                alpha, env, slot, p_BcmM, pairs, V_WBcm_W, delta_V_WBcm_W
            )
        ),
    )
    uc = wp.dot(
        n, wp.spatial_top(shift_to_M(delta_V_ABcm_W[env, slot], p_BcmM))
    )
    t = _distance_terms(d, env, k, vc)
    return wp.vec3(-t[0] * uc, t[1] * uc * uc, t[2])


class DistanceConstraint(HolonomicConstraint):
    """Distance closures: one row per DISTANCE loop-closing joint.

    Only the origins of `joint_X_p` and `joint_X_c` are used.
    """

    field = "distance"
    Data = DistanceData
    NAME = "distance"
    JOINT_TYPE = JointType.DISTANCE
    build_kernel = _build_distance_rows
    eval_kernel = _eval_distance_quantities

    def allocate_state(self, d) -> None:
        self.seat(d, "p_BcmM_W", wp.vec3)
        self.seat(d, "n_W", wp.vec3)
        self.seat(d, "lower_active", int)
        self.seat(d, "upper_active", int)
        self.seat(d, "vhat_lower", wp.float32)
        self.seat(d, "vhat_upper", wp.float32)
        self.seat(d, "Rinv", wp.float32)

    def build_extra_inputs(self) -> list:
        """Return `joint_qd_start` and the joint limit arrays."""
        return [
            self.model.joint_qd_start,
            self.model.joint_limit_lower,
            self.model.joint_limit_upper,
        ]

    def make_ls_terms(self, Payload):
        """Return the line-search link; each thread strides over rows."""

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
            d = cp.distance
            acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            for k in range(tid, d.num_rows, stride):
                acc += _distance_trial_terms(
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


__all__ = ["DistanceConstraint", "DistanceData"]
