"""Universal closure: coincident origins, two free rotations, no twist.

A universal joint is a D6 joint with two angular DOFs about unit axes a₀
(fixed in P) and a₁ (fixed in Q), so R_PQ = R(a₀, θ₀) R(a₁, θ₁). Let
a_A = R_WP a₀ and a_B = R_WQ a₁. The joint's own motion preserves a_A · a_B,
so the twist residual

    g_t = a_A · a_B - a₀ · a₁

is zero for any θ₀, θ₁, including axes authored at a non-right angle. Its
rate is ġ_t = uᵀ ω_AB_W with u = a_B × a_A, unnormalized so the row is
exact; |u| is the sine of the angle between the axes (1 for orthogonal
axes; parallel axes are rejected at intake). The ball's three rows plus this
one give Π = [[I, 0], [0, uᵀ]]:

    g = [p_PoQo_W; g_t],     v_c = [v_AmBm_W; uᵀ ω_AB_W],
    ℓ_c = ½ R⁻¹ |v̂ - v_AmBm_W|² + ½ R_r⁻¹ (v̂_t - uᵀ ω_AB_W)²,

with v̂ = -p_PoQo_W/(h + τ_d) and v̂_t = -g_t/(h + τ_d). The impulse is a
force R⁻¹ (v̂ - v_AmBm_W) and a couple R_r⁻¹ (v̂_t - uᵀ ω_AB_W) u at M. About
Bcm the curvature blocks are

    G_vv = R⁻¹ I,     G_wv = R⁻¹ [p]×,     G_ww = R_r⁻¹ u uᵀ - R⁻¹ [p]×².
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
from drake_warp.intake.field_readers import joint_is_universal
from drake_warp.math.scalar import ScalarInput, scalar_value

wp.set_module_options({"enable_backward": False})


#: Floor on a joint-axis length before normalization; shorter axes leave
#: the row inactive.
_MIN_AXIS = wp.constant(wp.float32(1.0e-9))


@wp.struct
class UniversalData:
    """Universal rows; arrays have shape [E, R] for R per environment.

    The body pair, p_AcmBcm_W and the active flag are in `BodyPairSlots`.
    """

    # Universal k occupies slot `slot_base + k`.
    slot_base: int
    num_rows: int
    bodies_per_env: int

    # --- Structural, read once at construction, shape [E, U] ---
    joint: wp.array2d[int]  # global joint index; -1 marks an unused row.
    body_b_local: wp.array2d[int]  # env-local index of body B (child).
    body_a_local: wp.array2d[int]  # env-local index of body A (parent),
    #   or -1 for the world.

    # --- Per-step, built from `body_q`, shape [E, U] ---
    p_BcmM_W: wp.array2d[wp.vec3]  # p_BcmM_W.                         [m]
    u_W: wp.array2d[wp.vec3]  # u = a_B × a_A, unnormalized.             [-]
    vhat: wp.array2d[wp.vec3]  # v̂ = -p_PoQo_W/(h + τ_d).              [m/s]
    shat: wp.array2d[wp.float32]  # v̂_t = -g_t/(h + τ_d).            [rad/s]
    Rinv: wp.array2d[wp.float32]  # R⁻¹ from w, for the translational
    #   rows; 0 marks an inactive row.                                    [kg]
    Rinv_ang: wp.array2d[wp.float32]  # R_r⁻¹ from w_r, for the twist
    #   row.                                                           [kg·m²]


@wp.kernel(module="unique", enable_backward=True)
def _build_universal_rows(
    d: UniversalData,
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
    """Build u, v̂, v̂_t, R⁻¹, R_r⁻¹ and the slot topology.

    One thread per (env, universal). a₀ and a₁ are the joint's two
    `joint_axis` entries, normalized.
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

    # A universal's DOF block is its two angular axes (`joint_is_universal`
    # checks there are exactly two). The first is fixed in frame P and the
    # second in frame Q, since the second rotation is the inner one.
    dof = joint_qd_start[joint]
    a0 = joint_axis[dof]
    a1 = joint_axis[dof + 1]
    len0 = wp.length(a0)
    len1 = wp.length(a1)
    if len0 < _MIN_AXIS or len1 < _MIN_AXIS:
        return
    a0 = a0 / len0
    a1 = a1 / len1

    axis_A_W = wp.quat_rotate(f.q_WP, a0)
    axis_B_W = wp.quat_rotate(f.q_WP, wp.quat_rotate(f.q_PQ, a1))

    # The twist residual and the direction of relative angular velocity that
    # changes it. `wp.dot(a0, a1)` is the authored value, invariant under the
    # joint's own two rotations.
    g_twist = wp.dot(axis_A_W, axis_B_W) - wp.dot(a0, a1)
    u_W = wp.cross(axis_B_W, axis_A_W)

    denom = dt + tau_d
    d.p_BcmM_W[env, k] = f.p_BcmM_W
    d.u_W[env, k] = u_W
    d.vhat[env, k] = -f.p_PoQo_W / denom
    d.shat[env, k] = -g_twist / denom
    d.Rinv[env, k] = wp.float32(1.0) / (eps * f.w_delassus)
    d.Rinv_ang[env, k] = wp.float32(1.0) / (
        eps
        * angular_delassus_weight(
            env, lbB, lbA, d.bodies_per_env, body_inertia, body_response_cols
        )
    )

    seat_slot(env, d.slot_base + k, lbB, lbA, f, pairs)


@wp.kernel(module="unique", enable_backward=True)
def _eval_universal_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    d: UniversalData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
):
    """Write ℓ_c, Γ_BBcm_W, -Γ_AAcm_W and G about Bcm at the iterate.

    One thread per (env, universal). Equations are in the module docstring.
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
    u = d.u_W[env, k]

    vc = frame_velocity(env, slot, p_BcmM, pairs, V_WBcm_W)
    dv_lin = d.vhat[env, k] - wp.spatial_top(vc)
    ds = d.shat[env, k] - wp.dot(u, wp.spatial_bottom(vc))

    slot_cost[env, slot] = wp.float32(0.5) * (
        Rinv * wp.dot(dv_lin, dv_lin) + Rinv_ang * ds * ds
    )
    write_pair_impulse(
        env,
        slot,
        p_BcmM,
        Rinv * dv_lin,
        (Rinv_ang * ds) * u,
        pairs,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
    )

    px = wp.skew(p_BcmM)
    G_vv[env, slot] = Rinv * wp.identity(n=3, dtype=wp.float32)
    G_wv[env, slot] = Rinv * px
    G_ww[env, slot] = Rinv_ang * wp.outer(u, u) - Rinv * (px * px)


@wp.func
def _universal_trial_terms(
    alpha: wp.float32,
    env: int,
    k: int,
    pairs: BodyPairSlots,
    d: UniversalData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
) -> wp.vec3:
    """Return (dℓ_c/dα, d²ℓ_c/dα², ℓ_c) for one universal at v + αΔv."""
    Rinv = d.Rinv[env, k]
    if Rinv == wp.float32(0.0):
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    Rinv_ang = d.Rinv_ang[env, k]

    slot = d.slot_base + k
    p_BcmM = d.p_BcmM_W[env, k]
    u = d.u_W[env, k]

    vc = frame_trial_velocity(
        alpha, env, slot, p_BcmM, pairs, V_WBcm_W, delta_V_WBcm_W
    )
    uc = shift_to_M(delta_V_ABcm_W[env, slot], p_BcmM)

    dv_lin = d.vhat[env, k] - wp.spatial_top(vc)
    ds = d.shat[env, k] - wp.dot(u, wp.spatial_bottom(vc))
    uc_lin = wp.spatial_top(uc)
    uc_s = wp.dot(u, wp.spatial_bottom(uc))
    return wp.vec3(
        -(Rinv * wp.dot(dv_lin, uc_lin) + Rinv_ang * ds * uc_s),
        Rinv * wp.dot(uc_lin, uc_lin) + Rinv_ang * uc_s * uc_s,
        wp.float32(0.5) * (Rinv * wp.dot(dv_lin, dv_lin) + Rinv_ang * ds * ds),
    )


class UniversalConstraint(HolonomicConstraint):
    """Universal closures: one 4-row constraint per universal joint.

    Rows are the D6 loop-closing joints that
    `intake.field_readers.joint_is_universal` accepts (two angular DOFs, no
    linear DOF). Other D6 closures are rejected by `intake/support.py`.
    """

    field = "universal"
    Data = UniversalData
    NAME = "universal"
    JOINT_TYPE = JointType.D6
    build_kernel = _build_universal_rows
    eval_kernel = _eval_universal_quantities

    def select_rows(self):
        """Return the `joint_is_universal` mask over joints."""
        return joint_is_universal(self.model)

    def allocate_state(self, d) -> None:
        self.seat(d, "p_BcmM_W", wp.vec3)
        self.seat(d, "u_W", wp.vec3)
        self.seat(d, "vhat", wp.vec3)
        self.seat(d, "shat", wp.float32)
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
            d = cp.universal
            acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            for k in range(tid, d.num_rows, stride):
                acc += _universal_trial_terms(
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


__all__ = ["UniversalConstraint", "UniversalData"]
