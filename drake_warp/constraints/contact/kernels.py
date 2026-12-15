"""Per-patch contact potential, impulse, and Hessian, and line-search terms.

A patch's potential is the sum over its contacts of ℓ_T + ℓ_N, evaluated at
v_r = [I, 0] Φ(p_BcmC_W) V_ABcm_W (notation in `contact/__init__.py`). Each
contact contributes the impulse γ = γ_T + γ_N n̂ and the 3x3 curvature

    G_p = c (I - t̂ t̂ᵀ - n̂ n̂ᵀ) - (dγ_N/dv_N) n̂ n̂ᵀ,               [kg]
    c = μ h f_N0 / sqrt(|v_T|² + u_s²),   t̂ = v_T / sqrt(|v_T|² + u_s²).

(|t̂| < 1.) With P = [p_BcmC_W]× and Φ = Φ(p_BcmC_W), the patch sums
shifted to B's COM are

    Γ_BBcm_W = Σ Φᵀ [γ; 0] = Σ [γ; p_BcmC_W × γ],
    G_c = Σ Φᵀ [[G_p, 0], [0, 0]] Φ = Σ [[G_p, -G_p P], [P G_p, -P G_p P]],

stored as the 3x3 blocks `G_vv` (linear-linear), `G_wv` (angular-linear)
and `G_ww` (angular-angular); the linear-angular block is `G_wv`ᵀ.
"""

import warp as wp

from drake_warp.constraints.contact.data import ContactData
from drake_warp.constraints.contact.law import (
    hc_antiderivative,
    hc_impulse_and_derivative,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.math.scalar import ScalarInput, scalar_value

wp.set_module_options({"enable_backward": False})


# -- Patch quantities: cost, spatial impulse, patch Hessian -------------


@wp.kernel(module="unique", enable_backward=True)
def eval_patch_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    c: ContactData,
    step_size: ScalarInput,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    pair_gamma_W: wp.array2d[wp.vec3],
):
    """Patch potential ℓ_c, impulse Γ_BBcm_W, and Hessian G_c at the iterate.

    One thread per (env, slot); each loops over its patch's contacts and
    accumulates the sums in the module docstring. Everything is in W; no
    contact frame is formed.

    Outputs, per (env, slot): `slot_cost` ℓ_c [J]; `Gamma_BBcm_W` [N·s;
    N·m·s]; `minus_Gamma_AAcm_W` = Φ(p_AcmBcm_W)ᵀ Γ_BBcm_W; the blocks
    `G_vv`, `G_wv`, `G_ww`. Per contact: `pair_gamma_W`, the impulse γ on Bc
    from A [N·s], for force output. Slots with no retained contacts
    (including every slot outside contact's range) are left untouched.
    """
    # Struct members aliased once; Warp indexes them like arrays, so nothing is
    # copied.
    dt = scalar_value(step_size)
    bodies_per_env = c.bodies_per_env
    patch_pair_start = c.patch_pair_start
    patch_pair_count_eff = c.patch_pair_count_eff
    patch_Rt = c.patch_Rt
    pair_p_BcmC_W = c.pair_p_BcmC_W
    pair_nhat_AB_W = c.pair_nhat_AB_W
    pair_stiffness = c.pair_stiffness
    pair_fe0 = c.pair_fe0
    pair_fn0 = c.pair_fn0
    pair_dissipation = c.pair_dissipation
    pair_mu_net = c.pair_mu_net
    stiction_tolerance = scalar_value(c.stiction_tolerance)
    # Env outer, patch slot inner: the pair arrays are [env, slot], so a
    # thread's inner loop walks them contiguously.
    env, p = wp.tid()
    if p >= pairs.num_slots:
        return
    if active[env] == 0:
        return

    zero3 = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    zero33 = wp.mat33(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )

    count = patch_pair_count_eff[env, p]
    if count == 0:
        # No zero-fill: every consumer of these pools skips an inactive slot.
        return

    bB = env * bodies_per_env + pairs.body_b_local[env, p]
    VB = V_WBcm_W[bB]
    w_WB = wp.spatial_bottom(VB)
    v_WB = wp.spatial_top(VB)

    lbA = pairs.body_a_local[env, p]
    p_AB = pairs.p_AcmBcm_W[env, p]
    w_WA = zero3
    v_WA = zero3
    if lbA >= 0:
        VA = V_WBcm_W[env * bodies_per_env + lbA]
        w_WA = wp.spatial_bottom(VA)
        v_WA = wp.spatial_top(VA)

    Rt = patch_Rt[env, p]
    start = patch_pair_start[env, p]

    cost = wp.float32(0.0)
    Gamma_t = zero3
    Gamma_f = zero3
    acc_ww = zero33
    acc_wv = zero33
    acc_vv = zero33

    for j in range(count):
        slot = start + j
        p_BC = pair_p_BcmC_W[env, slot]

        # Relative velocity v_AcBc_W (Drake: CalcContactVelocities).
        v_rel = v_WB + wp.cross(w_WB, p_BC)
        if lbA >= 0:
            p_AC = p_AB + p_BC
            v_rel = v_rel - (v_WA + wp.cross(w_WA, p_AC))

        # Lagged Hunt and Crossley model (Drake: CalcLaggedHuntCrossleyModel).
        n = pair_nhat_AB_W[env, slot]
        mu = pair_mu_net[env, slot]
        d = pair_dissipation[env, slot]
        k_s = pair_stiffness[env, slot]
        fe0 = pair_fe0[env, slot]
        n0 = pair_fn0[env, slot] * dt

        # Friction regularization: Irrotational Contact Fields, v3, Eq. (26).
        # See the pinned references in the implementation README.
        vs = wp.max(stiction_tolerance, mu * Rt * n0)

        vn = wp.dot(v_rel, n)
        vt = v_rel - vn * n
        vt_soft = wp.sqrt(wp.dot(vt, vt) + vs * vs) - vs
        t_hat = vt / (vt_soft + vs)

        # The impulse is n(vn); the lagged n0 bounds friction.
        gn_pair = hc_impulse_and_derivative(dt, vn, fe0, k_s, d)
        gn = gn_pair[0]
        dgn = gn_pair[1]
        N = hc_antiderivative(dt, vn, fe0, k_s, d)

        cost += mu * vt_soft * n0 - N
        gamma = -mu * t_hat * n0 + gn * n
        # Pair Hessian G = c1*(I - t_hat t_hat' - n n') - dgn * n n'
        #               = c1*I - c1*Pt - (c1 + dgn)*Pn.
        c1 = mu * n0 / (vt_soft + vs)
        Gk = (
            wp.mat33(
                c1,
                wp.float32(0.0),
                wp.float32(0.0),
                wp.float32(0.0),
                c1,
                wp.float32(0.0),
                wp.float32(0.0),
                wp.float32(0.0),
                c1,
            )
            - c1 * wp.outer(t_hat, t_hat)
            - (c1 + dgn) * wp.outer(n, n)
        )
        pair_gamma_W[env, slot] = gamma  # impulse at C on B from A, in W [N*s]

        # Shift impulse and Hessian from the contact point C to B's COM
        # (Drake: CalcPatchQuantities, ShiftSecondOrderTensor).
        Gamma_t += wp.cross(p_BC, gamma)
        Gamma_f += gamma
        px = wp.skew(p_BC)
        pxG = px * Gk
        acc_ww += -pxG * px
        acc_wv += pxG
        acc_vv += Gk

    slot_cost[env, p] = cost
    Gamma_BBcm_W[env, p] = wp.spatial_vector(Gamma_f, Gamma_t)
    # Warp skips the dynamic loop when replaying the forward values in
    # backward. Read the stored impulse so the adjoint of p_AB × Γ uses
    # the final sum even on replay. Each thread owns its slot.
    patch_impulse = wp.spatial_top(Gamma_BBcm_W[env, p])
    minus_Gamma_AAcm_W[env, p] = wp.spatial_vector(
        Gamma_f, Gamma_t + wp.cross(p_AB, patch_impulse)
    )
    G_ww[env, p] = acc_ww
    G_wv[env, p] = acc_wv
    G_vv[env, p] = acc_vv


# -- Line search support -------------------------------------------------


@wp.func
def pair_trial_terms(
    dt: wp.float32,
    a: wp.float32,
    env: int,
    slot: int,
    pairs: BodyPairSlots,
    c: ContactData,
    V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
) -> wp.vec3:
    """One contact's `(dℓ/dα, d²ℓ/dα², ℓ)` at the trial point v + α Δv.

    Let U = `delta_V_ABcm_W` be the image of Δv in V_ABcm_W and
    u = [I, 0] Φ(p_BcmC_W) U the contact's relative velocity along Δv. Then

        dℓ/dα = -u·γ = μ h f_N0 (t̂·u) - γ_N (n̂·u),
        d²ℓ/dα² = uᵀ G_p u = c (u·u - (t̂·u)²) - (c + dγ_N/dv_N) (n̂·u)²,

    with γ, G_p, c, and t̂ as in the module docstring, evaluated at the trial
    velocity. Only dot products are needed, so no 3x3 matrix is formed.
    `a` is α and `slot` indexes the [E, N_c] contact arrays.
    """
    bodies_per_env = c.bodies_per_env
    patch_Rt = c.patch_Rt
    pair_p_BcmC_W = c.pair_p_BcmC_W
    pair_nhat_AB_W = c.pair_nhat_AB_W
    pair_stiffness = c.pair_stiffness
    pair_fe0 = c.pair_fe0
    pair_fn0 = c.pair_fn0
    pair_dissipation = c.pair_dissipation
    pair_mu_net = c.pair_mu_net

    p = c.pair_patch[env, slot]

    bB = env * bodies_per_env + pairs.body_b_local[env, p]
    VB = V_WBcm_W[bB] + a * delta_V_WBcm_W[bB]

    p_BC = pair_p_BcmC_W[env, slot]
    v_rel = wp.spatial_top(VB) + wp.cross(wp.spatial_bottom(VB), p_BC)

    lbA = pairs.body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        VA = V_WBcm_W[bA] + a * delta_V_WBcm_W[bA]
        p_AC = pairs.p_AcmBcm_W[env, p] + p_BC
        v_rel -= wp.spatial_top(VA) + wp.cross(wp.spatial_bottom(VA), p_AC)

    U = delta_V_ABcm_W[env, p]
    u_c = wp.spatial_top(U) + wp.cross(wp.spatial_bottom(U), p_BC)

    n = pair_nhat_AB_W[env, slot]
    mu = pair_mu_net[env, slot]
    d = pair_dissipation[env, slot]
    k_s = pair_stiffness[env, slot]
    fe0 = pair_fe0[env, slot]
    n0 = pair_fn0[env, slot] * dt

    vs = wp.max(scalar_value(c.stiction_tolerance), mu * patch_Rt[env, p] * n0)
    vn = wp.dot(v_rel, n)
    vt = v_rel - vn * n
    vt_soft = wp.sqrt(wp.dot(vt, vt) + vs * vs) - vs
    t_hat = vt / (vt_soft + vs)

    tu = wp.dot(t_hat, u_c)
    nu = wp.dot(n, u_c)
    uu = wp.dot(u_c, u_c)

    gn_pair = hc_impulse_and_derivative(dt, vn, fe0, k_s, d)
    gn = gn_pair[0]
    dgn = gn_pair[1]
    c1 = mu * n0 / (vt_soft + vs)

    # -u_c . gamma_c with gamma_c = -mu * t_hat * n0 + gamma_n * n.
    return wp.vec3(
        mu * n0 * tu - gn * nu,
        c1 * (uu - tu * tu) - (c1 + dgn) * nu * nu,
        mu * vt_soft * n0 - hc_antiderivative(dt, vn, fe0, k_s, d),
    )


__all__ = ["eval_patch_quantities", "pair_trial_terms"]
