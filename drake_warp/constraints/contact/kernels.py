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

wp.set_module_options({"enable_backward": False})


# -- Patch quantities: cost, spatial impulse, patch Hessian -------------


# A patch with more retained contacts than this is evaluated by a whole block
# (`eval_patch_block`); smaller ones by one thread (`eval_patch`).
BLOCK_PATCH_MIN_CONTACTS = 32

vec7 = wp.types.vector(length=7, dtype=wp.float32)


@wp.struct
class PatchSums:
    """A patch's running sums over its contacts, all in W at B's COM.

    `cost` ℓ_c [J]; `Gamma_f`, `Gamma_t` the force and moment parts of
    Γ_BBcm_W [N·s, N·m·s]; `ww`, `wv`, `vv` the blocks of G_c.
    """

    cost: wp.float32
    Gamma_f: wp.vec3
    Gamma_t: wp.vec3
    ww: wp.mat33
    wv: wp.mat33
    vv: wp.mat33


@wp.struct
class PatchFrame:
    """The input of a patch's contacts: its bodies' COM velocities in W."""

    v_WB: wp.vec3
    w_WB: wp.vec3
    v_WA: wp.vec3
    w_WA: wp.vec3
    has_A: int
    p_AB: wp.vec3
    Rt: wp.float32


@wp.func
def patch_frame(
    env: int,
    p: int,
    pairs: BodyPairSlots,
    c: ContactData,
    V_WBcm_W: wp.array[wp.spatial_vector],
) -> PatchFrame:
    """Load slot p's body velocities, COM offset, and friction scale."""
    f = PatchFrame()
    bodies_per_env = c.bodies_per_env
    VB = V_WBcm_W[env * bodies_per_env + pairs.body_b_local[env, p]]
    f.w_WB = wp.spatial_bottom(VB)
    f.v_WB = wp.spatial_top(VB)
    lbA = pairs.body_a_local[env, p]
    f.has_A = int(lbA >= 0)
    f.v_WA = wp.vec3(0.0)
    f.w_WA = wp.vec3(0.0)
    if lbA >= 0:
        VA = V_WBcm_W[env * bodies_per_env + lbA]
        f.w_WA = wp.spatial_bottom(VA)
        f.v_WA = wp.spatial_top(VA)
    f.p_AB = pairs.p_AcmBcm_W[env, p]
    f.Rt = c.patch_Rt[env, p]
    return f


@wp.func
def zero_patch_sums() -> PatchSums:
    z = PatchSums()
    z.cost = wp.float32(0.0)
    z.Gamma_f = wp.vec3(0.0)
    z.Gamma_t = wp.vec3(0.0)
    z.ww = wp.mat33(0.0)
    z.wv = wp.mat33(0.0)
    z.vv = wp.mat33(0.0)
    return z


@wp.func
def add_contact(
    env: int,
    slot: int,
    f: PatchFrame,
    c: ContactData,
    dt: wp.float32,
    pair_gamma_W: wp.array2d[wp.vec3],
    acc: PatchSums,
) -> PatchSums:
    """Return `acc` plus one contact's ℓ, Γ, and G shifted to B's COM.

    Also writes the contact's impulse γ on Bc from A [N·s] to
    `pair_gamma_W`.
    """
    p_BC = c.pair_p_BcmC_W[env, slot]

    # Relative velocity v_AcBc_W (Drake: CalcContactVelocities).
    v_rel = f.v_WB + wp.cross(f.w_WB, p_BC)
    if f.has_A != 0:
        p_AC = f.p_AB + p_BC
        v_rel = v_rel - (f.v_WA + wp.cross(f.w_WA, p_AC))

    # Lagged Hunt and Crossley model (Drake: CalcLaggedHuntCrossleyModel).
    n = c.pair_nhat_AB_W[env, slot]
    mu = c.pair_mu_net[env, slot]
    d = c.pair_dissipation[env, slot]
    k_s = c.pair_stiffness[env, slot]
    fe0 = c.pair_fe0[env, slot]
    n0 = c.pair_fn0[env, slot] * dt

    # Friction regularization: Irrotational Contact Fields, v3, Eq. (26).
    # See the pinned references in the implementation README.
    vs = wp.max(c.stiction_tolerance, mu * f.Rt * n0)

    vn = wp.dot(v_rel, n)
    vt = v_rel - vn * n
    vt_soft = wp.sqrt(wp.dot(vt, vt) + vs * vs) - vs
    t_hat = vt / (vt_soft + vs)

    # The impulse is n(vn); the lagged n0 bounds friction.
    gn_pair = hc_impulse_and_derivative(dt, vn, fe0, k_s, d)
    gn = gn_pair[0]
    dgn = gn_pair[1]
    N = hc_antiderivative(dt, vn, fe0, k_s, d)

    gamma = -mu * t_hat * n0 + gn * n
    # Pair Hessian G = c1*(I - t_hat t_hat' - n n') - dgn * n n'
    #               = c1*I - c1*Pt - (c1 + dgn)*Pn.
    c1 = mu * n0 / (vt_soft + vs)
    Gk = (
        c1 * wp.identity(n=3, dtype=wp.float32)
        - c1 * wp.outer(t_hat, t_hat)
        - (c1 + dgn) * wp.outer(n, n)
    )
    pair_gamma_W[env, slot] = gamma  # impulse at C on B from A, in W [N*s]

    # Shift impulse and Hessian from the contact point C to B's COM
    # (Drake: CalcPatchQuantities, ShiftSecondOrderTensor).
    out = acc
    out.cost = acc.cost + mu * vt_soft * n0 - N
    out.Gamma_t = acc.Gamma_t + wp.cross(p_BC, gamma)
    out.Gamma_f = acc.Gamma_f + gamma
    px = wp.skew(p_BC)
    pxG = px * Gk
    out.ww = acc.ww - pxG * px
    out.wv = acc.wv + pxG
    out.vv = acc.vv + Gk
    return out


@wp.func
def store_patch(
    env: int,
    p: int,
    f: PatchFrame,
    sums: PatchSums,
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
):
    """Write a patch's sums to its slot of the body-pair pools."""
    slot_cost[env, p] = sums.cost
    Gamma_BBcm_W[env, p] = wp.spatial_vector(sums.Gamma_f, sums.Gamma_t)
    # ShiftSpatialForce(Gamma_BBcm_W, p_AB): the same impulse about A's COM.
    minus_Gamma_AAcm_W[env, p] = wp.spatial_vector(
        sums.Gamma_f, sums.Gamma_t + wp.cross(f.p_AB, sums.Gamma_f)
    )
    G_ww[env, p] = sums.ww
    G_wv[env, p] = sums.wv
    G_vv[env, p] = sums.vv


@wp.func
def eval_patch(
    env: int,
    p: int,
    pairs: BodyPairSlots,
    c: ContactData,
    dt: wp.float32,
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

    Evaluates slot p of environment env on one thread, looping over its
    patch's contacts and accumulating the sums in the module docstring.
    Everything is in W; no contact frame is formed.

    Outputs, per (env, slot): `slot_cost` ℓ_c [J]; `Gamma_BBcm_W` [N·s;
    N·m·s]; `minus_Gamma_AAcm_W` = Φ(p_AcmBcm_W)ᵀ Γ_BBcm_W; the blocks
    `G_vv`, `G_wv`, `G_ww`. Per contact: `pair_gamma_W`, the impulse γ on Bc
    from A [N·s], for force output. Slots with no retained contacts
    (including every slot outside contact's range) are left untouched.
    """
    count = c.patch_pair_count_eff[env, p]
    if count == 0:
        # No zero-fill: every consumer of these pools skips an inactive slot.
        return
    f = patch_frame(env, p, pairs, c, V_WBcm_W)
    start = c.patch_pair_start[env, p]
    sums = zero_patch_sums()
    for j in range(count):
        sums = add_contact(env, start + j, f, c, dt, pair_gamma_W, sums)
    store_patch(
        env,
        p,
        f,
        sums,
        slot_cost,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
        G_ww,
        G_wv,
        G_vv,
    )


@wp.func
def eval_patch_block(
    env: int,
    p: int,
    lane: int,
    stride: int,
    pairs: BodyPairSlots,
    c: ContactData,
    dt: wp.float32,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    pair_gamma_W: wp.array2d[wp.vec3],
):
    """`eval_patch` with the patch's contacts split over a block's lanes.

    Lane `lane` of `stride` sums every `stride`-th contact; the partial sums
    are added with `wp.tile_sum`, in an order fixed by the block width, and
    lane 0 stores the result. Block-collective: every lane must call it with
    the same p, and the patch must have retained contacts.
    """
    f = patch_frame(env, p, pairs, c, V_WBcm_W)
    start = c.patch_pair_start[env, p]
    count = c.patch_pair_count_eff[env, p]
    sums = zero_patch_sums()
    for j in range(lane, count, stride):
        sums = add_contact(env, start + j, f, c, dt, pair_gamma_W, sums)
    head = vec7(
        sums.cost,
        sums.Gamma_f[0],
        sums.Gamma_f[1],
        sums.Gamma_f[2],
        sums.Gamma_t[0],
        sums.Gamma_t[1],
        sums.Gamma_t[2],
    )
    head = wp.tile_extract(wp.tile_sum(wp.tile(head, preserve_type=True)), 0)
    ww = wp.mat33(sums.ww)
    wv = wp.mat33(sums.wv)
    vv = wp.mat33(sums.vv)
    ww = wp.tile_extract(wp.tile_sum(wp.tile(ww, preserve_type=True)), 0)
    wv = wp.tile_extract(wp.tile_sum(wp.tile(wv, preserve_type=True)), 0)
    vv = wp.tile_extract(wp.tile_sum(wp.tile(vv, preserve_type=True)), 0)
    if lane == 0:
        total = PatchSums()
        total.cost = head[0]
        total.Gamma_f = wp.vec3(head[1], head[2], head[3])
        total.Gamma_t = wp.vec3(head[4], head[5], head[6])
        total.ww = ww
        total.wv = wv
        total.vv = vv
        store_patch(
            env,
            p,
            f,
            total,
            slot_cost,
            Gamma_BBcm_W,
            minus_Gamma_AAcm_W,
            G_ww,
            G_wv,
            G_vv,
        )


@wp.kernel(module="unique", enable_backward=False)
def eval_patch_per_slot(
    active: wp.array[int],
    pairs: BodyPairSlots,
    c: ContactData,
    dt: wp.float32,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    pair_gamma_W: wp.array2d[wp.vec3],
):
    """One thread per (env, slot), every patch on one thread; see `eval_patch`.

    For many environments, which fill the device without splitting a patch.
    """
    env, p = wp.tid()
    if p < c.slot_base or p >= pairs.env_active_count[env]:
        return
    if active[env] == 0:
        return
    eval_patch(
        env,
        p,
        pairs,
        c,
        dt,
        V_WBcm_W,
        slot_cost,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
        G_ww,
        G_wv,
        G_vv,
        pair_gamma_W,
    )


@wp.kernel(module="unique", enable_backward=False)
def eval_patch_quantities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    c: ContactData,
    dt: wp.float32,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    pair_gamma_W: wp.array2d[wp.vec3],
):
    """Evaluate every live patch of env with one block of `stride` lanes.

    Contact's live patches are its slots up to `env_active_count`. A patch
    of at most `BLOCK_PATCH_MIN_CONTACTS` contacts goes to one lane
    (`eval_patch`), the lanes striding over patches; a larger one is split
    over the whole block (`eval_patch_block`). Block-collective: every lane
    must call it. The branch around the block form tests a count every lane
    reads alike.
    """
    env, lane = wp.tid()
    if active[env] == 0:
        return
    stride = wp.block_dim()
    end = pairs.env_active_count[env]
    for p in range(c.slot_base + lane, end, stride):
        if c.patch_pair_count_eff[env, p] <= BLOCK_PATCH_MIN_CONTACTS:
            eval_patch(
                env,
                p,
                pairs,
                c,
                dt,
                V_WBcm_W,
                slot_cost,
                Gamma_BBcm_W,
                minus_Gamma_AAcm_W,
                G_ww,
                G_wv,
                G_vv,
                pair_gamma_W,
            )
    for p in range(c.slot_base, end):
        if c.patch_pair_count_eff[env, p] > BLOCK_PATCH_MIN_CONTACTS:
            eval_patch_block(
                env,
                p,
                lane,
                stride,
                pairs,
                c,
                dt,
                V_WBcm_W,
                slot_cost,
                Gamma_BBcm_W,
                minus_Gamma_AAcm_W,
                G_ww,
                G_wv,
                G_vv,
                pair_gamma_W,
            )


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

    vs = wp.max(c.stiction_tolerance, mu * patch_Rt[env, p] * n0)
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


__all__ = ["eval_patch", "eval_patch_quantities", "pair_trial_terms"]
