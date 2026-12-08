"""Slot storage and velocity kernels shared by all body-pair constraints.

Each body-pair row occupies a slot. A slot records bodies A and B, the
offset p_AcmBcm_W, and whether it is active this step (`BodyPairSlots`).
Every member writes the same per-slot outputs (`BodyPairPools`): ℓ_c, the
impulse Γ_BBcm_W, the negated A-side impulse -Γ_AAcm_W, and the curvature
G_c about Bcm, stored as three 3x3 blocks. In [linear; angular] order,

    G_c = [[G_vv, G_wvᵀ],
           [G_wv, G_ww]]      [kg, kg·m; kg·m, kg·m²].

The slot Jacobian J_c = J_B - Φ(p_AcmBcm_W) J_A is never stored; it is
evaluated column by column from the body Jacobians (`pair_jacobian_column`).
Arrays indexed by slot have shape [E, S]; arrays indexed by body have
shape [E·B] for B bodies per environment.
"""

from dataclasses import dataclass

import warp as wp

from drake_warp.dynamics.stage import (
    BodySpan,
    DynamicsResult,
    has_identity_jacobian,
    packed_column,
)

wp.set_module_options({"enable_backward": False})


@wp.struct
class BodyPairSlots:
    """The body pair and activity of every slot.

    `solve/` maps body-pair rows through J using only this struct and
    `BodyPairPools`, never a member's own data. Each member writes only its
    own slot range.
    """

    # Slots per env (S) and bodies per env.
    num_slots: int
    bodies_per_env: int

    # --- Per-(env, slot) topology, shape [E, S] ---
    body_b_local: wp.array2d[int]  # env-local index of body B (the
    #   always-dynamic body of the pair).
    body_a_local: wp.array2d[int]  # env-local index of body A, or
    #   -1 if A is anchored (welded to the world).
    p_AcmBcm_W: wp.array2d[wp.vec3]  # p_AcmBcm_W. Unread where A is
    #   anchored.                                                           [m]
    active: wp.array2d[int]  # 1 iff the slot contributes a term
    #   this step. Cleared by the set, set by the member that owns the slot.

    # --- Per-env, shape [E] ---
    env_active_count: wp.array[int]  # only slots [0, count) can be
    #   active, so the Hessian contracts rows [0, 6*count). An upper bound:
    #   slots inside the prefix are still gated by `active`.

    # --- Per-body, shape [E*B] ---
    body_active: wp.array[int]  # 1 iff the body belongs to an active
    #   slot this step. Gates per-body Jacobian work; a body flagged 0 may
    #   hold a stale `body_jacobian` block, which must not be read.


@dataclass(frozen=True)
class BodyPairPools:
    """Per-slot inputs and outputs of `BodyPairConstraint.evaluate`.

    Owned by the solve (`solve/buffers.py`). The outputs are the only solver
    buffers a body-pair constraint writes. All are expressed in W.
    """

    # V_WBcm_W at the iterate, [E*B] spatial_vector [m/s; rad/s]. Input.
    V_WBcm_W: wp.array
    # ℓ_c per slot, [E, S] float32 [J].
    cost: wp.array
    # Γ_BBcm_W, impulse on B at Bcm, [E, S] spatial_vector [N·s; N·m·s].
    Gamma_BBcm_W: wp.array
    # -Γ_AAcm_W = Φ(p_AcmBcm_W)ᵀ Γ_BBcm_W, the negated impulse on A at Acm,
    # [E, S] spatial_vector. Assembly subtracts it.
    minus_Gamma_AAcm_W: wp.array
    # Blocks of G_c about Bcm (see module docstring), [E, S] mat33:
    G_ww: wp.array  # angular-angular [kg·m²]
    G_wv: wp.array  # angular-linear [kg·m]
    G_vv: wp.array  # linear-linear [kg]


@dataclass(frozen=True)
class BodyPairBuildContext:
    """Per-step inputs shared by every body-pair member's `build`.

    Configuration-dependent inputs (`body_q`, input velocities) come from
    the `Dynamics` stage each member holds, which must have run this step.
    """

    contacts: object  # a `newton.Contacts`, or None for no contact this step
    dt: float  # time step h [s]


# -- Body Jacobian access ------------------------------------------------


@wp.func
def _body_span(dyn: DynamicsResult, body: int) -> BodySpan:
    """Constraint view of one body's structurally supported DOFs."""
    if dyn.body_cols[body] == 0:
        return BodySpan(0, 0, 0, -1)
    lookup = dyn.body_lookup[body]
    if has_identity_jacobian(dyn, body):
        lookup = -2
    return BodySpan(
        dyn.body_local_dof_start[body],
        dyn.body_cols[body],
        dyn.body_src_row_start[body],
        lookup,
    )


@wp.kernel
def slot_spans(
    pairs: BodyPairSlots,
    dyn: DynamicsResult,
    span_b: wp.array2d[BodySpan],
    span_a: wp.array2d[BodySpan],
):
    """One thread per (env, slot): its bodies' Jacobian spans for this step.

    Writes `_body_span` of B to `span_b` and of A to `span_a`, or zeros
    (no columns) for an inactive slot and an anchored A. Slot topology and
    the Jacobian layout are fixed within a step, so the per-DOF gradient
    rows read these records instead of each slot's topology and layout.
    """
    env, p = wp.tid()
    if p >= pairs.num_slots:
        return
    none = BodySpan(0, 0, 0, -1)
    span_b[env, p] = none
    span_a[env, p] = none
    if pairs.active[env, p] == 0:
        return
    B = pairs.bodies_per_env
    span_b[env, p] = _body_span(dyn, env * B + pairs.body_b_local[env, p])
    lbA = pairs.body_a_local[env, p]
    if lbA >= 0:
        span_a[env, p] = _body_span(dyn, env * B + lbA)


@wp.func
def _span_column(
    body_jac: wp.array[wp.float32], span: BodySpan, k: int
) -> wp.spatial_vector:
    """Read packed column k of the body Jacobian."""
    zero = wp.spatial_vector(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )
    if span[3] == -2:
        # Identity Jacobian: column k is the k-th unit spatial vector.
        x = zero
        x[k] = wp.float32(1.0)
        return x
    base = span[2] + 6 * k
    return wp.spatial_vector(
        body_jac[base + 0],
        body_jac[base + 1],
        body_jac[base + 2],
        body_jac[base + 3],
        body_jac[base + 4],
        body_jac[base + 5],
    )


@wp.func
def _pair_column(
    rb: BodySpan,
    ra: BodySpan,
    col: int,
    pairs: BodyPairSlots,
    env: int,
    slot: int,
    dyn: DynamicsResult,
) -> wp.spatial_vector:
    """J_B[:, col] − Φ(offset) J_A[:, col], with absent columns zero."""
    body_jac = dyn.body_jacobian
    xv = wp.vec3(0.0)
    xw = wp.vec3(0.0)
    kb = packed_column(dyn, rb, col)
    if kb >= 0:
        XB = _span_column(body_jac, rb, kb)
        xv = wp.spatial_top(XB)
        xw = wp.spatial_bottom(XB)
    ka = packed_column(dyn, ra, col)
    if ka >= 0:
        XA = _span_column(body_jac, ra, ka)
        aw = wp.spatial_bottom(XA)
        xw = xw - aw
        xv = xv - (
            wp.spatial_top(XA) + wp.cross(aw, pairs.p_AcmBcm_W[env, slot])
        )
    return wp.spatial_vector(xv, xw)


@wp.func
def pair_jacobian_column_spans(
    env: int,
    slot: int,
    col: int,
    pairs: BodyPairSlots,
    span_b: wp.array2d[BodySpan],
    span_a: wp.array2d[BodySpan],
    dyn: DynamicsResult,
) -> wp.spatial_vector:
    return _pair_column(
        span_b[env, slot],
        span_a[env, slot],
        col,
        pairs,
        env,
        slot,
        dyn,
    )


@wp.func
def pair_jacobian_column(
    env: int,
    slot: int,
    col: int,
    pairs: BodyPairSlots,
    dyn: DynamicsResult,
) -> wp.spatial_vector:
    """Return the body-pair Jacobian column for one env-local DOF."""
    if pairs.active[env, slot] == 0:
        return wp.spatial_vector()
    first = env * pairs.bodies_per_env
    rb = _body_span(dyn, first + pairs.body_b_local[env, slot])
    ra = BodySpan(0, 0, 0, -1)
    a = pairs.body_a_local[env, slot]
    if a >= 0:
        ra = _body_span(dyn, first + a)
    return _pair_column(rb, ra, col, pairs, env, slot, dyn)


# -- Body spatial velocities ------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def body_spatial_velocities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    dyn: DynamicsResult,
    v_flat: wp.array[wp.float32],
    dof_per_env: int,
    V_off: wp.array[wp.spatial_vector],
    off_scale: wp.float32,
    V_WBcm_W: wp.array[wp.spatial_vector],
):
    """Compute V_WBcm_W = J_B v + s·b_B for every flagged body.

    One thread per body (flat index over all environments). Skips converged
    environments and bodies not flagged in `pairs.body_active`. Only the
    body's own DOF columns are summed; a body whose Jacobian is the identity
    (a lone FREE root) copies its six DOF velocities directly.

    `V_off` holds b_B, the body velocity from prescribed root motion, which
    no DOF carries. Pass `off_scale` s = 1 to map a velocity v, and s = 0 to
    map a direction Δv.

    Outputs:
        V_WBcm_W: [E*B] spatial_vector [m/s; rad/s].
    """
    # These read the velocity rows, not the constraint rows: a kinematic body
    # still contributes its own velocity to a constraint.
    body_active = pairs.body_active
    bodies_per_env = pairs.bodies_per_env
    body_jac = dyn.body_jacobian
    body_src_row_start = dyn.velocity_src_row_start
    body_local_dof_start = dyn.body_local_dof_start
    body_cols = dyn.body_nnz
    body = wp.tid()
    env = body // bodies_per_env
    if active[env] == 0:
        return
    # Only bodies in an active slot need a spatial velocity; every V_WBcm_W
    # reader
    # guards on the same `pairs.active`.
    if body_active[body] == 0:
        return
    base = env * dof_per_env
    dof_start = body_local_dof_start[body]

    if has_identity_jacobian(dyn, body):
        V_WBcm_W[body] = (
            wp.spatial_vector(
                v_flat[base + dof_start + 0],
                v_flat[base + dof_start + 1],
                v_flat[base + dof_start + 2],
                v_flat[base + dof_start + 3],
                v_flat[base + dof_start + 4],
                v_flat[base + dof_start + 5],
            )
            + off_scale * V_off[body]
        )
        return

    # Row-indexed rather than named lin/ang: J's six rows and the spatial
    # vector's six components share a layout.
    r0 = wp.float32(0.0)
    r1 = wp.float32(0.0)
    r2 = wp.float32(0.0)
    r3 = wp.float32(0.0)
    r4 = wp.float32(0.0)
    r5 = wp.float32(0.0)
    cols = body_cols[body]
    src = body_src_row_start[body]
    # Column j's six rows are six consecutive elements, so each iteration is
    # one contiguous 24-byte read.
    for j in range(cols):
        vj = v_flat[dyn.jacobian_dof[src // 6 + j]]
        k = src + 6 * j
        r0 += body_jac[k + 0] * vj
        r1 += body_jac[k + 1] * vj
        r2 += body_jac[k + 2] * vj
        r3 += body_jac[k + 3] * vj
        r4 += body_jac[k + 4] * vj
        r5 += body_jac[k + 5] * vj
    V_WBcm_W[body] = (
        wp.spatial_vector(r0, r1, r2, r3, r4, r5) + off_scale * V_off[body]
    )


@wp.kernel(module="unique", enable_backward=False)
def advance_body_velocities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    alpha: wp.array[wp.float32],
    delta_V_WBcm_W: wp.array[wp.spatial_vector],
    V_WBcm_W: wp.array[wp.spatial_vector],
):
    """Apply an accepted step to body velocities: V_WBcm_W += α J_B Δv.

    J is fixed during the solve, so J(v + αΔv) = Jv + α(JΔv) avoids
    re-forming Jv. One thread per body; the same guards as
    `body_spatial_velocities`. `alpha` is per environment.
    """
    body_active = pairs.body_active
    bodies_per_env = pairs.bodies_per_env
    body = wp.tid()
    env = body // bodies_per_env
    if active[env] == 0:
        return
    if body_active[body] == 0:
        return
    V_WBcm_W[body] = V_WBcm_W[body] + alpha[env] * delta_V_WBcm_W[body]


@wp.kernel(module="unique", enable_backward=False)
def pair_relative_velocities(
    active: wp.array[int],
    pairs: BodyPairSlots,
    V_WBcm_W: wp.array[wp.spatial_vector],
    V_ABcm_W: wp.array2d[wp.spatial_vector],
):
    """Compute V_ABcm_W = V_WBcm_W - Φ(p_AcmBcm_W) V_WAcm_W per slot.

    One thread per (env, slot). Given the body images of Δv instead, it
    produces the slot images of Δv. Inactive slots are left stale; every
    reader skips them on the same `active` test.
    """
    bodies_per_env = pairs.bodies_per_env
    env, slot = wp.tid()
    if slot >= pairs.num_slots:
        return
    if active[env] == 0:
        return
    if pairs.active[env, slot] == 0:
        return
    bB = env * bodies_per_env + pairs.body_b_local[env, slot]
    VB = V_WBcm_W[bB]
    w = wp.spatial_bottom(VB)
    v = wp.spatial_top(VB)
    lbA = pairs.body_a_local[env, slot]
    if lbA >= 0:
        VA = V_WBcm_W[env * bodies_per_env + lbA]
        wA = wp.spatial_bottom(VA)
        vA = wp.spatial_top(VA)
        w = w - wA
        v = v - (vA + wp.cross(wA, pairs.p_AcmBcm_W[env, slot]))
    V_ABcm_W[env, slot] = wp.spatial_vector(v, w)


# -- Constraint Hessian (dense reference version) -----------------------


@wp.kernel(module="unique", enable_backward=False)
def accumulate_pair_hessian_dense(
    pairs: BodyPairSlots,
    dyn: DynamicsResult,
    dof_per_env: int,
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    hessian_c: wp.array3d[wp.float32],
):
    """Reference body-pair Hessian Σ_slots J_cᵀ G_c J_c, entry by entry.

    One thread per (env, i, j), O(n² S) work per environment. Used by tests
    to check the solve's tiled contraction; the solve does not call it.

    Outputs:
        hessian_c: [E, n, n] float32 [kg, kg·m, kg·m²].
    """
    env, i, j = wp.tid()
    if i >= dof_per_env or j >= dof_per_env:
        return

    h = wp.float32(0.0)
    for slot in range(pairs.num_slots):
        if pairs.active[env, slot] == 0:
            continue

        Xi = pair_jacobian_column(env, slot, i, pairs, dyn)
        Xj = pair_jacobian_column(env, slot, j, pairs, dyn)

        # X_i' G_Bp X_j with G_Bp = [Gww, Gwv; Gwv', Gvv].
        Gwv = G_wv[env, slot]
        top = G_ww[env, slot] * wp.spatial_bottom(Xj) + Gwv * wp.spatial_top(Xj)
        bottom = wp.transpose(Gwv) * wp.spatial_bottom(Xj) + G_vv[
            env, slot
        ] * wp.spatial_top(Xj)
        h += wp.dot(wp.spatial_bottom(Xi), top) + wp.dot(
            wp.spatial_top(Xi), bottom
        )

    hessian_c[env, i, j] = h


__all__ = [
    "BodyPairBuildContext",
    "BodyPairPools",
    "BodyPairSlots",
    "accumulate_pair_hessian_dense",
    "advance_body_velocities",
    "body_spatial_velocities",
    "pair_jacobian_column",
    "pair_jacobian_column_spans",
    "pair_relative_velocities",
    "slot_spans",
]
