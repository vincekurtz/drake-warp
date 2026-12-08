"""Newton-loop kernels: setup, gradient and Hessian assembly, convergence.

Notation follows `solve/__init__.py`. The gradient ∇ℓ = A v - r - j and the
Hessian H = A + Σ_c J_cᵀ G_c J_c are assembled per environment. For a
body-pair slot s, J_s = J_B - Φ(p_AcmBcm_W) J_A is never stored; its columns
are formed on the fly (`pair_jacobian_column`). Kernels read only the shared
`BodyPairSlots` and slot pools, so contact and loop closures are contracted
together over one slot range.

Two Hessian paths exist: a cooperative-tile assembly, one environment per
block with operands staged in shared memory, and, for environments too wide
for that tile, a blocked contraction of the slot products, one block per
tile of H (`make_blocked_hessian_products`), followed by a thread-per-entry
pass that adds the remaining terms and applies the Jacobi scaling.
`pack_pair_hessian_products` packs the slot Jacobians from the slot
topology for tests that contract them independently.

Both assemble H in the dense solve space (`solve/__init__.py`): row k is
DOF `dense_dofs[k]`, and `dof_dense[i]` is DOF i's row, or -1 for a
loop-closure dummy DOF, whose row of H is diagonal and is solved by
`scatter_direction`. Arrays named `*_dense` are in solve space; the rest
are in DOF order.
"""

from functools import cache

import warp as wp

from drake_warp.constraints.pairs import (
    BodyPairSlots,
    pair_jacobian_column,
    pair_jacobian_column_spans,
)
from drake_warp.dynamics.stage import (
    BodySpan,
    DynamicsResult,
    dynamics_diag,
    dynamics_row_dot,
    packed_column,
)
from drake_warp.solve.status import SolveStatus

wp.set_module_options({"enable_backward": False})


@wp.func_native("WP_TILE_SYNC();")
def _block_barrier():
    pass


@wp.struct
class SolveMomentum:
    """Read-only view of A for assembling H in solve space.

    FreeMotion owns the packed M values [E, structural pairs]. The solve
    owns the shared [n, n] index into M (-1 for a structural zero) and the
    per-step [E, n] diagonal of A. Entries have the mixed units of M.
    """

    mass: wp.array2d[wp.float32]
    index: wp.array2d[int]
    diagonal: wp.array2d[wp.float32]


@wp.func
def momentum_entry(a: SolveMomentum, env: int, i: int, j: int) -> wp.float32:
    if i == j:
        return a.diagonal[env, i]
    slot = a.index[i, j]
    if slot >= 0:
        return a.mass[env, slot]
    return wp.float32(0.0)


@wp.kernel(module="unique", enable_backward=False)
def compute_scale(
    dof_per_env: int,
    dyn: DynamicsResult,
    d_scale: wp.array2d[wp.float32],
    a_inv_diag: wp.array2d[wp.float32],
    dof_dense: wp.array[int],
    solve_diagonal: wp.array2d[wp.float32],
):
    """One thread per (env, DOF): D = diag(A)^(-1/2) and diag(A)⁻¹.

    Writes `d_scale[env, i] = 1/sqrt(A_ii)` [1/sqrt(kg) or 1/sqrt(kg·m²)] and
    `a_inv_diag[env, i] = 1/A_ii` [1/kg or 1/(kg·m²)], with A_ii clamped
    below at 10⁻²⁰. D ∇ℓ and D⁻¹ v both have units sqrt(J), so one tolerance
    serves every convergence test. 1/A_ii is the inverse-inertia weight w of
    the near-rigid DOF rows.
    """
    env, i = wp.tid()
    aii = dynamics_diag(dyn, env, dof_per_env, i)
    k = dof_dense[i]
    if k >= 0:
        solve_diagonal[env, k] = aii
    aii = max(aii, wp.float32(1.0e-20))
    di = wp.float32(1.0) / wp.sqrt(aii)
    d_scale[env, i] = di
    a_inv_diag[env, i] = di * di


@wp.kernel(module="unique", enable_backward=False)
def init_newton_state(
    newton_active: wp.array[int],
    converged_env: wp.array[int],
    iterations_env: wp.array[int],
    ls_iterations_total: wp.array[int],
    alpha: wp.array[wp.float32],
    ls_status: wp.array[int],
    hessian_iteration: wp.array[int],
):
    """One thread per env: reset the solve diagnostics.

    Marks every environment active, clears the iteration counters and α,
    sets `ls_status` to CONVERGED and `hessian_iteration` to -1 (none
    assembled).
    """
    env = wp.tid()
    iterations_env[env] = 0
    ls_iterations_total[env] = 0
    newton_active[env] = 1
    converged_env[env] = 0
    alpha[env] = wp.float32(0.0)
    ls_status[env] = int(SolveStatus.CONVERGED)
    hessian_iteration[env] = -1


# Step floor in ulps of the momentum scale. At the minimizer the gradient
# `A v - r - j` is the rounding left by terms of the scale's size, and the step
# it drives moves `D^-1 v` by a few ulps of that scale; eight leaves margin for
# the reductions and stays an order of magnitude under the default tolerance.
_STEP_FLOOR_ULPS = 8.0
_FLOAT32_EPS = 1.1920929e-7


#: The five squared norms the convergence test reads, per environment:
#: ‖D ∇ℓ‖², ‖D r‖², ‖D A v‖², ‖D j‖² and ‖D⁻¹ 1‖² [J or kg-weighted].
ConvergenceSums = wp.types.vector(length=5, dtype=wp.float32)


@wp.func
def convergence_terms(
    env: int,
    i: int,
    d_scale: wp.array2d[wp.float32],
    grad: wp.array2d[wp.float32],
    r_env: wp.array2d[wp.float32],
    constraint_impulse: wp.array2d[wp.float32],
    dof_impulse: wp.array2d[wp.float32],
) -> ConvergenceSums:
    """DOF i's share of each of the five `ConvergenceSums`.

    j = `constraint_impulse + dof_impulse`; A v is not stored and is
    recovered as ∇ℓ + r + j, since ∇ℓ = A v - r - j.
    """
    di = d_scale[env, i]
    gi = grad[env, i]
    ri = r_env[env, i]
    ji = constraint_impulse[env, i] + dof_impulse[env, i]
    pi = gi + ri + ji
    return ConvergenceSums(
        di * gi * di * gi,
        di * ri * di * ri,
        di * pi * di * pi,
        di * ji * di * ji,
        wp.float32(1.0) / (di * di),
    )


@wp.kernel(module="unique", enable_backward=False)
def update_active_conditional(
    max_iterations: int,
    closing_an_iteration: int,
    tolerance: wp.float32,
    conv_sums: wp.array[ConvergenceSums],
    alpha: wp.array[wp.float32],
    dell0: wp.array[wp.float32],
    step_norm_sq: wp.array[wp.float32],
    direction_kind: wp.array[int],
    ls_iterations: wp.array[int],
    ls_status: wp.array[int],
    ls_iterations_total: wp.array[int],
    iterations_env: wp.array[int],
    newton_active: wp.array[int],
    converged_env: wp.array[int],
    scaled_tolerance: wp.array[wp.float32],
    active_count: wp.array[int],
    hessian_iteration: wp.array[int],
):
    """One thread per env: close the last iteration and test convergence.

    With m, s, θ and θ_Δ as defined in `solve/__init__.py` (ε = `tolerance`,
    j = `constraint_impulse + dof_impulse`, and A v recovered as
    ∇ℓ + r + j), the environment converges when

        1. gradient:   ‖D ∇ℓ‖ ≤ θ
        2. decrement:  -∇ℓᵀΔv ≤ θ²      (k > 0, Newton direction only)
        3. step:       max(1, α) ‖D⁻¹ Δv‖ ≤ θ_Δ  (k > 0)

    Test 2 uses the full direction, independent of α; the diagonal fallback
    has no decrement interpretation. Test 3's scale omits ‖D j‖: before
    convergence a stiff contact can carry an impulse far above the momentum
    terms while its curvature keeps the step small, and a threshold scaled
    by that impulse would stop early.

    The squared norms come from `conv_sums` (see `convergence_terms`),
    reduced over the environment's DOFs by `reduce_state_terms` at the
    current iterate.

    The environment is deactivated, with a `SolveStatus` in `ls_status`, on
    convergence (CONVERGED), when the last search returned α ≤ 0 or a
    non-descent direction (REJECTED_DIRECTION, unless a search error was
    already recorded), when ‖D⁻¹ α Δv‖ is at or below the float32 floor
    8·eps32·m (STAGNATION), or after `max_iterations` iterations
    (NEWTON_ITERATION_LIMIT, unless a search error was recorded). Otherwise
    it increments `active_count[0]`, which drives the graph's while loop.

    `closing_an_iteration` is 0 for the check before the first iteration
    and 1 afterward, when it also advances `iterations_env`,
    `ls_iterations_total` and `hessian_iteration`. `direction_kind` is the
    factorization's usability flag (1 for a Newton direction). θ is stored
    in `scaled_tolerance`.
    """
    env = wp.tid()
    if newton_active[env] == 0:
        return

    if closing_an_iteration != 0:
        # H was assembled at v_k before this iteration's accepted step.
        hessian_iteration[env] = iterations_env[env]
        iterations_env[env] = iterations_env[env] + 1
        ls_iterations_total[env] = ls_iterations_total[env] + ls_iterations[env]

    k = iterations_env[env]
    sums = conv_sums[env]
    gnorm_sq = sums[0]
    rnorm_sq = sums[1]
    pnorm_sq = sums[2]
    jnorm_sq = sums[3]
    unit_sq = sums[4]
    momentum = wp.sqrt(wp.max(rnorm_sq, pnorm_sq))
    scale = wp.max(momentum, wp.sqrt(jnorm_sq))
    unit = wp.sqrt(unit_sq)
    tol = tolerance * (unit + scale)
    scaled_tolerance[env] = tol

    # 1. Gradient.
    if wp.sqrt(gnorm_sq) <= tol:
        newton_active[env] = 0
        converged_env[env] = 1
        ls_status[env] = int(SolveStatus.CONVERGED)
        return

    if k > 0:
        # A rejected search cannot satisfy a step-based convergence criterion.
        # A saturated search (-5) that still returned a positive step along a
        # descent direction lowered the cost, so it is accepted.
        if alpha[env] <= wp.float32(0.0) or dell0[env] >= wp.float32(0.0):
            newton_active[env] = 0
            if ls_status[env] == 0:
                ls_status[env] = int(SolveStatus.REJECTED_DIRECTION)
            return
        # 2. Decrease predicted along the full Newton direction.
        # A diagonal fallback has no Newton-decrement interpretation.
        if direction_kind[env] == 1 and -dell0[env] <= tol * tol:
            newton_active[env] = 0
            converged_env[env] = 1
            ls_status[env] = int(SolveStatus.CONVERGED)
            return
        # 3. Both the full direction and the accepted step must be small.
        step_norm = wp.sqrt(step_norm_sq[env])
        step_tol = tolerance * momentum
        if step_norm <= wp.min(alpha[env], wp.float32(1.0)) * step_tol:
            newton_active[env] = 0
            converged_env[env] = 1
            ls_status[env] = int(SolveStatus.CONVERGED)
            return
        # Float32 resolution of the accepted step.
        step_floor = wp.float32(_STEP_FLOOR_ULPS * _FLOAT32_EPS) * momentum
        if step_norm <= step_floor:
            newton_active[env] = 0
            ls_status[env] = int(SolveStatus.STAGNATION)
            return

    if k >= max_iterations:
        # Iteration budget exhausted; `converged_env[env]` stays 0. A
        # saturated final search keeps its more specific status.
        newton_active[env] = 0
        if ls_status[env] == 0:
            ls_status[env] = int(SolveStatus.NEWTON_ITERATION_LIMIT)
        wp.printf(
            "[WARNING] SolverDrake: env %d hit newton_max_iterations (%d) "
            "without converging\n",
            env,
            max_iterations,
        )
        return

    wp.atomic_add(active_count, 0, 1)


@wp.kernel(module="unique", enable_backward=False)
def pack_pair_hessian_products(
    first_env: int,
    active: wp.array[int],
    pairs: BodyPairSlots,
    dyn: DynamicsResult,
    dense_dof: int,
    dense_dofs: wp.array[int],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    J_pack: wp.array3d[wp.float32],
    GJ_pack: wp.array3d[wp.float32],
):
    """One thread per (env, slot p, solve column c): pack the GEMM operands.

    Writes the column of the slot Jacobian J_p and of G_p J_p for DOF
    `dense_dofs[c]` into column c, rows 6p..6p+5, of `J_pack` and `GJ_pack`
    ([batch, 6S, n], n = `dense_dof`), so the body-pair part of the dense
    Hessian is the row contraction

        Σ_p J_pᵀ G_p J_p = J_packᵀ GJ_pack.

    Rows are written only for slots below `env_active_count`; an inactive
    slot inside that prefix still gets its (zero-impulse) rows, since the
    contraction reads them.
    """
    batch_env, p, c = wp.tid()
    env = first_env + batch_env
    if p >= pairs.num_slots or c >= dense_dof:
        return
    if active[env] == 0:
        return
    # `hessian_from_products` contracts only rows [0, 6*n_active), so slots
    # past the active count need neither values nor a zero fill. Slots inside
    # that range do: one can be inactive (a contact patch emptied by a
    # pair-capacity overflow, a slack distance row), and its rows are
    # contracted regardless.
    if p >= pairs.env_active_count[env]:
        return

    row0 = 6 * p

    # Exactly zero outside the slot's two dof spans, so the products below are
    # zero there and the rows need no separate zero fill.
    X = pair_jacobian_column(env, p, dense_dofs[c], pairs, dyn)
    xv = wp.spatial_top(X)
    xw = wp.spatial_bottom(X)

    Gwv = G_wv[env, p]
    gw = G_ww[env, p] * xw + Gwv * xv
    gv = wp.transpose(Gwv) * xw + G_vv[env, p] * xv

    J_pack[batch_env, row0 + 0, c] = xv[0]
    J_pack[batch_env, row0 + 1, c] = xv[1]
    J_pack[batch_env, row0 + 2, c] = xv[2]
    J_pack[batch_env, row0 + 3, c] = xw[0]
    J_pack[batch_env, row0 + 4, c] = xw[1]
    J_pack[batch_env, row0 + 5, c] = xw[2]
    GJ_pack[batch_env, row0 + 0, c] = gv[0]
    GJ_pack[batch_env, row0 + 1, c] = gv[1]
    GJ_pack[batch_env, row0 + 2, c] = gv[2]
    GJ_pack[batch_env, row0 + 3, c] = gw[0]
    GJ_pack[batch_env, row0 + 4, c] = gw[1]
    GJ_pack[batch_env, row0 + 5, c] = gw[2]


@wp.kernel(module="unique", enable_backward=False)
def scatter_direction(
    active: wp.array[int],
    dyn: DynamicsResult,
    dof_per_env: int,
    dof_dense: wp.array[int],
    dv_dense: wp.array2d[wp.float32],
    dof_hdiag: wp.array2d[wp.float32],
    grad: wp.array2d[wp.float32],
    usable: wp.array[int],
    rel_shift: wp.float32,
    hessian: wp.array3d[wp.float32],
    dv: wp.array2d[wp.float32],
):
    """One thread per (env, DOF i): Δv_i in DOF order.

    A DOF of the dense system copies its solved Δv from `dv_dense`. A
    loop-closure dummy DOF (`dof_dense[i]` < 0) has no M block, body
    Jacobian column, or clique row, so its row of H is
    H_ii = A_ii + (DOF-constraint diagonal)_i alone, which is written to
    `hessian`. Its row of (S H S + ε_H I) y = -S ∇ℓ decouples, and
    Δv_i = S_ii y_i is what a dense solve would return for it. `usable` is
    the dense system's flag: a Newton direction (1) takes that Δv_i, the
    fallback (0) takes -S_ii² ∇ℓ_i, and an unusable direction (-1) takes 0,
    so Δv stays one direction.
    """
    env, i = wp.tid()
    if active[env] == 0:
        return
    k = dof_dense[i]
    if k >= 0:
        dv[env, i] = dv_dense[env, k]
        return
    h = dynamics_diag(dyn, env, dof_per_env, i) + dof_hdiag[env, i]
    hessian[env, i, i] = h
    # S_ii as `make_padded_solve_kernels` computes it.
    s = wp.float32(1.0)
    if h > wp.float32(1.0e-30):
        s = wp.float32(1.0) / wp.sqrt(h)
    rhs = -grad[env, i] * s
    out = wp.float32(0.0)
    if usable[env] == 1:
        out = s * rhs / (h * s * s + rel_shift)
    elif usable[env] == 0:
        out = rhs * s
    dv[env, i] = out


@wp.kernel(module="unique", enable_backward=False)
def scatter_dense_hessian(
    dense_dofs: wp.array[int],
    hessian_dense: wp.array3d[wp.float32],
    hessian: wp.array3d[wp.float32],
):
    """One thread per (env, k, m): copy the dense system's H into DOF order.

    Writes `hessian[env, dense_dofs[k], dense_dofs[m]]`. Entries involving a
    dummy DOF are set by `scatter_direction` (its diagonal) or stay zero.
    """
    env, k, m = wp.tid()
    hessian[env, dense_dofs[k], dense_dofs[m]] = hessian_dense[env, k, m]


# -- Codegen factories: specialized to the model's registered constraint set --


def make_assemble_gradient_terms(Payload, dof_terms, clique_grad):
    """Build the gradient, cost and DOF-curvature kernel for a constraint set.

    Args:
        Payload: The DOF constraint set's payload struct type.
        dof_terms: Fold over the diagonal DOF constraints (row i is DOF i),
            returning (γ_c, G_c, ℓ_c) for one DOF.
        clique_grad: Fold over the clique constraints, returning this DOF's
            share of (J_cᵀγ_c, diagonal of J_cᵀG_cJ_c, ℓ_c).

    Returns:
        The `assemble_gradient_terms` kernel.
    """

    @wp.kernel(module="unique", enable_backward=False)
    def assemble_gradient_terms(
        active: wp.array[int],
        pairs: BodyPairSlots,
        span_b: wp.array2d[BodySpan],
        span_a: wp.array2d[BodySpan],
        dyn: DynamicsResult,
        dof_per_env: int,
        dt: wp.float32,
        Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
        minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
        cs: Payload,
        row_hessian: wp.array2d[wp.float32],
        v_env: wp.array2d[wp.float32],
        r_env: wp.array2d[wp.float32],
        constraint_impulse: wp.array2d[wp.float32],
        dof_impulse: wp.array2d[wp.float32],
        dof_hdiag: wp.array2d[wp.float32],
        grad: wp.array2d[wp.float32],
        momentum_terms: wp.array2d[wp.float32],
        dof_cost_terms: wp.array2d[wp.float32],
        dof_dense: wp.array[int],
        hdiag_dense: wp.array2d[wp.float32],
        grad_dense: wp.array2d[wp.float32],
    ):
        """One thread per (env, DOF i): impulses, DOF terms, and gradient.

        Writes, for row i:

            constraint_impulse = Σ_s (J_sᵀ Γ_s)_i          body-pair slots
            dof_impulse        = Σ_c (J_cᵀ γ_c)_i          DOF constraints
            dof_hdiag          = Σ_c (J_cᵀ G_c J_c)_ii     DOF constraints
            grad               = (A v - r)_i - constraint_impulse - dof_impulse
            momentum_terms     = ½ v_i (A v)_i - r_i v_i
            dof_cost_terms     = this DOF's share of Σ_c ℓ_c

        Γ_s = `Gamma_BBcm_W` on B and the stored `minus_Gamma_AAcm_W` on A
        (subtracted). A DOF of the dense system also writes its `dof_hdiag`
        and `grad` to row `dof_dense[i]` of `hdiag_dense` and `grad_dense`,
        which may alias the DOF-ordered arrays when the map is the identity.
        A clique row's cost is counted once, by its first DOF, which also
        stores the row's G_c in `row_hessian` for the Hessian assemblies.
        `reduce_state_terms` sums the per-DOF costs.
        """
        env, i = wp.tid()
        if i >= dof_per_env:
            return
        if active[env] == 0:
            return

        body_jac = dyn.body_jacobian

        # 1. Body-pair impulse JᵀΓ over the potentially active prefix.
        # The set places fixed closure rows first and compacted contact last.
        # `span_b` and `span_a` hold each slot's Jacobian spans for this step
        # (`slot_spans`); an inactive slot or anchored A has no columns.
        impulse = wp.float32(0.0)
        # An off-tree placeholder has no physical mass block or body support.
        n_slots = pairs.env_active_count[env]
        if dyn.mass_diag[i] < 0:
            n_slots = 0
        for p in range(n_slots):
            rb = span_b[env, p]
            rank = packed_column(dyn, rb, i)
            if rank >= 0:
                Gamma = Gamma_BBcm_W[env, p]
                if rb[3] == -2:
                    impulse += Gamma[i - rb[0]]
                else:
                    base = rb[2] + 6 * rank
                    acc = wp.float32(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gamma[r]
                    impulse += acc
            ra = span_a[env, p]
            rank = packed_column(dyn, ra, i)
            if rank >= 0:
                Gs = minus_Gamma_AAcm_W[env, p]
                if ra[3] == -2:
                    impulse -= Gs[i - ra[0]]
                else:
                    base = ra[2] + 6 * rank
                    acc = wp.float32(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gs[r]
                    impulse -= acc
        constraint_impulse[env, i] = impulse

        # 2. Dof-space constraint terms: every registered DOF constraint's share
        #    of this dof, then this dof's share of every coupler it takes part
        #    in. `dof_terms` is the fold over the constraint set built in
        #    `constraints/dof/`.
        terms = dof_terms(cs, env, i, v_env[env, i], dt)
        dof_imp = terms[0]
        hdiag = terms[1]
        cost_i = terms[2]

        # A clique constraint's rows have their own indexing, so this dof finds
        # the rows it takes part in. Both of a coupler's threads evaluate the
        # same row from the same velocities and each keeps its own entry of
        # `Jᵀgamma`, which keeps the one-thread-per-dof shape. The cost belongs
        # to the row, so the slot-0 dof adds it and stores the row's `G` in
        # `row_hessian` for the Hessian assemblies, which place the off-diagonal
        # entries a per-dof thread cannot.
        ct = clique_grad(cs, env, i, v_env, dt, row_hessian)
        dof_imp += ct[0]
        hdiag += ct[1]
        cost_i += ct[2]

        dof_hdiag[env, i] = hdiag
        dof_impulse[env, i] = dof_imp
        dof_cost_terms[env, i] = cost_i

        # 3. Gradient and momentum cost.
        #   gradient      = A v - r - impulse_pairs - impulse_dof
        #   momentum cost = ½ vᵀA v - rᵀv
        # The momentum product visits the structural neighbors of row i.
        av = dynamics_row_dot(dyn, env, dof_per_env, i, v_env)
        ri = r_env[env, i]
        gi = av - ri - impulse - dof_imp
        grad[env, i] = gi
        k = dof_dense[i]
        if k >= 0:
            hdiag_dense[env, k] = hdiag
            grad_dense[env, k] = gi
        momentum_terms[env, i] = (
            wp.float32(0.5) * v_env[env, i] * av - ri * v_env[env, i]
        )

    return assemble_gradient_terms


@cache
def make_reduce_state_terms(block_dim: int):
    """Build the per-env cost, step-norm and convergence-norm reduction.

    The summation order depends only on `block_dim`, so results are bitwise
    reproducible regardless of scheduling.
    """
    T = int(block_dim)
    vec4 = wp.vec4

    @wp.kernel(module="unique", enable_backward=False)
    def reduce_state_terms(
        active: wp.array[int],
        dof_per_env: int,
        pairs: BodyPairSlots,
        momentum_terms: wp.array2d[wp.float32],
        dof_cost_terms: wp.array2d[wp.float32],
        slot_cost: wp.array2d[wp.float32],
        alpha: wp.array[wp.float32],
        dv: wp.array2d[wp.float32],
        d_scale: wp.array2d[wp.float32],
        after_line_search: int,
        momentum_cost: wp.array[wp.float32],
        cost_c: wp.array[wp.float32],
        step_norm_sq: wp.array[wp.float32],
        grad: wp.array2d[wp.float32],
        r_env: wp.array2d[wp.float32],
        constraint_impulse: wp.array2d[wp.float32],
        dof_impulse: wp.array2d[wp.float32],
        conv_sums: wp.array[ConvergenceSums],
    ):
        """One block per env: reduce the costs, step norm and norm sums.

        Writes `momentum_cost` = ½ vᵀA v - rᵀv [J], `cost_c` = Σ_c ℓ_c [J]
        (DOF terms plus active slot costs), `step_norm_sq` =
        ‖D⁻¹ α Δv‖² [J], and the `conv_sums` that
        `update_active_conditional` reads. Before the first line search
        (`after_line_search` = 0) the step norm is zero. Inactive
        environments keep their values.
        """
        env, lane = wp.tid()
        # Block-uniform: the whole block leaves together.
        if active[env] == 0:
            return
        acc = vec4(0.0, 0.0, 0.0, 0.0)
        conv = ConvergenceSums()
        a = alpha[env]
        for i in range(lane, dof_per_env, T):
            conv += convergence_terms(
                env, i, d_scale, grad, r_env, constraint_impulse, dof_impulse
            )
            step = wp.float32(0.0)
            if after_line_search != 0:
                step = a * dv[env, i] / d_scale[env, i]
            acc += vec4(
                momentum_terms[env, i],
                dof_cost_terms[env, i],
                wp.float32(0.0),
                step * step,
            )
        for s in range(lane, pairs.env_active_count[env], T):
            if pairs.active[env, s] != 0:
                acc += vec4(
                    wp.float32(0.0),
                    wp.float32(0.0),
                    slot_cost[env, s],
                    wp.float32(0.0),
                )
        t = wp.tile_zeros((T,), dtype=vec4, storage="shared")
        t[lane] = acc
        red = wp.tile_extract(wp.tile_sum(t), 0)
        tc = wp.tile_zeros((T,), dtype=ConvergenceSums, storage="shared")
        tc[lane] = conv
        conv_red = wp.tile_extract(wp.tile_sum(tc), 0)
        if lane == 0:
            momentum_cost[env] = red[0]
            cost_c[env] = red[1] + red[2]
            step_norm_sq[env] = red[3]
            conv_sums[env] = conv_red

    return reduce_state_terms


def make_hessian_from_products(Payload, clique_entry):
    """Build the thread-per-entry pass of the blocked Hessian assembly.

    Args:
        Payload: The clique constraints' payload struct type.
        clique_entry: Returns the clique off-diagonal entry H_ij from the
            stored per-row G_c.

    Returns:
        The `hessian_from_products` kernel.
    """

    @wp.kernel(module="unique", enable_backward=False)
    def hessian_from_products(
        active: wp.array[int],
        dense_dof: int,
        dense_dofs: wp.array[int],
        momentum: SolveMomentum,
        jgj: wp.array3d[wp.float32],
        hdiag_dense: wp.array2d[wp.float32],
        cs: Payload,
        row_hessian: wp.array2d[wp.float32],
        chol_scale: wp.array2d[wp.float32],
        rel_shift: wp.float32,
        hessian_dense: wp.array3d[wp.float32],
        chol_a: wp.array3d[wp.float32],
    ):
        """One thread per (env, i, j): one entry of H and of S H S + ε_H I.

            H_ij = A_ij + (Σ_s J_sᵀ G_s J_s)_ij + DOF-constraint terms,

        with i, j rows of the solve space (n = `dense_dof`) and the slot
        products read from the upper triangle of `jgj`
        (`make_blocked_hessian_products`), so H is exactly symmetric. The
        DOF terms are `hdiag_dense` on the diagonal and clique entries off
        it, read at DOFs `dense_dofs[i]` and `dense_dofs[j]`. Writes H_ij to
        `hessian_dense` and S_i H_ij S_j (+ ε_H = `rel_shift` on the
        diagonal) to `chol_a`, with S = `chol_scale` computed beforehand from
        the same diagonal. The padding of `chol_a` is left untouched.
        """
        env, i, j = wp.tid()
        if i >= dense_dof or j >= dense_dof:
            return
        if active[env] == 0:
            return
        h = momentum_entry(momentum, env, i, j)
        if i <= j:
            h += jgj[env, i, j]
        else:
            h += jgj[env, j, i]
        if i == j:
            h += hdiag_dense[env, i]
        else:
            # Off-diagonal clique block. `JᵀGJ` puts `coef_a²G` on the diagonal
            # (already in `hdiag_dense`, so the Jacobi row scales include it)
            # and `coef_a*coef_b*G` on the symmetric off-diagonal entries,
            # which only the thread owning both indices can place.
            h += clique_entry(
                cs, env, dense_dofs[i], dense_dofs[j], row_hessian
            )
        hessian_dense[env, i, j] = h

        scaled = h * chol_scale[env, i] * chol_scale[env, j]
        if i == j:
            # `rel_shift` is defined on the scaled matrix, whose diagonal is 1,
            # so it lifts every eigenvalue by that amount.
            scaled += rel_shift
        chol_a[env, i, j] = scaled

    return hessian_from_products


@cache
def make_tiled_hessian_assembly(
    n: int,
    k_block: int,
    block_threads: int,
    Payload,
    clique_scatter,
    dtype=wp.float32,
):
    """Build the cooperative-tile Hessian assembly, one environment per block.

    The body-pair term Σ_s J_sᵀ G_s J_s is an (n x 6S)(6S x n) product. Each
    block stages `k_block` rows of J_s and G_s J_s at a time in shared memory
    and accumulates them with `wp.tile_matmul`, so the [E, 6S, n] operands
    are never stored globally. Shared memory is 2·`k_block`·n + n² scalars,
    independent of S.

    Args:
        n: Rows of the dense solve space per environment.
        k_block: Contraction depth, a multiple of 6 so no slot is split.
        block_threads: Threads per block; the launch must use the same width.
        Payload: The clique constraints' payload struct type.
        clique_scatter: Adds the clique off-diagonal entries to H in global
            memory.
        dtype: Scalar type.

    Returns:
        The `hessian_assemble_tiled` kernel.
    """
    tiny = dtype(1.0e-30)
    slots_per_block = k_block // 6
    fill_slots = slots_per_block * n
    fill_trips = (fill_slots + block_threads - 1) // block_threads

    @wp.func
    def _row_scale(d: dtype) -> dtype:
        if d > tiny:
            return dtype(1.0) / wp.sqrt(d)
        return dtype(1.0)

    @wp.kernel(module="unique", enable_backward=False)
    def hessian_assemble_tiled(
        active: wp.array[int],
        pairs: BodyPairSlots,
        span_b: wp.array2d[BodySpan],
        span_a: wp.array2d[BodySpan],
        dyn: DynamicsResult,
        dense_dofs: wp.array[int],
        dof_dense: wp.array[int],
        momentum: SolveMomentum,
        G_ww: wp.array2d[wp.mat33],
        G_wv: wp.array2d[wp.mat33],
        G_vv: wp.array2d[wp.mat33],
        hdiag_dense: wp.array2d[dtype],
        cs: Payload,
        row_hessian: wp.array2d[dtype],
        grad_dense: wp.array2d[dtype],
        hessian_dense: wp.array3d[dtype],
        scale: wp.array2d[dtype],
        rhs: wp.array3d[dtype],
    ):
        """One block per env: assemble H, then S and the scaled right side.

        Works in solve space, with column c of each slot Jacobian taken at
        DOF `dense_dofs[c]`. Writes H to `hessian_dense`, S_k = 1/sqrt(H_kk)
        to `scale` (1 where H_kk ≤ 10⁻³⁰), and -S ∇ℓ to `rhs`. Inactive
        environments keep their last values.
        """
        env, lane = wp.tid()
        if active[env] == 0:
            # An inactive env keeps its last iteration's Hessian and scales.
            return

        n_active = pairs.env_active_count[env]
        H = wp.tile_zeros((n, n), dtype=dtype, storage="shared")
        for trip in range(
            wp.static((n * n + block_threads - 1) // block_threads)
        ):
            # All lanes participate in each shared tile write.
            idx = min(lane + trip * block_threads, n * n - 1)
            i = idx // n
            j = idx % n
            H[i, j] = momentum_entry(momentum, env, i, j)

        # Block-uniform trip count: `n_active` is per environment.
        for p0 in range(0, n_active, slots_per_block):
            Jk = wp.tile_zeros((k_block, n), dtype=dtype, storage="shared")
            Gk = wp.tile_zeros((k_block, n), dtype=dtype, storage="shared")
            # Every thread writes the tile on every trip, with no branch around
            # the write. A write into a shared tile is a block-collective op in
            # Warp, so a lane that skips one deadlocks the block; only the value
            # is masked, never the store. Lanes past the last slot fold onto it
            # and store the identical value; slots past `n_active` store the
            # zero the tile already holds.
            for trip in range(fill_trips):
                idx = lane + trip * block_threads
                if idx >= fill_slots:
                    idx = fill_slots - 1
                pp = idx / n
                c = idx - pp * n
                p = p0 + pp
                live = wp.float32(1.0)
                if p >= n_active:
                    # Clamped so the reads below stay in bounds; multiplied out.
                    p = n_active - 1
                    live = wp.float32(0.0)
                X = pair_jacobian_column_spans(
                    env,
                    p,
                    dense_dofs[c],
                    pairs,
                    span_b,
                    span_a,
                    dyn,
                )
                xv = wp.spatial_top(X) * live
                xw = wp.spatial_bottom(X) * live
                Gwv = G_wv[env, p]
                gw = G_ww[env, p] * xw + Gwv * xv
                gv = wp.transpose(Gwv) * xw + G_vv[env, p] * xv
                r0 = 6 * pp
                for t in range(3):
                    Jk[r0 + t, c] = xv[t]
                    Jk[r0 + 3 + t, c] = xw[t]
                    Gk[r0 + t, c] = gv[t]
                    Gk[r0 + 3 + t, c] = gw[t]
            H += wp.tile_matmul(wp.tile_transpose(Jk), Gk)

        H = wp.tile_diag_add(H, wp.tile_load(hdiag_dense[env], shape=n))
        wp.tile_store(hessian_dense[env], H)

        # Other lanes update off-diagonals and read back the diagonal.
        _block_barrier()
        clique_scatter(
            cs, env, lane, block_threads, row_hessian, dof_dense, hessian_dense
        )

        # Jacobi row scales from the diagonal just stored.
        for i in range(lane, n, block_threads):
            si = _row_scale(hessian_dense[env, i, i])
            scale[env, i] = si
            rhs[env, i, 0] = -grad_dense[env, i] * si

    return hessian_assemble_tiled


@cache
def make_blocked_hessian_products(
    n: int, tile: int, k_block: int, block_threads: int, dtype=wp.float32
):
    """Build the blocked contraction Σ_s J_sᵀ G_s J_s for wide environments.

    One block per (environment, `tile` x `tile` block of the dense solve
    space) on or above the block diagonal, so an n x n product never has to
    fit in one block's shared memory. A slot contributes to block (bi, bj)
    only if its bodies are moved by a DOF of the row range and by a DOF of
    the column range (`packed_column`), so each block first compacts
    the active slots, one window of `block_threads` at a time, to those
    that touch it. It then stages `k_block` rows of J_s (its row range of
    columns) and of G_s J_s (its column range) for the kept slots in shared
    memory, formed from the slot Jacobian spans as in
    `make_tiled_hessian_block`, and accumulates them with `wp.tile_matmul`.

    Args:
        n: Rows of the dense solve space per environment.
        tile: Width of a block of the product.
        k_block: Contraction depth, a multiple of 6 so no slot is split.
        block_threads: Threads per block; the launch must use the same width.
        dtype: Scalar type.

    Returns:
        `(kernel, num_blocks)`: launch `kernel` with `dim=(E, num_blocks)`.
    """
    nb = (n + tile - 1) // tile
    num_blocks = nb * (nb + 1) // 2
    slots_per_block = k_block // 6
    fill_slots = slots_per_block * tile
    fill_trips = (fill_slots + block_threads - 1) // block_threads
    window = block_threads
    # The compacted list plus one dump entry for the slots left out.
    list_size = window + 1

    @wp.func
    def touches(
        env: int,
        p: int,
        lo: int,
        hi: int,
        pairs: BodyPairSlots,
        span_b: wp.array2d[BodySpan],
        span_a: wp.array2d[BodySpan],
        dyn: DynamicsResult,
        dense_dofs: wp.array[int],
    ) -> bool:
        # Whether a dense DOF in [lo, hi) moves either body of slot p.
        rb = span_b[env, p]
        ra = span_a[env, p]
        hit = bool(False)
        for c in range(lo, hi):
            col = dense_dofs[c]
            if (
                packed_column(dyn, rb, col) >= 0
                or packed_column(dyn, ra, col) >= 0
            ):
                hit = True
                break
        return hit

    @wp.kernel(module="unique", enable_backward=False)
    def hessian_products_blocked(
        active: wp.array[int],
        pairs: BodyPairSlots,
        span_b: wp.array2d[BodySpan],
        span_a: wp.array2d[BodySpan],
        dyn: DynamicsResult,
        dense_dofs: wp.array[int],
        G_ww: wp.array2d[wp.mat33],
        G_wv: wp.array2d[wp.mat33],
        G_vv: wp.array2d[wp.mat33],
        jgj: wp.array3d[dtype],
    ):
        """Write block (bi, bj), bi ≤ bj, of Σ_s J_sᵀ G_s J_s to `jgj`.

        `jgj` is [E, n, n] in solve space. Blocks below the diagonal are
        not written: read entry (i, j) at (min(i, j), max(i, j)). Inactive
        environments keep their last values.
        """
        env, t, lane = wp.tid()
        if active[env] == 0:
            return
        # Row-major index of (bi, bj) among the blocks with bi ≤ bj.
        bi = int(0)
        rest = t
        while rest >= nb - bi:
            rest -= nb - bi
            bi += 1
        bj = bi + rest
        i0 = bi * tile
        j0 = bj * tile

        n_active = pairs.env_active_count[env]
        i_hi = wp.min(i0 + tile, n)
        j_hi = wp.min(j0 + tile, n)
        acc = wp.tile_zeros((tile, tile), dtype=dtype)
        # Block-uniform trip counts: `n_active` is per environment and
        # `kept` a block reduction. Every lane reaches every tile operation
        # and stores into the staging tiles on every trip; see
        # `make_tiled_hessian_block`.
        for w0 in range(0, n_active, window):
            q = w0 + lane
            # Kept if a DOF of the row range and one of the column range move
            # the slot's bodies. Warp does not short-circuit `and`, so the
            # tests are sequenced to keep reads inside the active slots.
            flag = int(0)
            if q < n_active:
                hit = touches(
                    env, q, i0, i_hi, pairs, span_b, span_a, dyn, dense_dofs
                )
                if hit and bi != bj:
                    hit = touches(
                        env, q, j0, j_hi, pairs, span_b, span_a, dyn, dense_dofs
                    )
                if hit:
                    flag = 1
            flags = wp.tile(flag)
            where = wp.untile(wp.tile_scan_exclusive(flags))
            kept = wp.tile_sum(flags)[0]
            kept_slots = wp.tile_zeros(
                (list_size,), dtype=int, storage="shared"
            )
            _block_barrier()
            # Every lane stores: a conditional store into the shared list
            # lost entries on CUDA (Warp 1.20), so a left-out slot writes
            # the dump entry past the list instead.
            dst = int(window)
            if flag != 0:
                dst = where
            kept_slots[dst] = q
            _block_barrier()
            for p0 in range(0, kept, slots_per_block):
                Jk = wp.tile_zeros(
                    (k_block, tile), dtype=dtype, storage="shared"
                )
                Gk = wp.tile_zeros(
                    (k_block, tile), dtype=dtype, storage="shared"
                )
                for trip in range(fill_trips):
                    idx = lane + trip * block_threads
                    if idx >= fill_slots:
                        idx = fill_slots - 1
                    pp = idx / tile
                    c = idx - pp * tile
                    kk = p0 + pp
                    live = wp.float32(1.0)
                    if kk >= kept:
                        kk = kept - 1
                        live = wp.float32(0.0)
                    p = kept_slots[kk]
                    # Columns past n are clamped for the read and zeroed.
                    ci = i0 + c
                    live_i = live
                    if ci >= n:
                        ci = n - 1
                        live_i = wp.float32(0.0)
                    cj = j0 + c
                    live_j = live
                    if cj >= n:
                        cj = n - 1
                        live_j = wp.float32(0.0)
                    Xi = pair_jacobian_column_spans(
                        env,
                        p,
                        dense_dofs[ci],
                        pairs,
                        span_b,
                        span_a,
                        dyn,
                    )
                    Xj = Xi
                    if cj != ci:
                        Xj = pair_jacobian_column_spans(
                            env,
                            p,
                            dense_dofs[cj],
                            pairs,
                            span_b,
                            span_a,
                            dyn,
                        )
                    iv = wp.spatial_top(Xi) * live_i
                    iw = wp.spatial_bottom(Xi) * live_i
                    xv = wp.spatial_top(Xj) * live_j
                    xw = wp.spatial_bottom(Xj) * live_j
                    Gwv = G_wv[env, p]
                    gw = G_ww[env, p] * xw + Gwv * xv
                    gv = wp.transpose(Gwv) * xw + G_vv[env, p] * xv
                    r0 = 6 * pp
                    for k in range(3):
                        Jk[r0 + k, c] = iv[k]
                        Jk[r0 + 3 + k, c] = iw[k]
                        Gk[r0 + k, c] = gv[k]
                        Gk[r0 + 3 + k, c] = gw[k]
                wp.tile_matmul(wp.tile_transpose(Jk), Gk, acc)
        wp.tile_store(jgj[env], acc, offset=(i0, j0))

    return hessian_products_blocked, num_blocks
