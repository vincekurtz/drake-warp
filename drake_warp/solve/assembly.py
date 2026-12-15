"""Newton-loop kernels: setup, gradient and Hessian assembly, convergence.

Notation follows `solve/__init__.py`. The gradient ∇ℓ = A v - r - j and the
Hessian H = A + Σ_c J_cᵀ G_c J_c are assembled per environment. For a
body-pair slot s, J_s = J_B - Φ(p_AcmBcm_W) J_A is never stored; its columns
are formed on the fly (`pair_jacobian_column`). Kernels read only the shared
`BodyPairSlots` and slot pools, so contact and loop closures are contracted
together over one slot range.

Two Hessian paths exist: a cooperative-tile assembly, one environment per
block with operands staged in shared memory, and a thread-per-entry
assembly for environments too wide for that tile.
"""

from functools import cache

import warp as wp

from drake_warp.constraints.pairs import BodyPairSlots, pair_jacobian_column
from drake_warp.dynamics.stage import (
    DynamicsResult,
    dynamics_diag,
    dynamics_row_dot,
    has_identity_jacobian,
)
from drake_warp.math.scalar import ScalarInput, scalar_value
from drake_warp.solve.status import SolveStatus

wp.set_module_options({"enable_backward": False})


@wp.func_native("WP_TILE_SYNC();")
def _block_barrier():
    pass


@wp.kernel(module="unique", enable_backward=True)
def compute_scale(
    dof_per_env: int,
    dyn: DynamicsResult,
    d_scale: wp.array2d[wp.float32],
    a_inv_diag: wp.array2d[wp.float32],
):
    """One thread per env: D = diag(A)^(-1/2) and diag(A)⁻¹.

    Writes `d_scale[env, i] = 1/sqrt(A_ii)` [1/sqrt(kg) or 1/sqrt(kg·m²)] and
    `a_inv_diag[env, i] = 1/A_ii` [1/kg or 1/(kg·m²)], with A_ii clamped
    below at 10⁻²⁰. D ∇ℓ and D⁻¹ v both have units sqrt(J), so one tolerance
    serves every convergence test. 1/A_ii is the inverse-inertia weight w of
    the near-rigid DOF rows.
    """
    env = wp.tid()
    for i in range(dof_per_env):
        aii = dynamics_diag(dyn, env, dof_per_env, i)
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


@wp.kernel(module="unique", enable_backward=False)
def update_active_conditional(
    dof_per_env: int,
    max_iterations: int,
    closing_an_iteration: int,
    require_stationarity: bool,
    tolerance: wp.float32,
    d_scale: wp.array2d[wp.float32],
    grad: wp.array2d[wp.float32],
    r_env: wp.array2d[wp.float32],
    constraint_impulse: wp.array2d[wp.float32],
    dof_impulse: wp.array2d[wp.float32],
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

    With `require_stationarity`, only test 1 suffices above the float32
    floor. Test 2 uses the full direction, independent of α. The fallback
    has no decrement interpretation. Test 3's scale omits ‖D j‖: before
    convergence a stiff contact can carry an impulse far above the momentum
    terms while its curvature keeps the step small, and a threshold scaled
    by that impulse would stop early.

    The environment is deactivated, with a `SolveStatus` in `ls_status`, on
    convergence (CONVERGED), when the last search returned α ≤ 0 or a
    non-descent direction (REJECTED_DIRECTION, unless a search error was
    already recorded), when ‖D⁻¹ α Δv‖ is at or below the float32 floor
    8·eps32·m (CONVERGED_TO_PRECISION if test 2 holds, else STAGNATION),
    or after `max_iterations` iterations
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
    gnorm_sq = wp.float32(0.0)
    rnorm_sq = wp.float32(0.0)
    pnorm_sq = wp.float32(0.0)
    jnorm_sq = wp.float32(0.0)
    unit_sq = wp.float32(0.0)
    for i in range(dof_per_env):
        di = d_scale[env, i]
        gi = grad[env, i]
        ri = r_env[env, i]
        ji = constraint_impulse[env, i] + dof_impulse[env, i]
        # `A v` is not stored; the gradient is `A v - r - j`.
        pi = gi + ri + ji
        gnorm_sq += di * gi * di * gi
        rnorm_sq += di * ri * di * ri
        pnorm_sq += di * pi * di * pi
        jnorm_sq += di * ji * di * ji
        unit_sq += wp.float32(1.0) / (di * di)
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
        if (
            not require_stationarity
            and direction_kind[env] == 1
            and -dell0[env] <= tol * tol
        ):
            newton_active[env] = 0
            converged_env[env] = 1
            ls_status[env] = int(SolveStatus.CONVERGED)
            return
        # 3. Both the full direction and the accepted step must be small.
        step_norm = wp.sqrt(step_norm_sq[env])
        step_tol = tolerance * momentum
        if (
            not require_stationarity
            and step_norm <= wp.min(alpha[env], wp.float32(1.0)) * step_tol
        ):
            newton_active[env] = 0
            converged_env[env] = 1
            ls_status[env] = int(SolveStatus.CONVERGED)
            return
        # Float32 floor on the step, reachable only when step_tol is below it
        # or `require_stationarity` skipped tests 2 and 3.
        step_floor = wp.float32(_STEP_FLOOR_ULPS * _FLOAT32_EPS) * momentum
        if step_norm <= step_floor:
            newton_active[env] = 0
            # Rounding may keep test 1 out of reach here. Test 2's decrement
            # λ_k describes v_k, the iterate before this step, and the exact
            # line search lowered ℓ from there, so for a locally quadratic ℓ
            # ½‖v - v*‖²_H ≤ ℓ(v_k) - ℓ* = λ_k²/2 ≤ θ²/2. Without
            # `require_stationarity`, test 2 would already have stopped the
            # solve, so this branch is reached only with it.
            if direction_kind[env] == 1 and -dell0[env] <= tol * tol:
                converged_env[env] = 1
                ls_status[env] = int(SolveStatus.CONVERGED_TO_PRECISION)
            else:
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
    dof_per_env: int,
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    J_pack: wp.array3d[wp.float32],
    GJ_pack: wp.array3d[wp.float32],
):
    """One thread per (env, slot p, DOF column c): pack the GEMM operands.

    Writes column c of the slot Jacobian J_p and of G_p J_p into rows
    6p..6p+5 of `J_pack` and `GJ_pack` ([batch, 6S, N]), so the body-pair part
    of the Hessian is the row contraction

        Σ_p J_pᵀ G_p J_p = J_packᵀ GJ_pack.

    Rows are written only for slots below `env_active_count`; an inactive
    slot inside that prefix still gets its (zero-impulse) rows, since the
    contraction reads them.
    """
    batch_env, p, c = wp.tid()
    env = first_env + batch_env
    if p >= pairs.num_slots or c >= dof_per_env:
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
    X = pair_jacobian_column(env, p, c, pairs, dyn)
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

    @wp.kernel(module="unique", enable_backward=True)
    def assemble_gradient_terms(
        active: wp.array[int],
        pairs: BodyPairSlots,
        dyn: DynamicsResult,
        dof_per_env: int,
        step_size: ScalarInput,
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
        (subtracted). A clique row's cost is counted once, by its first DOF,
        which also stores the row's G_c in `row_hessian` for the Hessian
        assemblies. `reduce_state_terms` sums the per-DOF costs.
        """
        dt = scalar_value(step_size)
        env, i = wp.tid()
        if i >= dof_per_env:
            return
        if active[env] == 0:
            return

        num_slots = pairs.env_active_count[env]
        bodies_per_env = pairs.bodies_per_env
        slot_active = pairs.active
        body_b_local = pairs.body_b_local
        body_a_local = pairs.body_a_local
        body_jac = dyn.body_jacobian
        body_src_row_start = dyn.body_src_row_start
        body_local_dof_start = dyn.body_local_dof_start
        body_cols = dyn.body_cols
        body_col_stride = dyn.body_col_stride

        # 1. Body-pair impulse JᵀΓ over the potentially active prefix.
        # The set places fixed closure rows first and compacted contact last.
        impulse = wp.float32(0.0)
        for p in range(num_slots):
            if slot_active[env, p] == 0:
                continue

            lbB = body_b_local[env, p]
            bB = env * bodies_per_env + lbB
            startB = body_local_dof_start[bB]
            colsB = body_cols[bB]
            if i >= startB and i < startB + colsB:
                Gamma = Gamma_BBcm_W[env, p]
                if has_identity_jacobian(dyn, bB):
                    impulse += Gamma[i - startB]
                else:
                    base = (
                        body_src_row_start[bB]
                        + (i - startB) * body_col_stride[bB]
                    )
                    acc = wp.float32(0.0)
                    for r in range(6):
                        acc += body_jac[base + r] * Gamma[r]
                    impulse += acc

            lbA = body_a_local[env, p]
            if lbA >= 0:
                bA = env * bodies_per_env + lbA
                startA = body_local_dof_start[bA]
                colsA = body_cols[bA]
                if i >= startA and i < startA + colsA:
                    Gs = minus_Gamma_AAcm_W[env, p]
                    if has_identity_jacobian(dyn, bA):
                        impulse -= Gs[i - startA]
                    else:
                        base = (
                            body_src_row_start[bA]
                            + (i - startA) * body_col_stride[bA]
                        )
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
        # `A v` walks the dof's articulation block only (`dynamics_row_dot`),
        # so it costs the block width rather than N and needs no dense `A`.
        av = dynamics_row_dot(dyn, env, dof_per_env, i, v_env)
        ri = r_env[env, i]
        grad[env, i] = av - ri - impulse - dof_imp
        momentum_terms[env, i] = (
            wp.float32(0.5) * v_env[env, i] * av - ri * v_env[env, i]
        )

    return assemble_gradient_terms


@cache
def make_reduce_state_terms(block_dim: int):
    """Build the per-env cost and step-norm reduction for one block width.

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
    ):
        """One block per env: reduce the costs and the last step's norm.

        Writes `momentum_cost` = ½ vᵀA v - rᵀv [J], `cost_c` = Σ_c ℓ_c [J]
        (DOF terms plus active slot costs), and `step_norm_sq` =
        ‖D⁻¹ α Δv‖² [J]. Before the first line search (`after_line_search`
        = 0) the step norm is zero. Inactive environments keep their values.
        """
        env, lane = wp.tid()
        # Block-uniform: the whole block leaves together.
        if active[env] == 0:
            return
        acc = vec4(0.0, 0.0, 0.0, 0.0)
        a = alpha[env]
        for i in range(lane, dof_per_env, T):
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
        if lane == 0:
            momentum_cost[env] = red[0]
            cost_c[env] = red[1] + red[2]
            step_norm_sq[env] = red[3]

    return reduce_state_terms


def make_hessian_from_products(Payload, clique_entry):
    """Build the thread-per-entry Hessian assembly for wide environments.

    Args:
        Payload: The clique constraints' payload struct type.
        clique_entry: Returns the clique off-diagonal entry H_ij from the
            stored per-row G_c.

    Returns:
        The `hessian_from_products` kernel.
    """

    @wp.kernel(module="unique", enable_backward=False)
    def hessian_from_products(
        first_env: int,
        active: wp.array[int],
        pairs: BodyPairSlots,
        dyn: DynamicsResult,
        dof_per_env: int,
        J_pack: wp.array3d[wp.float32],
        GJ_pack: wp.array3d[wp.float32],
        dof_hdiag: wp.array2d[wp.float32],
        cs: Payload,
        row_hessian: wp.array2d[wp.float32],
        chol_scale: wp.array2d[wp.float32],
        rel_shift: wp.float32,
        hessian: wp.array3d[wp.float32],
        chol_a: wp.array3d[wp.float32],
    ):
        """One thread per (env, i, j): one entry of H and of S H S + ε_H I.

            H_ij = A_ij + (J_packᵀ GJ_pack)_ij + DOF-constraint terms,

        contracting only rows [0, 6·`env_active_count`). The DOF terms are
        `dof_hdiag` on the diagonal and clique entries off it. Writes H_ij to
        `hessian` and S_i H_ij S_j (+ ε_H = `rel_shift` on the diagonal) to
        `chol_a`, with S = `chol_scale` computed beforehand from the same
        diagonal. The padding of `chol_a` is left untouched.
        """
        batch_env, i, j = wp.tid()
        env = first_env + batch_env
        if i >= dof_per_env or j >= dof_per_env:
            return
        if active[env] == 0:
            return
        h = dyn.dynamics_matrix_env[env, i, j]
        num_rows = 6 * pairs.env_active_count[env]
        for r in range(num_rows):
            h += J_pack[batch_env, r, i] * GJ_pack[batch_env, r, j]
        if i == j:
            h += dof_hdiag[env, i]
        else:
            # Off-diagonal clique block. `JᵀGJ` puts `coef_a²G` on the diagonal
            # (already in `dof_hdiag`, so the Jacobi row scales include it) and
            # `coef_a*coef_b*G` on the symmetric off-diagonal entries, which
            # only the thread owning both indices can place.
            h += clique_entry(cs, env, i, j, row_hessian)
        hessian[env, i, j] = h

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
        n: DOFs per environment.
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
        dyn: DynamicsResult,
        dof_per_env: int,
        G_ww: wp.array2d[wp.mat33],
        G_wv: wp.array2d[wp.mat33],
        G_vv: wp.array2d[wp.mat33],
        dof_hdiag: wp.array2d[dtype],
        cs: Payload,
        row_hessian: wp.array2d[dtype],
        grad: wp.array2d[dtype],
        hessian: wp.array3d[dtype],
        scale: wp.array2d[dtype],
        rhs: wp.array3d[dtype],
    ):
        """One block per env: assemble H, then S and the scaled right side.

        Writes H to `hessian`, S_i = 1/sqrt(H_ii) to `scale` (1 where H_ii
        ≤ 10⁻³⁰), and -S ∇ℓ to `rhs`. Inactive environments keep their last
        values.
        """
        env, lane = wp.tid()
        if active[env] == 0:
            # An inactive env keeps its last iteration's Hessian and scales.
            return

        n_active = pairs.env_active_count[env]
        H = wp.tile_load(dyn.dynamics_matrix_env[env], shape=(n, n))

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
                X = pair_jacobian_column(env, p, c, pairs, dyn)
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

        H = wp.tile_diag_add(H, wp.tile_load(dof_hdiag[env], shape=n))
        wp.tile_store(hessian[env], H)

        # Other lanes update off-diagonals and read back the diagonal.
        _block_barrier()
        clique_scatter(cs, env, lane, block_threads, row_hessian, hessian)

        # Jacobi row scales from the diagonal just stored.
        for i in range(lane, n, block_threads):
            si = _row_scale(hessian[env, i, i])
            scale[env, i] = si
            rhs[env, i, 0] = -grad[env, i] * si

    return hessian_assemble_tiled
