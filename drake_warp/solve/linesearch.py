"""Exact line search for α along Δv.

With φ(α) = ℓ(v + α Δv) (see `solve/__init__.py`), the search finds the
root of f(α) = φ'(α) / (-φ'(0)) on [0, α_max] by safeguarded Newton
iteration inside a shrinking bracket. The momentum part of φ' is affine in
α and computed once per direction; the constraint part comes from each
constraint family's folded line-search function at every trial α.
"""

from functools import cache

import warp as wp

from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.dynamics.stage import DynamicsResult, dynamics_row_dot
from drake_warp.math.scalar import ScalarInput, scalar_value
from drake_warp.solve.status import SolveStatus

wp.set_module_options({"enable_backward": False})


# Extra bisection trips `ls_solve_tiled` may spend after `max_ls_iterations`
# to find a step with negative slope. Halving from alpha_max this many times
# drops a float32 trial below the resolution of `v`, so the slope is the one
# at alpha = 0 and the fallback terminates.
_LS_FALLBACK_BISECTIONS = 32


@wp.func
def _solve_quadratic_in_unit_interval(
    a: wp.float32, b: wp.float32, c: wp.float32
) -> wp.float32:
    """Return the smallest root of a x² + b x + c in [0, 1], or -1.

    Coefficients are normalized by their largest magnitude first, so a
    uniform scaling neither changes the root nor overflows the discriminant.
    The quadratic term is dropped when |a| is below float32 roundoff
    relative to |b|. Roots within 4·eps32 of the interval are clamped into
    it. Returns -1 for nonfinite input, the zero polynomial, or no root.
    """
    if not wp.isfinite(a) or not wp.isfinite(b) or not wp.isfinite(c):
        return wp.float32(-1.0)
    scale = wp.max(wp.abs(a), wp.max(wp.abs(b), wp.abs(c)))
    if scale == wp.float32(0.0):
        return wp.float32(-1.0)
    a = a / scale
    b = b / scale
    c = c / scale
    if c == wp.float32(0.0):
        return wp.float32(0.0)
    eps = wp.float32(1.1920928955078125e-7)
    slop = wp.float32(4.0) * eps
    if wp.abs(a) <= eps * wp.abs(b):
        if b == wp.float32(0.0):
            return wp.float32(-1.0)
        root = -c / b
        if (
            not wp.isfinite(root)
            or root < -slop
            or root > wp.float32(1.0) + slop
        ):
            return wp.float32(-1.0)
        return wp.clamp(root, wp.float32(0.0), wp.float32(1.0))

    four_ac = wp.float32(4.0) * a * c
    disc = b * b - four_ac
    disc_roundoff = wp.float32(4.0) * eps * (b * b + wp.abs(four_ac))
    if disc < -disc_roundoff:
        return wp.float32(-1.0)
    sign = wp.float32(1.0)
    if b < wp.float32(0.0):
        sign = wp.float32(-1.0)
    q = -wp.float32(0.5) * (b + sign * wp.sqrt(wp.max(disc, wp.float32(0.0))))
    if q == wp.float32(0.0):
        return wp.float32(-1.0)
    r1 = q / a
    r2 = c / q
    root = wp.float32(2.0)
    if wp.isfinite(r1) and -slop <= r1 and r1 <= wp.float32(1.0) + slop:
        root = wp.clamp(r1, wp.float32(0.0), wp.float32(1.0))
    if wp.isfinite(r2) and -slop <= r2 and r2 <= wp.float32(1.0) + slop:
        root = wp.min(root, wp.clamp(r2, wp.float32(0.0), wp.float32(1.0)))
    if root > wp.float32(1.0):
        return wp.float32(-1.0)
    return root


# -- Exact line search ---------------------------------------------------


@cache
def make_ls_momentum_coeffs(block_dim: int):
    """Build the reduction of the momentum coefficients along Δv.

    The momentum part of the line-search slope is φ_A'(α) = `mom_b` +
    α `mom_a`. The summation order depends only on `block_dim`, so the
    accepted α is reproducible regardless of scheduling.
    """
    T = int(block_dim)

    @wp.kernel(module="unique", enable_backward=False)
    def ls_momentum_coeffs(
        active: wp.array[int],
        dof_per_env: int,
        dyn: DynamicsResult,
        grad: wp.array2d[wp.float32],
        constraint_impulse: wp.array2d[wp.float32],
        dof_impulse: wp.array2d[wp.float32],
        dv: wp.array2d[wp.float32],
        mom_a: wp.array[wp.float32],
        mom_b: wp.array[wp.float32],
        dell0: wp.array[wp.float32],
    ):
        """One block per env: the line-search coefficients at α = 0.

        Writes, all in [J]:

            mom_a = ΔvᵀA Δv,   mom_b = (A v - r)ᵀΔv,   dell0 = ∇ℓᵀΔv = φ'(0).

        A v - r is recovered as ∇ℓ + j from the gradient assembly at the
        same v, so the only matrix product is A Δv, applied per articulation
        block.
        """
        env, lane = wp.tid()
        # Block-uniform: the whole block leaves together.
        if active[env] == 0:
            return
        acc = wp.vec3(0.0, 0.0, 0.0)
        for i in range(lane, dof_per_env, T):
            dvi = dv[env, i]
            adv = dynamics_row_dot(dyn, env, dof_per_env, i, dv)
            gi = grad[env, i]
            avr = gi + constraint_impulse[env, i] + dof_impulse[env, i]
            acc += wp.vec3(dvi * adv, dvi * avr, gi * dvi)
        t = wp.tile_zeros((T,), dtype=wp.vec3, storage="shared")
        t[lane] = acc
        red = wp.tile_extract(wp.tile_sum(t), 0)
        if lane == 0:
            mom_a[env] = red[0]
            mom_b[env] = red[1]
            dell0[env] = red[2]

    return ls_momentum_coeffs


@wp.kernel(module="unique", enable_backward=False)
def ls_commit(
    dof_per_env: int,
    newton_active: wp.array[int],
    alpha: wp.array[wp.float32],
    dv: wp.array2d[wp.float32],
    v_env: wp.array2d[wp.float32],
    v_flat: wp.array[wp.float32],
):
    """One thread per (env, DOF): commit the step v ← v + α Δv.

    Writes both the [E, N] and flat views of v for active environments.
    """
    env, i = wp.tid()
    if i >= dof_per_env:
        return
    if newton_active[env] == 0:
        return
    v_new = v_env[env, i] + alpha[env] * dv[env, i]
    v_env[env, i] = v_new
    v_flat[env * dof_per_env + i] = v_new


# -- Exact line search: the whole root find, one block per environment -----


@cache
def make_ls_solve_tiled(
    block_dim: int, PairPayload, pair_terms, Payload, dof_terms, clique_ls
):
    """Build the exact line search, one cooperative-tile block per env.

    Each block runs the whole search in one launch. At each trial α its
    lanes stride over the environment's constraint rows and DOFs to
    accumulate the constraint parts of φ'(α), φ''(α) and φ(α), then reduce
    them across the block. Every branch around a tile operation depends
    only on block-uniform values.

    Args:
        block_dim: Threads per block; the launch must use the same width.
        PairPayload: Body-pair constraint payload struct type.
        pair_terms: Fold over body-pair constraints, returning their
            (φ', φ'', φ) contributions at α.
        Payload: DOF constraint payload struct type.
        dof_terms: Fold over diagonal DOF constraints, returning
            (γ_c, G_c, ℓ_c) at a trial velocity.
        clique_ls: Fold over clique constraints, returning their
            (φ', φ'', φ) contributions at α.

    Returns:
        The `ls_solve_tiled` kernel.
    """
    T = int(block_dim)

    @wp.func
    def _block_sum3(tid: int, v: wp.vec3) -> wp.vec3:
        # Three block reductions in one shared tile of vec3: one barrier per
        # trial evaluation.
        t = wp.tile_zeros((T,), dtype=wp.vec3, storage="shared")
        t[tid] = v
        s = wp.tile_sum(t)
        return wp.tile_extract(s, 0)

    @wp.kernel(module="unique", enable_backward=False)
    def ls_solve_tiled(
        dof_per_env: int,
        pairs: BodyPairSlots,
        step_size: ScalarInput,
        alpha_max: wp.float32,
        ls_tolerance: wp.float32,
        max_ls_iterations: int,
        newton_active: wp.array[int],
        mom_a: wp.array[wp.float32],
        mom_b: wp.array[wp.float32],
        dell0: wp.array[wp.float32],
        momentum_cost: wp.array[wp.float32],
        cost_c: wp.array[wp.float32],
        V_WBcm_W: wp.array[wp.spatial_vector],
        delta_V_WBcm_W: wp.array[wp.spatial_vector],
        delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
        cp: PairPayload,
        cs: Payload,
        v_env: wp.array2d[wp.float32],
        dv_env: wp.array2d[wp.float32],
        alpha: wp.array[wp.float32],
        ls_status: wp.array[int],
        ls_iterations: wp.array[int],
    ):
        """One block per env: find α minimizing φ(α) on [0, α_max].

        Algorithm, with f(α) = φ'(α) / (-φ'(0)):

        1. Reject the direction (α = 0, REJECTED_DIRECTION) if φ'(0) =
           `dell0` is not finite and negative, or φ'(α_max) is not finite.
        2. Accept α_max if φ'(α_max) ≤ `ls_tolerance`·(-φ'(0)).
        3. Otherwise start from the minimizer of the cubic Hermite
           interpolant of φ on [0, α_max] (as in Drake's
           `PerformExactLineSearch`), and iterate Newton steps on f, falling
           back to bisection when a step leaves the bracket or converges
           slowly. Stop when |f| or the step is below `ls_tolerance`.
        4. After `max_ls_iterations` trials, set LINE_SEARCH_ITERATION_LIMIT
           and return the bracket's lower end if positive (φ' < 0 there, so
           it lowers ℓ); else bisect toward 0 for up to 32 more trials.

        Writes `alpha`, `ls_status` and `ls_iterations`.
        """
        dt = scalar_value(step_size)
        env, tid = wp.tid()

        # Block-uniform: the whole block leaves together, so no tile op is
        # skipped by only part of it.
        if newton_active[env] == 0:
            if tid == 0:
                ls_iterations[env] = 0
            return

        # --- Trial evaluation at alpha_max, with cost for the Hermite guess.
        # Each family strides its own rows across the block: `pair_terms` over
        # every body-pair constraint's rows (contact pairs, holonomic rows),
        # `dof_terms` over dofs.
        acc = pair_terms(
            pairs,
            cp,
            env,
            tid,
            T,
            alpha_max,
            dt,
            V_WBcm_W,
            delta_V_WBcm_W,
            delta_V_ABcm_W,
        )
        for j in range(tid, dof_per_env, T):
            v_a = v_env[env, j] + alpha_max * dv_env[env, j]
            terms = dof_terms(cs, env, j, v_a, dt)
            w = dv_env[env, j]
            acc += wp.vec3(-w * terms[0], w * w * terms[1], terms[2])
        # Clique constraints are strided over the block per row rather than per
        # dof: `wc = J w` mixes the clique's components of the search direction,
        # so the slope `-gamma*wc` and the curvature `G*wc²` belong to the row
        # and do not split into per-dof halves without losing the cross terms.
        acc += clique_ls(cs, env, tid, T, v_env, dv_env, alpha_max, dt)
        red = _block_sum3(tid, acc)

        # --- Open the search. Every thread computes this from the reduced
        # scalars the whole block holds; electing one thread would need a
        # second barrier to broadcast the result.
        iteration = int(0)
        status = int(SolveStatus.CONVERGED)
        root = alpha_max
        done = int(0)

        d0 = dell0[env]
        if not wp.isfinite(d0) or d0 >= wp.float32(0.0):
            # The initial slope must be finite and negative.
            status = int(SolveStatus.REJECTED_DIRECTION)
            root = wp.float32(0.0)
            done = 1

        dell_amax = mom_b[env] + mom_a[env] * alpha_max + red[0]
        if done == 0 and not wp.isfinite(dell_amax):
            status = int(SolveStatus.REJECTED_DIRECTION)
            root = wp.float32(0.0)
            done = 1
        if done == 0 and dell_amax <= ls_tolerance * (-d0):
            # Descending, or within the relative slope tolerance at alpha_max.
            # The slope has units of energy; an absolute epsilon is not valid.
            done = 1

        scale = -d0
        x_lower = wp.float32(0.0)
        x_upper = alpha_max
        f_upper = wp.float32(0.0)
        minus_dx = -alpha_max
        minus_dx_prev = -alpha_max

        if done == 0:
            # Cubic Hermite initial guess between 0 and alpha_max, as in Drake's
            # PerformExactLineSearch.
            ell0 = momentum_cost[env] + cost_c[env]
            ell = (
                momentum_cost[env]
                + mom_b[env] * alpha_max
                + wp.float32(0.5) * mom_a[env] * alpha_max * alpha_max
                + red[2]
            )
            ca = (
                wp.float32(2.0) * (ell0 - ell)
                + d0 * alpha_max
                + dell_amax * alpha_max
            )
            cb = (
                -wp.float32(3.0) * (ell0 - ell)
                - wp.float32(2.0) * d0 * alpha_max
                - dell_amax * alpha_max
            )
            cc = d0 * alpha_max
            t = _solve_quadratic_in_unit_interval(
                wp.float32(3.0) * ca, wp.float32(2.0) * cb, cc
            )
            if t < wp.float32(0.0):
                t = wp.float32(0.5)  # Fallback: start at the bisection point.
            root = alpha_max * t
            if root <= wp.float32(0.0):
                root = wp.float32(0.5) * alpha_max
            f_upper = dell_amax / scale

        # --- Newton-with-bisection on f(a) = dl/da(a) / (-dl(0)) ------------
        # `done` is block-uniform (a function of block-reduced scalars only),
        # so the whole block runs the same number of trips and every
        # `_block_sum3` below is reached by all of it. The trip budget covers
        # the root find plus the saturation fallback below.
        for _it in range(max_ls_iterations + _LS_FALLBACK_BISECTIONS):
            if done != 0:
                break
            tacc = pair_terms(
                pairs,
                cp,
                env,
                tid,
                T,
                root,
                dt,
                V_WBcm_W,
                delta_V_WBcm_W,
                delta_V_ABcm_W,
            )
            for j in range(tid, dof_per_env, T):
                v_a = v_env[env, j] + root * dv_env[env, j]
                terms = dof_terms(cs, env, j, v_a, dt)
                w = dv_env[env, j]
                tacc += wp.vec3(
                    -w * terms[0], w * w * terms[1], wp.float32(0.0)
                )
            ct = clique_ls(cs, env, tid, T, v_env, dv_env, root, dt)
            tacc += wp.vec3(ct[0], ct[1], wp.float32(0.0))
            tred = _block_sum3(tid, tacc)

            iteration += 1
            f = (mom_b[env] + mom_a[env] * root + tred[0]) / scale
            df = (mom_a[env] + tred[1]) / scale

            # Maintain the bracket: replace the side whose sign f matches.
            if (f < wp.float32(0.0)) == (f_upper >= wp.float32(0.0)):
                x_lower = root
            else:
                x_upper = root
                f_upper = f

            if wp.abs(f) < ls_tolerance:
                done = 1
            elif iteration >= max_ls_iterations:
                # Saturated. `l` is convex and `x_lower` has dl/da < 0, so it
                # lowers the cost, while the last trial need not. Return it once
                # it is a positive step, bisecting toward 0 until it is.
                status = int(SolveStatus.LINE_SEARCH_ITERATION_LIMIT)
                if x_lower > wp.float32(0.0):
                    root = x_lower
                    done = 1
                else:
                    root = wp.float32(0.5) * x_upper
            else:
                newton_is_slow = wp.float32(2.0) * wp.abs(f) > wp.abs(
                    minus_dx_prev * df
                )
                minus_dx_prev = minus_dx

                bisect_minus_dx = wp.float32(0.5) * (x_lower - x_upper)
                next_minus_dx = bisect_minus_dx
                next_root = x_lower - bisect_minus_dx
                if not newton_is_slow and wp.abs(df) > wp.float32(0.0):
                    newton_minus_dx = f / df
                    newton_root = root - newton_minus_dx
                    if (
                        wp.isfinite(newton_root)
                        and newton_root >= x_lower
                        and newton_root <= x_upper
                    ):
                        next_minus_dx = newton_minus_dx
                        next_root = newton_root

                minus_dx = next_minus_dx
                root = next_root
                if wp.abs(next_minus_dx) < ls_tolerance:
                    done = 1

        if done == 0:
            # Fallback budget spent without a descending trial: no step.
            root = x_lower

        if tid == 0:
            alpha[env] = root
            ls_status[env] = status
            ls_iterations[env] = iteration

    return ls_solve_tiled
