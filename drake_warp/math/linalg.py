"""Jacobi-scaled dense solve for the Newton direction.

Per world, with S = diag(H)^(-1/2) and shift ε_H (`hessian_jacobi_shift`,
the README's ε in this formula), the Newton direction is

    (S H S + ε_H I) y = -S ∇ℓ,      Δv = S y.

S is an exact change of variables, not a regularization: with ε_H = 0 it gives
the same Δv as H Δv = -∇ℓ. It gives the scaled matrix a unit diagonal, which
float32 needs to factor Hessians whose diagonal spans many orders of
magnitude. If the solution is not a finite descent direction, the solve falls
back to Jacobi-preconditioned steepest descent, Δv = -S² ∇ℓ.

Systems are padded to a fixed size, with identity padding, so every world
has the same shape and the factorization is one batched launch.
"""

from functools import cache

import warp as wp

wp.set_module_options({"enable_backward": False})


@cache
def make_padded_solve_kernels(dtype=wp.float32):
    """Build the pack and unpack kernels around the blocked Cholesky solve.

    Returns `(init_padding, scale_and_rhs, unpack, flag_usable)`: fill the
    padding once, compute S and the scaled right-hand side -S ∇ℓ, map the
    solution y back to Δv = S y (or the fallback), and classify the
    direction. A diagonal entry H_ii ≤ 10⁻³⁰ is left unscaled (S_ii = 1).
    """
    # Below this threshold the diagonal carries no usable information in
    # float32, so the row is left unscaled.
    tiny = dtype(1.0e-30)

    @wp.func
    def _row_scale(d: dtype) -> dtype:
        if d > tiny:
            return dtype(1.0) / wp.sqrt(d)
        return dtype(1.0)

    @wp.kernel(module="unique", enable_backward=False)
    def _init_padding_block(
        chol_a: wp.array3d[dtype],
        rhs: wp.array3d[dtype],
        scale: wp.array2d[dtype],
        active_size: int,
    ):
        """Set the padding of the matrix to identity, S to 1, and rhs to 0.

        One thread per (env, i, j). Run once at allocation. The identity keeps
        the padded matrix SPD and matches the unit diagonal of the scaled
        active block.
        """
        env, i, j = wp.tid()
        if i < active_size and j < active_size:
            return
        if i == j:
            chol_a[env, i, j] = dtype(1.0)
        else:
            chol_a[env, i, j] = dtype(0.0)
        if j == 0:
            scale[env, i] = dtype(1.0)
            rhs[env, i, 0] = dtype(0.0)

    @wp.kernel(module="unique", enable_backward=False)
    def _hessian_scale_and_rhs(
        first_env: int,
        active: wp.array[int],
        env_active_patch_count: wp.array[int],
        active_size: int,
        a_env: wp.array3d[dtype],
        J_pack: wp.array3d[dtype],
        GJ_pack: wp.array3d[dtype],
        dof_hdiag: wp.array2d[dtype],
        grad: wp.array2d[dtype],
        scale: wp.array2d[dtype],
        rhs: wp.array3d[dtype],
    ):
        """Compute S_ii = H_ii^(-1/2) and rhs_i = -S_ii ∇ℓ_i for active envs.

        One thread per (env, i). H_ii = A_ii + Σ_r J_ri (G J)_ri + (DOF
        constraint diagonal)_i, using the body-pair rows `J_pack` and
        `GJ_pack` of the active slots. Recomputing the diagonal here is cheap
        and avoids a pass over the full assembled matrix.
        """
        batch_env, i = wp.tid()
        env = first_env + batch_env
        if i >= active_size:
            return
        if active[env] == 0:
            # A converged world's Hessian is not rewritten this iteration, so
            # its row keeps its value.
            return
        h = a_env[env, i, i]
        num_rows = 6 * env_active_patch_count[env]
        for r in range(num_rows):
            h += J_pack[batch_env, r, i] * GJ_pack[batch_env, r, i]
        h += dof_hdiag[env, i]
        si = _row_scale(h)
        scale[env, i] = si
        rhs[env, i, 0] = -grad[env, i] * si

    @wp.kernel(module="unique", enable_backward=False)
    def _flag_usable_solution(
        active: wp.array[int],
        src: wp.array3d[dtype],
        rhs: wp.array3d[dtype],
        scale: wp.array2d[dtype],
        active_size: int,
        usable: wp.array[int],
    ):
        """Set `usable` to 1 (Newton), 0 (fallback), or -1 (neither).

        One thread per active env. Since rhs = -S ∇ℓ and Δv = S y, the slope
        is ∇ℓᵀ Δv = -rhsᵀ y. The Newton direction is usable if S y is finite
        and the slope is negative; otherwise the fallback -S² ∇ℓ is used if it
        is finite and descending. Padding is excluded.
        """
        env = wp.tid()
        if active[env] == 0:
            return
        ok = int(1)
        fallback_ok = int(1)
        slope = dtype(0.0)
        fallback_slope = dtype(0.0)
        for i in range(active_size):
            y = src[env, i, 0]
            b = rhs[env, i, 0]
            s = scale[env, i]
            if not wp.isfinite(y * s) or wp.abs(y * s) > dtype(1.0e30):
                ok = int(0)
            if not wp.isfinite(b * s) or wp.abs(b * s) > dtype(1.0e30):
                fallback_ok = int(0)
            slope -= b * y
            fallback_slope -= b * b
        if not wp.isfinite(slope) or slope >= dtype(0.0):
            ok = int(0)
        if not wp.isfinite(fallback_slope) or fallback_slope >= dtype(0.0):
            fallback_ok = int(0)
        if ok == 0 and fallback_ok == 0:
            ok = int(-1)
        usable[env] = ok

    @wp.kernel(module="unique", enable_backward=False)
    def _unpack_solution_batched(
        active: wp.array[int],
        src: wp.array3d[dtype],
        rhs: wp.array3d[dtype],
        dst: wp.array2d[dtype],
        scale: wp.array2d[dtype],
        usable: wp.array[int],
        active_size: int,
    ):
        """Write Δv = S y, the fallback -S² ∇ℓ, or 0, according to `usable`.

        One thread per (env, i) of an active env.
        """
        env, i = wp.tid()
        if i >= active_size:
            return
        # A converged world is not factored this iteration; neither `src` nor
        # `usable` describes it and its `dv` is not consumed.
        if active[env] == 0:
            return
        s = scale[env, i]
        if usable[env] == 1:
            # Undo the change of variables: dv = S y.
            dst[env, i] = src[env, i, 0] * s
        elif usable[env] == 0:
            # `wp.tile_cholesky` returns NaN on a non-positive pivot, and a NaN
            # in `dv` propagates into the state and defeats the convergence
            # test. Fall back to the Jacobi-preconditioned steepest-descent
            # direction `dv = -D^-1 g` with `D = diag(H)`, which in the scaled
            # coordinates is `rhs * S` since `rhs = -S g` and `D^-1 = S^2`.
            # `D` is positive, so this is a descent direction and the line
            # search still makes progress.
            if i == 0:  # Print once per world.
                wp.printf(
                    "[WARNING] SolverDrake: Newton direction unusable in "
                    "env %d; falling back to steepest descent\n",
                    env,
                )
            dst[env, i] = rhs[env, i, 0] * s
        else:
            dst[env, i] = dtype(0.0)

    return (
        _init_padding_block,
        _hessian_scale_and_rhs,
        _unpack_solution_batched,
        _flag_usable_solution,
    )


@cache
def make_tiled_cholesky_kernel(n: int, block_threads: int, dtype=wp.float32):
    """Build the single-tile Jacobi-scaled Cholesky solve for n x n systems.

    The kernel runs one tile block of `block_threads` lanes per active world.
    It forms S H S + ε_H I from `hessian` and `scale` (ε_H = `rel_shift`),
    factors it into `L`, solves for y in `x` given rhs = -S ∇ℓ, and sets
    `usable` as `_flag_usable_solution` does. Launch with the same
    `block_threads`.
    """

    @wp.kernel(module="unique", enable_backward=False)
    def scale_factor_solve_tiled(
        active: wp.array[int],
        hessian: wp.array3d[dtype],
        scale: wp.array2d[dtype],
        rhs: wp.array2d[dtype],
        rel_shift: dtype,
        L: wp.array3d[dtype],
        x: wp.array2d[dtype],
        usable: wp.array[int],
    ):
        env, lane = wp.tid()
        if active[env] == 0:
            return

        H = wp.tile_load(hessian[env], shape=(n, n))
        # S H S with S = diag(scale): broadcasting the row scales along one axis
        # and their transpose along the other applies both sides without
        # forming S.
        cols = wp.tile_broadcast(
            wp.tile_load(scale[env], shape=n), shape=(n, n)
        )
        A = wp.tile_map(
            wp.mul, wp.tile_map(wp.mul, H, cols), wp.tile_transpose(cols)
        )
        # `rel_shift` is defined on the scaled matrix, whose diagonal is 1, so
        # it raises every eigenvalue by that amount.
        A = wp.tile_diag_add(A, wp.tile_ones(shape=n, dtype=dtype) * rel_shift)

        Lt = wp.tile_cholesky(A)
        wp.tile_store(L[env], Lt)
        wp.tile_store(
            x[env], wp.tile_cholesky_solve(Lt, wp.tile_load(rhs[env], shape=n))
        )

        # Check the physical direction and g·dv, then the diagonal fallback.
        # tile_store has synchronized x before this block-wide reduction.
        bad = int(0)
        fallback_bad = int(0)
        slope = dtype(0.0)
        fallback_slope = dtype(0.0)
        for i in range(lane, n, block_threads):
            y = x[env, i]
            b = rhs[env, i]
            s = scale[env, i]
            if not wp.isfinite(y * s) or wp.abs(y * s) > dtype(1.0e30):
                bad = 1
            if not wp.isfinite(b * s) or wp.abs(b * s) > dtype(1.0e30):
                fallback_bad = 1
            slope -= b * y
            fallback_slope -= b * b
        flags = wp.tile_zeros((block_threads,), dtype=int, storage="shared")
        fallback_flags = wp.tile_zeros(
            (block_threads,), dtype=int, storage="shared"
        )
        slopes = wp.tile_zeros((block_threads,), dtype=dtype, storage="shared")
        fallback_slopes = wp.tile_zeros(
            (block_threads,), dtype=dtype, storage="shared"
        )
        flags[lane] = bad
        fallback_flags[lane] = fallback_bad
        slopes[lane] = slope
        fallback_slopes[lane] = fallback_slope
        bad_count = wp.tile_extract(wp.tile_sum(flags), 0)
        fallback_bad_count = wp.tile_extract(wp.tile_sum(fallback_flags), 0)
        gdv = wp.tile_extract(wp.tile_sum(slopes), 0)
        gdv_fallback = wp.tile_extract(wp.tile_sum(fallback_slopes), 0)
        if lane == 0:
            if bad_count == 0 and wp.isfinite(gdv) and gdv < dtype(0.0):
                usable[env] = 1
            elif (
                fallback_bad_count == 0
                and wp.isfinite(gdv_fallback)
                and gdv_fallback < dtype(0.0)
            ):
                usable[env] = 0
            else:
                usable[env] = -1

    return scale_factor_solve_tiled


__all__ = ["make_padded_solve_kernels", "make_tiled_cholesky_kernel"]
