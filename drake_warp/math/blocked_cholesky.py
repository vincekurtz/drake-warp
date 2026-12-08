# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Modified for batched, masked solves.

"""Batched, masked Cholesky factorization and solve.

Each world factors its own SPD matrix A = L Lᵀ and solves L Lᵀ x = b, with
one thread block per world. Worlds whose `env_active` flag is 0 are skipped.
Matrices are padded to a multiple of `block_size`; padding rows and columns
past the active size are treated as identity.

The blocked walk is tile-sparse. A tile of L is nonzero only if its tile of
A is, or fill reaches it through an earlier column, so the walk tracks which
tiles are nonzero and skips every product with a zero tile. Zero tiles of L
are stored as zeros, so any reader may treat L as dense. The result equals
the dense factorization's up to the summation order of skipped zero terms,
which is none: a skipped product is exactly zero.

Based on Warp's tile blocked-Cholesky example
(`warp/examples/tile/example_tile_block_cholesky.py`).
"""

from functools import cache

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func_native("WP_TILE_SYNC();")
def _block_sync():
    """Barrier across the block; also orders its global-memory writes."""
    ...


# Threads per block for a single-tile dense Cholesky, by system size. A dense
# n x n factorization is n sequential column steps, each ending in a block-wide
# barrier, with parallel work per step shrinking as it descends, so narrow
# blocks that let an SM host more worlds at once win up to n = 32, where a
# tile row fits in one warp; above that the factorization needs more lanes.
# This rule applies to the single-tile kernel only; the blocked walk uses
# `block_size`-square tiles and a fixed 128 threads.
_SINGLE_TILE_THREADS = ((32, 32), (40, 64))
_SINGLE_TILE_THREADS_WIDE = 128


def single_tile_cholesky_block_dim(n: int) -> int:
    """Return the thread-block width for an n x n single-tile Cholesky."""
    for limit, threads in _SINGLE_TILE_THREADS:
        if n <= limit:
            return threads
    return _SINGLE_TILE_THREADS_WIDE


@cache
def _create_single_tile_cholesky_factor_solve_masked(n: int, dtype=wp.float32):
    """Build a one-tile kernel that factors A = L Lᵀ and solves L Lᵀ x = b.

    Both substitutions use the factor still on chip. The padding of `A` must
    already be identity; the kernel does not mask by active size.
    """

    @wp.kernel(module="unique", enable_backward=False)
    def single_tile_cholesky_factor_solve_masked(
        A: wp.array3d[dtype],
        L: wp.array3d[dtype],
        b: wp.array2d[dtype],
        x: wp.array2d[dtype],
        env_active: wp.array[int],
    ):
        env, _tid_block = wp.tid()
        if env_active[env] == 0:
            return

        A_tile = wp.tile_load(A[env], shape=(n, n), storage="shared")
        L_tile = wp.tile_cholesky(A_tile)
        if L:
            wp.tile_store(L[env], L_tile)

        rhs = wp.tile_load(b[env], shape=(n,))
        sol = wp.tile_cholesky_solve(L_tile, rhs)
        wp.tile_store(x[env], sol)

    return single_tile_cholesky_factor_solve_masked


@cache
def _make_substitution(block_size, dtype, sparse=False):
    """Build L y = b, Lᵀ x = y over `block_size` tiles.

    With `sparse`, `nz[I, J]` flags the nonzero tiles of L and products with
    a zero tile are skipped; otherwise `nz` is not read.
    """

    @wp.func
    def substitute(
        L_env: wp.array2d[dtype],
        b_env: wp.array2d[dtype],
        x_env: wp.array2d[dtype],
        y_env: wp.array2d[dtype],
        n: int,
        nz: wp.array2d[int],
    ):
        # Forward substitution: L y = b.
        for i in range(0, n, block_size):
            rhs_tile = wp.tile_load(b_env, shape=(block_size, 1), offset=(i, 0))

            if i > 0:
                for j in range(0, i, block_size):
                    # Nested so a dense build never reads `nz`.
                    if wp.static(sparse):  # noqa: SIM102
                        if nz[i // block_size, j // block_size] == 0:
                            continue
                    L_block = wp.tile_load(
                        L_env, shape=(block_size, block_size), offset=(i, j)
                    )
                    y_block = wp.tile_load(
                        y_env, shape=(block_size, 1), offset=(j, 0)
                    )
                    wp.tile_matmul(L_block, y_block, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(
                L_env, shape=(block_size, block_size), offset=(i, i)
            )
            wp.tile_lower_solve_inplace(L_tile, rhs_tile)
            wp.tile_store(y_env, rhs_tile, offset=(i, 0))

        # Back substitution: L^T x = y.
        for i in range(n - block_size, -1, -block_size):
            rhs_tile = wp.tile_load(y_env, shape=(block_size, 1), offset=(i, 0))

            if i + block_size < n:
                for j in range(i + block_size, n, block_size):
                    # Nested so a dense build never reads `nz`.
                    if wp.static(sparse):  # noqa: SIM102
                        if nz[j // block_size, i // block_size] == 0:
                            continue
                    L_tile = wp.tile_load(
                        L_env, shape=(block_size, block_size), offset=(j, i)
                    )
                    L_T_tile = wp.tile_transpose(L_tile)
                    x_tile = wp.tile_load(
                        x_env, shape=(block_size, 1), offset=(j, 0)
                    )
                    wp.tile_matmul(L_T_tile, x_tile, rhs_tile, alpha=-1.0)

            L_tile = wp.tile_load(
                L_env, shape=(block_size, block_size), offset=(i, i)
            )
            wp.tile_upper_solve_inplace(wp.tile_transpose(L_tile), rhs_tile)
            wp.tile_store(x_env, rhs_tile, offset=(i, 0))

    return substitute


@cache
def _create_blocked_cholesky_factor_solve_kernel_batched_masked(
    block_size: int, dtype=wp.float32
):
    """Build a blocked kernel that factors A = L Lᵀ and solves L Lᵀ x = b.

    Warp's `blocked_cholesky_kernel` and `blocked_cholesky_solve_kernel`,
    batched, masked, tile-sparse, and fused into one launch.
    """

    substitute = _make_substitution(block_size, dtype, sparse=True)

    @wp.kernel(module="unique", enable_backward=False)
    def blocked_cholesky_factor_solve_batched_masked(
        A: wp.array3d[dtype],
        L: wp.array3d[dtype],
        b: wp.array3d[dtype],
        x: wp.array3d[dtype],
        y: wp.array3d[dtype],
        active_matrix_size: int,
        env_active: wp.array[int],
        nonzero: wp.array3d[int],
    ):
        """Factor A = L Lᵀ, then solve L y = b and Lᵀ x = y.

        One thread block per world. Walks `block_size`-square tiles; loaded
        tiles of A are set to identity past `active_matrix_size`, so the
        padded factorization stays well-posed. `nonzero[env, I, J]` records
        which tiles of L are nonzero; products with a zero tile are skipped.
        """
        env, tid_block = wp.tid()
        if env_active[env] == 0:
            return

        num_threads_per_block = wp.block_dim()

        A_env = A[env]
        L_env = L[env]
        b_env = b[env]
        x_env = x[env]
        y_env = y[env]
        nz = nonzero[env]

        n = ((active_matrix_size + block_size - 1) // block_size) * block_size

        # Factorization.
        for k in range(0, n, block_size):
            end = k + block_size

            A_kk_tile = wp.tile_load(
                A_env,
                shape=(block_size, block_size),
                offset=(k, k),
                storage="shared",
            )

            if k + block_size > active_matrix_size:
                num_tile_elements = block_size * block_size
                num_iterations = (
                    num_tile_elements + num_threads_per_block - 1
                ) // num_threads_per_block
                for it in range(num_iterations):
                    linear_index = tid_block + it * num_threads_per_block
                    linear_index = linear_index % num_tile_elements
                    row = linear_index // block_size
                    col = linear_index % block_size
                    value = A_kk_tile[row, col]
                    if (
                        k + row >= active_matrix_size
                        or k + col >= active_matrix_size
                    ):
                        value = wp.where(row == col, dtype(1.0), dtype(0.0))
                    A_kk_tile[row, col] = value

            kt = k // block_size
            if k > 0:
                for j in range(0, k, block_size):
                    if nz[kt, j // block_size] == 0:
                        continue
                    L_block = wp.tile_load(
                        L_env, shape=(block_size, block_size), offset=(k, j)
                    )
                    L_block_T = wp.tile_transpose(L_block)
                    wp.tile_matmul(L_block, L_block_T, A_kk_tile, alpha=-1.0)

            L_kk_tile = wp.tile_cholesky(A_kk_tile)
            wp.tile_store(L_env, L_kk_tile, offset=(k, k))
            if tid_block == 0:
                nz[kt, kt] = 1

            for i in range(end, n, block_size):
                A_ik_tile = wp.tile_load(
                    A_env,
                    shape=(block_size, block_size),
                    offset=(i, k),
                    storage="shared",
                )

                if (
                    i + block_size > active_matrix_size
                    or k + block_size > active_matrix_size
                ):
                    num_tile_elements = block_size * block_size
                    num_iterations = (
                        num_tile_elements + num_threads_per_block - 1
                    ) // num_threads_per_block
                    for it in range(num_iterations):
                        linear_index = tid_block + it * num_threads_per_block
                        linear_index = linear_index % num_tile_elements
                        row = linear_index // block_size
                        col = linear_index % block_size
                        value = A_ik_tile[row, col]
                        if (
                            i + row >= active_matrix_size
                            or k + col >= active_matrix_size
                        ):
                            value = wp.where(
                                i + row == k + col, dtype(1.0), dtype(0.0)
                            )
                        A_ik_tile[row, col] = value

                # The tile of L is nonzero if A's is or an update fills it.
                # Every lane reduces the same tile, so `live` is uniform.
                it = i // block_size
                live = int(0)
                if wp.tile_extract(
                    wp.tile_max(wp.tile_map(wp.abs, A_ik_tile)), 0
                ) != dtype(0.0):
                    live = 1
                if k > 0:
                    for j in range(0, k, block_size):
                        jt = j // block_size
                        if nz[it, jt] == 0 or nz[kt, jt] == 0:
                            continue
                        live = 1
                        L_tile = wp.tile_load(
                            L_env, shape=(block_size, block_size), offset=(i, j)
                        )
                        L_2_tile = wp.tile_load(
                            L_env, shape=(block_size, block_size), offset=(k, j)
                        )
                        L_T_tile = wp.tile_transpose(L_2_tile)
                        wp.tile_matmul(L_tile, L_T_tile, A_ik_tile, alpha=-1.0)

                if live != 0:
                    t = wp.tile_transpose(A_ik_tile)
                    wp.tile_lower_solve_inplace(L_kk_tile, t)
                    sol_tile = wp.tile_transpose(t)
                    wp.tile_store(L_env, sol_tile, offset=(i, k))
                else:
                    wp.tile_store(
                        L_env,
                        wp.tile_zeros(
                            shape=(block_size, block_size), dtype=dtype
                        ),
                        offset=(i, k),
                    )
                if tid_block == 0:
                    nz[it, kt] = live
            # The flags written by lane 0 are read by every lane from the next
            # column on.
            _block_sync()

        substitute(L_env, b_env, x_env, y_env, n, nz)

    return blocked_cholesky_factor_solve_batched_masked


class BlockCholeskySolverBatched:
    """Batched, masked dense Cholesky solver, one system per world.

    Uses the single-tile kernel when the padded matrix is one tile, else the
    blocked kernel. Matrices are [batch_size, N, N] with N the equation count
    rounded up to a multiple of `block_size`.

    Args:
        max_num_equations: Largest system size per world.
        batch_size: Number of worlds.
        block_size: Tile width.
        device: Warp device.
        dtype: Matrix element type.
        store_factor: Retain L after a single-tile solve. Blocked solves
            always use L as workspace.
    """

    def __init__(
        self,
        max_num_equations: int,
        batch_size: int,
        block_size: int = 16,
        device=None,
        dtype=wp.float32,
        *,
        store_factor: bool = True,
    ):
        max_num_equations = (
            (max_num_equations + block_size - 1) // block_size
        ) * block_size

        self.max_num_equations = max_num_equations
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype

        # When one tile covers the whole matrix, the single-tile path skips the
        # blocked walk and keeps L on chip between factor and solve.
        self.single_tile_factor_solve_masked = None
        if max_num_equations == block_size:
            self.single_tile_factor_solve_masked = (
                _create_single_tile_cholesky_factor_solve_masked(
                    block_size, dtype
                )
            )
            self.num_threads_per_block = single_tile_cholesky_block_dim(
                block_size
            )
        else:
            self.factor_solve_kernel_masked = (
                _create_blocked_cholesky_factor_solve_kernel_batched_masked(
                    block_size, dtype
                )
            )
            # The walk is sequential over tiles, so a world's latency is the
            # sum of its tile operations; 128 lanes shorten each.
            self.num_threads_per_block = 128

        self.L = None
        if store_factor or self.single_tile_factor_solve_masked is None:
            self.L = wp.zeros(
                shape=(
                    self.batch_size,
                    self.max_num_equations,
                    self.max_num_equations,
                ),
                dtype=self.dtype,
                device=self.device,
            )
        self.y = wp.zeros(
            shape=(self.batch_size, self.max_num_equations, 1),
            dtype=self.dtype,
            device=self.device,
        )
        # Nonzero flags of L's tiles, rewritten by every factorization and
        # read only within it.
        tiles = self.max_num_equations // block_size
        self.nonzero = wp.zeros(
            shape=(self.batch_size, tiles, tiles), dtype=int, device=device
        )

    def factorize_and_solve_masked(
        self, A, rhs, result, num_active_equations: int, env_active
    ):
        """Factor A = L Lᵀ and solve L Lᵀ `result` = `rhs`.

        If allocated, `self.L` retains the factor.

        Worlds whose `env_active` flag is 0 are skipped.
        """
        assert num_active_equations <= self.max_num_equations
        assert A.shape[0] == self.batch_size
        assert A.shape[1] == A.shape[2] == self.max_num_equations

        if self.single_tile_factor_solve_masked is not None:
            n = self.max_num_equations
            wp.launch_tiled(
                self.single_tile_factor_solve_masked,
                dim=self.batch_size,
                inputs=[
                    A,
                    self.L,
                    rhs.reshape((self.batch_size, n)),
                    result.reshape((self.batch_size, n)),
                    env_active,
                ],
                block_dim=self.num_threads_per_block,
                device=self.device,
            )
            return

        wp.launch_tiled(
            self.factor_solve_kernel_masked,
            dim=self.batch_size,
            inputs=[
                A,
                self.L,
                rhs,
                result,
                self.y,
                int(num_active_equations),
                env_active,
                self.nonzero,
            ],
            block_dim=self.num_threads_per_block,
            device=self.device,
        )
