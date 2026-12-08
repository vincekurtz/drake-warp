"""Host-side tile and block-width sizing for the solve.

Covers the line-search block width, the tiled Hessian assembly's contraction
depth and shared-memory budget, the dense Cholesky tile width, and the
per-device resolution of block widths.
"""

import warp as wp


def device_block_dim(device, threads: int) -> int:
    """Return the block width [threads] a tiled launch runs with on `device`.

    CUDA launches run with `threads`. CPU launches run one lane per block
    unless `wp.config.enable_cpu_blocks` is set. Kernels whose factories
    bake in a lane stride or a per-lane tile shape must be built with this
    width, so the stride matches the launch on either device. The solver
    reads `enable_cpu_blocks` when it is built; changing it afterwards
    requires a new solver.
    """
    if wp.get_device(device).is_cpu and not wp.config.enable_cpu_blocks:
        return 1
    return int(threads)


# Widest matrix `BlockCholeskySolverBatched` factors as a single tile with
# `wp.tile_cholesky_solve`, keeping the factor in shared memory between the
# factorization and the substitutions. Above this width the kernel fails to
# build, so wider systems use the blocked walk.
_MAX_SINGLE_TILE = 64

# Tile width of the blocked Cholesky walk, for matrices wider than one tile.
_BLOCKED_TILE = 24


# Rows the tiled Hessian assembly stages per contraction step, a multiple of 6
# so a step boundary never splits a slot. Deeper k-blocks enlarge the staged
# operands next to the n x n accumulator and reduce the blocks an SM can host.
_HESSIAN_K_BLOCK = 24

# Threads per block for the tiled Hessian assembly (a GEMM on staged operands).
HESSIAN_TILE_THREADS = 128

# Threads per block for the tiled Cholesky are chosen by
# `math/blocked_cholesky.py: single_tile_cholesky_block_dim`; the factorization
# does not share the assembly's width.

# Threads per block of the fused line search, one block per environment. Each
# thread strides over the environment's contact pairs and dofs, so the useful
# width is max(pairs, dofs), rounded to a warp and clamped: below a warp the
# reduction wastes lanes, and beyond _MAX_LS_THREADS the extra warps add
# barrier latency to a search of two or three trips.
_MIN_LS_THREADS = 32
_MAX_LS_THREADS = 64


def ls_block_dim(dof_per_env: int, pair_capacity: int) -> int:
    """Return the `ls_solve_tiled` block width [threads].

    The width covers max(`dof_per_env`, `pair_capacity`) rounded up to a warp
    and clamped to [32, 64].
    """
    want = max(int(dof_per_env), int(pair_capacity))
    want = (want + 31) // 32 * 32
    return max(_MIN_LS_THREADS, min(want, _MAX_LS_THREADS))


# Most shared memory per block the tiled assembly may request: the n x n
# accumulator plus two k x n staging operands, in f32. Shared memory caps how
# many blocks an SM can host; at 128 threads a block, 12.5 KB leaves room for
# eight blocks (1024 threads) on a 100 KB SM. Models over the budget use the
# blocked assembly (`make_blocked_hessian_products`), which has no such limit
# and allocates an [E, n, n] product array instead.
HESSIAN_TILE_SHARED_BYTES = 12800

# Width of one block of the product for environments too wide for one tile
# (`make_blocked_hessian_products`).
HESSIAN_BLOCK_TILE = 16
HESSIAN_BLOCK_THREADS = 64


def hessian_k_block(rows: int) -> int:
    """Return the contraction depth for an env with `rows = 6 S` [rows].

    A multiple of 6, at most 24 and at least 6, so a step never splits a slot.
    """
    return max(min(rows, _HESSIAN_K_BLOCK) // 6, 1) * 6


def default_cholesky_block_size(dof_per_env: int) -> int:
    """Return the dense Cholesky tile width for an N x N Hessian.

    N = `dof_per_env`. Up to 64 DOFs factor as one tile; wider systems use the
    blocked walk with 24-wide tiles.
    """
    n = max(int(dof_per_env), 1)
    if n <= _MAX_SINGLE_TILE:
        return n
    return _BLOCKED_TILE
