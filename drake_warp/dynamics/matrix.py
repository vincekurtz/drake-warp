"""Per-environment assembly of the momentum operator A.

A = M + diag(dof_diagonal), with `dof_diagonal` = armature + h·damping on
dynamic tree DOFs, armature on kinematic DOFs, and armature + 1 on
loop-closure dummy DOFs. M is stored as per-articulation blocks; A is
scattered into a dense [E, N, N] array for Hessian assembly.
"""

from __future__ import annotations

import warp as wp

from drake_warp.math.scalar import ScalarInput, scalar_value

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=True)
def assemble_dof_diagonal(
    joint_armature: wp.array[wp.float32],
    joint_damping: wp.array[wp.float32],
    dof_off_tree: wp.array[wp.float32],
    dof_kinematic: wp.array[int],
    step_size: ScalarInput,
    dof_diagonal: wp.array[wp.float32],
):
    """One thread per DOF: the diagonal `dof_diagonal` = A_ii - M_ii.

    The viscous damping force -damping·v is integrated implicitly, at
    v_{n+1}, by adding h·damping to A. Because r omits the matching
    -h·damping·v_n, the net effect is r = A v_n - h·damping·v_n + h τ, which
    applies the damping force exactly once.

    Kinematic DOFs take no damping, so r = A v_n on their rows. Loop-closure
    dummy DOFs (`dof_off_tree` = 1) take a unit diagonal and no damping: r is
    zero there, so the minimizer holds them at zero velocity.
    """
    dt = scalar_value(step_size)
    i = wp.tid()
    d = joint_armature[i] + dof_off_tree[i]
    if dof_off_tree[i] == wp.float32(0.0) and dof_kinematic[i] == 0:
        d += dt * joint_damping[i]
    dof_diagonal[i] = d


@wp.kernel(enable_backward=True)
def assemble_dynamics_matrix_multi_env(
    a_env: wp.array3d[wp.float32],
    m_flat: wp.array[wp.float32],
    dof_diagonal: wp.array[wp.float32],
    articulation_m_start: wp.array[int],
    articulation_m_rows: wp.array[int],
    env_articulation_ids: wp.array2d[int],
    env_articulation_count: wp.array[int],
    articulation_local_dof_start: wp.array[int],
    max_articulations_per_env: int,
    dof_per_env: int,
):
    """One thread per (env, i, j): `a_env[env, i, j]` = A_ij.

    A_ij is the entry of the owning articulation's M block if both DOFs lie in
    it (zero otherwise), plus `dof_diagonal` when i = j.
    """
    env, i, j = wp.tid()
    out = wp.float32(0.0)

    count = env_articulation_count[env]
    count = min(count, max_articulations_per_env)

    for slot in range(count):
        art = env_articulation_ids[env, slot]
        if art < 0:
            continue
        rows = articulation_m_rows[art]
        local_dof_start = articulation_local_dof_start[art]
        if (
            i >= local_dof_start
            and i < local_dof_start + rows
            and j >= local_dof_start
            and j < local_dof_start + rows
        ):
            li = i - local_dof_start
            lj = j - local_dof_start
            src = articulation_m_start[art] + li * rows + lj
            out = m_flat[src]

    if i == j:
        # `dof_diagonal` is 1 on a loop closure's own dofs, which belong to no
        # articulation and would otherwise leave a zero row and column in an
        # SPD matrix. See `free_motion/topology.py`.
        out = out + dof_diagonal[env * dof_per_env + i]

    a_env[env, i, j] = out


__all__ = ["assemble_dof_diagonal", "assemble_dynamics_matrix_multi_env"]
