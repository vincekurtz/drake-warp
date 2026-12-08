"""Per-environment assembly of the momentum operator A.

A = M + diag(dof_diagonal), with `dof_diagonal` = armature + h·damping on
dynamic tree DOFs, armature on kinematic DOFs, and armature + 1 on
loop-closure dummy DOFs. M stores one triangle of the tree pattern; A is
scattered into a dense [E, N, N] array only on request
(`Dynamics.dense_matrix`).
"""

from __future__ import annotations

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.kernel
def assemble_dof_diagonal(
    joint_armature: wp.array[wp.float32],
    joint_damping: wp.array[wp.float32],
    dof_off_tree: wp.array[wp.float32],
    dof_kinematic: wp.array[int],
    dt: wp.float32,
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
    i = wp.tid()
    d = joint_armature[i] + dof_off_tree[i]
    if dof_off_tree[i] == wp.float32(0.0) and dof_kinematic[i] == 0:
        d += dt * joint_damping[i]
    dof_diagonal[i] = d


@wp.kernel
def assemble_dynamics_matrix_multi_env(
    a_env: wp.array3d[wp.float32],
    mass: wp.array2d[wp.float32],
    diagonal: wp.array[wp.float32],
    row_start: wp.array[int],
    neighbors: wp.array[wp.vec2i],
):
    """Scatter each physical mass row and its A − M diagonal into zeroed A."""
    env, i = wp.tid()
    for k in range(row_start[i], row_start[i + 1]):
        item = neighbors[k]
        a_env[env, i, item[0]] = mass[env, item[1]]
    a_env[env, i, i] = a_env[env, i, i] + diagonal[env * a_env.shape[1] + i]
