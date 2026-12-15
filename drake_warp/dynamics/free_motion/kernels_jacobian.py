# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Body Jacobians J_B, the 6 x nv maps from v to V_WBcm_W.

Column i of J_B is s_i shifted from its joint's child COM to Bcm if DOF i
supports B (belongs to B's joint or a tree ancestor), and zero otherwise.

Storage is packed per articulation and column major: an articulation with n
tree joints has a 6n x nv block, and entry (row, col) is at
`articulation_J_start + col·6n + row`. Rows 6k..6k+5 belong to the child of
the articulation's k-th joint. Threads index rows and loop over columns, so
this layout coalesces.

Drake: multibody/tree/multibody_tree.cc,
`MultibodyTree::CalcJacobianSpatialVelocity`.
"""

from __future__ import annotations

import warp as wp

from drake_warp.math.spatial import (
    shift_velocity,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=True)
def eval_rigid_jacobian_columns(
    articulation_joint_start: wp.array[int],
    articulation_joint_count: wp.array[int],
    articulation_J_start: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_support_mask: wp.array[wp.uint64],
    dof_local_joint_slot: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_active: wp.array[int],
    J: wp.array[wp.float32],
):
    """One thread per (articulation, column, joint): one 6-row cell of J.

    The support bitmask decides whether the cell is zero; either way all six
    entries are written, so no clearing pass is needed. Valid only for
    articulations of at most 64 joints. Bodies with `body_active` = 0 are
    skipped and keep stale entries.
    """
    art, col, slot = wp.tid()

    joint_start = articulation_joint_start[art]
    joint_count = articulation_joint_count[art]
    if slot >= joint_count:
        return
    articulation_dof_start = joint_qd_start[joint_start]
    if (
        col
        >= joint_qd_start[joint_start + joint_count] - articulation_dof_start
    ):
        return

    row_body = joint_child[joint_start + slot]
    if body_active[row_body] == 0:
        return

    base = articulation_J_start[art] + col * (joint_count * 6) + 6 * slot

    col_slot = dof_local_joint_slot[articulation_dof_start + col]
    supports = (
        joint_support_mask[joint_start + slot] >> wp.uint64(col_slot)
    ) & wp.uint64(1)
    if supports == wp.uint64(0):
        for axis in range(6):
            J[base + axis] = wp.float32(0.0)
        return

    col_joint = joint_start + col_slot
    col_body = joint_child[col_joint]
    p_col_row = wp.transform_point(
        body_q[row_body], body_com[row_body]
    ) - wp.transform_point(body_q[col_body], body_com[col_body])
    S_Brow = shift_velocity(joint_S_s[articulation_dof_start + col], p_col_row)
    for axis in range(6):
        J[base + axis] = wp.float32(S_Brow[axis])


# Ancestor walk adapted from featherstone/kernels.py `eval_rigid_jacobian`;
# see the module docstring.
@wp.kernel(enable_backward=True)
def eval_rigid_jacobian_parallel(
    articulation_joint_start: wp.array[int],
    articulation_joint_count: wp.array[int],
    articulation_J_start: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_active: wp.array[int],
    J: wp.array[wp.float32],
):
    """One thread per (articulation, joint, axis): one row of J.

    Clears the row, then walks the tree ancestors and writes component `axis`
    of each supporting s_i shifted to the child COM. Valid for any
    articulation size. Bodies with `body_active` = 0 are skipped and keep
    stale entries.
    """
    art, joint_slot, axis = wp.tid()

    joint_start = articulation_joint_start[art]
    joint_count = articulation_joint_count[art]
    joint_end = joint_start + joint_count
    if joint_slot >= joint_count:
        return
    # Each (joint_slot, axis) thread owns one row of the child body's block, so
    # the per-body mask gates the whole row.
    if body_active[joint_child[joint_start + joint_slot]] == 0:
        return

    articulation_dof_start = joint_qd_start[joint_start]
    articulation_dof_count = joint_qd_start[joint_end] - articulation_dof_start
    J_offset = articulation_J_start[art]

    # Column-major block: consecutive threads own consecutive rows and write
    # consecutive addresses.
    col_stride = joint_count * 6
    row_base = J_offset + joint_slot * 6 + axis

    # The ancestor walk below writes only the support entries, so the whole
    # row is cleared first. No other thread touches this row, and clearing all
    # columns keeps J defined for the mass-matrix contraction test.
    for col in range(articulation_dof_count):
        J[row_base + col * col_stride] = wp.float32(0.0)

    # Every thread evaluates the whole shifted 6-vector and keeps one
    # component; branching on `axis` would split each warp and serialize the
    # ancestor walk.
    joint = joint_start + joint_slot
    row_body = joint_child[joint]
    p_row = wp.transform_point(body_q[row_body], body_com[row_body])
    while joint != -1:
        col_body = joint_child[joint]
        p_col = wp.transform_point(body_q[col_body], body_com[col_body])
        p_col_row = p_row - p_col
        joint_dof_start = joint_qd_start[joint]
        joint_dof_end = joint_qd_start[joint + 1]
        joint_dof_count = joint_dof_end - joint_dof_start

        for dof in range(joint_dof_count):
            col = (joint_dof_start - articulation_dof_start) + dof
            S_Bc = joint_S_s[joint_dof_start + dof]
            S_Brow = shift_velocity(S_Bc, p_col_row)
            J[row_base + col * col_stride] = wp.float32(S_Brow[axis])

        joint = joint_ancestor[joint]
