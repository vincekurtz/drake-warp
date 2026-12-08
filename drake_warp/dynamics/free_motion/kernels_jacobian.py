# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Body Jacobians J_B, the 6 x nv maps from v to V_WBcm_W.

Column i of J_B is s_i shifted from its joint's child COM to Bcm if DOF i
supports B (belongs to B's joint or a tree ancestor), and zero otherwise.

Storage is body-major, with six consecutive scalars per supporting DOF.
Columns within a body are sorted in Newton DOF order.
"""

import warp as wp

from drake_warp.math.spatial import shift_velocity

wp.set_module_options({"enable_backward": False})


@wp.kernel
def eval_body_jacobian_columns(
    entry_body: wp.array[int],
    entry_dof: wp.array[int],
    dof_joint: wp.array[int],
    joint_child: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_active: wp.array[int],
    J: wp.array[wp.float32],
):
    """One thread per supported column: shift s_i to the active body's COM."""
    entry = wp.tid()
    b = entry_body[entry]
    if body_active[b] == 0:
        return
    i = entry_dof[entry]
    c = joint_child[dof_joint[i]]
    p = wp.transform_point(body_q[b], body_com[b]) - wp.transform_point(
        body_q[c], body_com[c]
    )
    column = shift_velocity(joint_S_s[i], p)
    for axis in range(6):
        J[6 * entry + axis] = column[axis]
