"""Composite-rigid-body (CRB) assembly of the mass matrix M.

M = Σ_B J_Bᵀ M_BBcm_W J_B, computed per articulation without forming J_B.
All inertias and motion subspaces are referred to one point O per
articulation, the root body's COM, which keeps the shift terms m|c|² small in
float32. For a body or composite with mass m and COM offset c = p_OBcm_W:

    h = m c                            first moment [kg·m]
    I_O = I_cm + m (|c|² I - c cᵀ)     rotational inertia about O [kg·m²]
    M_O = [[m I, -[h]×], [[h]×, I_O]]  spatial inertia about O

These parameters add across bodies. With the composite M_O of the subtree
rooted at joint(i), and s_i shifted to O,

    M_ij = s_jᵀ M_O,joint(i) s_i   for DOF j at or above joint(i).

Drake: multibody/tree/multibody_tree.cc, `MultibodyTree::CalcMassMatrix`
(composite body algorithm); Featherstone 2008, Rigid Body Dynamics Algorithms,
Section 6.2.
"""

from __future__ import annotations

import warp as wp

from drake_warp.math.spatial import inertia_com_world, shift_velocity

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=True)
def crb_body_composite_init(
    articulation_joint_start: wp.array[int],
    articulation_joint_count: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    body_q: wp.array[wp.transform],
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[wp.float32],
    body_com: wp.array[wp.vec3],
    joint_S_s: wp.array[wp.spatial_vector],
    crb_mass: wp.array[wp.float32],
    crb_h: wp.array[wp.vec3],
    crb_inertia: wp.array[wp.mat33],
    dof_S_ref: wp.array[wp.spatial_vector],
):
    """One thread per (articulation, joint): the child body's m, h, I_O.

    Also writes `dof_S_ref` = s_i shifted from the child COM to O for the
    joint's DOFs.
    """
    art, slot = wp.tid()
    joint_start = articulation_joint_start[art]
    if slot >= articulation_joint_count[art]:
        return
    joint = joint_start + slot
    child = joint_child[joint]

    zero3 = wp.vec3(0.0, 0.0, 0.0)
    if child < 0:
        crb_mass[joint] = wp.float32(0.0)
        crb_h[joint] = zero3
        crb_inertia[joint] = wp.mat33(
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
            wp.float32(0.0),
        )
        return

    root_body = joint_child[joint_start]
    p_ref = wp.transform_point(body_q[root_body], body_com[root_body])

    X_wc = body_q[child]
    p_Bcm = wp.transform_point(X_wc, body_com[child])

    mass = body_mass[child]
    I_com_W = inertia_com_world(X_wc, body_inertia[child])
    # Offset from the reference point to this body's COM, in W.
    c = p_Bcm - p_ref
    I3 = wp.mat33(
        wp.float32(1.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(1.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(1.0),
    )
    crb_mass[joint] = mass
    crb_h[joint] = mass * c
    crb_inertia[joint] = I_com_W + mass * (wp.dot(c, c) * I3 - wp.outer(c, c))

    # `joint_S_s` is referred to the child body COM; shift it to the reference
    # point so every subspace in the articulation shares one origin.
    p_BcmRef = p_ref - p_Bcm
    dof_start = joint_qd_start[joint]
    dof_end = joint_qd_start[joint + 1]
    for dof in range(dof_start, dof_end):
        dof_S_ref[dof] = shift_velocity(joint_S_s[dof], p_BcmRef)


@wp.kernel(enable_backward=True)
def crb_accumulate(
    subtree_start: wp.array[int],
    subtree_joint: wp.array[int],
    self_mass: wp.array[wp.float32],
    self_h: wp.array[wp.vec3],
    self_inertia: wp.array[wp.mat33],
    crb_mass: wp.array[wp.float32],
    crb_h: wp.array[wp.vec3],
    crb_inertia: wp.array[wp.mat33],
):
    """One thread per joint: (m, h, I_O) summed over its subtree.

    Gathers from the CSR subtree lists built at construction; their fixed
    order makes the sum bit-reproducible.
    """
    joint = wp.tid()
    m = wp.float32(0.0)
    h = wp.vec3(0.0, 0.0, 0.0)
    inertia = wp.mat33(
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
        wp.float32(0.0),
    )
    for k in range(subtree_start[joint], subtree_start[joint + 1]):
        d = subtree_joint[k]
        m += self_mass[d]
        h += self_h[d]
        inertia += self_inertia[d]
    crb_mass[joint] = m
    crb_h[joint] = h
    crb_inertia[joint] = inertia


@wp.kernel(enable_backward=True)
def crb_assemble_mass_matrix(
    articulation_dof_start: wp.array[wp.int32],
    articulation_j_cols: wp.array[wp.int32],
    articulation_m_start: wp.array[wp.int32],
    dof_joint_index: wp.array[wp.int32],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    dof_S_ref: wp.array[wp.spatial_vector],
    crb_mass: wp.array[wp.float32],
    crb_h: wp.array[wp.vec3],
    crb_inertia: wp.array[wp.mat33],
    mass_matrix: wp.array[wp.float32],
):
    """One thread per (articulation, local DOF i): M_ij and M_ji.

    M_ij = s_jᵀ M_O,joint(i) s_i for every DOF j of joint(i) or its tree
    ancestors. Thread i writes pairs with ancestor DOFs and pairs within its
    own joint with j ≤ i, so each pair is written once; entries outside this
    pattern keep their prior zero.
    """
    art, i_local = wp.tid()
    n = articulation_j_cols[art]
    if i_local >= n:
        return
    dof_start = articulation_dof_start[art]
    i = dof_start + i_local

    S_i = dof_S_ref[i]
    w_i = wp.spatial_bottom(S_i)
    v_i = wp.spatial_top(S_i)

    joint_i = dof_joint_index[i]
    I_c = crb_inertia[joint_i]
    h_c = crb_h[joint_i]
    m_c = crb_mass[joint_i]

    # `F = I^c S_i`, with `I^c` the 6x6 composite about the reference point.
    tau = I_c @ w_i + wp.cross(h_c, v_i)
    force = m_c * v_i - wp.cross(h_c, w_i)

    m_start = articulation_m_start[art]
    joint = joint_i
    own_joint = int(1)
    while joint >= 0:
        d0 = joint_qd_start[joint]
        d1 = joint_qd_start[joint + 1]
        for d in range(d0, d1):
            j_local = d - dof_start
            # Pairs inside i's own joint are written by the larger index only.
            if own_joint == 0 or j_local <= i_local:
                S_j = dof_S_ref[d]
                value = wp.dot(wp.spatial_bottom(S_j), tau) + wp.dot(
                    wp.spatial_top(S_j), force
                )
                mass_matrix[m_start + i_local * n + j_local] = value
                if j_local != i_local:
                    mass_matrix[m_start + j_local * n + i_local] = value
        own_joint = int(0)
        joint = joint_ancestor[joint]
