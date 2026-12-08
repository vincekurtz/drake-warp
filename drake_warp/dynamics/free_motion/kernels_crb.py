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


@wp.kernel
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


@wp.kernel
def crb_accumulate(
    subtree_start: wp.array[int],
    subtree_joint: wp.array[int],
    self_mass: wp.array[wp.float32],
    self_h: wp.array[wp.vec3],
    self_inertia: wp.array[wp.mat33],
    joint_qd_start: wp.array[int],
    dof_S_ref: wp.array[wp.spatial_vector],
    dof_force_ref: wp.array[wp.spatial_vector],
):
    """One thread per joint: sum its subtree inertia and apply it to each s_i.

    Gathers from the CSR subtree lists built at construction; their fixed
    order makes the sum bit-reproducible.
    """
    joint = wp.tid()
    begin = subtree_start[joint]
    end = subtree_start[joint + 1]
    if begin == end or joint_qd_start[joint] == joint_qd_start[joint + 1]:
        return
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
    for k in range(begin, end):
        d = subtree_joint[k]
        m += self_mass[d]
        h += self_h[d]
        inertia += self_inertia[d]
    for i in range(joint_qd_start[joint], joint_qd_start[joint + 1]):
        S_i = dof_S_ref[i]
        w = wp.spatial_bottom(S_i)
        v = wp.spatial_top(S_i)
        tau = inertia @ w + wp.cross(h, v)
        force = m * v - wp.cross(h, w)
        dof_force_ref[i] = wp.spatial_vector(force, tau)


@wp.kernel
def crb_assemble_mass_matrix(
    pairs: wp.array[wp.vec2i],
    dof_per_env: int,
    dof_S_ref: wp.array[wp.spatial_vector],
    dof_force_ref: wp.array[wp.spatial_vector],
    mass_matrix: wp.array2d[wp.float32],
):
    """One thread per (world, structural pair): M_ij = s_jᵀ Iᶜ_i s_i."""
    env, slot = wp.tid()
    pair = pairs[slot]
    i = env * dof_per_env + pair[0]
    j = env * dof_per_env + pair[1]

    F_i = dof_force_ref[i]
    tau = wp.spatial_bottom(F_i)
    force = wp.spatial_top(F_i)
    S_j = dof_S_ref[j]
    mass_matrix[env, slot] = wp.dot(wp.spatial_bottom(S_j), tau) + wp.dot(
        wp.spatial_top(S_j), force
    )
