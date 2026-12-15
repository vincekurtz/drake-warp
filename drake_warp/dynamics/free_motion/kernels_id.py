# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Recursive Newton–Euler at zero joint acceleration, and the input r.

The forward sweep (root to tip) computes X_WB, V_WBcm_W and the bias
acceleration A_WBcm_W of every body. Each body's net force is then

    F_B = M_BBcm_W A_WBcm_W + [0; ω × (I_BBcm_W ω)] - m_B (1 - c_B) g,

with spatial inertia M_BBcm_W, gravity g, and gravity compensation
c_B (`mujoco:gravcomp`, 0 if absent). The backward sweep (tip to root)
accumulates subtree forces and projects them onto each joint:

    τ = joint_f + Σ_B J_Bᵀ (F_app,B - F_B),

where F_app,B is Newton's `State.body_f`. This τ is the top-level package's
τ: gravity, applied forces, minus Coriolis/centrifugal terms. Finally
r = (M + diag(armature)) v_n + h τ. The tiled sweeps run one articulation per
block and one tree level per barrier-separated pass.

Drake: multibody/tree/multibody_tree.cc, `MultibodyTree::CalcInverseDynamics`;
Featherstone 2008, Rigid Body Dynamics Algorithms, Section 5.3 (recursive
Newton-Euler).
"""

from __future__ import annotations

from functools import cache

import warp as wp
from newton import JointType

from drake_warp.dynamics.mobilizer import (
    calc_across_mobilizer_transform,
    calc_mobilizer_velocity_and_bias_body_world,
    compose_child_body_transform,
    is_identity_transform,
    project_tau_no_drives,
    revolute_identity_child_kinematics,
)
from drake_warp.math.scalar import ScalarInput, scalar_value
from drake_warp.math.spatial import (
    compose_acceleration,
    compose_velocity,
    dynamic_bias_force_com_world,
    gravity_force_com_world,
    shift_force,
    spatial_inertia_com_world,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=True)
def assemble_free_motion_momentum_kernel(
    articulation_M_start: wp.array[int],
    articulation_M_rows: wp.array[int],
    articulation_dof_start: wp.array[int],
    M: wp.array[wp.float32],
    armature: wp.array[wp.float32],
    drake_v0: wp.array[wp.float32],
    drake_tau: wp.array[wp.float32],
    dof_kinematic: wp.array[int],
    step_size: ScalarInput,
    drake_r: wp.array[wp.float32],
):
    """One thread per (articulation, local DOF i): r_i [N·s or N·m·s].

        r_i = Σ_j M_ij v_n,j + armature_i v_n,i + h τ_i.

    Since A also contains h·damping_i, this equals A v_n - h k (see
    `dynamics/matrix.py`). Kinematic DOFs take τ_i = 0: a KINEMATIC body does
    not respond to forces, and its articulation is entirely kinematic, so
    r = A v_n there and the minimizer keeps v = v_n.
    """
    dt = scalar_value(step_size)
    art, i = wp.tid()
    rows = articulation_M_rows[art]
    if i >= rows:
        return
    base = articulation_M_start[art]
    ds = articulation_dof_start[art]
    gi = ds + i
    acc = wp.float32(0.0)
    for j in range(rows):
        acc += M[base + i * rows + j] * drake_v0[ds + j]
    acc += armature[gi] * drake_v0[gi]
    tau = drake_tau[gi]
    if dof_kinematic[gi] != 0:
        tau = wp.float32(0.0)
    drake_r[gi] = acc + dt * tau


@wp.func
def _tau_joint(
    joint: int,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_f: wp.array[wp.float32],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_ft_s: wp.array[wp.spatial_vector],
    tau: wp.array[wp.float32],
):
    jtype = joint_type[joint]
    parent = joint_parent[joint]
    child = joint_child[joint]
    dof_start = joint_qd_start[joint]
    lin_axis_count = joint_dof_dim[joint, 0]
    ang_axis_count = joint_dof_dim[joint, 1]

    f_b_s = body_fb_s[child]
    f_t_s = body_ft_s[child]
    # `body_f_ext` is Newton's `State.body_f`, an applied
    # wrench about the COM in W. The residual carries `-F_app`
    # so that projecting it yields `+J^T F_app` in `tau`.
    f_ext = body_f_ext[child]
    f_s = f_b_s + f_t_s - f_ext

    project_tau_no_drives(
        jtype,
        joint_S_s,
        joint_f,
        dof_start,
        lin_axis_count,
        ang_axis_count,
        f_s,
        tau,
    )

    if parent >= 0:
        p_child = wp.transform_point(body_q[child], body_com[child])
        p_parent = wp.transform_point(body_q[parent], body_com[parent])
        f_s = shift_force(f_s, p_parent - p_child)
    # The kernel owns the atomic add. Warp replays this function while
    # differentiating it, after the subtree wrenches have been accumulated.
    return parent, f_s


# The level kernels below run only as adjoints, one warp per tree. Every lane
# reaches this barrier between levels, so cotangents written at one level are
# visible to the next.
_WARP_SYNC = """
#ifdef __CUDA_ARCH__
    __syncwarp();
#endif
"""


@wp.func_native(_WARP_SYNC, adj_snippet=_WARP_SYNC)
def _level_barrier(): ...


@wp.kernel(enable_backward=True)
def tau_level(
    level_joints: wp.array[int],
    level_count: int,
    width: int,
    first_level: int,
    count: int,
    joint_type: wp.array[int],
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    joint_f: wp.array[wp.float32],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_fb_s: wp.array[wp.spatial_vector],
    body_f_ext: wp.array[wp.spatial_vector],
    body_ft_s: wp.array[wp.spatial_vector],
    tau: wp.array[wp.float32],
):
    """Recorded per-level backward sweep of joint forces τ.

    One thread per (articulation, lane) runs `_tau_joint` for the joints of
    levels `first_level − [0, count)`, tip to root, with a warp barrier
    between levels when several lanes share a level. A recorded step replays
    this kernel in place of the tiled sweep, so its adjoint is per level.
    """
    art, slot = wp.tid()
    for offset in range(count):
        level = first_level - offset
        if width > 1 and count > 1:
            _level_barrier()
        joint = int(-1)
        if slot < width:
            joint = level_joints[(art * level_count + level) * width + slot]
        if joint >= 0:
            parent, force = _tau_joint(
                joint,
                joint_type,
                joint_parent,
                joint_child,
                joint_qd_start,
                joint_dof_dim,
                joint_f,
                joint_S_s,
                body_q,
                body_com,
                body_fb_s,
                body_f_ext,
                body_ft_s,
                tau,
            )
            if parent >= 0:
                wp.atomic_add(body_ft_s, parent, force)


@cache
def make_eval_rigid_tau_no_drives_tiled(tile_size: int):
    """Build the backward sweep that computes τ, one block per articulation.

    Levels run tip to root, separated by block-wide barriers. For each joint
    with child B, the subtree force F = F_B + F_child-subtrees - F_app,B
    (about Bcm, in W) gives τ_i = joint_f_i - s_iᵀ F on the joint's DOFs and
    is shifted to the parent's COM and atomically added to `body_ft_s`.
    Launch with `block_dim = tile_size`.
    """

    @wp.kernel
    def _eval_rigid_tau_no_drives_tiled(
        articulation_level_joint_index: wp.array[wp.int32],
        max_articulation_level_count: int,
        max_articulation_level_width: int,
        joint_type: wp.array[int],
        joint_parent: wp.array[int],
        joint_child: wp.array[int],
        joint_qd_start: wp.array[int],
        joint_dof_dim: wp.array2d[int],
        joint_f: wp.array[wp.float32],
        joint_S_s: wp.array[wp.spatial_vector],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        body_fb_s: wp.array[wp.spatial_vector],
        body_f_ext: wp.array[wp.spatial_vector],
        body_ft_s: wp.array[wp.spatial_vector],
        tau: wp.array[wp.float32],
    ):
        art, tid = wp.tid()
        for reverse_level in range(max_articulation_level_count):
            level_index = max_articulation_level_count - reverse_level - 1
            stride = wp.block_dim()
            slot = tid
            while slot < max_articulation_level_width:
                flat_index = (
                    art * max_articulation_level_count + level_index
                ) * max_articulation_level_width + slot
                joint = articulation_level_joint_index[flat_index]
                if joint >= 0:
                    parent, force = _tau_joint(
                        joint,
                        joint_type,
                        joint_parent,
                        joint_child,
                        joint_qd_start,
                        joint_dof_dim,
                        joint_f,
                        joint_S_s,
                        body_q,
                        body_com,
                        body_fb_s,
                        body_f_ext,
                        body_ft_s,
                        tau,
                    )
                    if parent >= 0:
                        wp.atomic_add(body_ft_s, parent, force)

                slot = slot + stride

            if tile_size > 1:
                sync_values = wp.tile_zeros(
                    (tile_size,), dtype=wp.int32, storage="shared"
                )
                sync_values[tid] = wp.int32(0)
                _ = wp.tile_sum(sync_values)

    return _eval_rigid_tau_no_drives_tiled


@wp.func
def _id_joint(
    joint: int,
    jtype: int,
    joint_parent: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    joint_axis: wp.array[wp.vec3],
    joint_dof_dim: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    joint_X_p: wp.array[wp.transform],
    joint_X_c: wp.array[wp.transform],
    joint_S_s: wp.array[wp.spatial_vector],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
    shortcut: bool = True,
):
    parent = joint_parent[joint]
    child = joint_child[joint]
    q_start = joint_q_start[joint]
    qd_start = joint_qd_start[joint]
    lin_axis_count = joint_dof_dim[joint, 0]
    ang_axis_count = joint_dof_dim[joint, 1]

    X_wpj = joint_X_p[joint]
    if parent >= 0:
        X_wpj = body_q[parent] * joint_X_p[joint]
    X_wc = wp.transform_identity()
    v_PB_W = wp.spatial_vector(wp.vec3(), wp.vec3())
    A_PB_W = wp.spatial_vector(wp.vec3(), wp.vec3())
    if (
        shortcut
        and jtype == JointType.REVOLUTE
        and is_identity_transform(joint_X_c[joint])
    ):
        X_wc, v_PB_W, A_PB_W = revolute_identity_child_kinematics(
            joint_axis,
            X_wpj,
            body_com[child],
            joint_q,
            q_start,
            joint_qd,
            qd_start,
            joint_S_s,
        )
    else:
        X_j = calc_across_mobilizer_transform(
            jtype,
            joint_axis,
            qd_start,
            lin_axis_count,
            ang_axis_count,
            joint_q,
            q_start,
        )
        X_wc = compose_child_body_transform(
            X_wpj,
            X_j,
            joint_X_c[joint],
            shortcut,
        )
        v_PB_W, A_PB_W = calc_mobilizer_velocity_and_bias_body_world(
            jtype,
            joint_axis,
            lin_axis_count,
            ang_axis_count,
            X_wpj,
            X_j,
            joint_X_c[joint],
            body_com[child],
            joint_q,
            q_start,
            joint_qd,
            qd_start,
            joint_S_s,
        )
    body_q[child] = X_wc

    v_s = v_PB_W
    a_s = A_PB_W
    if parent >= 0:
        v_parent_s = body_v_s[parent]
        a_parent_s = body_a_s[parent]
        p_parent = wp.transform_point(body_q[parent], body_com[parent])
        p_child = wp.transform_point(X_wc, body_com[child])
        p_PB_W = p_child - p_parent
        v_s = compose_velocity(v_parent_s, p_PB_W, v_PB_W)
        a_s = compose_acceleration(
            a_parent_s, v_parent_s, p_PB_W, v_PB_W, A_PB_W
        )

    body_v_s[child] = v_s
    body_a_s[child] = a_s


@cache
def make_id_level(revolute_only: bool, differentiate_child_frame: bool):
    """Build the recorded per-level forward sweep of pose and velocity.

    One thread per (articulation, lane) runs `_id_joint` for the joints of
    levels `first_level + [0, count)`, root to tip, with a warp barrier
    between levels when several lanes share a level. A recorded step replays
    this kernel in place of the tiled sweep, so its adjoint is per level.
    With `differentiate_child_frame`, the X_BM = I shortcuts are disabled so
    `joint_X_c` receives gradients.
    """

    @wp.kernel(enable_backward=True, module="unique")
    def id_level(
        level_joints: wp.array[int],
        level_count: int,
        width: int,
        first_level: int,
        count: int,
        joint_type: wp.array[int],
        joint_parent: wp.array[int],
        joint_child: wp.array[int],
        joint_q_start: wp.array[int],
        joint_qd_start: wp.array[int],
        joint_q: wp.array[wp.float32],
        joint_qd: wp.array[wp.float32],
        joint_axis: wp.array[wp.vec3],
        joint_dof_dim: wp.array2d[int],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        joint_X_p: wp.array[wp.transform],
        joint_X_c: wp.array[wp.transform],
        joint_S_s: wp.array[wp.spatial_vector],
        body_v_s: wp.array[wp.spatial_vector],
        body_a_s: wp.array[wp.spatial_vector],
    ):
        art, slot = wp.tid()
        for offset in range(count):
            level = first_level + offset
            if width > 1 and count > 1:
                _level_barrier()
            joint = int(-1)
            if slot < width:
                joint = level_joints[(art * level_count + level) * width + slot]
            if joint >= 0:
                if wp.static(revolute_only):
                    jtype = int(JointType.REVOLUTE)
                else:
                    jtype = joint_type[joint]
                _id_joint(
                    joint,
                    jtype,
                    joint_parent,
                    joint_child,
                    joint_q_start,
                    joint_qd_start,
                    joint_q,
                    joint_qd,
                    joint_axis,
                    joint_dof_dim,
                    body_q,
                    body_com,
                    joint_X_p,
                    joint_X_c,
                    joint_S_s,
                    body_v_s,
                    body_a_s,
                    wp.static(not differentiate_child_frame),
                )

    return id_level


@cache
def make_eval_rigid_id_tiled_articulations(tile_size: int):
    """Build the forward sweep of pose, velocity, and bias acceleration.

    One block per articulation, levels root to tip separated by barriers. For
    each joint, the mobilizer terms (`dynamics/mobilizer.py`) are composed
    with the parent's motion:

        V_WBcm_W = Φ(p_PcmBcm_W) V_WPcm_W + V_PBcm_W,
        A_WBcm_W = shifted parent acceleration + A_PBcm_W + Coriolis term.

    Writes `body_q` (X_WB), `joint_S_s` (s_i), `body_v_s` (V_WBcm_W) and
    `body_a_s` (A_WBcm_W). Launch with `block_dim = tile_size`.
    """

    @wp.kernel
    def _eval_rigid_id_tiled_articulations(
        articulation_level_joint_index: wp.array[wp.int32],
        max_articulation_level_count: int,
        max_articulation_level_width: int,
        joint_type: wp.array[int],
        joint_parent: wp.array[int],
        joint_child: wp.array[int],
        joint_q_start: wp.array[int],
        joint_qd_start: wp.array[int],
        joint_q: wp.array[wp.float32],
        joint_qd: wp.array[wp.float32],
        joint_axis: wp.array[wp.vec3],
        joint_dof_dim: wp.array2d[int],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        joint_X_p: wp.array[wp.transform],
        joint_X_c: wp.array[wp.transform],
        joint_S_s: wp.array[wp.spatial_vector],
        body_v_s: wp.array[wp.spatial_vector],
        body_a_s: wp.array[wp.spatial_vector],
    ):
        art, tid = wp.tid()
        for level_index in range(max_articulation_level_count):
            stride = wp.block_dim()
            slot = tid
            while slot < max_articulation_level_width:
                flat_index = (
                    art * max_articulation_level_count + level_index
                ) * max_articulation_level_width + slot
                joint = articulation_level_joint_index[flat_index]
                if joint >= 0:
                    _id_joint(
                        joint,
                        joint_type[joint],
                        joint_parent,
                        joint_child,
                        joint_q_start,
                        joint_qd_start,
                        joint_q,
                        joint_qd,
                        joint_axis,
                        joint_dof_dim,
                        body_q,
                        body_com,
                        joint_X_p,
                        joint_X_c,
                        joint_S_s,
                        body_v_s,
                        body_a_s,
                    )

                slot = slot + stride

            sync_values = wp.tile_zeros(
                (tile_size,), dtype=wp.int32, storage="shared"
            )
            sync_values[tid] = wp.int32(0)
            _ = wp.tile_sum(sync_values)

    return _eval_rigid_id_tiled_articulations


# Per-body step adapted from featherstone/kernels.py `compute_link_velocity`;
# see the module docstring.
@wp.kernel(enable_backward=True)
def eval_rigid_body_dynamics_parallel(
    joint_child: wp.array[int],
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[wp.float32],
    body_q: wp.array[wp.transform],
    body_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    body_gravcomp: wp.array[wp.float32],
    body_I_s: wp.array[wp.spatial_matrix],
    body_v_s: wp.array[wp.spatial_vector],
    body_f_s: wp.array[wp.spatial_vector],
    body_a_s: wp.array[wp.spatial_vector],
):
    """One thread per joint; writes F_B and M_BBcm_W for its child B.

    `body_f_s` = F_B (see the module docstring) and `body_I_s` = M_BBcm_W,
    the 6x6 spatial inertia about Bcm in W.
    """
    joint = wp.tid()
    child = joint_child[joint]
    if child < 0:
        return

    X_wc = body_q[child]
    v_s = body_v_s[child]
    a_s = body_a_s[child]
    mass = body_mass[child]
    body_inertia_d = body_inertia[child]
    # `gravity` ends with the entry for the global world (-1), which negative
    # indexing reaches directly.
    world_g = gravity[body_world[child]]

    # Per-body gravity compensation leaves the body under `(1 - gravcomp) * g`.
    # A null array (the attribute is not registered) skips the load.
    if body_gravcomp:
        world_g = world_g * (1.0 - body_gravcomp[child])

    I_s = spatial_inertia_com_world(X_wc, body_inertia_d, mass)
    f_b_s = I_s * a_s + dynamic_bias_force_com_world(X_wc, body_inertia_d, v_s)
    f_g_s = gravity_force_com_world(mass, world_g)

    body_f_s[child] = f_b_s - f_g_s
    body_I_s[child] = I_s
