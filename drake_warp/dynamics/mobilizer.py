# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Per-joint-type (mobilizer) kinematics, referenced at the child COM.

For a joint from parent P to child B with frames F and M (see the package
docstring), these functions compute the across-joint transform X_FM, the
motion-subspace columns s_i, the across-joint velocity V_PBcm_W = Σ s_i v_i,
and the velocity-product acceleration bias A_PBcm_W (the across-joint
acceleration when joint accelerations are zero). Each dispatches on
`newton.JointType`.

Drake: multibody/tree/mobilizer.h, `Mobilizer::CalcAcrossMobilizerTransform`
and `Mobilizer::CalcAcrossMobilizerSpatialVelocity`.
"""

from __future__ import annotations

import warp as wp
from newton import JointType

from drake_warp._newton_internal import (
    compute_2d_rotational_dofs,
    compute_3d_rotational_dofs,
    transform_2d_rotational_axes,
    transform_3d_rotational_axes,
)
from drake_warp.math.spatial import (
    transform_mobilizer_accel_bias_to_body,
    transform_mobilizer_velocity_to_body,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def is_identity_transform(X: wp.transform) -> bool:
    """Whether composing X preserves the stored pose, including quaternion sign.

    Evaluated on the live anchor, so in-place `joint_X_c` edits need no
    notification.
    """
    p = wp.transform_get_translation(X)
    q = wp.transform_get_rotation(X)
    return (
        p[0] == 0.0
        and p[1] == 0.0
        and p[2] == 0.0
        and q[0] == 0.0
        and q[1] == 0.0
        and q[2] == 0.0
        and q[3] == 1.0
    )


@wp.func
def compose_child_body_transform(
    X_WF: wp.transform,
    X_FM: wp.transform,
    X_BM: wp.transform,
    shortcut: bool = True,
) -> wp.transform:
    """Body pose X_WB = X_WF X_FM X_BM⁻¹.

    With `shortcut`, the inverse is skipped when X_BM = I. A recorded step
    that differentiates `joint_X_c` passes False, since the derivative with
    respect to X_BM is nonzero even at X_BM = I.
    """
    X_WM = X_WF * X_FM
    if shortcut and is_identity_transform(X_BM):
        return X_WM
    return X_WM * wp.transform_inverse(X_BM)


@wp.func
def revolute_identity_child_kinematics(
    joint_axis: wp.array[wp.vec3],
    X_WF: wp.transform,
    body_com_child: wp.vec3,
    joint_q: wp.array[wp.float32],
    q_start: int,
    joint_qd: wp.array[wp.float32],
    qd_start: int,
    joint_S_s: wp.array[wp.spatial_vector],
):
    """Kinematics of a REVOLUTE joint whose child anchor X_BM is identity.

    With unit axis â_W in W, ω = â_W v_i, and r = p_MoBcm_W (Mo = Bo):

        s_i = [â_W × r; â_W],   V_PBcm_W = s_i v_i,
        A_PBcm_W = [ω × (ω × r); 0].

    Returns:
        `(X_WB, V_PBcm_W, A_PBcm_W)`. Also writes s_i to
        `joint_S_s[qd_start]`.
    """
    axis = joint_axis[qd_start]
    q_FM = wp.quat_from_axis_angle(axis, wp.float32(joint_q[q_start]))
    q_WF = wp.transform_get_rotation(X_WF)
    q_WB = q_WF * q_FM
    X_WB = wp.transform(wp.transform_get_translation(X_WF), q_WB)
    axis_W = wp.quat_rotate(q_WF, axis)
    p_MoBcm_W = wp.quat_rotate(q_WB, body_com_child)
    S_s = wp.spatial_vector(wp.cross(axis_W, p_MoBcm_W), axis_W)
    joint_S_s[qd_start] = S_s
    w_W = axis_W * joint_qd[qd_start]
    A_PB_W = wp.spatial_vector(
        wp.cross(w_W, wp.cross(w_W, p_MoBcm_W)), wp.vec3()
    )
    return X_WB, S_s * joint_qd[qd_start], A_PB_W


# Adapted from featherstone/kernels.py `jcalc_transform`; see module docstring.
@wp.func
def calc_across_mobilizer_transform(
    joint_type: int,
    joint_axis: wp.array[wp.vec3],
    axis_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    joint_q: wp.array[wp.float32],
    q_start: int,
) -> wp.transform:
    """The across-joint transform X_FM from the joint's coordinates q.

    PRISMATIC/REVOLUTE translate/rotate along `joint_axis`; BALL reads a
    quaternion; FREE/DISTANCE read [p_FM; quaternion]; D6 composes up to three
    translations and up to three rotations about successive axes. Unknown
    types return identity.
    """
    if joint_type == JointType.PRISMATIC:
        q = wp.float32(joint_q[q_start])
        axis = joint_axis[axis_start]
        return wp.transform(axis * q, wp.quat_identity())

    if joint_type == JointType.REVOLUTE:
        q = wp.float32(joint_q[q_start])
        axis = joint_axis[axis_start]
        return wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, q))

    if joint_type == JointType.BALL:
        qx = wp.float32(joint_q[q_start + 0])
        qy = wp.float32(joint_q[q_start + 1])
        qz = wp.float32(joint_q[q_start + 2])
        qw = wp.float32(joint_q[q_start + 3])
        return wp.transform(wp.vec3(), wp.quat(qx, qy, qz, qw))

    if joint_type == JointType.FIXED:
        return wp.transform_identity()

    if joint_type == JointType.FREE or joint_type == JointType.DISTANCE:
        px = wp.float32(joint_q[q_start + 0])
        py = wp.float32(joint_q[q_start + 1])
        pz = wp.float32(joint_q[q_start + 2])
        qx = wp.float32(joint_q[q_start + 3])
        qy = wp.float32(joint_q[q_start + 4])
        qz = wp.float32(joint_q[q_start + 5])
        qw = wp.float32(joint_q[q_start + 6])
        return wp.transform(wp.vec3(px, py, pz), wp.quat(qx, qy, qz, qw))

    if joint_type == JointType.D6:
        pos = wp.vec3()
        rot = wp.quat_identity()

        if lin_axis_count > 0:
            pos = pos + joint_axis[axis_start + 0] * wp.float32(
                joint_q[q_start + 0]
            )
        if lin_axis_count > 1:
            pos = pos + joint_axis[axis_start + 1] * wp.float32(
                joint_q[q_start + 1]
            )
        if lin_axis_count > 2:
            pos = pos + joint_axis[axis_start + 2] * wp.float32(
                joint_q[q_start + 2]
            )

        ia = axis_start + lin_axis_count
        iq = q_start + lin_axis_count
        if ang_axis_count == 1:
            rot = wp.quat_from_axis_angle(
                joint_axis[ia], wp.float32(joint_q[iq])
            )
        if ang_axis_count == 2:
            rot, _ = compute_2d_rotational_dofs(
                joint_axis[ia + 0],
                joint_axis[ia + 1],
                wp.float32(joint_q[iq + 0]),
                wp.float32(joint_q[iq + 1]),
                wp.float32(0.0),
                wp.float32(0.0),
            )
        if ang_axis_count == 3:
            rot, _ = compute_3d_rotational_dofs(
                joint_axis[ia + 0],
                joint_axis[ia + 1],
                joint_axis[ia + 2],
                wp.float32(joint_q[iq + 0]),
                wp.float32(joint_q[iq + 1]),
                wp.float32(joint_q[iq + 2]),
                wp.float32(0.0),
                wp.float32(0.0),
                wp.float32(0.0),
            )

        return wp.transform(pos, rot)

    return wp.transform_identity()


@wp.func
def _d6_angular_axis(
    joint_axis: wp.array[wp.vec3],
    axis_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    joint_q: wp.array[wp.float32],
    q_start: int,
    axis: int,
) -> wp.vec3:
    """Angular axis `axis` (0, 1, or 2) of a D6 joint, expressed in F.

    Axis i is rotated by the rotations about the axes before it, so it
    depends on q (Newton's `transform_{2,3}d_rotational_axes`).
    """
    ia = axis_start + lin_axis_count
    iq = q_start + lin_axis_count
    if ang_axis_count == 1:
        return joint_axis[ia]

    if ang_axis_count == 2:
        axis_0, axis_1 = transform_2d_rotational_axes(
            joint_axis[ia + 0], joint_axis[ia + 1], wp.float32(joint_q[iq + 0])
        )
        if axis == 0:
            return axis_0
        return axis_1

    if ang_axis_count == 3:
        axis_0, axis_1, axis_2 = transform_3d_rotational_axes(
            joint_axis[ia + 0],
            joint_axis[ia + 1],
            joint_axis[ia + 2],
            wp.float32(joint_q[iq + 0]),
            wp.float32(joint_q[iq + 1]),
        )
        if axis == 0:
            return axis_0
        if axis == 1:
            return axis_1
        return axis_2

    return wp.vec3()


@wp.func
def calc_mobilizer_velocity_and_bias_body_world(
    joint_type: int,
    joint_axis: wp.array[wp.vec3],
    lin_axis_count: int,
    ang_axis_count: int,
    X_WF: wp.transform,
    X_FM: wp.transform,
    X_BM: wp.transform,
    body_com_child: wp.vec3,
    joint_q: wp.array[wp.float32],
    q_start: int,
    joint_qd: wp.array[wp.float32],
    qd_start: int,
    joint_S_s: wp.array[wp.spatial_vector],
):
    """Motion subspace, velocity, and bias of one joint at the child COM.

    Each column s_i shifts the mobilizer twist per unit v_i from Mo to Bcm
    (offset p_MoBcm_F) and rotates it from F to W. The bias A_PBcm_W is the
    acceleration at zero joint acceleration: the centripetal term of that
    shift, plus, for a multi-axis D6, the mobilizer's own term
    Σ_i (ω_<i × â_i) v_i, where ω_<i is the angular velocity of the axes
    before axis â_i. FREE and DISTANCE velocities are [v_FBcm; ω] in F
    (Newton's convention); their columns are F's basis rotated into W, with
    zero bias.

    Returns:
        `(V_PBcm_W, A_PBcm_W)`. Also writes each s_i to `joint_S_s`.
    """
    R_FM = wp.transform_get_rotation(X_FM)

    # Offset from Mo to the child COM, expressed in F: `X_MB` maps body-frame
    # points into M and `R_FM` rotates the result into F.
    X_MB = wp.transform_inverse(X_BM)
    p_MoBcm_F = wp.quat_rotate(R_FM, wp.transform_point(X_MB, body_com_child))

    if joint_type == JointType.PRISMATIC:
        axis = joint_axis[qd_start]
        S_s = transform_mobilizer_velocity_to_body(
            X_WF,
            p_MoBcm_F,
            wp.spatial_vector(axis, wp.vec3()),
        )
        joint_S_s[qd_start] = S_s
        V_FM_F = wp.spatial_vector(axis * joint_qd[qd_start], wp.vec3())
        A_PB_W = transform_mobilizer_accel_bias_to_body(
            X_WF, p_MoBcm_F, V_FM_F, wp.spatial_vector(wp.vec3(), wp.vec3())
        )
        return S_s * joint_qd[qd_start], A_PB_W

    if joint_type == JointType.REVOLUTE:
        axis = joint_axis[qd_start]
        q_WF = wp.transform_get_rotation(X_WF)
        S_s = wp.spatial_vector(
            wp.quat_rotate(q_WF, wp.cross(axis, p_MoBcm_F)),
            wp.quat_rotate(q_WF, axis),
        )
        joint_S_s[qd_start] = S_s
        qd = joint_qd[qd_start]
        w_FM_F = axis * qd
        A_PB_W = wp.spatial_vector(
            wp.quat_rotate(q_WF, wp.cross(w_FM_F, wp.cross(w_FM_F, p_MoBcm_F))),
            wp.vec3(),
        )
        return S_s * qd, A_PB_W

    if joint_type == JointType.BALL:
        one = wp.float32(1.0)
        zero = wp.float32(0.0)
        S_0 = transform_mobilizer_velocity_to_body(
            X_WF,
            p_MoBcm_F,
            wp.spatial_vector(wp.vec3(), wp.vec3(one, zero, zero)),
        )
        S_1 = transform_mobilizer_velocity_to_body(
            X_WF,
            p_MoBcm_F,
            wp.spatial_vector(wp.vec3(), wp.vec3(zero, one, zero)),
        )
        S_2 = transform_mobilizer_velocity_to_body(
            X_WF,
            p_MoBcm_F,
            wp.spatial_vector(wp.vec3(), wp.vec3(zero, zero, one)),
        )
        joint_S_s[qd_start + 0] = S_0
        joint_S_s[qd_start + 1] = S_1
        joint_S_s[qd_start + 2] = S_2
        w_FM_F = wp.vec3(
            joint_qd[qd_start + 0],
            joint_qd[qd_start + 1],
            joint_qd[qd_start + 2],
        )
        V_FM_F = wp.spatial_vector(wp.vec3(), w_FM_F)
        A_PB_W = transform_mobilizer_accel_bias_to_body(
            X_WF, p_MoBcm_F, V_FM_F, wp.spatial_vector(wp.vec3(), wp.vec3())
        )
        return S_0 * joint_qd[qd_start + 0] + S_1 * joint_qd[
            qd_start + 1
        ] + S_2 * joint_qd[qd_start + 2], A_PB_W

    if joint_type == JointType.FIXED:
        return wp.spatial_vector(wp.vec3(), wp.vec3()), wp.spatial_vector(
            wp.vec3(), wp.vec3()
        )

    if joint_type == JointType.FREE or joint_type == JointType.DISTANCE:
        # Newton's FREE/DISTANCE velocities are `[v_com(3); w(3)]` in the
        # parent-anchor basis F: the linear DOFs move the child COM and the
        # angular ones rotate about axes through it (see
        # `write_free_distance_motion_subspace` in
        # newton/_src/sim/articulation.py).
        # Referenced at that COM the six columns are the F basis twists rotated
        # into W, with no shift and no bias because the subspace is constant
        # in F.
        q_WF = wp.transform_get_rotation(X_WF)
        ex = wp.quat_rotate(q_WF, wp.vec3(1.0, 0.0, 0.0))
        ey = wp.quat_rotate(q_WF, wp.vec3(0.0, 1.0, 0.0))
        ez = wp.quat_rotate(q_WF, wp.vec3(0.0, 0.0, 1.0))
        joint_S_s[qd_start + 0] = wp.spatial_vector(ex, wp.vec3())
        joint_S_s[qd_start + 1] = wp.spatial_vector(ey, wp.vec3())
        joint_S_s[qd_start + 2] = wp.spatial_vector(ez, wp.vec3())
        joint_S_s[qd_start + 3] = wp.spatial_vector(wp.vec3(), ex)
        joint_S_s[qd_start + 4] = wp.spatial_vector(wp.vec3(), ey)
        joint_S_s[qd_start + 5] = wp.spatial_vector(wp.vec3(), ez)
        v_W = (
            ex * joint_qd[qd_start + 0]
            + ey * joint_qd[qd_start + 1]
            + ez * joint_qd[qd_start + 2]
        )
        w_W = (
            ex * joint_qd[qd_start + 3]
            + ey * joint_qd[qd_start + 4]
            + ez * joint_qd[qd_start + 5]
        )
        return wp.spatial_vector(v_W, w_W), wp.spatial_vector(
            wp.vec3(), wp.vec3()
        )

    if joint_type == JointType.D6:
        v_j_s = wp.spatial_vector(wp.vec3(), wp.vec3())
        V_FM_F = wp.spatial_vector(wp.vec3(), wp.vec3())
        # A multi-axis D6 stacks its angular axes: `_d6_angular_axis` rotates
        # axis i by the rotations of the axes before it, so those columns of S
        # are not constant in F and the mobilizer has its own bias acceleration
        # `A_FM_F = sum_i S_dot_i qd_i = sum_i (w_prev_i x axis_i) qd_i`, with
        # `w_prev_i` the angular velocity of the axes inboard of i.
        w_prev = wp.vec3()
        a_ang_FM_F = wp.vec3()
        if lin_axis_count > 0:
            axis = joint_axis[qd_start + 0]
            S_s = transform_mobilizer_velocity_to_body(
                X_WF, p_MoBcm_F, wp.spatial_vector(axis, wp.vec3())
            )
            v_j_s = v_j_s + S_s * joint_qd[qd_start + 0]
            V_FM_F = V_FM_F + wp.spatial_vector(
                axis * joint_qd[qd_start + 0], wp.vec3()
            )
            joint_S_s[qd_start + 0] = S_s
        if lin_axis_count > 1:
            axis = joint_axis[qd_start + 1]
            S_s = transform_mobilizer_velocity_to_body(
                X_WF, p_MoBcm_F, wp.spatial_vector(axis, wp.vec3())
            )
            v_j_s = v_j_s + S_s * joint_qd[qd_start + 1]
            V_FM_F = V_FM_F + wp.spatial_vector(
                axis * joint_qd[qd_start + 1], wp.vec3()
            )
            joint_S_s[qd_start + 1] = S_s
        if lin_axis_count > 2:
            axis = joint_axis[qd_start + 2]
            S_s = transform_mobilizer_velocity_to_body(
                X_WF, p_MoBcm_F, wp.spatial_vector(axis, wp.vec3())
            )
            v_j_s = v_j_s + S_s * joint_qd[qd_start + 2]
            V_FM_F = V_FM_F + wp.spatial_vector(
                axis * joint_qd[qd_start + 2], wp.vec3()
            )
            joint_S_s[qd_start + 2] = S_s
        if ang_axis_count > 0:
            axis = _d6_angular_axis(
                joint_axis,
                qd_start,
                lin_axis_count,
                ang_axis_count,
                joint_q,
                q_start,
                0,
            )
            dof = qd_start + lin_axis_count + 0
            S_s = transform_mobilizer_velocity_to_body(
                X_WF, p_MoBcm_F, wp.spatial_vector(wp.vec3(), axis)
            )
            v_j_s = v_j_s + S_s * joint_qd[dof]
            w_axis = axis * joint_qd[dof]
            a_ang_FM_F = a_ang_FM_F + wp.cross(w_prev, w_axis)
            w_prev = w_prev + w_axis
            V_FM_F = V_FM_F + wp.spatial_vector(wp.vec3(), w_axis)
            joint_S_s[dof] = S_s
        if ang_axis_count > 1:
            axis = _d6_angular_axis(
                joint_axis,
                qd_start,
                lin_axis_count,
                ang_axis_count,
                joint_q,
                q_start,
                1,
            )
            dof = qd_start + lin_axis_count + 1
            S_s = transform_mobilizer_velocity_to_body(
                X_WF, p_MoBcm_F, wp.spatial_vector(wp.vec3(), axis)
            )
            v_j_s = v_j_s + S_s * joint_qd[dof]
            w_axis = axis * joint_qd[dof]
            a_ang_FM_F = a_ang_FM_F + wp.cross(w_prev, w_axis)
            w_prev = w_prev + w_axis
            V_FM_F = V_FM_F + wp.spatial_vector(wp.vec3(), w_axis)
            joint_S_s[dof] = S_s
        if ang_axis_count > 2:
            axis = _d6_angular_axis(
                joint_axis,
                qd_start,
                lin_axis_count,
                ang_axis_count,
                joint_q,
                q_start,
                2,
            )
            dof = qd_start + lin_axis_count + 2
            S_s = transform_mobilizer_velocity_to_body(
                X_WF, p_MoBcm_F, wp.spatial_vector(wp.vec3(), axis)
            )
            v_j_s = v_j_s + S_s * joint_qd[dof]
            w_axis = axis * joint_qd[dof]
            a_ang_FM_F = a_ang_FM_F + wp.cross(w_prev, w_axis)
            w_prev = w_prev + w_axis
            V_FM_F = V_FM_F + wp.spatial_vector(wp.vec3(), w_axis)
            joint_S_s[dof] = S_s
        A_PB_W = transform_mobilizer_accel_bias_to_body(
            X_WF, p_MoBcm_F, V_FM_F, wp.spatial_vector(wp.vec3(), a_ang_FM_F)
        )
        return v_j_s, A_PB_W

    wp.printf(
        "FreeMotion motion subspace not implemented for joint type %d\n",
        joint_type,
    )
    return wp.spatial_vector(wp.vec3(), wp.vec3()), wp.spatial_vector(
        wp.vec3(), wp.vec3()
    )


# Adapted from featherstone/kernels.py `jcalc_tau`, minus the drive term;
# see the module docstring.
@wp.func
def project_tau_no_drives(
    joint_type: int,
    joint_S_s: wp.array[wp.spatial_vector],
    joint_f: wp.array[wp.float32],
    dof_start: int,
    lin_axis_count: int,
    ang_axis_count: int,
    body_f_s: wp.spatial_vector,
    tau: wp.array[wp.float32],
):
    """Generalized force τ_i = joint_f_i - s_iᵀ F on each DOF i of a joint.

    F (`body_f_s`) is the net spatial force the subtree needs at the child
    COM, in W; `joint_f` is `Control.joint_f`. Drives are not evaluated here.
    """
    if joint_type == JointType.BALL:
        for i in range(3):
            S_s = joint_S_s[dof_start + i]
            tau[dof_start + i] = -wp.dot(S_s, body_f_s) + joint_f[dof_start + i]
        return

    if joint_type == JointType.FREE or joint_type == JointType.DISTANCE:
        for i in range(6):
            S_s = joint_S_s[dof_start + i]
            tau[dof_start + i] = -wp.dot(S_s, body_f_s) + joint_f[dof_start + i]
        return

    if (
        joint_type == JointType.PRISMATIC
        or joint_type == JointType.REVOLUTE
        or joint_type == JointType.D6
    ):
        axis_count = lin_axis_count + ang_axis_count
        for i in range(axis_count):
            j = dof_start + i
            S_s = joint_S_s[j]
            tau[j] = -wp.dot(S_s, body_f_s) + joint_f[j]
