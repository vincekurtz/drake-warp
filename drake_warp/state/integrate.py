"""Position update q_{n+1} = q_n + h N(q_n) v_{n+1} (semi-implicit Euler).

Here P is a joint's parent frame (`joint_X_p`, on the parent body) and Q its
child frame (`joint_X_c`, on the child body B).

    PRISMATIC, REVOLUTE, D6:  q_{n+1} = q_n + h v_{n+1}, per axis.
    BALL:   quaternion R_PQ updated by ω = v_{n+1} [rad/s], expressed in P:
            q_{n+1} = normalize(q_n + (h/2) [ω; 0] ⊗ q_n).
    FREE, DISTANCE:  q = (p_PoQo_P, R_PQ) and v = [v_Bcm; ω], the velocity of
            Bcm and the angular velocity, both expressed in P. The COM moves
            linearly, p_PoBcm ← p_PoBcm + h v_Bcm, the rotation updates as for
            BALL, and the new origin is p_PoQo = p_PoBcm - R_PQ p_QoBcm_Q.
    FIXED:  no coordinates.

Quaternions are stored xyzw. Coordinates of kinematic joints are copied
from the input state unchanged.
"""

from __future__ import annotations

import warp as wp
from newton import JointType, Model, State

from drake_warp.math.scalar import ScalarInput, scalar_input, scalar_value
from drake_warp.math.tape import copy_array

wp.set_module_options({"enable_backward": False})


@wp.func
def _quat_integrate_xyzw(q: wp.quat, w: wp.vec3, dt: wp.float32) -> wp.quat:
    """Return normalize(q + (h/2) [ω; 0] ⊗ q), with ω = `w` and h = `dt`.

    ω is expressed in the frame q rotates into (the joint's parent frame).
    """
    qx = wp.float32(q.x)
    qy = wp.float32(q.y)
    qz = wp.float32(q.z)
    qw = wp.float32(q.w)
    half_dt = wp.float32(0.5) * dt
    x = qx + half_dt * (qw * w.x + w.y * qz - w.z * qy)
    y = qy + half_dt * (qw * w.y + w.z * qx - w.x * qz)
    z = qz + half_dt * (qw * w.z + w.x * qy - w.y * qx)
    s = qw - half_dt * (w.x * qx + w.y * qy + w.z * qz)
    norm = wp.sqrt(x * x + y * y + z * z + s * s)
    if norm > wp.float32(0.0):
        inv_norm = wp.float32(1.0) / norm
        x = x * inv_norm
        y = y * inv_norm
        z = z * inv_norm
        s = s * inv_norm
    return wp.quat(wp.float32(x), wp.float32(y), wp.float32(z), wp.float32(s))


@wp.kernel(enable_backward=True)
def _integrate_generalized_positions_semi_implicit(
    joint_type: wp.array[int],
    joint_child: wp.array[int],
    joint_q_start: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_dof_dim: wp.array2d[int],
    body_com: wp.array[wp.vec3],
    joint_X_c: wp.array[wp.transform],
    dof_kinematic: wp.array[int],
    joint_q_in: wp.array[wp.float32],
    v: wp.array[wp.float32],
    step_size: ScalarInput,
    joint_q_out: wp.array[wp.float32],
):
    """One thread per joint: write its q_{n+1} to `joint_q_out`.

    The update per joint type is given in the module docstring.
    """
    joint = wp.tid()
    q_start = joint_q_start[joint]
    qd_start = joint_qd_start[joint]
    axis_count = joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1]
    jtype = joint_type[joint]
    h = scalar_value(step_size)

    # A kinematic body's pose is written by the caller, so `joint_q` is copied
    # through rather than integrated. A joint's DOFs are all kinematic or none,
    # so the first DOF decides for the joint.
    if axis_count > 0 and dof_kinematic[qd_start] != 0:
        for coord in range(joint_q_start[joint + 1] - q_start):
            joint_q_out[q_start + coord] = joint_q_in[q_start + coord]
        return

    if jtype == JointType.PRISMATIC or jtype == JointType.REVOLUTE:
        joint_q_out[q_start] = joint_q_in[q_start] + h * wp.float32(v[qd_start])
        return

    if jtype == JointType.BALL:
        q = wp.quat(
            joint_q_in[q_start + 0],
            joint_q_in[q_start + 1],
            joint_q_in[q_start + 2],
            joint_q_in[q_start + 3],
        )
        w = wp.vec3(
            wp.float32(v[qd_start + 0]),
            wp.float32(v[qd_start + 1]),
            wp.float32(v[qd_start + 2]),
        )
        q_next = _quat_integrate_xyzw(q, w, h)
        joint_q_out[q_start + 0] = q_next.x
        joint_q_out[q_start + 1] = q_next.y
        joint_q_out[q_start + 2] = q_next.z
        joint_q_out[q_start + 3] = q_next.w
        return

    if jtype == JointType.FREE or jtype == JointType.DISTANCE:
        # Transform the body COM into the child joint frame before advancing
        # its parent-frame position and recovering the child joint origin.
        q = wp.quat(
            joint_q_in[q_start + 3],
            joint_q_in[q_start + 4],
            joint_q_in[q_start + 5],
            joint_q_in[q_start + 6],
        )
        v_com = wp.vec3(
            wp.float32(v[qd_start + 0]),
            wp.float32(v[qd_start + 1]),
            wp.float32(v[qd_start + 2]),
        )
        w = wp.vec3(
            wp.float32(v[qd_start + 3]),
            wp.float32(v[qd_start + 4]),
            wp.float32(v[qd_start + 5]),
        )
        q_next = _quat_integrate_xyzw(q, w, h)
        com = wp.transform_point(
            wp.transform_inverse(joint_X_c[joint]), body_com[joint_child[joint]]
        )
        p_origin = wp.vec3(
            joint_q_in[q_start + 0],
            joint_q_in[q_start + 1],
            joint_q_in[q_start + 2],
        )
        p_com_next = p_origin + wp.quat_rotate(q, com) + h * v_com
        p_origin_next = p_com_next - wp.quat_rotate(q_next, com)
        joint_q_out[q_start + 0] = p_origin_next.x
        joint_q_out[q_start + 1] = p_origin_next.y
        joint_q_out[q_start + 2] = p_origin_next.z
        joint_q_out[q_start + 3] = q_next.x
        joint_q_out[q_start + 4] = q_next.y
        joint_q_out[q_start + 5] = q_next.z
        joint_q_out[q_start + 6] = q_next.w
        return

    if jtype == JointType.FIXED:
        return

    for axis in range(axis_count):
        joint_q_out[q_start + axis] = joint_q_in[
            q_start + axis
        ] + h * wp.float32(v[qd_start + axis])


def integrate_positions(
    model: Model,
    state_in: State,
    state_out: State,
    v: wp.array,
    dof_kinematic: wp.array,
    dt: ScalarInput,
) -> None:
    """Write q_{n+1} and v_{n+1} to `state_out`.

    Also copies `body_f` from `state_in` to `state_out` when both have it.

    Args:
        model: The Newton model.
        state_in: Input state holding q_n.
        state_out: Output state; receives `joint_q` = q_{n+1} and
            `joint_qd` = v_{n+1}.
        v: Solved v_{n+1}, flat in Newton DOF order [m/s or rad/s].
        dof_kinematic: Per-DOF flag; joints with kinematic DOFs keep q_n.
        dt: Time step h [s].

    Raises:
        TypeError: If `state_out` does not hold float32 `joint_q` and
            transform `body_q`.
    """
    if (
        state_out.joint_q.dtype != wp.float32
        or state_out.body_q.dtype != wp.transform
    ):
        raise TypeError(
            "Solver output requires float32 joint_q and transform body_q."
        )
    wp.launch(
        _integrate_generalized_positions_semi_implicit,
        dim=model.joint_count,
        inputs=[
            model.joint_type,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            model.joint_dof_dim,
            model.body_com,
            model.joint_X_c,
            dof_kinematic,
            state_in.joint_q,
            v,
            scalar_input(dt),
            state_out.joint_q,
        ],
        device=model.device,
    )
    if state_out.joint_qd is not v:
        copy_array(state_out.joint_qd, v)
    if (
        int(model.body_count) > 0
        and getattr(state_in, "body_f", None) is not None
        and getattr(state_out, "body_f", None) is not None
    ):
        copy_array(state_out.body_f, state_in.body_f)


__all__ = ["integrate_positions"]
