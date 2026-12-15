"""PD drives: one implicit, effort-limited actuator row per DOF.

Drive gains set the curvature independently of `DrakeParams.beta`.
At DOF velocity v_c = v_i the actuator force and impulse are

    y(v_c) = -K v_c + u,       K = h k_p + k_d,
    u = k_p (q* - q_n) + k_d v* + u_ff,
    γ_c = h · clamp(y, -τ_max, τ_max),

where k_p, k_d are Newton's `joint_target_ke`, `joint_target_kd`, q* and v*
the position and velocity targets, u_ff the feedforward `joint_act`, and
τ_max the `joint_effort_limit`. The potential with this impulse is

    ℓ_c = h y² / (2K),  G_c = h K          if |y| ≤ τ_max,
    ℓ_c = h τ_max (|y| - τ_max/2) / K, G_c = 0   otherwise,

so a saturated drive adds no curvature. If K = 0, ℓ_c = -γ_c v_c with
γ_c = h · clamp(u, -τ_max, τ_max).

Target modes: POSITION uses k_p and k_d with v* = 0; VELOCITY sets k_p = 0
and tracks v*; POSITION_VELOCITY tracks both. NONE and EFFORT have no row;
`Control.joint_f` enters the dynamics separately in every mode.

Units for a prismatic DOF (revolute in parentheses): K [N·s/m]
([N·m·s/rad]); u and τ_max [N] ([N·m]). Position targets are read from
`joint_target_q` at the DOF's scalar coordinate, which shares the layout of
`joint_q`.
"""

import warp as wp
from newton import JointTargetMode

from drake_warp.constraints.dof.base import DofBuildContext, DofConstraint
from drake_warp.intake.maps import model_can_have_drive_terms

wp.set_module_options({"enable_backward": False})


@wp.func
def drive_command(ctx: DofBuildContext, dof: int) -> wp.vec2:
    """Return K and u for the unclamped PD command u − K v."""
    mode = ctx.joint_target_mode[dof]
    if mode == ctx.mode_none or mode == JointTargetMode.EFFORT:
        return wp.vec2(0.0)

    # DOF order is Newton's throughout, so a DOF indexes its own entry
    # of the model's per-DOF PD arrays.
    kp = wp.float32(ctx.joint_target_ke[dof])
    kd = wp.float32(ctx.joint_target_kd[dof])
    if mode == JointTargetMode.VELOCITY:
        kp = wp.float32(0.0)
    coord = ctx.dof_coord_index[dof]
    if coord < 0 and kp > wp.float32(0.0):
        return wp.vec2(0.0)  # Position gain needs a coordinate.

    K = ctx.dt * kp + kd

    q0 = wp.float32(0.0)
    qd = wp.float32(0.0)
    if coord >= 0:
        q0 = ctx.joint_q[coord]
        qd = wp.float32(ctx.joint_target_q[coord])
    vd = wp.float32(0.0)
    if mode != JointTargetMode.POSITION:
        vd = wp.float32(ctx.joint_target_vel[dof])
    u0 = wp.float32(ctx.joint_act[dof])
    return wp.vec2(K, kp * (qd - q0) + kd * vd + u0)


@wp.func
def drive_terms(K: float, u: float, e: float, vc: float, dt: float) -> wp.vec3:
    y = -K * vc + u
    if K == wp.float32(0.0):
        gamma = dt * wp.clamp(u, -e, e)
        return wp.vec3(gamma, wp.float32(0.0), -gamma * vc)

    gamma = wp.float32(0.0)
    hdiag = wp.float32(0.0)
    cost = wp.float32(0.0)
    if y < -e:
        gamma = -dt * e
        cost = gamma * (y + wp.float32(0.5) * e) / K
    elif y > e:
        gamma = dt * e
        cost = gamma * (y - wp.float32(0.5) * e) / K
    else:
        gamma = dt * y
        hdiag = dt * K
        cost = wp.float32(0.5) * y * y * dt / K

    return wp.vec3(gamma, hdiag, cost)


@wp.struct
class DriveData:
    """Drive rows, one per (env, DOF), arrays of shape [E, N].

    `K`, `b`, and `e` store K, u, and τ_max from the module docstring.
    """

    # Updated in place so existing captured payloads observe notifications.
    enabled: wp.array[int]

    active: wp.array2d[int]
    K: wp.array2d[wp.float32]
    b: wp.array2d[wp.float32]
    e: wp.array2d[wp.float32]


class JointDrive(DofConstraint):
    """The PD actuator on every DOF with a position or velocity target mode.

    Args:
        model: The Newton model.
    """

    field = "drives"
    JOINT_INTERNAL = True
    Data = DriveData

    def __init__(self, model):
        self.model = model
        self.data = DriveData()
        self.data.enabled = wp.zeros(1, dtype=int, device=model.device)
        self.refresh_gates()

    def rows(self) -> int:
        """Return N, or 0 if the model has no target modes."""
        if getattr(self.model, "joint_target_mode", None) is None:
            return 0
        return int(self.model.joint_dof_count) // max(
            int(self.model.world_count), 1
        )

    def refresh_gates(self) -> None:
        """Recompute the device gate from the model's target modes.

        A drive with zero gains can still apply feedforward effort. Reads
        the model on the host, so it synchronizes and must run outside
        graph capture.
        """
        self._gate = model_can_have_drive_terms(self.model)
        self.data.enabled.fill_(int(self._gate))

    def allocate(self, layout) -> None:
        E, N = layout.num_envs, layout.dof_per_env
        dev = layout.device
        d = self.data
        d.active = wp.zeros((E, N), dtype=int, device=dev)
        d.K = wp.zeros((E, N), dtype=wp.float32, device=dev)
        d.b = wp.zeros((E, N), dtype=wp.float32, device=dev)
        d.e = wp.zeros((E, N), dtype=wp.float32, device=dev)

    def build(self, ctx) -> None:
        """No host work; the fused build kernel resolves the rows.

        Rows stay cleared when the step has no control targets.
        """
        # Target presence is a launch property; the model gate stays on device.
        pass

    # -- device contract -----------------------------------------------------

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.drives
            d.active[env, i] = 0
            d.K[env, i] = wp.float32(0.0)
            d.b[env, i] = wp.float32(0.0)
            d.e[env, i] = wp.float32(0.0)

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.drives
            if d.enabled[0] == 0 or ctx.targets_present == 0:
                return
            dof = env * ctx.dof_per_env + i
            if ctx.bam_mask and ctx.bam_mask[dof] != 0:
                return
            command = drive_command(ctx, dof)
            K = command[0]
            u0 = command[1]
            if K == wp.float32(0.0) and u0 == wp.float32(0.0):
                return

            d.active[env, i] = 1
            d.K[env, i] = K
            d.b[env, i] = u0
            d.e[env, i] = wp.float32(ctx.joint_effort_limit[dof])

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, i: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            d = cs.drives
            if d.active[env, i] != 1:
                return wp.vec3(
                    wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
                )

            K = d.K[env, i]
            e = d.e[env, i]
            return drive_terms(K, d.b[env, i], e, vc, dt)

        return terms


__all__ = ["DriveData", "JointDrive"]
