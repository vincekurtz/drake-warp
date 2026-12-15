"""Passive joint springs: one implicit row per DOF.

Newton's `joint_stiffness` k ≥ 0 [N/m or N·m/rad] pulls DOF i toward its
rest coordinate `joint_rest_q` q_rest [m or rad] with force
k (q_rest - q). Evaluating the force at q_n + h v_c, with DOF velocity
v_c = v_i, gives

    y(v_c) = -K v_c + u,       K = h k,       u = k (q_rest - q_n),
    γ_c = h y,   ℓ_c = h y² / (2K),   G_c = h K = h² k.

This is the PD drive law of `drives.py` with zero damping and no effort
limit. It is separate from the drive because a spring is passive: it acts in
every target mode and is never clamped by `joint_effort_limit`.

Springs act on the scalar-coordinate DOFs of tree joints (PRISMATIC,
REVOLUTE, and D6), the DOFs `intake.maps.friction_supported_dofs` selects,
as in `SolverFeatherstone`. `intake/support.py` rejects nonzero stiffness on
FREE, BALL, or DISTANCE DOFs and on loop-closing joints. k and q_rest are
read from the model every step; whether spring rows exist at all is a
host-side gate (`refresh_gates`).
"""

import warp as wp

from drake_warp.constraints.dof.base import DofBuildContext, DofConstraint
from drake_warp.intake.maps import (
    friction_supported_dofs,
    model_can_have_spring_terms,
)
from drake_warp.math.scalar import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.struct
class SpringData:
    """Spring rows, one per (env, DOF). A row is active iff `K > 0`."""

    # Updated in place so existing captured payloads observe notifications.
    enabled: wp.array[int]

    # int [num_envs*dof_per_env], global DOF order. 1 where a spring may
    # act (`intake.maps.friction_supported_dofs`); structural.
    supported: wp.array[int]

    # [E, N]. `K` stores K = h k [N·s/m or N·m·s/rad]; `b` stores
    # u = k (q_rest - q_n) [N or N·m].
    K: wp.array2d[wp.float32]
    b: wp.array2d[wp.float32]


class JointSpring(DofConstraint):
    """The passive spring on every supported DOF with positive stiffness.

    Args:
        model: The Newton model.
    """

    field = "springs"
    JOINT_INTERNAL = True
    Data = SpringData

    def __init__(self, model):
        self.model = model
        self.data = SpringData()
        self.data.enabled = wp.zeros(1, dtype=int, device=model.device)
        self._supported_np = friction_supported_dofs(model)
        self.data.supported = wp.array(
            self._supported_np, dtype=int, device=model.device
        )
        self.refresh_gates()

    def rows(self) -> int:
        """Return N, or 0 if no DOF can carry a spring."""
        if (
            getattr(self.model, "joint_stiffness", None) is None
            or getattr(self.model, "joint_rest_q", None) is None
        ):
            return 0
        if not bool(self._supported_np.any()):
            return 0
        return int(self.model.joint_dof_count) // max(
            int(self.model.world_count), 1
        )

    def refresh_gates(self) -> None:
        """Recompute whether any supported DOF has positive stiffness.

        Reads `joint_stiffness` on the host, so it synchronizes; call it on
        model change, not per step.
        """
        self._gate = model_can_have_spring_terms(
            self.model, self.data.supported
        )
        self.data.enabled.fill_(int(self._gate))

    def allocate(self, layout) -> None:
        E, N = layout.num_envs, layout.dof_per_env
        dev = layout.device
        self.data.K = wp.zeros((E, N), dtype=wp.float32, device=dev)
        self.data.b = wp.zeros((E, N), dtype=wp.float32, device=dev)

    def build(self, ctx) -> None:
        """No host work; the fused build kernel resolves the rows."""
        pass

    # -- device contract -----------------------------------------------------

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.springs
            d.K[env, i] = wp.float32(0.0)
            d.b[env, i] = wp.float32(0.0)

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.springs
            if d.enabled[0] == 0:
                return
            dof = env * ctx.dof_per_env + i
            if d.supported[dof] != 1:
                return
            k = wp.float32(ctx.joint_stiffness[dof])
            if k <= wp.float32(0.0):
                return
            # Supported DOFs have a scalar coordinate.
            coord = ctx.dof_coord_index[dof]
            d.K[env, i] = scalar_value(ctx.dt) * k
            d.b[env, i] = k * (ctx.joint_rest_q[coord] - ctx.joint_q[coord])

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, i: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            d = cs.springs
            K = d.K[env, i]
            if K <= wp.float32(0.0):
                return wp.vec3(
                    wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
                )
            y = -K * vc + d.b[env, i]
            return wp.vec3(dt * y, dt * K, wp.float32(0.5) * y * y * dt / K)

        return terms


__all__ = ["JointSpring", "SpringData"]
