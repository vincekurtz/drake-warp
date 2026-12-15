"""Joint position and velocity limits, one near-rigid row per DOF.

A limit on DOF i is a pair of one-sided near-rigid rows (see
`constraints/__init__.py`) sharing one R, with weight w = 1/A_ii:

    lower side:  v_c = +v_i,   v_c ≥ v̂_l
    upper side:  v_c = -v_i,   v_c ≥ v̂_u

Each side contributes ℓ = ½ R⁻¹ (v_c - v̂)² only while v_c < v̂, so the
generalized impulse on DOF i is γ_l - γ_u.

A position limit q_l ≤ q ≤ q_u sets v̂ from the input position q_n:

    v̂_l = (q_l - q_n) / (h + τ_d),     v̂_u = (q_n - q_u) / (h + τ_d).

A velocity limit |v_i| ≤ v_max sets v̂_l = v̂_u = -v_max. When both apply,
each side keeps the larger v̂, which is the stricter bound.

Newton's `joint_limit_ke` only gates whether a position limit exists
(`ke > 0`); `joint_limit_kd` is unused. Compliance comes from
`DrakeParams.beta` alone.
"""

import warp as wp

from drake_warp.constraints.dof.base import DofBuildContext, DofConstraint
from drake_warp.constraints.regularization import near_rigid_parameters
from drake_warp.intake.field_readers import (
    _LIMIT_SENTINEL,
    _VELOCITY_LIMIT_SENTINEL,
)
from drake_warp.intake.maps import (
    model_can_have_limit_terms,
    model_can_have_velocity_limit_terms,
)
from drake_warp.math.scalar import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.struct
class LimitData:
    """Limit rows, one per (env, DOF), arrays of shape [E, N].

    `lower_active`/`upper_active` flag the armed sides, `vhat_lower` and
    `vhat_upper` store v̂_l and v̂_u [m/s or rad/s], and `Rinv` stores R⁻¹
    [kg or kg·m²]; zero marks an inactive row. `position_enabled` and
    `velocity_enabled` are single-element device gates.
    """

    # Updated in place so existing captured payloads observe notifications.
    position_enabled: wp.array[int]
    velocity_enabled: wp.array[int]

    lower_active: wp.array2d[int]
    upper_active: wp.array2d[int]
    vhat_lower: wp.array2d[wp.float32]
    vhat_upper: wp.array2d[wp.float32]
    Rinv: wp.array2d[wp.float32]


class JointLimit(DofConstraint):
    """Position and velocity limits on every DOF that can carry one.

    Args:
        model: The Newton model.
        limit_supported: int [E·N]; 1 where a DOF's joint type admits a
            limit.
    """

    field = "limits"
    Data = LimitData

    def __init__(self, model, limit_supported):
        self.model = model
        self.limit_supported = limit_supported
        self.data = LimitData()
        self.data.position_enabled = wp.zeros(1, dtype=int, device=model.device)
        self.data.velocity_enabled = wp.zeros(1, dtype=int, device=model.device)
        self.refresh_gates()

    def rows(self) -> int:
        """Return N, or 0 if no DOF can carry a limit."""
        if int(self.limit_supported.size) == 0:
            return 0
        if not bool(self.limit_supported.numpy().any()):
            return 0
        return int(self.model.joint_dof_count) // max(
            int(self.model.world_count), 1
        )

    def refresh_gates(self) -> None:
        """Recompute the position and velocity gates from the model.

        Reads `joint_limit_ke` and `joint_velocity_limit` on the host, so it
        synchronizes; call it on model change, not per step.
        """
        self._position_gate = model_can_have_limit_terms(
            self.model, self.limit_supported
        )
        self._velocity_gate = model_can_have_velocity_limit_terms(
            self.model, self.limit_supported
        )
        self.data.position_enabled.fill_(int(self._position_gate))
        self.data.velocity_enabled.fill_(int(self._velocity_gate))

    def allocate(self, layout) -> None:
        E, N = layout.num_envs, layout.dof_per_env
        dev = layout.device
        d = self.data
        d.lower_active = wp.zeros((E, N), dtype=int, device=dev)
        d.upper_active = wp.zeros((E, N), dtype=int, device=dev)
        d.vhat_lower = wp.zeros((E, N), dtype=wp.float32, device=dev)
        d.vhat_upper = wp.zeros((E, N), dtype=wp.float32, device=dev)
        d.Rinv = wp.zeros((E, N), dtype=wp.float32, device=dev)

    def build(self, ctx) -> None:
        """No host work; the fused build kernel resolves the rows."""
        pass

    # -- device contract -----------------------------------------------------

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.limits
            d.lower_active[env, i] = 0
            d.upper_active[env, i] = 0
            d.vhat_lower[env, i] = wp.float32(0.0)
            d.vhat_upper[env, i] = wp.float32(0.0)
            d.Rinv[env, i] = wp.float32(0.0)

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.limits
            if d.position_enabled[0] == 0 and d.velocity_enabled[0] == 0:
                return
            dof = env * ctx.dof_per_env + i
            if ctx.limit_supported[dof] != 1:
                return

            l_active = int(0)
            u_active = int(0)
            vhat_l = wp.float32(0.0)
            vhat_u = wp.float32(0.0)
            parameters = near_rigid_parameters(
                scalar_value(ctx.dt), scalar_value(ctx.beta)
            )
            R = parameters[1] * wp.max(
                ctx.a_inv_diag[env, i], wp.float32(1.0e-20)
            )

            coord = ctx.dof_coord_index[dof]
            if (
                d.position_enabled[0] != 0
                and coord >= 0
                and ctx.joint_limit_ke[dof] > 0.0
            ):
                q0 = ctx.joint_q[coord]
                denom = scalar_value(ctx.dt) + parameters[0]
                lower = wp.float32(ctx.joint_limit_lower[dof])
                upper = wp.float32(ctx.joint_limit_upper[dof])
                if wp.isfinite(lower) and lower > wp.float32(-_LIMIT_SENTINEL):
                    l_active = 1
                    vhat_l = (lower - q0) / denom
                if wp.isfinite(upper) and upper < wp.float32(_LIMIT_SENTINEL):
                    u_active = 1
                    vhat_u = (q0 - upper) / denom

            # The same two half-spaces with a constant vhat. Where a position
            # limit already holds a side, the binding bound is the larger vhat.
            if d.velocity_enabled[0] != 0:
                vmax = wp.float32(ctx.joint_velocity_limit[dof])
                if vmax < wp.float32(_VELOCITY_LIMIT_SENTINEL):
                    vhat_v = -vmax
                    if l_active == 1:
                        vhat_l = wp.max(vhat_l, vhat_v)
                    else:
                        l_active = 1
                        vhat_l = vhat_v
                    if u_active == 1:
                        vhat_u = wp.max(vhat_u, vhat_v)
                    else:
                        u_active = 1
                        vhat_u = vhat_v

            d.lower_active[env, i] = l_active
            d.upper_active[env, i] = u_active
            d.vhat_lower[env, i] = vhat_l
            d.vhat_upper[env, i] = vhat_u
            if l_active == 1 or u_active == 1:
                d.Rinv[env, i] = wp.float32(1.0) / R

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, i: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            # `dt` is unused: the limit's bias absorbs it at build time.
            d = cs.limits
            impulse = wp.float32(0.0)
            hdiag = wp.float32(0.0)
            cost = wp.float32(0.0)
            Rinv = d.Rinv[env, i]

            if d.lower_active[env, i] == 1 and vc < d.vhat_lower[env, i]:
                dv = vc - d.vhat_lower[env, i]
                cost += wp.float32(0.5) * dv * dv * Rinv
                impulse += -dv * Rinv  # gamma_lower
                hdiag += Rinv
            if d.upper_active[env, i] == 1:
                # The upper-limit constraint velocity is vc = -v, which is why
                # its impulse enters with a minus sign.
                vu = -vc
                if vu < d.vhat_upper[env, i]:
                    dv = vu - d.vhat_upper[env, i]
                    cost += wp.float32(0.5) * dv * dv * Rinv
                    impulse -= -dv * Rinv  # -gamma_upper
                    hdiag += Rinv

            return wp.vec3(impulse, hdiag, cost)

        return terms


__all__ = ["JointLimit", "LimitData"]
