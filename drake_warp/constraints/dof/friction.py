"""Joint dry (Coulomb) friction, one regularized row per DOF.

Models friction inside a joint, such as gearbox or bearing friction, from
Newton's `joint_friction` τ_c ≥ 0 [N or N·m]. Within a step τ_c is fixed
(load-independent). The friction force holds the DOF in stiction with any
value in [-τ_c, τ_c], and equals -τ_c·sign(v_i) when sliding. DOFs with
τ_c = 0 have no row.

τ_c is read from `model.joint_friction` every step, so an actuator model may
rewrite it in place each step, including inside a captured graph. This is
how load-dependent friction is modeled. In a geared servo, friction grows
with the torque transmitted through the gearbox, so τ_c depends on the
solution. Making τ_c a function of v inside the solve would break
convexity. Instead, the model lags the load by one step: before each step it
computes τ_c from the previous step's `joint_external_f` observable (see
`SolverDrake.Observables`) and writes it into `joint_friction`. Isaac Lab's
BAM servo models work this way.

Whether friction rows exist at all is a host-side gate (`refresh_gates`), so
a model whose friction starts at zero everywhere must call
`notify_model_changed(JOINT_DOF_FORCE_PROPERTIES)` once it becomes positive.

The row has v_c = v_i and impulse bound γ_max = h τ_c. The
maximum-dissipation potential γ_max |v_c| is regularized into a Huber
function with regularization R = σ/A_ii:

    ℓ_c = v_c² / (2R)                     if |v_c| ≤ R γ_max   (stiction)
          γ_max |v_c| - R γ_max² / 2      otherwise            (sliding)

    γ_c = clamp(-v_c / R, -γ_max, γ_max),
    G_c = 1/R in stiction, 0 when sliding.

σ is `DrakeParams.joint_friction_sigma` [-]. In stiction the DOF creeps at
most R γ_max = σ h τ_c / A_ii; under a steady applied force |τ_a| < τ_c it
creeps at σ h τ_a / A_ii.

The law follows Drake's `SapJointFrictionConstraint`
(RobotLocomotion/drake#24920).
"""

import warp as wp

from drake_warp.constraints.dof.base import DofBuildContext, DofConstraint
from drake_warp.intake.maps import (
    friction_supported_dofs,
    model_can_have_friction_terms,
)
from drake_warp.math.scalar import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.struct
class FrictionData:
    """Friction rows, one per (env, DOF). A row is active iff `Rinv > 0`."""

    # Updated in place so existing captured payloads observe notifications.
    enabled: wp.array[int]

    # int [num_envs*dof_per_env], global DOF order. 1 where friction may
    # act (`intake.maps.friction_supported_dofs`); structural.
    supported: wp.array[int]

    # [E, N]. `Rinv` stores R⁻¹ = A_ii/σ [kg or kg·m²]; `gamma_max` stores
    # γ_max = h τ_c [N·s or N·m·s].
    Rinv: wp.array2d[wp.float32]
    gamma_max: wp.array2d[wp.float32]


class JointFriction(DofConstraint):
    """Dry friction on every supported DOF with positive `joint_friction`.

    Args:
        model: The Newton model.
    """

    field = "friction"
    JOINT_INTERNAL = True
    Data = FrictionData

    def __init__(self, model):
        self.model = model
        self.data = FrictionData()
        self.data.enabled = wp.zeros(1, dtype=int, device=model.device)
        self._supported_np = friction_supported_dofs(model)
        self.data.supported = wp.array(
            self._supported_np, dtype=int, device=model.device
        )
        self.refresh_gates()

    def rows(self) -> int:
        """Return N, or 0 if no DOF can carry joint friction."""
        if getattr(self.model, "joint_friction", None) is None:
            return 0
        if not bool(self._supported_np.any()):
            return 0
        return int(self.model.joint_dof_count) // max(
            int(self.model.world_count), 1
        )

    def refresh_gates(self) -> None:
        """Recompute whether any supported DOF has positive friction.

        Reads `joint_friction` on the host, so it synchronizes; call it on
        model change, not per step.
        """
        self._gate = model_can_have_friction_terms(
            self.model, self.data.supported
        )
        self.data.enabled.fill_(int(self._gate))

    def allocate(self, layout) -> None:
        E, N = layout.num_envs, layout.dof_per_env
        dev = layout.device
        self.data.Rinv = wp.zeros((E, N), dtype=wp.float32, device=dev)
        self.data.gamma_max = wp.zeros((E, N), dtype=wp.float32, device=dev)

    def build(self, ctx) -> None:
        """No host work; the fused build kernel resolves the rows."""
        pass

    # -- device contract -----------------------------------------------------

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.friction
            d.Rinv[env, i] = wp.float32(0.0)
            d.gamma_max[env, i] = wp.float32(0.0)

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            d = cs.friction
            if d.enabled[0] == 0:
                return
            dof = env * ctx.dof_per_env + i
            if d.supported[dof] != 1:
                return
            tau_c = wp.float32(ctx.joint_friction[dof])
            w = ctx.a_inv_diag[env, i]
            if tau_c <= wp.float32(0.0) or w <= wp.float32(0.0):
                return
            # R = sigma*w, so 1/R = A_ii/sigma.
            d.Rinv[env, i] = wp.float32(1.0) / (
                scalar_value(ctx.joint_friction_sigma) * w
            )
            d.gamma_max[env, i] = scalar_value(ctx.dt) * tau_c

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, i: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            # `dt` is unused: gamma_max absorbs it at build time.
            d = cs.friction
            Rinv = d.Rinv[env, i]
            if Rinv <= wp.float32(0.0):
                return wp.vec3(
                    wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
                )
            gamma_max = d.gamma_max[env, i]
            # Unprojected impulse y = -vc/R. Stiction, |vc| <= R*gamma_max,
            # is equivalent to |y| <= gamma_max.
            y = -vc * Rinv
            if wp.abs(y) <= gamma_max:
                return wp.vec3(y, Rinv, wp.float32(0.5) * vc * vc * Rinv)
            gamma = wp.sign(y) * gamma_max
            cost = gamma_max * wp.abs(vc) - (
                wp.float32(0.5) * gamma_max * gamma_max / Rinv
            )
            return wp.vec3(gamma, wp.float32(0.0), cost)

        return terms


__all__ = ["FrictionData", "JointFriction"]
