"""Fixed tendons: passive damping and an implicit tendon drive.

A fixed tendon couples joints s = 1..W through its length and velocity

    L = Σ_s J_s q_s,      v_c = Σ_s J_s v_s,

so it is a clique row with J_c = [J_1 … J_W]. It is authored with the
`drake:` attributes that `register_tendon_attributes` declares and that
`intake/tendons.py` validates. Each tendon carries passive damping d ≥ 0 and
a PD drive with stiffness k_p ≥ 0, damping k_d ≥ 0, effort limit e ≥ 0, and
targets L* and v* from `control.drake.fixed_tendon_target_pos` and
`fixed_tendon_target_vel`. The drive force on the tendon, evaluated
implicitly at L_n + h v_c, is

    f(v_c) = u - K v_c,     u = k_p (L* - L_n) + k_d v*,
                            K = h k_p + k_d,

clamped to [-e, e]. The joints receive J_cᵀ f, the same force on every joint
for unit coefficients. The row's impulse and potential are

    γ_c = h clamp(f(v_c), -e, e) - h d v_c,
    ℓ_c = ℓ_a(v_c) + ½ h d v_c²,

where ℓ_a is the effort-limited drive potential of `drives.py`
(`actuator_terms`), and G_c = G_a + h d.

Convexity. dℓ_a/dv_c = -h clamp(u - K v_c, -e, e) is nondecreasing in v_c
exactly when K ≥ 0, and ½ h d v_c² is convex exactly when d ≥ 0. Intake
rejects negative gains, damping, and effort limits, and the build also
clamps them at zero, so a model edited after validation cannot make the
solve nonconvex.

The DOF tables are fixed at construction. Coefficients, damping, gains,
limits, and targets are read live each step, so in-place edits need no
notification. The drive is inactive when the step has no control context;
damping always applies.

Units: for revolute joints with unit coefficients, L [rad], v_c [rad/s], f
[N·m], k_p [N·m/rad], k_d and d [N·m·s/rad], γ_c [N·m·s], G_c [kg·m²].
"""

import warp as wp
from newton import Model, ModelBuilder

from drake_warp.constraints.dof.actuator import actuator_terms
from drake_warp.constraints.dof.base import CliqueConstraint, DofBuildContext
from drake_warp.math.scalar import scalar_value

wp.set_module_options({"enable_backward": False})


def register_tendon_attributes(builder: ModelBuilder) -> None:
    """Register the `drake:` fixed-tendon frequencies and attributes.

    Call before authoring tendons. Registering twice is harmless. A tendon
    is one row of the `drake:fixed_tendon` frequency; each joint it spans is one
    row of `drake:fixed_tendon_joint`, naming its tendon and joint:

    - `drake:fixed_tendon_damping` d, `fixed_tendon_target_ke` k_p,
      `fixed_tendon_target_kd` k_d (all default 0), and
      `fixed_tendon_effort_limit` e (default +inf), per tendon, on the
      model;
    - `drake:fixed_tendon_target_pos` L* and `fixed_tendon_target_vel` v*
      (default 0), per tendon, on the control;
    - `drake:fixed_tendon_joint_tendon`, `fixed_tendon_joint` (default -1), and
      `fixed_tendon_joint_coef` J_s (default 0), per entry.

    Args:
        builder: The Newton model builder.
    """
    for name in ("fixed_tendon", "fixed_tendon_joint"):
        builder.add_custom_frequency(
            ModelBuilder.CustomFrequency(name=name, namespace="drake")
        )

    def add(name, frequency, dtype, default, **kwargs):
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name=name,
                namespace="drake",
                frequency=f"drake:{frequency}",
                dtype=dtype,
                default=default,
                **kwargs,
            )
        )

    for name, default in (
        ("fixed_tendon_damping", 0.0),
        ("fixed_tendon_target_ke", 0.0),
        ("fixed_tendon_target_kd", 0.0),
        ("fixed_tendon_effort_limit", float("inf")),
    ):
        add(name, "fixed_tendon", wp.float32, default)
    for name in ("fixed_tendon_target_pos", "fixed_tendon_target_vel"):
        add(
            name,
            "fixed_tendon",
            wp.float32,
            0.0,
            assignment=Model.AttributeAssignment.CONTROL,
        )
    add(
        "fixed_tendon_joint_tendon",
        "fixed_tendon_joint",
        wp.int32,
        -1,
        references="drake:fixed_tendon",
    )
    add(
        "fixed_tendon_joint",
        "fixed_tendon_joint",
        wp.int32,
        -1,
        references="joint",
    )
    add("fixed_tendon_joint_coef", "fixed_tendon_joint", wp.float32, 0.0)


@wp.struct
class TendonData:
    """Tendon rows, K per environment, W entries per row.

    Index tables come from `intake.tendons.TendonIndexMaps`. The `tendon_*`
    arrays alias the model's `drake:` attributes. Per-step values have
    shape [E, K]: `K` is K, `u` is u, `e` is e, and `damping` is d; `coef`
    [E, K, W] holds J_s.
    """

    num_rows: int

    # Structural, fixed at construction.
    dofs: wp.array2d[int]
    entry: wp.array3d[int]
    tendon: wp.array2d[int]

    # Model attributes, read live.
    tendon_coef: wp.array[wp.float32]
    tendon_damping: wp.array[wp.float32]
    tendon_ke: wp.array[wp.float32]
    tendon_kd: wp.array[wp.float32]
    tendon_effort_limit: wp.array[wp.float32]

    # Resolved this step.
    active: wp.array2d[int]
    coef: wp.array3d[wp.float32]
    K: wp.array2d[wp.float32]
    u: wp.array2d[wp.float32]
    e: wp.array2d[wp.float32]
    damping: wp.array2d[wp.float32]


class TendonDrive(CliqueConstraint):
    """Every fixed tendon the model authors, one clique row each.

    Args:
        model: The Newton model.
        maps: The `intake.tendons.TendonIndexMaps`, or None.
    """

    field = "tendons"
    Data = TendonData

    def __init__(self, model, maps):
        self.model = model
        self.maps = maps
        self.data = TendonData()
        self.WIDTH = int(maps.width) if maps is not None else 1

    def rows(self) -> int:
        """Return the number of tendons K per environment (0 if none)."""
        return int(self.maps.count) if self.maps is not None else 0

    def allocate(self, layout) -> None:
        E, K, W = layout.num_envs, self.rows(), self.WIDTH
        dev = layout.device
        dk = self.model.drake
        d = self.data
        d.num_rows = K
        d.dofs = self.maps.dofs
        d.entry = self.maps.entry
        d.tendon = self.maps.tendon
        d.tendon_coef = dk.fixed_tendon_joint_coef
        d.tendon_damping = dk.fixed_tendon_damping
        d.tendon_ke = dk.fixed_tendon_target_ke
        d.tendon_kd = dk.fixed_tendon_target_kd
        d.tendon_effort_limit = dk.fixed_tendon_effort_limit

        def zeros2(dtype=wp.float32):
            return wp.zeros((E, K), dtype=dtype, device=dev)

        d.active = zeros2(int)
        d.coef = wp.zeros((E, K, W), dtype=wp.float32, device=dev)
        d.K = zeros2()
        d.u = zeros2()
        d.e = zeros2()
        d.damping = zeros2()

    def build(self, ctx) -> None:
        """No host work; the fused clique build kernel resolves the rows."""

    # -- device contract -----------------------------------------------------

    def make_clique_dof(self, Payload):
        @wp.func
        def clique_dof(cs: Payload, env: int, k: int, slot: int) -> int:
            return cs.tendons.dofs[k, slot]

        return clique_dof

    def make_clique_coef(self, Payload):
        @wp.func
        def clique_coef(cs: Payload, env: int, k: int, slot: int) -> wp.float32:
            return cs.tendons.coef[env, k, slot]

        return clique_coef

    def make_clear_row(self, Payload):
        W = self.WIDTH

        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, k: int):
            d = cs.tendons
            if k >= d.num_rows:
                return
            d.active[env, k] = 0
            for slot in range(W):
                d.coef[env, k, slot] = wp.float32(0.0)
            d.K[env, k] = wp.float32(0.0)
            d.u[env, k] = wp.float32(0.0)
            d.e[env, k] = wp.float32(0.0)
            d.damping[env, k] = wp.float32(0.0)

        return clear

    def make_build_row(self, Payload):
        W = self.WIDTH

        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, k: int):
            d = cs.tendons
            if k >= d.num_rows:
                return

            # Coefficients and the input-time length L_n.
            length = wp.float32(0.0)
            for slot in range(W):
                e = d.entry[env, k, slot]
                if e >= 0:
                    c = d.tendon_coef[e]
                    dof = env * ctx.dof_per_env + d.dofs[k, slot]
                    length += c * ctx.joint_q[ctx.dof_coord_index[dof]]
                    d.coef[env, k, slot] = c

            # `not (x > 0)` also maps NaN to zero, keeping ℓ_c convex.
            t = d.tendon[env, k]
            damping = d.tendon_damping[t]
            if not (damping > wp.float32(0.0)):
                damping = wp.float32(0.0)
            d.damping[env, k] = damping
            active = damping > wp.float32(0.0)

            ke = d.tendon_ke[t]
            kd = d.tendon_kd[t]
            if not (ke > wp.float32(0.0)):
                ke = wp.float32(0.0)
            if not (kd > wp.float32(0.0)):
                kd = wp.float32(0.0)
            if ctx.targets_present != 0 and (
                ke > wp.float32(0.0) or kd > wp.float32(0.0)
            ):
                target_pos = wp.float32(0.0)
                target_vel = wp.float32(0.0)
                if ctx.tendon_targets_present != 0:
                    target_pos = ctx.tendon_target_pos[t]
                    target_vel = ctx.tendon_target_vel[t]
                effort = d.tendon_effort_limit[t]
                if not (effort >= wp.float32(0.0)):
                    effort = wp.float32(0.0)
                d.K[env, k] = scalar_value(ctx.dt) * ke + kd
                d.u[env, k] = ke * (target_pos - length) + kd * target_vel
                d.e[env, k] = effort
                active = True

            if active:
                d.active[env, k] = 1

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, k: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            d = cs.tendons
            if d.active[env, k] == 0:
                return wp.vec3(
                    wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
                )
            e = d.e[env, k]
            t = actuator_terms(d.K[env, k], d.u[env, k], -e, e, vc, dt)
            hd = dt * d.damping[env, k]
            return wp.vec3(
                t[0] - hd * vc,
                t[1] + hd,
                t[2] + wp.float32(0.5) * hd * vc * vc,
            )

        return terms


__all__ = [
    "TendonData",
    "TendonDrive",
    "actuator_terms",
    "register_tendon_attributes",
]
