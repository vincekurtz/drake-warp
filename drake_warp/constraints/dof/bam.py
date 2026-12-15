"""BAM M1–M6 friction with a first-order motor, CENIC §V-C.

For motor effort z and response time T, T ż = u − K v − z uses the
PD command of `drives`. Eliminating z by implicit Euler yields the affine
row (h u + T z_n − h K v)/(T + h), already stabilizing. Apply the effort
limit to its output. Freeze the dry budget at the predicted motor effort
at v_n and the last external load. Solve viscous drag and regularized
stiction implicitly. Only the final velocity advances z.
"""

import numpy as np
import warp as wp

from drake_warp.constraints.dof.base import DofBuildContext, DofConstraint
from drake_warp.constraints.dof.drives import drive_command, drive_terms
from drake_warp.intake.maps import friction_supported_dofs

wp.set_module_options({"enable_backward": False})


@wp.struct
class _Parameters:
    # Units as in BamActuator.
    time_constant: float
    kv: float
    kc: float
    kcs: float
    velocity_scale: float
    alpha: float
    km: float
    ke: float
    kms: float
    kes: float
    kmq: float
    keq: float


@wp.struct
class _Row:
    active: int
    K: float
    u: float
    limit: float
    kv: float
    budget: float
    Rinv: float


@wp.struct
class BamData:
    """Solver-owned arrays in global DOF order.

    Motor state, external load, row bias, limit and budget are efforts
    [N or N·m]. K and kv are damping, R⁻¹ is generalized inertia.
    """

    params: wp.array[_Parameters]
    motor: wp.array[float]
    load: wp.array[float]
    rows: wp.array2d[_Row]  # [E,N]


@wp.func
def _budget(p: _Parameters, m: float, e: float, v: float):
    quadratic = wp.float32(0.0)
    if m * e < 0.0:
        if wp.abs(m) > wp.abs(e):
            quadratic = p.keq * e * e
        elif wp.abs(m) < wp.abs(e):
            quadratic = p.kmq * m * m
    weight = wp.exp(-wp.pow(wp.abs(v) / p.velocity_scale, p.alpha))
    return (
        p.kc
        + wp.abs(p.km * m - p.ke * e)
        + weight * (p.kcs + wp.abs(p.kms * m - p.kes * e) + quadratic)
    )


@wp.kernel
def _advance(d: BamData, v: wp.array2d[float], n: int):
    """One thread per DOF recovers z from the solved velocity."""
    env, i = wp.tid()
    row = d.rows[env, i]
    if row.active != 0:
        d.motor[env * n + i] = row.u - row.K * v[env, i]


@wp.kernel
def _reset(d: BamData, mask: wp.array[wp.bool], n: int):
    """One thread per DOF clears both histories in selected worlds."""
    i = wp.tid()
    if not mask or mask[i // n]:
        d.motor[i] = 0.0
        d.load[i] = 0.0


class BamDrive(DofConstraint):
    """Motor, viscous drag and dry gearbox friction on selected DOFs."""

    field = "bam"
    JOINT_INTERNAL = True
    Data = BamData

    def __init__(self, model, actuators):
        count = model.joint_dof_count
        supported = friction_supported_dofs(model)
        mask = np.zeros(count, dtype=np.int32)
        params = [_Parameters() for _ in range(count)]
        for a in actuators:
            if a.dof >= count or not supported[a.dof]:
                raise ValueError(f"BAM requires a scalar tree DOF, got {a.dof}")
            mask[a.dof] = 1
            for name, value in vars(a).items():
                if name != "dof":
                    setattr(params[a.dof], name, float(value))
        self.mask = wp.array(mask, dtype=int, device=model.device)
        self.data = BamData()
        self.data.params = wp.array(
            params, dtype=_Parameters, device=model.device
        )
        self.n = count // max(model.world_count, 1)

    def rows(self):
        return self.n

    def allocate(self, layout):
        self.data.rows = wp.empty(
            (layout.num_envs, self.n), dtype=_Row, device=layout.device
        )
        self.data.motor = wp.zeros(
            len(self.mask), dtype=float, device=layout.device
        )
        self.data.load = wp.zeros_like(self.data.motor)

    def build(self, ctx):
        pass

    def reset(self, mask=None):
        wp.launch(
            _reset,
            dim=len(self.mask),
            inputs=[self.data, mask, self.n],
            device=self.mask.device,
        )

    def advance(self, v):
        wp.launch(
            _advance,
            dim=v.shape,
            inputs=[self.data, v, self.n],
            device=self.mask.device,
        )

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            cs.bam.rows[env, i] = _Row()

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            j = env * ctx.dof_per_env + i
            if ctx.bam_mask[j] == 0 or ctx.targets_present == 0:
                return
            d = cs.bam
            p = d.params[j]
            command = drive_command(ctx, j)
            row = _Row()
            row.active = 1
            denom = p.time_constant + ctx.dt
            gain = ctx.dt / denom
            row.K = gain * command[0]
            row.u = gain * command[1] + (p.time_constant / denom) * d.motor[j]
            row.limit = ctx.joint_effort_limit[j]
            row.kv = p.kv
            v = ctx.joint_qd[j]
            m = wp.clamp(row.u - row.K * v, -row.limit, row.limit)
            row.budget = _budget(p, m, d.load[j], v)
            w = ctx.a_inv_diag[env, i]
            if w > 0.0:
                row.Rinv = 1.0 / (ctx.joint_friction_sigma * w)
            d.rows[env, i] = row

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, i: int, vc: float, dt: float
        ) -> wp.vec3:
            row = cs.bam.rows[env, i]
            if row.active == 0:
                return wp.vec3(0.0)
            motor = drive_terms(row.K, row.u, row.limit, vc, dt)
            drag = dt * row.kv
            result = motor + wp.vec3(-drag * vc, drag, 0.5 * drag * vc * vc)
            if row.budget > 0.0 and row.Rinv > 0.0:
                # Huber friction is a zero-bias drive in impulse units.
                result += drive_terms(row.Rinv, 0.0, dt * row.budget, vc, 1.0)
            return result

        return terms
