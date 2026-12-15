"""Mimic couplers: Newton's mimic joints as two-DOF near-rigid rows.

Newton states a mimic as q_f = a_0 + a q_l, for a follower DOF f, a leader
DOF l, and `joint_mimic_coeffs` (a_0, a). Each row is a bilateral near-rigid
row (see `constraints/__init__.py`) with

    g = q_f - a_0 - a q_l,      v_c = v_f - a v_l,      J_c = [1, -a],
    w = J_c diag(A)⁻¹ J_cᵀ = 1/A_ff + a²/A_ll,

so the impulse takes either sign and G_c = R⁻¹ always. Its Hessian block is

    H[f, f] += R⁻¹,   H[l, l] += a² R⁻¹,   H[f, l] = H[l, f] += -a R⁻¹.

Reaching v_c = v̂ leaves the residual g + h v_c = g τ_d / (h + τ_d), so a
violation decays geometrically.

Only the DOF pairing is fixed at construction. a_0, a, and whether the
mimic is enabled are read from the model's `joint_mimic_*` arrays each
step, so in-place edits need no notification.
"""

import warp as wp

from drake_warp.constraints.dof.base import CliqueConstraint, DofBuildContext
from drake_warp.constraints.regularization import near_rigid_parameters
from drake_warp.math.scalar import scalar_value

wp.set_module_options({"enable_backward": False})


@wp.struct
class MimicData:
    """Coupler rows, K per environment.

    The DOF pairing is shared by all environments. The per-step values have
    shape [E, K], since the model's mimic coefficients may differ per
    environment: `coef1` stores a, `vhat` stores v̂ [m/s or rad/s], and
    `Rinv` stores R⁻¹.
    """

    num_rows: int

    # Structural, shared across environments.
    dof_follower: wp.array[int]
    dof_leader: wp.array[int]
    # Follower joint whose `joint_mimic_*` entry each (env, row) reads.
    follower_joint: wp.array2d[int]

    # Resolved this step.
    active: wp.array2d[int]
    coef1: wp.array2d[wp.float32]
    vhat: wp.array2d[wp.float32]
    Rinv: wp.array2d[wp.float32]


class MimicCoupler(CliqueConstraint):
    """Every mimic the model authors, one two-DOF row each.

    Args:
        model: The Newton model.
        mimic_maps: The `intake.mimic.MimicIndexMaps` pairing, or None.
    """

    field = "couplers"
    Data = MimicData
    WIDTH = 2

    def __init__(self, model, mimic_maps):
        self.model = model
        self.maps = mimic_maps
        self.data = MimicData()

    def rows(self) -> int:
        """Return the number of couplers K (0 if the model has none).

        Unsupported mimics are rejected at intake, never dropped here.
        """
        return int(self.maps.count) if self.maps is not None else 0

    def allocate(self, layout) -> None:
        E, K = layout.num_envs, self.rows()
        dev = layout.device
        d = self.data
        d.num_rows = K
        d.dof_follower = self.maps.dof_follower
        d.dof_leader = self.maps.dof_leader
        d.follower_joint = self.maps.follower_joint
        d.active = wp.zeros((E, K), dtype=int, device=dev)
        d.coef1 = wp.zeros((E, K), dtype=wp.float32, device=dev)
        d.vhat = wp.zeros((E, K), dtype=wp.float32, device=dev)
        d.Rinv = wp.zeros((E, K), dtype=wp.float32, device=dev)

    def build(self, ctx) -> None:
        """No host work; the fused build kernel resolves the rows.

        Couplers apply whether or not the step has control inputs. A row is
        disabled while its `joint_mimic_joint` entry is negative.
        """

    # -- device contract -----------------------------------------------------

    def make_clique_dof(self, Payload):
        @wp.func
        def clique_dof(cs: Payload, env: int, k: int, slot: int) -> int:
            d = cs.couplers
            if slot == 0:
                return d.dof_follower[k]
            return d.dof_leader[k]

        return clique_dof

    def make_clique_coef(self, Payload):
        @wp.func
        def clique_coef(cs: Payload, env: int, k: int, slot: int) -> wp.float32:
            # J = [1, -coef1] on (follower, leader).
            if slot == 0:
                return wp.float32(1.0)
            return -cs.couplers.coef1[env, k]

        return clique_coef

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, k: int):
            d = cs.couplers
            if k >= d.num_rows:
                return
            d.active[env, k] = 0
            d.coef1[env, k] = wp.float32(0.0)
            d.vhat[env, k] = wp.float32(0.0)
            d.Rinv[env, k] = wp.float32(0.0)

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, k: int):
            d = cs.couplers
            if k >= d.num_rows:
                return

            jf = d.follower_joint[env, k]
            # No enable flag: clearing the leader to -1 disables the row.
            if ctx.joint_mimic_joint[jf] < 0:
                return
            coeffs = ctx.joint_mimic_coeffs[jf]
            c0 = coeffs[0]
            c1 = coeffs[1]

            lf = d.dof_follower[k]
            ll = d.dof_leader[k]

            # Both DOFs are the rate of a scalar coordinate (the model check
            # rejects the coupler otherwise), so both lookups are valid.
            qf = ctx.joint_q[ctx.dof_coord_index[env * ctx.dof_per_env + lf]]
            ql = ctx.joint_q[ctx.dof_coord_index[env * ctx.dof_per_env + ll]]
            g = qf - c0 - c1 * ql

            w = ctx.a_inv_diag[env, lf] + c1 * c1 * ctx.a_inv_diag[env, ll]
            parameters = near_rigid_parameters(
                scalar_value(ctx.dt), scalar_value(ctx.beta)
            )
            R = parameters[1] * wp.max(w, wp.float32(1.0e-20))

            d.active[env, k] = 1
            d.coef1[env, k] = c1
            d.vhat[env, k] = -g / (scalar_value(ctx.dt) + parameters[0])
            d.Rinv[env, k] = wp.float32(1.0) / R

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, k: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            d = cs.couplers
            if d.active[env, k] == 0:
                return wp.vec3(
                    wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
                )
            Rinv = d.Rinv[env, k]
            dvc = vc - d.vhat[env, k]
            # gamma = -(vc - vhat)/R, G = 1/R, l = 0.5*(vc - vhat)^2/R.
            return wp.vec3(
                -dvc * Rinv, Rinv, wp.float32(0.5) * dvc * dvc * Rinv
            )

        return terms


__all__ = ["MimicCoupler", "MimicData"]
