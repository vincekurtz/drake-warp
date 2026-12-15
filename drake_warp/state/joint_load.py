"""The external generalized load on each joint DOF over the last step.

For a dynamic tree DOF i, the load the rest of the system transmits to the
joint is

    f_ext,i = τ_i - τ_a,i + ((A v - r)_i - γ_int,i) / h      [N or N·m],

evaluated at the solved velocity v. τ (`FreeMotion.joint_tau`) is the
input-time generalized force from gravity, applied joint forces, and body
wrenches, minus Coriolis and centrifugal terms; τ_a is the applied joint
force `control.joint_f`. At the solution A v - r = Σ_c J_cᵀ γ_c, the
generalized impulse of every constraint. γ_int,i is the impulse of DOF i's
joint-internal rows (`DofConstraint.JOINT_INTERNAL`: its drive, joint
friction, and passive spring), evaluated at v_i.

Substituting r gives the equivalent momentum balance

    f_ext,i = ((M + diag(armature)) (v - v_n))_i / h + damping_i v_i
              - τ_a,i - γ_int,i / h,

so f_ext is the generalized force the joint must resist besides its own
actuation, friction, passive spring, and passive damping. It matches MuJoCo's
`-qfrc_bias + qfrc_constraint` without the DOF's own friction rows, except
that applied body wrenches are included. Kinematic and loop-closure dummy
DOFs report zero.
"""

import warp as wp

from drake_warp.constraints.dof.base import DofConstraintSet
from drake_warp.dynamics.free_motion import FreeMotion
from drake_warp.dynamics.stage import DynamicsResult, dynamics_row_dot
from drake_warp.math.scalar import ScalarInput, scalar_input, scalar_value
from drake_warp.solve import DrakeSolveResult

wp.set_module_options({"enable_backward": False})


def _make_joint_external_force_kernel(Payload, joint_internal_terms):
    """Build the f_ext kernel for one DOF constraint set.

    Args:
        Payload: The `DofConstraintSet.Payload` struct type.
        joint_internal_terms: Its `joint_internal_terms` function.

    Returns:
        A kernel launched over (E, N), one thread per DOF.
    """

    @wp.kernel(enable_backward=True)
    def joint_external_force(
        dyn: DynamicsResult,
        cs: Payload,
        dof_per_env: int,
        v_env: wp.array2d[wp.float32],
        r_env: wp.array2d[wp.float32],
        joint_tau: wp.array[wp.float32],
        joint_f: wp.array[wp.float32],
        dof_off_tree: wp.array[wp.float32],
        dof_kinematic: wp.array[int],
        step_size: ScalarInput,
        joint_external_f: wp.array[wp.float32],
    ):
        """Thread (env, i) writes `joint_external_f[env*N + i]` = f_ext,i."""
        dt = scalar_value(step_size)
        env, i = wp.tid()
        g = env * dof_per_env + i
        if dof_off_tree[g] != wp.float32(0.0) or dof_kinematic[g] != 0:
            joint_external_f[g] = wp.float32(0.0)
            return
        impulse = dynamics_row_dot(dyn, env, dof_per_env, i, v_env)
        impulse -= r_env[env, i]
        internal = joint_internal_terms(cs, env, i, v_env[env, i], dt)[0]
        joint_external_f[g] = (
            joint_tau[g] - joint_f[g] + (impulse - internal) / dt
        )

    return joint_external_force


class JointExternalForce:
    """Computes the optional `joint_external_f` observable.

    The kernel is specialized on the solver's DOF constraint set and built
    once here.

    Args:
        free_motion: Source of τ, τ_a, and the off-tree and kinematic DOF
            flags.
        constraints: The solve's DOF constraint set, for γ_int.
    """

    def __init__(self, free_motion: FreeMotion, constraints: DofConstraintSet):
        self.free_motion = free_motion
        self.constraints = constraints
        self._kernel = _make_joint_external_force_kernel(
            constraints.Payload, constraints.joint_internal_terms
        )

    def compute(
        self,
        out: wp.array,
        dyn: DynamicsResult,
        solve_result: DrakeSolveResult,
        dt: ScalarInput,
    ) -> None:
        """Write f_ext into `out`.

        Must run after `DrakeConvexSolve.solve()` and before the input state
        is overwritten.

        Args:
            out: float32 [joint_dof_count] destination [N or N·m].
            dyn: The `DynamicsResult` the solve used.
            solve_result: The solve's result, for v_{n+1} and r.
            dt: Time step h [s].
        """
        fm = self.free_motion
        E, N = solve_result.v_env.shape
        wp.launch(
            self._kernel,
            dim=(E, N),
            inputs=[
                dyn,
                self.constraints.payload,
                N,
                solve_result.v_env,
                solve_result.r_env,
                fm.joint_tau,
                fm.joint_f_input,
                fm.dof_off_tree,
                fm.dof_kinematic,
                scalar_input(dt),
            ],
            outputs=[out],
            device=out.device,
        )


__all__ = ["JointExternalForce"]
