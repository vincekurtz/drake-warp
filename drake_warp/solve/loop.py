"""The Newton loop for v_{n+1} = argmin ℓ(v).

Each environment iterates independently: evaluate ∇ℓ, test convergence,
solve for Δv, line-search for α, and commit v ← v + α Δv. The loop is a
`wp.capture_while` on the count of still-active environments, so it can be
captured in a graph; outside capture, Warp runs it as a host loop. See
`solve/__init__.py` for the notation.
"""

from dataclasses import dataclass
from functools import cached_property
from weakref import WeakValueDictionary, ref

import warp as wp
from newton import JointTargetMode

from drake_warp._warp_internal import use_tape
from drake_warp.constraints.dof.base import DofBuildContext, DofConstraintSet
from drake_warp.constraints.dof.couplers import MimicCoupler
from drake_warp.constraints.dof.drives import JointDrive
from drake_warp.constraints.dof.friction import JointFriction
from drake_warp.constraints.dof.limits import JointLimit
from drake_warp.constraints.dof.springs import JointSpring
from drake_warp.constraints.dof.tendons import TendonDrive
from drake_warp.dynamics.stage import Dynamics, DynamicsResult
from drake_warp.intake.maps import dof_index_maps
from drake_warp.intake.mimic import mimic_index_maps
from drake_warp.intake.support import check_supported_constraints
from drake_warp.intake.tendons import tendon_index_maps
from drake_warp.math.arrays import copy_f32, copy_f32_where
from drake_warp.math.blocked_cholesky import BlockCholeskySolverBatched
from drake_warp.math.scalar import ScalarInput, scalar_input
from drake_warp.math.tape import recording
from drake_warp.params import DrakeParams
from drake_warp.solve.adjoint import AdjointWorkspace, make_adjoint_operators
from drake_warp.solve.assembly import make_assemble_gradient_terms
from drake_warp.solve.buffers import SolveBuffersMixin
from drake_warp.solve.kernel_table import make_drake_kernel_table
from drake_warp.solve.sizing import default_cholesky_block_size


@dataclass(frozen=True)
class DrakeSolveResult:
    """Results of `DrakeConvexSolve.solve()`, as views of solver buffers.

    The arrays are overwritten by the next solve. E = environments, N = DOFs
    per environment, S = body-pair slots per environment. Generalized
    quantities are in Newton DOF order; floats are float32.
    """

    #: Final iterate, the candidate v_{n+1}, [E, N] [m/s or rad/s]. It is an
    #: approximate minimizer only where `converged_env` is 1.
    v_env: wp.array
    #: Flat [E*N] view of `v_env`, sharing storage.
    v_flat: wp.array
    #: ∇ℓ = A v - r - j at the final iterate, [E, N] [N·s or N·m·s].
    grad: wp.array
    #: r = A v_n - h k, the momentum input of the solve, [E, N]
    #: [N·s or N·m·s].
    r_env: wp.array
    #: Last assembled H, [E, N, N] [kg, kg·m, or kg·m²], evaluated at the
    #: iterate `hessian_iteration`. That is the final v on a recorded step
    #: without `require_stationarity`; otherwise it is the iterate before the
    #: last step. Unspecified where `hessian_iteration` is -1.
    hessian: wp.array
    #: int [E]: zero-based index of the iterate at which `hessian` was
    #: assembled (the initial guess is 0); -1 if none was assembled.
    hessian_iteration: wp.array
    #: Σ_s J_sᵀ Γ_s over body-pair slots at the final iterate, [E, N]
    #: [N·s or N·m·s]. Excludes DOF constraint impulses.
    constraint_impulse: wp.array
    #: ½ vᵀA v - rᵀv at the final iterate, [E] [J].
    momentum_cost: wp.array
    #: Σ_c ℓ_c at the final iterate, [E] [J].
    cost_c: wp.array
    #: Per-slot Γ_BBcm_W at the final iterate, [E, S] [N·s; N·m·s].
    slot_Gamma_BBcm_W: wp.array
    #: Last accepted α, [E] [-]; zero if no line search ran.
    alpha: wp.array
    #: int [E]: Newton iterations taken, including a rejected one.
    newton_iterations_env: wp.array
    #: int [E]: line-search trials summed over all iterations.
    line_search_iterations_env: wp.array
    #: int [E]: 1 if a convergence criterion passed, else 0.
    converged_env: wp.array
    #: int [E]: final `SolveStatus` code.
    ls_status: wp.array
    #: Per-contact impulse on B by A at contact point C, expressed in W,
    #: [E, C] [N·s], for C contacts per environment. None if not provided.
    pair_gamma_W: wp.array | None = None


class DrakeConvexSolve(SolveBuffersMixin):
    """Minimizes ℓ(v) for every environment in parallel.

    Owns the DOF constraint set, the solve buffers, and the velocity warm
    start. Iteration limits and tolerances come from `DrakeParams`.

    Args:
        dynamics: Supplies A, the body Jacobians, and the layout.
        body_pairs: The `BodyPairConstraintSet`; must register `contact`.
        config: Solver parameters.

    Raises:
        TypeError: If `config` is not a `DrakeParams`.
    """

    def __init__(
        self,
        dynamics: Dynamics,
        body_pairs,
        *,
        # Required, no default: `DrakeParams` is the single definition of
        # every solver default.
        config: DrakeParams,
    ):
        if not isinstance(config, DrakeParams):
            raise TypeError(
                "DrakeConvexSolve requires a DrakeParams, got "
                f"{type(config).__name__}."
            )
        self.config = config
        block_size = config.cholesky_block_size
        # The dynamics stage owns the model, the layout and free motion; the
        # body-pair constraint set provides its slot count, its payload and its
        # folded line-search terms.
        self.dynamics = dynamics
        self.body_pairs = body_pairs
        self.contact = body_pairs["contact"]
        self.model = dynamics.model
        self.free_motion = dynamics.free_motion
        layout = dynamics.layout
        self.device = layout.device
        self._adjoint_workspaces = WeakValueDictionary()
        # Bytes of small snapshots the largest recorded step has retained;
        # sizes each new step's snapshot arena.
        self.snapshot_capacity = 0
        self.num_envs = layout.num_envs
        self.dof_per_env = layout.dof_per_env
        self.dof_count = layout.dof_count
        self.body_count = layout.body_count
        self.bodies_per_env = layout.bodies_per_env
        # At least one slot is allocated so every per-slot buffer has a shape
        # and every launch a dimension, even on a model with no body-pair
        # constraint.
        self.num_slots = max(int(body_pairs.num_slots), 1)
        self.slots = body_pairs.slots
        self.jacobi_shift = float(config.hessian_jacobi_shift)
        self._mode_none = int(JointTargetMode.NONE)

        self.k = make_drake_kernel_table()

        # The batched Cholesky that produces the Newton direction; it pads
        # every env to its tile.
        if block_size is None:
            block_size = default_cholesky_block_size(self.dof_per_env)
        self.block_solver = BlockCholeskySolverBatched(
            max_num_equations=self.dof_per_env,
            batch_size=self.num_envs,
            block_size=int(block_size),
            device=self.device,
            dtype=wp.float32,
        )
        self.padded_dof = self.block_solver.max_num_equations

        # Dof-space constraint (gain/limit/coupler) model introspection.
        check_supported_constraints(self.model)
        dof_maps = dof_index_maps(self.model, self.device)
        self.dof_coord_index = dof_maps.dof_coord_index
        self.limit_supported = dof_maps.limit_supported
        # Free motion's mask, not a copy: `Dynamics.refresh_kinematic_bodies`
        # rewrites that array and the seed and the DOF constraints follow.
        self.dof_kinematic = self.free_motion.dof_kinematic
        # A hand-built `Model` that never went through `finalize` may carry no
        # `joint_velocity_limit`; the constraint's gate is then False and this
        # stand-in is only read as a launch argument.
        self.joint_velocity_limit = getattr(
            self.model, "joint_velocity_limit", None
        )

        # The DOF-space constraints. Each defines its own cost, owns its own
        # data and builds its own rows; the set folds them into one build
        # launch, one `terms` function and one payload struct that the assembly
        # and the line search both take. A new constraint type is a new module
        # under `constraints/dof/` and one more entry here.
        # `check_supported_constraints` has already rejected every unsupported
        # mimic, so a `None` from `mimic_index_maps` means the model authored
        # none.
        self.constraints = DofConstraintSet(
            [
                JointDrive(self.model),
                JointLimit(self.model, self.limit_supported),
                JointFriction(self.model),
                JointSpring(self.model),
                MimicCoupler(
                    self.model,
                    mimic_index_maps(self.model, layout),
                ),
                TendonDrive(
                    self.model,
                    tendon_index_maps(self.model, layout),
                ),
            ],
            layout,
        )

        self._allocate()

        # The gradient assembly is generated against this model's constraint
        # set: each constraint's cost is defined once, in its own module, and
        # folded into the kernel here. The line search is built the same way in
        # `_allocate`, where its block width is known.
        self._assemble_gradient_terms = make_assemble_gradient_terms(
            self.constraints.Payload,
            self.constraints.terms,
            self.constraints.clique_grad,
        )

    def solve(
        self,
        dyn: DynamicsResult,
        r: wp.array,
        dt: ScalarInput,
        *,
        state=None,
        joint_target_q: wp.array | None = None,
        joint_target_vel: wp.array | None = None,
        joint_act: wp.array | None = None,
        tendon_target_pos: wp.array | None = None,
        tendon_target_vel: wp.array | None = None,
    ) -> DrakeSolveResult:
        """Minimize ℓ(v) = ½ vᵀA v - rᵀv + Σ_c ℓ_c(v_c) in every environment.

        Starts from the previous solution in `v_flat` (warm start), with
        kinematic DOFs reset to their prescribed velocities. Body-pair
        constraints must already be built for this step.

        Args:
            dyn: This step's dynamics (A and body Jacobians).
            r: Momentum input r = A v_n - h k, flat [E*N] [N·s or N·m·s].
            dt: Time step h [s].
            state: If given, enables the joint drives; otherwise their rows
                stay inactive. Limits, friction, and mimics always apply.
            joint_target_q: Position targets in coordinate order (the
                layout of `joint_q`), or None for 0.
            joint_target_vel: DOF-indexed velocity targets, or None for 0.
            joint_act: DOF-indexed feedforward actuation, or None for 0.
            tendon_target_pos: Tendon-indexed drive position targets L*
                (`control.drake.fixed_tendon_target_pos`), or None for 0.
            tendon_target_vel: Tendon-indexed drive velocity targets v*
                (`control.drake.fixed_tendon_target_vel`), or None for 0.

        Returns:
            Views of the solver buffers, valid until the next solve.
        """
        E, N = self.num_envs, self.dof_per_env
        dt = scalar_input(dt)
        p = self.config
        tolerance = p.newton_tolerance
        max_iterations = p.newton_max_iterations
        alpha_max = p.line_search_alpha_max
        ls_tolerance = p.line_search_tolerance
        max_ls_iterations = p.line_search_max_iterations
        # Momentum arrives flat in dof order; copy it into solver-owned scratch.
        # The velocity iterate needs no copy: `v_flat` is both the warm start
        # and the iterate.
        wp.launch(
            copy_f32,
            dim=E * N,
            inputs=[r, self.r_env.reshape(E * N)],
            device=self.device,
        )
        self._seed_kinematic_velocities()

        wp.launch(
            self.k.compute_scale,
            dim=E,
            inputs=[N, dyn, self.d_scale, self.a_inv_diag],
            device=self.device,
        )

        self._build_dof_constraints(
            joint_target_q,
            joint_target_vel,
            joint_act,
            dt,
            targets_present=state is not None,
            tendon_target_pos=tendon_target_pos,
            tendon_target_vel=tendon_target_vel,
        )

        # Reset diagnostics before testing the initial residual. An already
        # converged guess does not enter the Newton loop or assemble H.
        wp.launch(
            self.k.init_newton_state,
            dim=E,
            inputs=[
                self.newton_active,
                self.converged_env,
                self.newton_iterations_env,
                self.ls_iterations_total,
                self.alpha,
                self.ls_status,
                self.hessian_iteration,
            ],
            device=self.device,
        )

        trace = recording()
        with use_tape(None):
            self._newton_loop_capture(
                dyn=dyn,
                dt=dt,
                tolerance=float(tolerance),
                max_iterations=int(max_iterations),
                alpha_max=float(alpha_max),
                ls_tolerance=float(ls_tolerance),
                max_ls_iterations=int(max_ls_iterations),
            )
            if trace is not None and not p.require_stationarity:
                self._factor_at_solution(dyn)

        if trace is not None:
            trace.record_solution(self, dyn, dt)

        return DrakeSolveResult(
            v_env=self.v_env,
            v_flat=self.v_flat,
            grad=self.grad,
            r_env=self.r_env,
            hessian=self.hessian,
            hessian_iteration=self.hessian_iteration,
            constraint_impulse=self.constraint_impulse,
            momentum_cost=self.momentum_cost,
            cost_c=self.cost_c,
            slot_Gamma_BBcm_W=self.pool["Gamma_BBcm_W"],
            pair_gamma_W=self.contact.pair_gamma_W,
            alpha=self.alpha,
            newton_iterations_env=self.newton_iterations_env,
            line_search_iterations_env=self.ls_iterations_total,
            converged_env=self.converged_env,
            ls_status=self.ls_status,
        )

    def refresh_dof_constraint_gates(self) -> None:
        """Recompute which DOF constraint types the model can have.

        Gains or limits written to the model can switch a constraint type on
        or off. This reads model arrays to the host and synchronizes, so call
        it from `notify_model_changed`, not per step.
        """
        self.constraints.refresh_gates()

    def adjoint_workspace(self, tape, slots):
        """Return the `AdjointWorkspace` shared by `tape`'s recorded steps.

        Each tape executes its callbacks in reverse order on the current
        stream. Independent tapes own separate workspaces. The last
        recorded step releases the workspace when the tape is reset.

        Args:
            tape: The recording tape.
            slots: Body-pair slot count of the recorded step.

        Returns:
            The workspace for (`tape`, stream, `slots`).
        """
        stream = (
            wp.get_stream(self.device).cuda_stream
            if self.device.is_cuda
            else None
        )
        key = (ref(tape), stream, slots)
        work = self._adjoint_workspaces.get(key)
        if work is None:
            work = AdjointWorkspace(self, slots)
            self._adjoint_workspaces[key] = work
        return work

    @cached_property
    def adjoint_operators(self):
        """The adjoint's residual and Hessian kernels for this solve."""
        return make_adjoint_operators(
            self.constraints.CliquePayload,
            self.constraints.clique_hessian_entry,
        )

    def _launch_body_velocities(
        self, dyn, v_flat, V_out, active, *, with_prescribed: bool
    ) -> None:
        """Compute V_WBcm_W = J_B v (+ b_B) for every active body.

        `with_prescribed` adds the prescribed-root bias b_B
        (`Dynamics.body_velocity_offset`). Use it for an iterate v, not for a
        search direction Δv.
        """
        wp.launch(
            self.k.body_spatial_velocities,
            dim=self.body_count,
            inputs=[
                active,
                self.slots,
                dyn,
                v_flat,
                self.dof_per_env,
                self.dynamics.body_velocity_offset,
                wp.float32(1.0 if with_prescribed else 0.0),
                V_out,
            ],
            device=self.device,
        )

    def _eval_stationarity(self, dyn, dt, active):
        """Evaluate the constraint terms and stationarity residual at v.

        Body velocities are recomputed as J v, never accumulated from
        committed steps, so ∇ℓ is a function of v alone: the convergence test
        and the residual that backward re-evaluates at the accepted v agree
        exactly. Accumulating α J Δv instead lets float32 rounding drift from
        J v, and stiff friction curvature can turn that drift into a change
        in ‖D ∇ℓ‖ larger than θ. Unrecorded steps pay the J v product too;
        AGENTS.md ("Deliberate differences") records the measured cost.
        """
        self._launch_body_velocities(
            dyn, self.v_flat, self.V_WBcm_W, active, with_prescribed=True
        )
        self.body_pairs.evaluate(self.pair_pools, active, dt)
        self._assemble_stationarity(dyn, dt, active)

    def _assemble_stationarity(self, dyn, dt, active, *, record_only=None):
        inputs = [
            active,
            self.slots,
            dyn,
            self.dof_per_env,
            scalar_input(dt),
            self.pool["Gamma_BBcm_W"],
            self.pool["minus_Gamma_AAcm_W"],
            self.constraints.payload,
            self.constraints.row_hessian,
            self.v_env,
            self.r_env,
            self.constraint_impulse,
            self.dof_impulse,
            self.dof_hdiag,
            self.grad,
            self.momentum_terms,
            self.dof_cost_terms,
        ]
        dim = (self.num_envs, self.dof_per_env)
        if record_only is None:
            wp.launch(
                self._assemble_gradient_terms,
                dim=dim,
                inputs=inputs,
                device=self.device,
            )
        else:
            record_only.record_launch(
                self._assemble_gradient_terms, dim, 0, inputs, [], self.device
            )

    def _eval_state(
        self, dyn, dt: ScalarInput, active, *, after_line_search: bool = False
    ) -> None:
        """Evaluate ℓ, ∇ℓ, and the constraint terms at the current v.

        Computes body velocities, each body-pair slot's (ℓ_c, Γ, G_c), the
        DOF constraint terms, ∇ℓ, the costs, and ‖D⁻¹ α Δv‖².
        `after_line_search` means v ← v + α Δv was just committed, so the
        step norm is taken from α Δv.
        """
        self._eval_stationarity(dyn, dt, active)
        wp.launch_tiled(
            self._reduce_state_terms,
            dim=self.num_envs,
            inputs=[
                active,
                self.dof_per_env,
                self.slots,
                self.momentum_terms,
                self.dof_cost_terms,
                self.pool["cost"],
                self.alpha,
                self.dv_env,
                self.d_scale,
                int(after_line_search),
                self.momentum_cost,
                self.cost_c,
                self.step_norm_sq,
            ],
            block_dim=self.ls_block_dim,
            device=self.device,
        )

    def _update_active(
        self,
        tolerance: float,
        max_iterations: int,
        *,
        closing_an_iteration: bool,
    ) -> None:
        """Close the last iteration and test convergence per environment.

        See `update_active_conditional`.
        """
        self.active_count.zero_()
        wp.launch(
            self.k.update_active_conditional,
            dim=self.num_envs,
            inputs=[
                self.dof_per_env,
                int(max_iterations),
                int(closing_an_iteration),
                self.config.require_stationarity,
                float(tolerance),
                self.d_scale,
                self.grad,
                self.r_env,
                self.constraint_impulse,
                self.dof_impulse,
                self.alpha,
                self.dell0,
                self.step_norm_sq,
                self.chol_usable,
                self.ls_iterations,
                self.ls_status,
                self.ls_iterations_total,
                self.newton_iterations_env,
                self.newton_active,
                self.converged_env,
                self.scaled_tolerance,
                self.active_count,
                self.hessian_iteration,
            ],
            device=self.device,
        )

    # -- Newton direction ------------------------------------------------------

    def _factor_tiled(self, dyn, active) -> None:
        """Assemble H, then factor and solve S H S + ε_H I, one tile per env.

        Produces the same outputs as the thread-per-entry path.
        """
        assemble, factor_solve = self._tiled_solve
        E, N = self.num_envs, self.dof_per_env
        wp.launch_tiled(
            assemble,
            dim=E,
            inputs=[
                active,
                self.slots,
                dyn,
                self.dof_per_env,
                self.pool["G_ww"],
                self.pool["G_wv"],
                self.pool["G_vv"],
                self.dof_hdiag,
                self.constraints.clique_payload,
                self.constraints.row_hessian,
                self.grad,
                self.hessian,
                self.chol_scale,
                self.chol_rhs,
            ],
            block_dim=self._tiled_block_dim,
            device=self.device,
        )
        wp.launch_tiled(
            factor_solve,
            dim=E,
            inputs=[
                active,
                self.hessian,
                self.chol_scale,
                self.chol_rhs.reshape((E, N)),
                self.jacobi_shift,
                self.block_solver.L,
                self.chol_x.reshape((E, N)),
                self.chol_usable,
            ],
            block_dim=self._chol_block_dim,
            device=self.device,
        )

    def _assemble_packed_hessian(self, dyn, active, first_env, count):
        """Assemble H and the scaled system for one batch of environments."""
        wp.launch(
            self.k.pack_pair_hessian_products,
            dim=(count, self.num_slots, self.dof_per_env),
            inputs=[
                first_env,
                active,
                self.slots,
                dyn,
                self.dof_per_env,
                self.pool["G_ww"],
                self.pool["G_wv"],
                self.pool["G_vv"],
                self.J_pack,
                self.GJ_pack,
            ],
            device=self.device,
        )

        # The scaled entry S_ii H_ij S_jj needs both diagonal entries of H.
        wp.launch(
            self._hessian_scale_and_rhs,
            dim=(count, self.dof_per_env),
            inputs=[
                first_env,
                active,
                self.slots.env_active_count,
                self.dof_per_env,
                dyn.dynamics_matrix_env,
                self.J_pack,
                self.GJ_pack,
                self.dof_hdiag,
                self.grad,
                self.chol_scale,
                self.chol_rhs,
            ],
            device=self.device,
        )
        wp.launch(
            self._hessian_from_products,
            dim=(count, self.dof_per_env, self.dof_per_env),
            inputs=[
                first_env,
                active,
                self.slots,
                dyn,
                self.dof_per_env,
                self.J_pack,
                self.GJ_pack,
                self.dof_hdiag,
                self.constraints.clique_payload,
                self.constraints.row_hessian,
                self.chol_scale,
                self.jacobi_shift,
                self.hessian,
                self.chol_a,
            ],
            device=self.device,
        )

    def _factor_hessian(self, dyn, active) -> None:
        """Assemble H and factor S H S + ε_H I in `active` environments.

        Writes `hessian`, `chol_scale`, the factor `block_solver.L`, the
        scaled solution of (S H S + ε_H I) y = -S ∇ℓ into `chol_x`, and
        `chol_usable`. Uses the cooperative-tile path when the environment
        fits one tile, else the thread-per-entry path with a blocked
        Cholesky. Inactive environments are skipped on the device.
        """
        if self._tiled_solve is not None:
            self._factor_tiled(dyn, active)
        else:
            batch = self.J_pack.shape[0]
            for first in range(0, self.num_envs, batch):
                self._assemble_packed_hessian(
                    dyn, active, first, min(batch, self.num_envs - first)
                )
            self.block_solver.factorize_and_solve_masked(
                self.chol_a,
                self.chol_rhs,
                self.chol_x,
                self.dof_per_env,
                active,
            )
            # The tiled factorization writes this itself; the blocked walk has
            # no per-env block, so it takes a separate launch.
            wp.launch(
                self._flag_usable_solution,
                dim=self.num_envs,
                inputs=[
                    active,
                    self.chol_x,
                    self.chol_rhs,
                    self.chol_scale,
                    self.dof_per_env,
                    self.chol_usable,
                ],
                device=self.device,
            )

    def _solve_newton_direction(self, dyn) -> None:
        """Compute Δv in every active environment, into `dv_env`.

        Solves (S H S + ε_H I) y = -S ∇ℓ and sets Δv = S y, or the
        diagonal fallback Δv = -S² ∇ℓ if that fails (see
        `solve/__init__.py`).
        """
        self._factor_hessian(dyn, self.newton_active)
        wp.launch(
            self._unpack_solution,
            dim=(self.num_envs, self.padded_dof),
            inputs=[
                self.newton_active,
                self.chol_x,
                self.chol_rhs,
                self.dv_env,
                self.chol_scale,
                self.chol_usable,
                self.dof_per_env,
            ],
            device=self.device,
        )

    # -- Exact line search -----------------------------------------------------

    def _run_exact_line_search(
        self,
        dyn,
        dt: ScalarInput,
        *,
        alpha_max: float,
        ls_tolerance: float,
        max_ls_iterations: int,
    ) -> None:
        """Find α minimizing ℓ(v + α Δv), into `self.alpha`.

        Computes J_B Δv per body, J_s Δv per slot, and the momentum
        coefficients, then runs `ls_solve_tiled`.
        """
        # Search-direction data: delta_V_WBcm_W = J dv, per-slot U, momentum
        # coeffs.
        self._launch_body_velocities(
            dyn,
            self.dv_flat,
            self.delta_V_WBcm_W,
            self.newton_active,
            with_prescribed=False,
        )
        wp.launch(
            self.k.pair_relative_velocities,
            dim=(self.num_envs, self.num_slots),
            inputs=[
                self.newton_active,
                self.slots,
                self.delta_V_WBcm_W,
                self.delta_V_ABcm_W,
            ],
            device=self.device,
        )
        wp.launch_tiled(
            self._ls_momentum_coeffs,
            dim=self.num_envs,
            inputs=[
                self.newton_active,
                self.dof_per_env,
                dyn,
                self.grad,
                self.constraint_impulse,
                self.dof_impulse,
                self.dv_env,
                self.mom_a,
                self.mom_b,
                self.dell0,
            ],
            block_dim=self.ls_block_dim,
            device=self.device,
        )
        wp.launch_tiled(
            self._ls_solve,
            dim=self.num_envs,
            inputs=[
                self.dof_per_env,
                self.slots,
                scalar_input(dt),
                float(alpha_max),
                float(ls_tolerance),
                int(max_ls_iterations),
                self.newton_active,
                self.mom_a,
                self.mom_b,
                self.dell0,
                self.momentum_cost,
                self.cost_c,
                self.V_WBcm_W,
                self.delta_V_WBcm_W,
                self.delta_V_ABcm_W,
                self.body_pairs.payload,
                self.constraints.payload,
                self.v_env,
                self.dv_env,
                self.alpha,
                self.ls_status,
                self.ls_iterations,
            ],
            block_dim=self.ls_block_dim,
            device=self.device,
        )

    # -- Newton loop -----------------------------------------------------------

    def _newton_body(
        self,
        *,
        dyn,
        dt: ScalarInput,
        tolerance: float,
        max_iterations: int,
        alpha_max: float,
        ls_tolerance: float,
        max_ls_iterations: int,
    ) -> None:
        """One Newton iteration: Δv, α, v ← v + α Δv, evaluate, test.

        The body of the `wp.capture_while` loop.
        """
        self._solve_newton_direction(dyn)
        self._run_exact_line_search(
            dyn,
            dt,
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )
        wp.launch(
            self.k.ls_commit,
            dim=(self.num_envs, self.dof_per_env),
            inputs=[
                self.dof_per_env,
                self.newton_active,
                self.alpha,
                self.dv_env,
                self.v_env,
                self.v_flat,
            ],
            device=self.device,
        )
        self._eval_state(dyn, dt, self.newton_active, after_line_search=True)
        self._update_active(
            float(tolerance), int(max_iterations), closing_an_iteration=True
        )

    def _newton_loop_capture(
        self,
        *,
        dyn,
        dt: ScalarInput,
        tolerance: float,
        max_iterations: int,
        alpha_max: float,
        ls_tolerance: float,
        max_ls_iterations: int,
    ) -> None:
        """Evaluate and test the initial guess, then loop until all converge."""
        self._eval_state(dyn, dt, self.newton_active)
        self._update_active(
            float(tolerance), int(max_iterations), closing_an_iteration=False
        )
        wp.capture_while(
            self.active_count,
            while_body=self._newton_body,
            dyn=dyn,
            dt=dt,
            tolerance=float(tolerance),
            max_iterations=int(max_iterations),
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )

    # -- Per-step inputs -------------------------------------------------------

    def _factor_at_solution(self, dyn) -> None:
        """Factor S H S + ε_H I at the accepted velocity in every environment.

        For a recorded step without `require_stationarity`, whose backward
        solves once with this factor. Each environment's last evaluation was
        at its accepted v, so its curvature is current. `hessian_iteration`
        becomes the Newton iteration count, the index of that iterate.
        """
        self._factor_hessian(dyn, self._ones_envs)
        wp.copy(self.hessian_iteration, self.newton_iterations_env)

    def _seed_kinematic_velocities(self) -> None:
        """Set kinematic DOFs of the warm start to their input v_n.

        Their gradient is then zero and Δv stays zero on them throughout the
        solve, so kinematic bodies move at the prescribed velocity at every
        iterate. Always launched, so a kinematic flag changed after graph
        capture takes effect on replay.
        """
        wp.launch(
            copy_f32_where,
            dim=self.num_envs * self.dof_per_env,
            inputs=[
                self.free_motion.joint_qd_input,
                self.dof_kinematic,
                self.v_flat,
            ],
            device=self.device,
        )

    def _dof_build_context(
        self,
        joint_target_q,
        joint_target_vel,
        joint_act,
        dt: ScalarInput,
        *,
        targets_present: bool,
        tendon_target_pos=None,
        tendon_target_vel=None,
    ) -> DofBuildContext:
        """Return the `DofBuildContext` for this step.

        `joint_target_q` is coordinate-indexed; the other target arrays are
        DOF-indexed. Any may be None (read as zero). Model arrays are
        referenced, not copied.
        """

        def or_zero(arr):
            return arr if arr is not None else self.zero_control

        ctx = DofBuildContext()
        ctx.dof_per_env = int(self.dof_per_env)
        ctx.dt = dt
        ctx.beta = scalar_input(self.config.beta)
        ctx.joint_friction_sigma = scalar_input(
            self.config.joint_friction_sigma
        )
        ctx.mode_none = int(self._mode_none)
        ctx.targets_present = 1 if targets_present else 0

        ctx.dof_coord_index = self.dof_coord_index
        ctx.dof_kinematic = self.dof_kinematic
        ctx.limit_supported = self.limit_supported

        ctx.joint_q = self.free_motion.joint_q_input
        ctx.a_inv_diag = self.a_inv_diag

        ctx.joint_target_mode = self.model.joint_target_mode
        ctx.joint_target_ke = self.model.joint_target_ke
        ctx.joint_target_kd = self.model.joint_target_kd
        ctx.joint_effort_limit = self.model.joint_effort_limit
        ctx.joint_target_q = (
            joint_target_q if joint_target_q is not None else self.zero_coord
        )
        ctx.joint_target_vel = or_zero(joint_target_vel)
        ctx.joint_act = or_zero(joint_act)

        ctx.joint_limit_lower = self.model.joint_limit_lower
        ctx.joint_limit_upper = self.model.joint_limit_upper
        ctx.joint_limit_ke = self.model.joint_limit_ke
        ctx.joint_velocity_limit = or_zero(self.joint_velocity_limit)

        ctx.joint_friction = or_zero(
            getattr(self.model, "joint_friction", None)
        )
        # Read only where `JointSpring` is gated on, which requires both.
        ctx.joint_stiffness = or_zero(
            getattr(self.model, "joint_stiffness", None)
        )
        rest_q = getattr(self.model, "joint_rest_q", None)
        ctx.joint_rest_q = rest_q if rest_q is not None else self.zero_coord

        ctx.joint_mimic_joint = self.model.joint_mimic_joint
        ctx.joint_mimic_coeffs = self.model.joint_mimic_coeffs

        ctx.tendon_target_pos = or_zero(tendon_target_pos)
        ctx.tendon_target_vel = or_zero(tendon_target_vel)
        ctx.tendon_targets_present = int(
            tendon_target_pos is not None or tendon_target_vel is not None
        )
        return ctx

    def _build_dof_constraints(
        self,
        joint_target_q,
        joint_target_vel,
        joint_act,
        dt: ScalarInput,
        *,
        targets_present: bool,
        tendon_target_pos=None,
        tendon_target_vel=None,
    ) -> None:
        """Build this step's rows for every DOF constraint.

        `targets_present` gates only the drives; limits, friction, springs,
        and mimics always apply. Inactive rows are cleared.
        """
        ctx = self._dof_build_context(
            joint_target_q,
            joint_target_vel,
            joint_act,
            dt,
            targets_present=targets_present,
            tendon_target_pos=tendon_target_pos,
            tendon_target_vel=tendon_target_vel,
        )
        self.constraints.build(ctx)


__all__ = ["DrakeConvexSolve", "DrakeSolveResult"]
