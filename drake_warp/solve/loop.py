"""The Newton loop for v_{n+1} = argmin ℓ(v).

Each environment iterates independently: evaluate ∇ℓ, test convergence,
solve for Δv, line-search for α, and commit v ← v + α Δv. The loop is a
`wp.capture_while` on the count of still-active environments, so it can be
captured in a graph; outside capture, Warp runs it as a host loop. See
`solve/__init__.py` for the notation.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import warp as wp
from newton import JointTargetMode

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
from drake_warp.params import DrakeParams
from drake_warp.solve.assembly import (
    SolveMomentum,
    make_assemble_gradient_terms,
)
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
    #: Storage of `hessian`; read it through that property.
    _hessian: wp.array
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
    #: Fills `_hessian` from the dense system's H; None when they alias.
    _fill_hessian: Callable[[], None] | None = field(default=None, repr=False)

    @property
    def hessian(self) -> wp.array:
        """Last assembled H, [E, N, N] [kg, kg·m, or kg·m²].

        Evaluated at the iterate `hessian_iteration` (before that
        iteration's step), not at the final v. Unspecified where
        `hessian_iteration` is -1. When the dense Newton system leaves DOFs
        out, the solve keeps H only in its own order, and each access copies
        it into this DOF-ordered array (a launch on the solver's device;
        do not access it during graph capture).
        """
        if self._fill_hessian is not None:
            self._fill_hessian()
        return self._hessian


class DrakeConvexSolve(SolveBuffersMixin):
    """Minimizes ℓ(v) for every environment in parallel.

    Owns the DOF constraint set, the solve buffers, and the velocity warm
    start. Iteration limits and tolerances come from `DrakeParams`.
    The dense Newton system covers `dense_dof` DOFs per environment: row k
    is DOF `dense_dofs[k]`, and `dof_dense[i]` is DOF i's row or -1 (see
    `solve/__init__.py`). `compact` is True when some DOF is left out, in
    which case the dense system has its own buffers.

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

        mimic_maps = mimic_index_maps(self.model, layout)
        dense_dofs = _dense_dofs(
            self.free_motion.dof_off_tree.numpy()[: self.dof_per_env],
            mimic_maps,
        )
        self.dense_dof = int(dense_dofs.size)
        self.compact = self.dense_dof < self.dof_per_env
        dof_dense = np.full(self.dof_per_env, -1, dtype=np.int32)
        dof_dense[dense_dofs] = np.arange(self.dense_dof, dtype=np.int32)
        self.dense_dofs = wp.array(dense_dofs, dtype=int, device=self.device)
        self.dof_dense = wp.array(dof_dense, dtype=int, device=self.device)

        # Every world shares the solve-space map into one packed triangle.
        row, col = dof_dense[self.free_motion.mass_pairs.numpy()].T
        slots = np.arange(row.size, dtype=np.int32)
        indices = np.full((self.dense_dof, self.dense_dof), -1, dtype=np.int32)
        indices[row, col] = slots
        indices[col, row] = slots
        self.momentum = SolveMomentum()
        self.momentum.index = wp.array(indices, dtype=int, device=self.device)
        self.momentum.mass = self.free_motion.M
        self.momentum.diagonal = wp.empty(
            (self.num_envs, self.dense_dof),
            dtype=wp.float32,
            device=self.device,
        )

        # The batched Cholesky that produces the Newton direction over the
        # dense DOFs; it pads every env to its tile.
        if block_size is None:
            block_size = default_cholesky_block_size(self.dense_dof)
        self.block_solver = BlockCholeskySolverBatched(
            max_num_equations=self.dense_dof,
            batch_size=self.num_envs,
            block_size=int(block_size),
            store_factor=False,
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
                MimicCoupler(self.model, mimic_maps),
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
        dt: float,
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
            dim=(E, N),
            inputs=[
                N,
                dyn,
                self.d_scale,
                self.a_inv_diag,
                self.dof_dense,
                self.momentum.diagonal,
            ],
            device=self.device,
        )
        wp.launch(
            self.k.slot_spans,
            dim=(E, self.num_slots),
            inputs=[self.slots, dyn, self.span_b, self.span_a],
            device=self.device,
        )

        self._build_dof_constraints(
            joint_target_q,
            joint_target_vel,
            joint_act,
            float(dt),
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

        self._newton_loop_capture(
            dyn=dyn,
            dt=float(dt),
            tolerance=float(tolerance),
            max_iterations=int(max_iterations),
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )
        return DrakeSolveResult(
            v_env=self.v_env,
            v_flat=self.v_flat,
            grad=self.grad,
            r_env=self.r_env,
            _hessian=self.hessian,
            _fill_hessian=self._fill_hessian if self.compact else None,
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

    def _advance_body_velocities(self, active) -> None:
        """Update V_WBcm_W ← V_WBcm_W + α J_B Δv after a committed step."""
        wp.launch(
            self.k.advance_body_velocities,
            dim=self.body_count,
            inputs=[
                active,
                self.slots,
                self.alpha,
                self.delta_V_WBcm_W,
            ],
            outputs=[self.V_WBcm_W],
            device=self.device,
        )

    def _eval_state(
        self, dyn, dt: float, active, *, after_line_search: bool = False
    ) -> None:
        """Evaluate ℓ, ∇ℓ, and the constraint terms at the current v.

        Computes body velocities, each body-pair slot's (ℓ_c, Γ, G_c), the
        DOF constraint terms, ∇ℓ, the costs, and ‖D⁻¹ α Δv‖².
        After an accepted step, body velocities advance by α J_B Δv because
        J_B is fixed during the solve.
        """
        if after_line_search:
            self._advance_body_velocities(active)
        else:
            self._launch_body_velocities(
                dyn, self.v_flat, self.V_WBcm_W, active, with_prescribed=True
            )
        self.body_pairs.evaluate(self.pair_pools, active, dt)
        wp.launch(
            self._assemble_gradient_terms,
            dim=(self.num_envs, self.dof_per_env),
            inputs=[
                active,
                self.slots,
                self.span_b,
                self.span_a,
                dyn,
                self.dof_per_env,
                float(dt),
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
                self.dof_dense,
                self.hdiag_dense,
                self.grad_dense,
            ],
            device=self.device,
        )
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
                self.grad,
                self.r_env,
                self.constraint_impulse,
                self.dof_impulse,
                self.conv_sums,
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
                int(max_iterations),
                int(closing_an_iteration),
                float(tolerance),
                self.conv_sums,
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

    def _solve_direction_tiled(self, dyn) -> None:
        """Assemble H, then factor and solve S H S + ε_H I, one tile per env.

        Produces the same outputs as the blocked path.
        """
        assemble, factor_solve = self._tiled_solve
        E, n = self.num_envs, self.dense_dof
        wp.launch_tiled(
            assemble,
            dim=E,
            inputs=[
                self.newton_active,
                self.slots,
                self.span_b,
                self.span_a,
                dyn,
                self.dense_dofs,
                self.dof_dense,
                self.momentum,
                self.pool["G_ww"],
                self.pool["G_wv"],
                self.pool["G_vv"],
                self.hdiag_dense,
                self.constraints.clique_payload,
                self.constraints.row_hessian,
                self.grad_dense,
                self.hessian_dense,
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
                self.newton_active,
                self.hessian_dense,
                self.chol_scale,
                self.chol_rhs.reshape((E, n)),
                self.jacobi_shift,
                None,  # The direction solve consumes the factor on chip.
                self.chol_x.reshape((E, n)),
                self.chol_usable,
            ],
            block_dim=self._chol_block_dim,
            device=self.device,
        )

    def _solve_newton_direction(self, dyn) -> None:
        """Compute Δv in every active environment, into `dv_env`.

        Solves (S H S + ε_H I) y = -S ∇ℓ and sets Δv = S y, or the
        diagonal fallback Δv = -S² ∇ℓ if that fails (see
        `solve/__init__.py`). The dense system uses the cooperative-tile
        path when it fits one tile, else the blocked products, a
        thread-per-entry pass and a blocked Cholesky. With `compact`, the
        dense solution is scattered to DOF order and the diagonal rows left
        out are solved one by one.
        Inactive environments are skipped on the device.
        """
        n = self.dense_dof
        if self._tiled_solve is not None:
            self._solve_direction_tiled(dyn)
        else:
            products, num_blocks = self._blocked_products
            wp.launch_tiled(
                products,
                dim=(self.num_envs, num_blocks),
                inputs=[
                    self.newton_active,
                    self.slots,
                    self.span_b,
                    self.span_a,
                    dyn,
                    self.dense_dofs,
                    self.pool["G_ww"],
                    self.pool["G_wv"],
                    self.pool["G_vv"],
                    self.jgj,
                ],
                block_dim=self._blocked_block_dim,
                device=self.device,
            )

            # The scaled entry S_ii H_ij S_jj needs both diagonal entries of H.
            wp.launch(
                self._hessian_scale_and_rhs,
                dim=(self.num_envs, n),
                inputs=[
                    self.newton_active,
                    n,
                    self.momentum.diagonal,
                    self.jgj,
                    self.hdiag_dense,
                    self.grad_dense,
                    self.chol_scale,
                    self.chol_rhs,
                ],
                device=self.device,
            )
            wp.launch(
                self._hessian_from_products,
                dim=(self.num_envs, n, n),
                inputs=[
                    self.newton_active,
                    n,
                    self.dense_dofs,
                    self.momentum,
                    self.jgj,
                    self.hdiag_dense,
                    self.constraints.clique_payload,
                    self.constraints.row_hessian,
                    self.chol_scale,
                    self.jacobi_shift,
                    self.hessian_dense,
                    self.chol_a,
                ],
                device=self.device,
            )
            self.block_solver.factorize_and_solve_masked(
                self.chol_a,
                self.chol_rhs,
                self.chol_x,
                n,
                self.newton_active,
            )
            # The tiled factorization writes this itself; the blocked walk has
            # no per-env block, so it takes a separate launch.
            wp.launch(
                self._flag_usable_solution,
                dim=self.num_envs,
                inputs=[
                    self.newton_active,
                    self.chol_x,
                    self.chol_rhs,
                    self.chol_scale,
                    n,
                    self.chol_usable,
                ],
                device=self.device,
            )
        wp.launch(
            self._unpack_solution,
            dim=(self.num_envs, self.padded_dof),
            inputs=[
                self.newton_active,
                self.chol_x,
                self.chol_rhs,
                self.dv_dense,
                self.chol_scale,
                self.chol_usable,
                n,
            ],
            device=self.device,
        )
        if self.compact:
            wp.launch(
                self.k.scatter_direction,
                dim=(self.num_envs, self.dof_per_env),
                inputs=[
                    self.newton_active,
                    dyn,
                    self.dof_per_env,
                    self.dof_dense,
                    self.dv_dense,
                    self.dof_hdiag,
                    self.grad,
                    self.chol_usable,
                    self.jacobi_shift,
                    self.hessian,
                    self.dv_env,
                ],
                device=self.device,
            )

    def _fill_hessian(self) -> None:
        """Copy the dense system's H into the DOF-ordered `hessian`.

        A placeholder DOF's diagonal is written there by
        `scatter_direction`; its other entries stay zero.
        """
        wp.launch(
            self.k.scatter_dense_hessian,
            dim=(self.num_envs, self.dense_dof, self.dense_dof),
            inputs=[self.dense_dofs, self.hessian_dense, self.hessian],
            device=self.device,
        )

    # -- Exact line search -----------------------------------------------------

    def _run_exact_line_search(
        self,
        dyn,
        dt: float,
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
                float(dt),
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
        dt: float,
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
        dt: float,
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
            dt=float(dt),
            tolerance=float(tolerance),
            max_iterations=int(max_iterations),
            alpha_max=float(alpha_max),
            ls_tolerance=float(ls_tolerance),
            max_ls_iterations=int(max_ls_iterations),
        )

    # -- Per-step inputs -------------------------------------------------------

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
        dt: float,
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
        ctx.dt = float(dt)
        ctx.beta = float(self.config.beta)
        ctx.joint_friction_sigma = float(self.config.joint_friction_sigma)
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
        dt: float,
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


def _dense_dofs(dof_off_tree, mimic_maps) -> np.ndarray:
    """Return the env-local DOFs of the dense Newton system, ascending.

    A loop-closure dummy DOF has no M block and no body Jacobian column, so
    its row of H is H_ii alone and it is left out. A mimic coupler adds an
    off-diagonal entry, so every DOF a coupler names is kept. Tendons refuse
    loop-closing joints. The result is never empty.

    Args:
        dof_off_tree: float [N], 1 on the loop-closure dummy DOFs of one
            environment.
        mimic_maps: The model's `MimicIndexMaps`, or None.

    Returns:
        int32 [n], 1 ≤ n ≤ N: row k of the dense system is DOF `dofs[k]`.
    """
    keep = np.asarray(dof_off_tree) == 0.0
    if mimic_maps is not None and mimic_maps.count > 0:
        for dofs in (mimic_maps.dof_follower, mimic_maps.dof_leader):
            keep[dofs.numpy()] = True
    if not keep.any():
        keep[0] = True
    return np.flatnonzero(keep).astype(np.int32)
