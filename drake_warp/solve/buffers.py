"""Buffer allocation for `DrakeConvexSolve`.

Every buffer is allocated once, so the Newton loop can be captured in a
graph. Shapes use E environments, N DOFs per environment, n ≤ N dense DOFs
per environment (`dense_dof`, the leading DOFs the dense Newton system
covers), S body-pair slots per environment (the sum of the body-pair
constraints' `rows()`), and B bodies in total. Float buffers are float32.
"""

import warp as wp

from drake_warp.constraints.pairs import BodyPairPools
from drake_warp.dynamics.stage import BodySpan
from drake_warp.math.blocked_cholesky import single_tile_cholesky_block_dim
from drake_warp.math.linalg import (
    make_padded_solve_kernels,
    make_tiled_cholesky_kernel,
)
from drake_warp.solve.assembly import (
    ConvergenceSums,
    make_blocked_hessian_products,
    make_hessian_from_products,
    make_reduce_state_terms,
    make_tiled_hessian_assembly,
)
from drake_warp.solve.linesearch import (
    make_ls_momentum_coeffs,
    make_ls_solve_tiled,
)
from drake_warp.solve.sizing import (
    HESSIAN_BLOCK_THREADS,
    HESSIAN_BLOCK_TILE,
    HESSIAN_TILE_SHARED_BYTES,
    HESSIAN_TILE_THREADS,
    device_block_dim,
    hessian_k_block,
    ls_block_dim,
)


class SolveBuffersMixin:
    """Allocation pass of `DrakeConvexSolve`, mixed into that class."""

    def _allocate(self) -> None:
        E, N, B = self.num_envs, self.dof_per_env, self.body_count
        S = self.num_slots
        dev = self.device
        f32 = wp.float32
        smat33 = wp.mat33
        sspatial = wp.spatial_vector

        def zeros(shape, dtype=f32):
            return wp.zeros(shape, dtype=dtype, device=dev)

        # Iterate v_k and search direction Δv, in DOF order [m/s or rad/s].
        # Flat [E*N] and [E, N] views share storage. `v_flat` is never cleared
        # between steps, so it warm-starts each solve at the previous
        # solution; `SolverDrake.reset()` re-seeds it.
        self.v_flat = zeros(E * N)  # v_k
        self.v_env = self.v_flat.reshape((E, N))
        self.dv_flat = zeros(E * N)  # Δv
        self.dv_env = self.dv_flat.reshape((E, N))
        self.r_env = zeros((E, N))  # r = A v_n - h k   [N·s or N·m·s]

        # Each slot's body Jacobian spans for this step (`slot_spans`), [E, S].
        self.span_b = wp.zeros((E, S), dtype=BodySpan, device=dev)
        self.span_a = wp.zeros((E, S), dtype=BodySpan, device=dev)

        # Body spatial velocities at each COM, in W [m/s; rad/s].
        self.V_WBcm_W = zeros(B, dtype=sspatial)  # J_B v_k + b_B
        self.delta_V_WBcm_W = zeros(B, dtype=sspatial)  # J_B Δv
        self.delta_V_ABcm_W = zeros((E, S), dtype=sspatial)  # J_s Δv per slot
        # The line search forms V + alpha*U inline in each constraint's trial
        # terms; there is no V_trial array.

        # Per-slot outputs shared by all body-pair constraints, evaluated at
        # v_k: ℓ_c [J]; Γ_BBcm_W [N·s; N·m·s]; the stored -Γ_AAcm_W; and
        # the 3x3 blocks G_ww, G_wv, G_vv of G_c (see `solve/__init__.py`).
        self.pool = {
            "cost": zeros((E, S)),
            "Gamma_BBcm_W": zeros((E, S), dtype=sspatial),
            "minus_Gamma_AAcm_W": zeros((E, S), dtype=sspatial),
            "G_ww": zeros((E, S), dtype=smat33),
            "G_wv": zeros((E, S), dtype=smat33),
            "G_vv": zeros((E, S), dtype=smat33),
        }
        self.pair_pools = BodyPairPools(V_WBcm_W=self.V_WBcm_W, **self.pool)

        # Gradient (generalized coordinates). The Hessian is allocated with the
        # Cholesky scratch below.
        # Σ_s J_sᵀ Γ_s over body-pair slots   [N·s or N·m·s]
        self.constraint_impulse = zeros((E, N))
        self.grad = zeros((E, N))  # ∇ℓ = A v - r - j   [N·s or N·m·s]
        # Body-pair products Σ_s J_sᵀ G_s J_s [kg, kg·m, kg·m²], [E, n, n] in
        # solve space, upper triangle only, for environments too wide for the
        # single-tile path; the tiled path does not allocate it. Sized in
        # `_allocate_cholesky`.
        self.jgj = None

        # Costs (per env) [J]. The trial cost and its two derivatives along the
        # search line are block reductions inside `ls_solve_tiled`, not arrays.
        self.momentum_cost = zeros(E)  # ½ vᵀA v - rᵀv
        self.cost_c = zeros(E)  # Σ_c ℓ_c at v
        # Each dof's share of the two costs, written by
        # `assemble_gradient_terms` and summed in a fixed order by
        # `reduce_state_terms`, so the totals do not depend on launch
        # scheduling.
        self.momentum_terms = zeros((E, N))
        self.dof_cost_terms = zeros((E, N))

        # DOF-constraint accumulators; the constraints' own data lives in
        # `DofConstraintSet`.
        self.dof_impulse = zeros((E, N))  # Σ_c J_cᵀ γ_c   [N·s or N·m·s]
        self.dof_hdiag = zeros((E, N))  # diag(Σ_c J_cᵀ G_c J_c)
        # 1/A_ii, the inverse-inertia weight w of near-rigid DOF rows.
        self.a_inv_diag = zeros((E, N))
        # Zero stand-ins for absent per-DOF and per-coordinate inputs.
        self.zero_control = wp.zeros(
            self.dof_count, dtype=wp.float32, device=dev
        )
        self.zero_coord = wp.zeros(
            int(self.model.joint_coord_count), dtype=wp.float32, device=dev
        )

        # Convergence bookkeeping (see `update_active_conditional`).
        self.d_scale = zeros((E, N))  # D_ii = 1/sqrt(A_ii)
        self.scaled_tolerance = zeros(E)  # θ   [sqrt(J)]
        self.step_norm_sq = zeros(E)  # ‖D⁻¹ α Δv‖² of the last step   [J]
        # The convergence test's squared norms at the current iterate.
        self.conv_sums = wp.zeros(E, dtype=ConvergenceSums, device=dev)
        self.newton_active = wp.zeros(E, dtype=int, device=dev)
        self.converged_env = wp.zeros(E, dtype=int, device=dev)
        self.newton_iterations_env = wp.zeros(E, dtype=int, device=dev)
        self.hessian_iteration = wp.full(E, -1, dtype=int, device=dev)
        self.active_count = wp.zeros(1, dtype=int, device=dev)

        # Line search along φ(α) = ℓ(v + α Δv). Only values that outlive the
        # search are stored; the bracket lives in registers of
        # `ls_solve_tiled`.
        self.alpha = zeros(E)  # accepted α   [-]
        self.mom_a = zeros(E)  # ΔvᵀA Δv   [J]
        self.mom_b = zeros(E)  # (A v - r)ᵀΔv   [J]
        self.dell0 = zeros(E)  # φ'(0) = ∇ℓᵀΔv; < 0 for descent   [J]
        self.ls_status = wp.zeros(E, dtype=int, device=dev)  # SolveStatus
        self.ls_iterations = wp.zeros(E, dtype=int, device=dev)  # this step
        self.ls_iterations_total = wp.zeros(E, dtype=int, device=dev)  # summed
        self.ls_block_dim = device_block_dim(
            dev, ls_block_dim(N, int(self.contact.max_rigid_contacts))
        )
        # Both per-env reductions share the line search's block width: they
        # stride the same dofs and slots and reduce in one tile of that size.
        self._reduce_state_terms = make_reduce_state_terms(self.ls_block_dim)
        self._ls_momentum_coeffs = make_ls_momentum_coeffs(self.ls_block_dim)
        self._ls_solve = make_ls_solve_tiled(
            self.ls_block_dim,
            self.body_pairs.Payload,
            self.body_pairs.ls_terms,
            self.constraints.Payload,
            self.constraints.terms,
            self.constraints.clique_line_search,
        )

        # Newton-direction buffers: the dense Hessian and the Cholesky scratch.
        self._tiled_solve = None
        self._ones_envs = wp.full(E, 1, dtype=int, device=dev)
        self._allocate_cholesky()

    def _allocate_cholesky(self) -> None:
        """Allocate the Hessian, the padded factorization scratch and `L`.

        H is [E, N, N], in DOF order. The dense system works on solve-space
        buffers ([E, n] and [E, n, n], `*_dense`); without `compact` they
        alias the DOF-ordered ones. H entries that couple a left-out DOF to
        any other DOF are zero and never written. The factorization scratch
        is padded to the Cholesky tile.
        """
        E, N, S = self.num_envs, self.dof_per_env, self.num_slots
        n = self.dense_dof
        dev = self.device

        def zeros(shape, dtype=wp.float32):
            return wp.zeros(shape, dtype=dtype, device=dev)

        self.hessian = zeros((E, N, N))  # H
        if self.compact:
            self.hessian_dense = zeros((E, n, n))  # H in solve space
            self.a_dense = zeros((E, n, n))  # A in solve space, per step
            self.grad_dense = zeros((E, n))  # ∇ℓ in solve space
            self.hdiag_dense = zeros((E, n))  # `dof_hdiag` in solve space
            self.dv_dense = zeros((E, n))  # Δv in solve space
        else:
            self.hessian_dense = self.hessian
            self.a_dense = None  # the step's A is used directly
            self.grad_dense = self.grad
            self.hdiag_dense = self.dof_hdiag
            self.dv_dense = self.dv_env
        # Dense Cholesky scratch: the padded Hessian, rhs and solution.
        self.chol_a = wp.zeros(
            (E, self.padded_dof, self.padded_dof), dtype=wp.float32, device=dev
        )
        self.chol_rhs = wp.zeros(
            (E, self.padded_dof, 1), dtype=wp.float32, device=dev
        )
        self.chol_x = wp.zeros(
            (E, self.padded_dof, 1), dtype=wp.float32, device=dev
        )
        # Jacobi scaling S_ii = 1/sqrt(H_ii), used to form S H S and to
        # recover Δv = S y.
        self.chol_scale = wp.zeros(
            (E, self.padded_dof), dtype=wp.float32, device=dev
        )
        (
            init_padding_block,
            self._hessian_scale_and_rhs,
            self._unpack_solution,
            self._flag_usable_solution,
        ) = make_padded_solve_kernels()
        # The padding outside the active block is invariant, so it is filled
        # once here; the per-iteration passes write the active block only.
        if self.padded_dof > n:
            wp.launch(
                init_padding_block,
                dim=(E, self.padded_dof, self.padded_dof),
                inputs=[
                    self.chol_a,
                    self.chol_rhs,
                    self.chol_scale,
                    n,
                ],
                device=dev,
            )
        # Per env: 1 Newton direction, 0 diagonal fallback -S²∇ℓ, -1 neither
        # usable.
        self.chol_usable = wp.zeros(E, dtype=int, device=dev)

        # Cooperative-tile Hessian assembly and solve, for dense blocks small
        # enough to hold an n x n tile. `default_cholesky_block_size` routes
        # those to the single-tile Cholesky, so `padded_dof == dense_dof` is
        # the condition. Wider models use the blocked products, the
        # thread-per-entry assembly and the blocked walk.
        self._tiled_block_dim = device_block_dim(dev, HESSIAN_TILE_THREADS)
        self._chol_block_dim = device_block_dim(
            dev, single_tile_cholesky_block_dim(n)
        )
        k_block = hessian_k_block(6 * S)
        tile_bytes = 4 * (n**2 + 2 * k_block * n)
        if (
            self.padded_dof == n
            and S > 0
            and tile_bytes <= HESSIAN_TILE_SHARED_BYTES
        ):
            self._tiled_solve = (
                make_tiled_hessian_assembly(
                    n,
                    k_block,
                    self._tiled_block_dim,
                    self.constraints.CliquePayload,
                    self.constraints.clique_hessian_scatter,
                ),
                make_tiled_cholesky_kernel(n, self._chol_block_dim),
            )
        else:
            self.jgj = zeros((E, n, n))
            self._blocked_block_dim = device_block_dim(
                dev, HESSIAN_BLOCK_THREADS
            )
            self._blocked_products = make_blocked_hessian_products(
                n,
                HESSIAN_BLOCK_TILE,
                k_block,
                self._blocked_block_dim,
            )

        # Thread-per-entry Hessian assembly from the blocked products, for
        # environments too wide for the tile. Built here rather than in the
        # kernel table because it is specialized on the constraint set.
        self._hessian_from_products = make_hessian_from_products(
            self.constraints.CliquePayload,
            self.constraints.clique_hessian_entry,
        )

    # -- Evaluation pipeline -------------------------------------------------
