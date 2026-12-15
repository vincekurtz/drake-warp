"""Implicit velocity adjoint of one recorded step.

Backward treats the accepted velocity v as the solution of ∇ℓ(v) = 0. For a
loss L it solves H λ = ∂L/∂v for each world and seeds the stationarity
residual with −λ. Kinematic DOFs are held fixed. `GradientStatus` records
which stage produced λ. The kernels store λ in float64 arrays named `x`.

With `require_stationarity`, a world is differentiated only if ‖D ∇ℓ(v)‖ ≤ θ
or its solve converged to float32 precision, and λ solves H λ = ∂L/∂v with
H the unshifted Hessian at v. The solve first reuses the forward Cholesky
factor of S H S + ε_H I as a preconditioner, with up to two corrections
against the exact residual. A world that still misses the tolerance, or has
no usable factor, assembles and factors H afresh. Residuals and corrections
accumulate in float64.

Without it, any converged solve is differentiated with one solve,
λ = S (S H S + ε_H I)⁻¹ S ∂L/∂v, against the factor that the recorded forward
step assembled at v after its Newton loop. No residual is formed and nothing
is refined. Only a world whose factorization failed assembles and factors
the unshifted H at v once more.

Storage. A recorded step keeps its Cholesky factor `L`, scale S, and the
6x6 curvature blocks G_c of its body-pair slots. Each backward pass rebuilds
the dense slot products J_c and G_c J_c in the tape's shared
`AdjointWorkspace`."""

from copy import copy

import warp as wp

from drake_warp.solve.buffers import packed_batch_size
from drake_warp.solve.status import GradientStatus, SolveStatus

wp.set_module_options({"enable_backward": False})

# A correction is accepted when max_i |D_ii r_i| ≤ tol · max_i |D_ii b_i|
# for residual r and right-hand side b, about 17 float32 roundoffs.
_RELATIVE_TOLERANCE = wp.constant(2.0e-6)
# Corrections applied with a fresh factor. A float32 factor of a stiff
# closure can lose several digits.
_FINAL_REFINEMENTS = 4
# Status of a world accepted after 0, 1, or 2 corrections with the forward
# factor.
_REUSE_STATUS = (
    int(GradientStatus.REUSED),
    int(GradientStatus.REFINED_ONCE),
    int(GradientStatus.REFINED_TWICE),
)


@wp.kernel
def _record_status(
    require_stationarity: int,
    iteration: wp.array[int],
    usable: wp.array[int],
    converged: wp.array[int],
    solve_status: wp.array[int],
    grad: wp.array2d[float],
    scale: wp.array2d[float],
    tolerance: wp.array[float],
    factor_valid: wp.array[int],
    forward_error: wp.array[int],
    status: wp.array[int],
):
    """One thread per world: record whether forward left a usable result.

    The forward factor is valid if H was assembled and the Newton solve with
    it was usable. A world with ∇ℓ = 0 exactly fails the descent test behind
    `usable`, so backward factors H afresh for it.

    `forward_error` is FORWARD_SOLVE_FAILED for a world whose solve did not
    converge. With `require_stationarity`, it is EXCESSIVE_RESIDUAL for a
    converged world whose scaled gradient misses its tolerance, unless the
    solve converged to float32 precision (`SolveStatus.CONVERGED_TO_PRECISION`).
    Otherwise it is 0.
    """
    e = wp.tid()
    factor_valid[e] = int(iteration[e] >= 0 and usable[e] == 1)
    error = int(0)
    if converged[e] == 0:
        error = int(GradientStatus.FORWARD_SOLVE_FAILED)
    elif require_stationarity != 0 and solve_status[e] != int(
        SolveStatus.CONVERGED_TO_PRECISION
    ):
        norm_sq = float(0.0)
        for i in range(grad.shape[1]):
            g = scale[e, i] * grad[e, i]
            norm_sq += g * g
        if wp.sqrt(norm_sq) > tolerance[e]:
            error = int(GradientStatus.EXCESSIVE_RESIDUAL)
    forward_error[e] = error
    status[e] = int(GradientStatus.PENDING)


@wp.kernel
def _start(
    rhs: wp.array2d[float],
    factor_valid: wp.array[int],
    forward_error: wp.array[int],
    kin: wp.array[int],
    invalid_reaction: wp.array[int],
    residual: wp.array2d[float],
    x: wp.array2d[wp.float64],
    seeded: wp.array[int],
    active: wp.array[int],
    status: wp.array[int],
):
    """Thread (world e, DOF i): set x = 0 and the residual to the seed.

    Lane 0 classifies the world. A forward error takes precedence, then a
    non-finite dynamic seed (NONFINITE_SEED, typically passed down from a
    later step whose gradient is invalid). A world left PENDING needs a
    solve; it starts active if its forward factor can be reused.
    """
    e, i = wp.tid()
    N = rhs.shape[1]
    residual[e, i] = wp.where(kin[e * N + i] == 0, rhs[e, i], 0.0)
    x[e, i] = wp.float64(0.0)
    if i == 0:
        any_seed = int(0)
        dynamic_seed = int(0)
        finite_seed = bool(True)
        for j in range(N):
            if rhs[e, j] != 0.0:
                any_seed = 1
                if kin[e * N + j] == 0:
                    dynamic_seed = 1
                    finite_seed = finite_seed and wp.isfinite(rhs[e, j])
        seeded[e] = any_seed
        code = int(GradientStatus.PENDING)
        if forward_error[e] != 0:
            code = forward_error[e]
        elif not finite_seed:
            code = int(GradientStatus.NONFINITE_SEED)
        elif invalid_reaction[e] != 0:
            code = int(GradientStatus.UNSUPPORTED_REACTION)
        elif dynamic_seed == 0:
            code = int(GradientStatus.ZERO_RHS)
        status[e] = code
        active[e] = int(code == int(GradientStatus.PENDING)) * factor_valid[e]


@wp.kernel
def _accept_solution(
    active: wp.array[int],
    x: wp.array2d[wp.float64],
    success: int,
    status: wp.array[int],
    pending: wp.array[int],
):
    """One thread per world: accept an active world's single solve.

    The world gets `success` if x is finite, else ADJOINT_SOLVE_FAILED.
    `pending` is raised while any world remains PENDING.
    """
    e = wp.tid()
    if active[e]:
        finite = bool(True)
        for i in range(x.shape[1]):
            finite = finite and wp.isfinite(x[e, i])
        status[e] = wp.where(
            finite, success, int(GradientStatus.ADJOINT_SOLVE_FAILED)
        )
    if status[e] == int(GradientStatus.PENDING):
        wp.atomic_max(pending, 0, 1)


@wp.kernel
def _scaled_rhs(
    active: wp.array[int],
    scale: wp.array2d[float],
    r: wp.array2d[float],
    rhs: wp.array3d[float],
):
    """Write the padded preconditioned residual S r."""
    e, i = wp.tid()
    if active[e]:
        rhs[e, i, 0] = float(0.0)
        if i < r.shape[1]:
            rhs[e, i, 0] = scale[e, i] * r[e, i]


@wp.kernel
def _add_scaled(
    active: wp.array[int],
    scale: wp.array2d[float],
    step: wp.array3d[float],
    x: wp.array2d[wp.float64],
):
    """Accumulate the correction x += S y in float64."""
    e, i = wp.tid()
    if active[e]:
        x[e, i] += wp.float64(scale[e, i]) * wp.float64(step[e, i, 0])


@wp.kernel
def _pair_product(
    first: int,
    active: wp.array[int],
    count: wp.array[int],
    gj: wp.array3d[float],
    x: wp.array2d[wp.float64],
    gx: wp.array2d[wp.float64],
):
    """Thread (world, slot row k): (G J x)_k for active slots."""
    b, r = wp.tid()
    e = first + b
    if active[e] and r < 6 * count[e]:
        value = wp.float64(0.0)
        for j in range(x.shape[1]):
            value += wp.float64(gj[b, r, j]) * x[e, j]
        gx[b, r] = value


def make_adjoint_operators(Payload, clique_entry):
    """Build the residual and Hessian kernels for one clique payload type.

    Both evaluate H = A + diag(DOF rows) + clique rows + Σ_c J_cᵀ G_c J_c,
    with `jac` and `gj` holding J_c and G_c J_c for the active slots.
    """

    @wp.func
    def base(
        A: wp.array3d[float],
        diag: wp.array2d[float],
        cs: Payload,
        rows: wp.array2d[float],
        e: int,
        i: int,
        j: int,
    ):
        if i == j:
            return A[e, i, j] + diag[e, i]
        return A[e, i, j] + clique_entry(cs, e, i, j, rows)

    @wp.kernel(module="unique", enable_backward=False)
    def residual(
        first: int,
        active: wp.array[int],
        count: wp.array[int],
        A: wp.array3d[float],
        diag: wp.array2d[float],
        cs: Payload,
        rows: wp.array2d[float],
        jac: wp.array3d[float],
        gx: wp.array2d[wp.float64],
        x: wp.array2d[wp.float64],
        rhs: wp.array2d[float],
        kin: wp.array[int],
        r: wp.array2d[float],
    ):
        """Thread (world, DOF i): r_i = b_i - (H x)_i, zero if kinematic."""
        b, i = wp.tid()
        e = first + b
        if active[e]:
            if kin[e * x.shape[1] + i]:
                r[e, i] = 0.0
                return
            value = wp.float64(0.0)
            for j in range(x.shape[1]):
                value += wp.float64(base(A, diag, cs, rows, e, i, j)) * x[e, j]
            for k in range(6 * count[e]):
                value += wp.float64(jac[b, k, i]) * gx[b, k]
            r[e, i] = wp.float32(wp.float64(rhs[e, i]) - value)

    @wp.kernel(module="unique", enable_backward=False)
    def assemble(
        first: int,
        active: wp.array[int],
        count: wp.array[int],
        A: wp.array3d[float],
        diag: wp.array2d[float],
        cs: Payload,
        rows: wp.array2d[float],
        jac: wp.array3d[float],
        gj: wp.array3d[float],
        kin: wp.array[int],
        H: wp.array3d[float],
    ):
        """Thread (world, i, j) of the padded H; kinematic rows are identity."""
        b, i, j = wp.tid()
        e = first + b
        if active[e]:
            h = wp.float64(i == j)
            if (
                i < A.shape[1]
                and j < A.shape[1]
                and kin[e * A.shape[1] + i] == 0
                and kin[e * A.shape[1] + j] == 0
            ):
                h = wp.float64(base(A, diag, cs, rows, e, i, j))
                for k in range(6 * count[e]):
                    h += wp.float64(jac[b, k, i]) * wp.float64(gj[b, k, j])
            H[e, i, j] = wp.float32(h)

    return residual, assemble


@wp.kernel
def _check(
    active: wp.array[int],
    r: wp.array2d[float],
    rhs: wp.array2d[float],
    kin: wp.array[int],
    scale: wp.array2d[float],
    success: int,
    final: int,
    status: wp.array[int],
    pending: wp.array[int],
):
    """One thread per world: accept x or flag that a later stage must run.

    An active world that meets the tolerance becomes inactive with status
    `success`. In the final stage a world that misses it reports
    ADJOINT_SOLVE_FAILED and stays active for further corrections.
    `pending` is raised while a world remains PENDING, or, in the final
    stage, active.
    """
    e = wp.tid()
    if active[e]:
        error = float(0.0)
        norm = float(0.0)
        finite = bool(True)
        for i in range(rhs.shape[1]):
            finite = finite and wp.isfinite(r[e, i])
            error = wp.max(error, wp.abs(scale[e, i] * r[e, i]))
            if kin[e * rhs.shape[1] + i] == 0:
                norm = wp.max(norm, wp.abs(scale[e, i] * rhs[e, i]))
        if finite and error <= _RELATIVE_TOLERANCE * norm:
            active[e] = 0
            status[e] = success
        elif final:
            status[e] = int(GradientStatus.ADJOINT_SOLVE_FAILED)
    needs_more = status[e] == int(GradientStatus.PENDING)
    if final:
        needs_more = active[e] != 0
    if needs_more:
        wp.atomic_max(pending, 0, 1)


@wp.kernel
def _fallback(
    status: wp.array[int],
    rhs: wp.array2d[float],
    kin: wp.array[int],
    padded: wp.array3d[float],
    active: wp.array[int],
):
    """Activate PENDING worlds and write their padded right-hand side."""
    e, i = wp.tid()
    if i == 0:
        active[e] = int(status[e] == int(GradientStatus.PENDING))
    b = float(0.0)
    if i < rhs.shape[1] and kin[e * rhs.shape[1] + i] == 0:
        b = rhs[e, i]
    padded[e, i, 0] = b


@wp.kernel
def _scale_diagonal(
    active: wp.array[int],
    H: wp.array3d[float],
    scale: wp.array2d[float],
    rhs: wp.array3d[float],
):
    """Set S = diag(H)^(-1/2) and scale the right-hand side by S."""
    e, i = wp.tid()
    if active[e]:
        scale[e, i] = 1.0 / wp.sqrt(H[e, i, i])
        rhs[e, i, 0] *= scale[e, i]


@wp.kernel
def _scale_final(
    active: wp.array[int], H: wp.array3d[float], scale: wp.array2d[float]
):
    """Form S H S."""
    e, i, j = wp.tid()
    if active[e]:
        H[e, i, j] *= scale[e, i] * scale[e, j]


@wp.kernel
def _replace(
    active: wp.array[int],
    result: wp.array3d[float],
    x: wp.array2d[wp.float64],
    scale: wp.array2d[float],
    valid: wp.array[int],
):
    """Set x = S y from the fresh factor, which later passes may reuse."""
    e, i = wp.tid()
    if active[e]:
        x[e, i] = wp.float64(result[e, i, 0]) * wp.float64(scale[e, i])
        if i == 0:
            valid[e] = 1


@wp.kernel
def _finish(
    status: wp.array[int],
    seeded: wp.array[int],
    x: wp.array2d[wp.float64],
    valid: wp.array[int],
    seed: wp.array2d[float],
):
    """One thread per world: write the residual seed -x.

    A seeded world without a valid solution, or any world with an
    unsupported reaction seed, gets NaN. A failed fresh factor is not
    reused by a later backward pass.
    """
    e = wp.tid()
    code = status[e]
    if code == int(GradientStatus.ADJOINT_SOLVE_FAILED):
        valid[e] = 0
    invalid = (code < 0 and seeded[e] != 0) or code == int(
        GradientStatus.UNSUPPORTED_REACTION
    )
    for i in range(x.shape[1]):
        value = wp.float32(0.0)
        if invalid:
            value = wp.float32(wp.nan)
        elif seeded[e] != 0:
            value = wp.float32(-x[e, i])
        seed[e, i] = value


class AdjointWorkspace:
    """Temporary arrays overwritten by each step of one tape's backward pass.

    `slots` is the body-pair slot count; `jac` and `gj` hold J_c and
    G_c J_c for one batch of the step being reversed, [batch, 6S, N].
    """

    def __init__(self, solve, slots):
        E, N = solve.num_envs, solve.dof_per_env
        device = solve.device
        self.active = wp.empty(E, dtype=int, device=device)
        self.seeded = wp.empty(E, dtype=int, device=device)
        self.pending = wp.empty(1, dtype=int, device=device)
        self.force_seeded = wp.empty(1, dtype=int, device=device)
        self.invalid_reaction = wp.empty(E, dtype=int, device=device)
        batch = packed_batch_size(E, slots, N)
        self.jac, self.gj = (
            wp.empty((batch, 6 * slots, N), device=device) for _ in range(2)
        )
        self.gx = wp.empty((batch, 6 * slots), dtype=wp.float64, device=device)
        self.x = wp.empty((E, N), dtype=wp.float64, device=device)
        self.r = wp.empty((E, N), device=device)
        self.H = wp.empty_like(solve.block_solver.L)
        self.y, self.b, self.solution = (
            wp.empty_like(solve.block_solver.y) for _ in range(3)
        )


class VelocityAdjoint:
    """A recorded step's factor, curvature, and per-world `status`."""

    def __init__(self, solve, dyn, trace):
        saved = trace.saved
        E = solve.num_envs
        self.device = solve.device
        self.work = trace.adjoint_workspace
        self.valid, self.forward_error, self.status = (
            wp.empty(E, dtype=int, device=self.device) for _ in range(3)
        )
        # Reuse the kernel configuration. Only the factor survives forward;
        # each triangular solve overwrites its intermediate y.
        self.factor = copy(solve.block_solver)
        self.factor.L = trace.snapshot(solve.block_solver.L)
        self.factor.y = self.work.y
        self.require_stationarity = bool(solve.config.require_stationarity)
        self.scale = trace.snapshot(solve.chol_scale)
        self.weight = saved(solve.d_scale)
        self.kin = saved(solve.dof_kinematic)
        self.all_worlds = solve._ones_envs
        self.pack = None
        if not trace.no_pairs:
            self.pack = (
                solve.k.pack_pair_hessian_products,
                [
                    saved(solve.slots),
                    saved(dyn),
                    solve.dof_per_env,
                    saved(solve.pool["G_ww"]),
                    saved(solve.pool["G_wv"]),
                    saved(solve.pool["G_vv"]),
                    self.work.jac,
                    self.work.gj,
                ],
            )
        self.base = [
            saved(solve.slots.env_active_count),
            saved(dyn.dynamics_matrix_env),
            saved(solve.dof_hdiag),
            saved(solve.constraints.clique_payload),
            saved(solve.constraints.row_hessian),
        ]
        self.residual, self.assemble = solve.adjoint_operators
        self.launch(
            _record_status,
            E,
            [
                int(solve.config.require_stationarity),
                solve.hessian_iteration,
                solve.chol_usable,
                solve.converged_env,
                solve.ls_status,
                solve.grad,
                solve.d_scale,
                solve.scaled_tolerance,
                self.valid,
                self.forward_error,
                self.status,
            ],
        )

    def launch(self, kernel, dim, inputs):
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def backward(self, rhs, seed):
        """Solve H λ = `rhs` per world and write −λ to `seed`, [E, N]."""
        work = self.work
        E, N = work.x.shape
        self.launch(
            _start,
            (E, N),
            [
                rhs,
                self.valid,
                self.forward_error,
                self.kin,
                work.invalid_reaction,
                work.r,
                work.x,
                work.seeded,
                work.active,
                self.status,
            ],
        )
        self._packed = False
        if self.require_stationarity:
            self._reuse(rhs, 0)
        else:
            self._solve_once(rhs)
        self.launch(
            _finish, E, [self.status, work.seeded, work.x, self.valid, seed]
        )

    def _solve_once(self, rhs):
        """Solve once with the forward factor; factor H only where none."""
        self._apply_factor()
        self._accept(int(GradientStatus.REUSED))
        self._if_pending(self._factor_once, rhs)

    def _factor_once(self, rhs):
        """Assemble and factor H at v for worlds without a forward factor."""
        self._factor(rhs)
        self._accept(int(GradientStatus.REFACTORED))

    def _apply_factor(self):
        """Apply x += S (L Lᵀ)⁻¹ S r to the active worlds."""
        work = self.work
        E, N = work.x.shape
        self.launch(
            _scaled_rhs,
            work.b.shape[:2],
            [work.active, self.scale, work.r, work.b],
        )
        self.factor.solve_factored_masked(work.b, work.solution, work.active)
        self.launch(
            _add_scaled,
            (E, N),
            [work.active, self.scale, work.solution, work.x],
        )

    def _accept(self, success):
        work = self.work
        work.pending.zero_()
        self.launch(
            _accept_solution,
            work.active.size,
            [work.active, work.x, success, self.status, work.pending],
        )

    def _reuse(self, rhs, stage):
        """Correct x with the forward factor, then continue if needed."""
        self._trial(rhs, _REUSE_STATUS[stage], final=False)
        if stage + 1 < len(_REUSE_STATUS):
            self._if_pending(self._reuse, rhs, stage + 1)
        else:
            self._if_pending(self._factor_final, rhs)

    def _if_pending(self, stage, *args):
        """Run `stage` if a world still needs it.

        A captured graph tests the device predicate in a conditional node.
        Eager execution reads the predicate back to the host.
        """
        if self.device.is_capturing:
            wp.capture_if(self.work.pending, lambda: stage(*args))
        elif self.work.pending.numpy()[0]:
            stage(*args)

    def _trial(self, rhs, success, *, final):
        """Apply one correction x += S (L Lᵀ)⁻¹ S r and test the residual."""
        self._apply_factor()
        self._check(rhs, success, final)

    def _batches(self):
        """Pack body-pair slots, reusing a single batch across refinements."""
        work = self.work
        worlds, dofs = work.x.shape
        batch, rows = work.gx.shape
        for first in range(0, worlds, batch):
            count = min(worlds - first, batch)
            if self.pack is not None and not self._packed:
                kernel, inputs = self.pack
                self.launch(
                    kernel,
                    (count, rows // 6, dofs),
                    [first, self.all_worlds, *inputs],
                )
                self._packed = batch == worlds
            yield first, count

    def _check(self, rhs, success, final):
        work = self.work
        for first, count in self._batches():
            if self.pack is not None:
                self.launch(
                    _pair_product,
                    (count, work.gx.shape[1]),
                    [
                        first,
                        work.active,
                        self.base[0],
                        work.gj,
                        work.x,
                        work.gx,
                    ],
                )
            self.launch(
                self.residual,
                (count, work.x.shape[1]),
                [
                    first,
                    work.active,
                    *self.base,
                    work.jac,
                    work.gx,
                    work.x,
                    rhs,
                    self.kin,
                    work.r,
                ],
            )
        work.pending.zero_()
        self.launch(
            _check,
            work.active.size,
            [
                work.active,
                work.r,
                rhs,
                self.kin,
                self.weight,
                success,
                int(final),
                self.status,
                work.pending,
            ],
        )

    def _factor_final(self, rhs):
        """Assemble and factor H for the PENDING worlds, then refine."""
        self._factor(rhs)
        self._check(rhs, int(GradientStatus.REFACTORED), final=True)
        self._if_pending(self._refine_final, rhs)

    def _factor(self, rhs):
        """Assemble, factor, and solve H λ = `rhs` for the PENDING worlds.

        The fresh factor replaces the forward one, so later backward passes
        on this step reuse it.
        """
        work = self.work
        E, N = work.x.shape
        self.launch(
            _fallback,
            work.b.shape[:2],
            [self.status, rhs, self.kin, work.b, work.active],
        )
        for first, count in self._batches():
            self.launch(
                self.assemble,
                (count, *work.H.shape[1:]),
                [
                    first,
                    work.active,
                    *self.base,
                    work.jac,
                    work.gj,
                    self.kin,
                    work.H,
                ],
            )
        self.launch(
            _scale_diagonal,
            self.scale.shape,
            [work.active, work.H, self.scale, work.b],
        )
        self.launch(
            _scale_final, work.H.shape, [work.active, work.H, self.scale]
        )
        self.factor.factorize_and_solve_masked(
            work.H, work.b, work.solution, N, work.active
        )
        self.launch(
            _replace,
            (E, N),
            [work.active, work.solution, work.x, self.scale, self.valid],
        )

    def _refine_final(self, rhs):
        for _ in range(_FINAL_REFINEMENTS):
            self._trial(rhs, int(GradientStatus.REFACTORED), final=True)
