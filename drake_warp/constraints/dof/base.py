"""The DOF constraint family and its generated kernels.

A DOF constraint's Jacobian J_c is constant during the solve and its
constraint velocity v_c is a scalar. Diagonal constraints (limits, drives,
joint friction, springs) have J_c = e_i, one row per DOF. Clique constraints
(couplers) span several DOFs.

Each constraint supplies three device functions, which the set fuses into
generated kernels:

    clear_row   zero the row's data                     once per step
    build_row   resolve activation, bias, and R         once per step
    terms       (γ_c, G_c, ℓ_c) at a given v_c          per Newton iterate
                                                        and line-search trial

`terms` takes v_c as an argument so that the gradient assembly can call it
at v and the line search at v + αΔv.
"""

from abc import abstractmethod

import warp as wp

from drake_warp.constraints.base import Constraint, fold, make_payload_struct
from drake_warp.math.scalar import ScalarInput
from drake_warp.math.tape import recording

wp.set_module_options({"enable_backward": False})


@wp.struct
class DofBuildContext:
    """Inputs any DOF constraint's `build_row` may read.

    Array fields alias the model's own arrays, so in-place model edits take
    effect on the next step. Per-DOF arrays use the flat global DOF index
    env·N + i, for N DOFs per environment.
    """

    # DOFs per environment, N.
    dof_per_env: int
    # Time step h [s].
    dt: ScalarInput
    # Near-rigid stabilization β [-]; a runtime value, not specialized on.
    beta: ScalarInput
    # Joint dry-friction regularization σ [-]; a runtime value.
    joint_friction_sigma: ScalarInput
    mode_none: int

    # Whether this solve has a state/control context. Missing target or
    # feedforward arrays use zero values. Limits, joint friction, and mimics
    # apply either way.
    targets_present: int

    # Per-DOF index maps (structural; fixed at construction).
    dof_coord_index: wp.array[int]
    dof_kinematic: wp.array[int]
    limit_supported: wp.array[int]

    # Input positions q_n, in Newton coordinate order.
    joint_q: wp.array[wp.float32]
    # 1/A_ii, [E, N] [1/kg or 1/(kg·m²)]: the DOF rows' weight w.
    a_inv_diag: wp.array2d[wp.float32]

    # Actuation (PD drives).
    joint_target_mode: wp.array[int]
    joint_target_ke: wp.array[float]
    joint_target_kd: wp.array[float]
    joint_effort_limit: wp.array[float]
    # Position targets q* in Newton coordinate order (the layout of
    # `joint_q`); velocity targets and feedforward in DOF order.
    joint_target_q: wp.array[float]
    joint_target_vel: wp.array[float]
    joint_act: wp.array[float]

    # Limits (position and velocity).
    joint_limit_lower: wp.array[float]
    joint_limit_upper: wp.array[float]
    joint_limit_ke: wp.array[float]
    joint_velocity_limit: wp.array[float]

    # Joint dry-friction bound τ_c [N or N·m], per DOF.
    joint_friction: wp.array[float]

    # Passive springs: stiffness k [N/m or N·m/rad] per DOF, and rest
    # coordinates q_rest [m or rad] in Newton coordinate order.
    joint_stiffness: wp.array[float]
    joint_rest_q: wp.array[float]

    # Couplers (Newton mimics).
    joint_mimic_joint: wp.array[int]
    joint_mimic_coeffs: wp.array[wp.vec2]

    # Tendon drive targets L* and v*, `control.drake.fixed_tendon_target_pos`
    # and `fixed_tendon_target_vel`, indexed by global tendon. Read only when
    # `tendon_targets_present` is nonzero; otherwise both are 0.
    tendon_target_pos: wp.array[wp.float32]
    tendon_target_vel: wp.array[wp.float32]
    tendon_targets_present: int


class DofConstraint(Constraint):
    """A constraint on one DOF, with v_c = v_i and J_c = e_i.

    Row i is DOF i, so the thread that owns a DOF owns its row. Subclasses
    declare `field` and `Data` (see `Constraint`) and the three factories
    below. Each factory takes the payload struct type, because the
    generated function names its own member literally.
    """

    #: Nonzero entries of J_c per row. Wider cliques use `CliqueConstraint`.
    WIDTH = 1
    #: Whether row i is DOF i with coefficient 1.
    DIAGONAL = True
    #: Whether row i models a force the joint applies to itself (its drive,
    #: gearbox friction, or passive spring) rather than a load from the rest
    #: of the system. Only diagonal rows may set it; see
    #: `SolverDrake.ObservableKind`.
    JOINT_INTERNAL = False

    @abstractmethod
    def make_clear_row(self, Payload):
        """Return `@wp.func (ctx, cs, env, i)` that zeroes row i.

        Runs for every row, including kinematic DOFs that are never built,
        so an unbuilt row is inactive.
        """

    @abstractmethod
    def make_build_row(self, Payload):
        """Return `@wp.func (ctx, cs, env, i)` that resolves row i.

        Runs after `clear_row`, only for non-kinematic DOFs.
        """

    @abstractmethod
    def make_terms(self, Payload):
        """Return `@wp.func (cs, env, i, vc, dt) -> vec3(γ_c, G_c, ℓ_c)`.

        Evaluates row i at constraint velocity `vc`; `dt` is h [s].
        """


class CliqueConstraint(DofConstraint):
    """A DOF constraint whose rows each couple `WIDTH` DOFs.

    Row k has v_c = Σ_s J_s v_{d_s} over its entries s in [0, WIDTH), with
    DOF d_s and coefficient J_s. Its curvature adds J_s J_t G_c to
    H[d_s, d_t]; the diagonal part is accumulated with the other DOF
    constraints and the off-diagonal part is placed by index during Hessian
    assembly.

    `rows()` counts rows, not DOFs, and the factories' row argument is k.
    A row's ℓ_c and stored G_c are attributed to the DOF in entry 0.
    """

    DIAGONAL = False

    @abstractmethod
    def make_clique_dof(self, Payload):
        """Return `@wp.func (cs, env, k, slot) -> int`, the DOF d_s."""

    @abstractmethod
    def make_clique_coef(self, Payload):
        """Return `@wp.func (cs, env, k, slot) -> float32`, the entry J_s."""


class DofConstraintSet:
    """A model's DOF constraints and the fused functions built for them.

    Owns the payload structs, the build kernels, and the fused `terms` and
    clique functions that the gradient assembly, Hessian assembly, and line
    search call. Constraints with zero rows are dropped.

    Args:
        constraints: The `DofConstraint` members.
        layout: The solve's `intake.maps.Layout`.
    """

    def __init__(self, constraints, layout):
        self.layout = layout
        self.constraints = [c for c in constraints if c.rows() > 0]
        for c in self.constraints:
            c.allocate(layout)

        self.Payload = make_payload_struct(self.constraints)
        self.payload = self.Payload()

        # Diagonal rows are DOFs and need no search; clique rows have their own
        # indexing, so the two shapes are folded separately.
        self.diagonal = [c for c in self.constraints if c.DIAGONAL]
        self.clique = [c for c in self.constraints if not c.DIAGONAL]

        # One `G` per clique row, at per-constraint offsets; the gradient pass
        # stores it and the Hessian assemblies read it back. The Hessian
        # assemblies take a narrower payload of clique data only.
        self.CliquePayload = make_payload_struct(
            self.clique, name="CliquePayload"
        )
        self.clique_payload = self.CliquePayload()

        entries = []
        clique_entries = []
        offset = 0
        for c in self.clique:
            entries.append((c, offset))
            clique_entries.append((c, offset))
            offset += c.rows()
        self.clique_rows = offset
        self.row_hessian = wp.zeros(
            (layout.num_envs, max(offset, 1)),
            dtype=wp.float32,
            device=layout.device,
        )

        self.terms = _make_dof_terms(self.Payload, self.diagonal)
        # The diagonal rows that are internal to their own joint, summed.
        self.joint_internal_terms = _make_dof_terms(
            self.Payload, [c for c in self.diagonal if c.JOINT_INTERNAL]
        )
        (self.clear_kernel, self.build_kernel, self.clear_build_kernel) = (
            _make_dof_build_kernels(self.Payload, self.diagonal)
            if self.diagonal
            else (None, None, None)
        )
        (
            self.clique_clear_kernel,
            self.clique_build_kernel,
            self.clique_clear_build_kernel,
        ) = (
            _make_clique_build_kernels(self.Payload, entries)
            if self.clique
            else (None, None, None)
        )
        self.clique_build_dim = max((c.rows() for c in self.clique), default=0)
        self.clique_grad = _make_clique_grad(self.Payload, entries)
        self.clique_line_search = _make_clique_line_search(
            self.Payload, entries
        )
        self.clique_hessian_entry = _make_clique_hessian_entry(
            self.CliquePayload, clique_entries
        )
        self.clique_hessian_scatter = _make_clique_hessian_scatter(
            self.CliquePayload, clique_entries
        )
        self._seat_payloads()

    def _seat_payloads(self) -> None:
        """Copy each constraint's data into both payload structs.

        Struct assignment copies scalar fields by value; array fields share
        storage. Re-seat after changing any host-side scalar.
        """
        for c in self.constraints:
            setattr(self.payload, c.field, c.data)
        for c in self.clique:
            setattr(self.clique_payload, c.field, c.data)

    def __bool__(self) -> bool:
        return bool(self.constraints)

    def __getitem__(self, field: str):
        """Return the registered constraint whose payload name is `field`.

        Raises:
            KeyError: If the model has no such constraint.
        """
        for c in self.constraints:
            if c.field == field:
                return c
        raise KeyError(
            f"no {field!r} constraint on this model; "
            f"registered: {[c.field for c in self.constraints]}"
        )

    def refresh_gates(self) -> None:
        """Re-derive every constraint's host gate after a model change."""
        for c in self.constraints:
            refresh = getattr(c, "refresh_gates", None)
            if refresh is not None:
                refresh()

    def build(self, ctx: DofBuildContext) -> None:
        """Clear and rebuild every row for this step.

        Runs each constraint's host `build`, re-seats the payloads, then
        launches the diagonal and clique kernels. The launches are
        unconditional because they also clear rows inactive this step. An
        unrecorded step clears and builds in one fused launch. A recorded
        step clears in a separate kernel without an adjoint, so backward
        replays only the build.

        Args:
            ctx: This step's `DofBuildContext`.
        """
        for c in self.constraints:
            c.build(ctx)
        self._seat_payloads()
        recorded = recording() is not None
        for clear, build, fused, rows in (
            (
                self.clear_kernel,
                self.build_kernel,
                self.clear_build_kernel,
                self.layout.dof_per_env,
            ),
            (
                self.clique_clear_kernel,
                self.clique_build_kernel,
                self.clique_clear_build_kernel,
                self.clique_build_dim,
            ),
        ):
            for kernel in (clear, build) if recorded else (fused,):
                if kernel is not None:
                    wp.launch(
                        kernel,
                        dim=(self.layout.num_envs, rows),
                        inputs=[ctx, self.payload],
                        device=self.layout.device,
                    )


def _make_pair_terms(Payload):
    """Return the `fold` step that sums two `terms` functions."""

    def pair(prev, cur):
        @wp.func
        def summed(
            cs: Payload, env: int, i: int, vc: wp.float32, dt: wp.float32
        ) -> wp.vec3:
            return prev(cs, env, i, vc, dt) + cur(cs, env, i, vc, dt)

        return summed

    return pair


def _make_pair_void(Payload):
    """Return the `fold` step that runs two row functions in order."""

    def pair(prev, cur):
        @wp.func
        def both(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            prev(ctx, cs, env, i)
            cur(ctx, cs, env, i)

        return both

    return pair


def _make_dof_terms(Payload, constraints):
    """Sum every diagonal constraint's `terms` into one `@wp.func`."""

    @wp.func
    def zero(
        cs: Payload, env: int, i: int, vc: wp.float32, dt: wp.float32
    ) -> wp.vec3:
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    links = [c.make_terms(Payload) for c in constraints]
    return fold(zero, links, _make_pair_terms(Payload))


def _make_dof_build_kernels(Payload, constraints):
    """Build the kernels that clear and build every diagonal row.

    Each kernel runs one thread per (env, DOF). The first clears every
    constraint's row. The second builds them unless the DOF is kinematic. A
    kinematic DOF's velocity is prescribed, so its rows stay inactive. The
    third fuses both for unrecorded steps.

    Returns:
        The clear, build, and fused clear-and-build kernels.
    """

    @wp.func
    def noop(ctx: DofBuildContext, cs: Payload, env: int, i: int):
        pass

    pair = _make_pair_void(Payload)
    clear = fold(noop, [c.make_clear_row(Payload) for c in constraints], pair)
    build = fold(noop, [c.make_build_row(Payload) for c in constraints], pair)

    @wp.kernel(module="unique", enable_backward=False)
    def clear_dof_rows(ctx: DofBuildContext, cs: Payload):
        env, i = wp.tid()
        clear(ctx, cs, env, i)

    @wp.kernel(module="unique", enable_backward=True)
    def build_dof_rows(ctx: DofBuildContext, cs: Payload):
        env, i = wp.tid()
        if ctx.dof_kinematic[env * ctx.dof_per_env + i] != 0:
            return
        build(ctx, cs, env, i)

    @wp.kernel(module="unique", enable_backward=False)
    def clear_build_dof_rows(ctx: DofBuildContext, cs: Payload):
        env, i = wp.tid()
        clear(ctx, cs, env, i)
        if ctx.dof_kinematic[env * ctx.dof_per_env + i] != 0:
            return
        build(ctx, cs, env, i)

    return clear_dof_rows, build_dof_rows, clear_build_dof_rows


# -- Clique constraints: the generated paths ---------------------------------
# A clique row's G is needed twice per Newton iteration, at two indexings: the
# per-DOF gradient thread (which has vc) and the Hessian assembly (which has
# the matrix entry). The gradient pass stores it once (the slot-0 DOF writes
# `row_hessian[env, offset + k]`) and the Hessian assemblies read it back.


def _make_clique_grad(Payload, entries):
    """Sum the clique constraints' contributions to one DOF i.

    The result has signature `(cs, env, i, v_env, dt, row_hessian) ->
    vec3(Σ J_ci γ_c, Σ J_ci² G_c, Σ ℓ_c)`, summed over rows c: entry i of
    J_cᵀ γ_c, entry (i, i) of J_cᵀ G_c J_c, and the cost of rows whose
    entry 0 is DOF i. J_ci is the row's total coefficient on DOF i.
    It also stores each row's G_c in `row_hessian` for Hessian assembly.
    """

    @wp.func
    def zero(
        cs: Payload,
        env: int,
        i: int,
        v_env: wp.array2d[wp.float32],
        dt: wp.float32,
        row_hessian: wp.array2d[wp.float32],
    ) -> wp.vec3:
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    def pair(prev, cur):
        @wp.func
        def summed(
            cs: Payload,
            env: int,
            i: int,
            v_env: wp.array2d[wp.float32],
            dt: wp.float32,
            row_hessian: wp.array2d[wp.float32],
        ) -> wp.vec3:
            return prev(cs, env, i, v_env, dt, row_hessian) + cur(
                cs, env, i, v_env, dt, row_hessian
            )

        return summed

    links = [_clique_grad_link(Payload, c, offset) for c, offset in entries]
    return fold(zero, links, pair)


def _clique_grad_link(Payload, c, offset):
    """One clique constraint's per-DOF gradient term, in its own scope."""
    K = int(c.rows())
    W = int(c.WIDTH)
    OFF = int(offset)
    clique_dof = c.make_clique_dof(Payload)
    clique_coef = c.make_clique_coef(Payload)
    terms = c.make_terms(Payload)

    @wp.func
    def one(
        cs: Payload,
        env: int,
        i: int,
        v_env: wp.array2d[wp.float32],
        dt: wp.float32,
        row_hessian: wp.array2d[wp.float32],
    ) -> wp.vec3:
        impulse = wp.float32(0.0)
        hdiag = wp.float32(0.0)
        cost = wp.float32(0.0)
        for k in range(K):
            # Slots of this row that DOF i occupies.
            c_total = wp.float32(0.0)
            first = int(-1)
            for slot in range(W):
                if clique_dof(cs, env, k, slot) == i:
                    c_total += clique_coef(cs, env, k, slot)
                    if first < 0:
                        first = slot
            if first < 0:
                continue

            vc = wp.float32(0.0)
            for slot in range(W):
                vc += (
                    clique_coef(cs, env, k, slot)
                    * v_env[env, clique_dof(cs, env, k, slot)]
                )
            t = terms(cs, env, k, vc, dt)
            impulse += c_total * t[0]
            hdiag += c_total * c_total * t[1]
            if first == 0:
                # The cost and the stored `G` belong to the row; the slot-0 DOF
                # owns both.
                cost += t[2]
                row_hessian[env, OFF + k] = t[1]
        return wp.vec3(impulse, hdiag, cost)

    return one


def _make_clique_line_search(Payload, entries):
    """Sum the clique constraints' line-search terms over their rows.

    The result has signature `(cs, env, tid, stride, v_env, dv_env, alpha,
    dt) -> vec3(dℓ/dα, d²ℓ/dα², ℓ)`. With u = J_c Δv, a row contributes
    dℓ_c/dα = -u γ_c and d²ℓ_c/dα² = u² G_c at v + αΔv. It strides over rows
    rather than DOFs, because u mixes the clique's DOFs.
    """

    @wp.func
    def zero(
        cs: Payload,
        env: int,
        tid: int,
        stride: int,
        v_env: wp.array2d[wp.float32],
        dv_env: wp.array2d[wp.float32],
        alpha: wp.float32,
        dt: wp.float32,
    ) -> wp.vec3:
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    def pair(prev, cur):
        @wp.func
        def summed(
            cs: Payload,
            env: int,
            tid: int,
            stride: int,
            v_env: wp.array2d[wp.float32],
            dv_env: wp.array2d[wp.float32],
            alpha: wp.float32,
            dt: wp.float32,
        ) -> wp.vec3:
            return prev(cs, env, tid, stride, v_env, dv_env, alpha, dt) + cur(
                cs, env, tid, stride, v_env, dv_env, alpha, dt
            )

        return summed

    links = [_clique_ls_link(Payload, c) for c, _ in entries]
    return fold(zero, links, pair)


def _clique_ls_link(Payload, c):
    """One clique constraint's line-search contribution, in its own scope."""
    K = int(c.rows())
    W = int(c.WIDTH)
    clique_dof = c.make_clique_dof(Payload)
    clique_coef = c.make_clique_coef(Payload)
    terms = c.make_terms(Payload)

    @wp.func
    def one(
        cs: Payload,
        env: int,
        tid: int,
        stride: int,
        v_env: wp.array2d[wp.float32],
        dv_env: wp.array2d[wp.float32],
        alpha: wp.float32,
        dt: wp.float32,
    ) -> wp.vec3:
        acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        for k in range(tid, K, stride):
            vc = wp.float32(0.0)
            wc = wp.float32(0.0)
            for slot in range(W):
                dof = clique_dof(cs, env, k, slot)
                coef = clique_coef(cs, env, k, slot)
                w = dv_env[env, dof]
                vc += coef * (v_env[env, dof] + alpha * w)
                wc += coef * w
            t = terms(cs, env, k, vc, dt)
            acc += wp.vec3(-wc * t[0], wc * wc * t[1], t[2])
        return acc

    return one


def _make_clique_hessian_entry(Payload, entries):
    """Sum the clique contributions to off-diagonal Hessian entry (i, j).

    The result has signature `(cs, env, i, j, row_hessian) -> float32` and
    returns Σ J_ci J_cj G_c over rows that couple i and j. Rows sharing a
    DOF pair (e.g. a mimic authored both ways) add.
    """

    @wp.func
    def zero(
        cs: Payload,
        env: int,
        i: int,
        j: int,
        row_hessian: wp.array2d[wp.float32],
    ) -> wp.float32:
        return wp.float32(0.0)

    def pair(prev, cur):
        @wp.func
        def summed(
            cs: Payload,
            env: int,
            i: int,
            j: int,
            row_hessian: wp.array2d[wp.float32],
        ) -> wp.float32:
            return prev(cs, env, i, j, row_hessian) + cur(
                cs, env, i, j, row_hessian
            )

        return summed

    links = [_clique_entry_link(Payload, c, offset) for c, offset in entries]
    return fold(zero, links, pair)


def _clique_entry_link(Payload, c, offset):
    """One clique constraint's off-diagonal entry term, in its own scope."""
    K = int(c.rows())
    W = int(c.WIDTH)
    OFF = int(offset)
    clique_dof = c.make_clique_dof(Payload)
    clique_coef = c.make_clique_coef(Payload)

    @wp.func
    def one(
        cs: Payload,
        env: int,
        i: int,
        j: int,
        row_hessian: wp.array2d[wp.float32],
    ) -> wp.float32:
        acc = wp.float32(0.0)
        for k in range(K):
            G = row_hessian[env, OFF + k]
            if G == wp.float32(0.0):
                continue
            for a in range(W):
                if clique_dof(cs, env, k, a) != i:
                    continue
                for b in range(W):
                    if a == b:
                        continue
                    if clique_dof(cs, env, k, b) == j:
                        acc += (
                            clique_coef(cs, env, k, a)
                            * clique_coef(cs, env, k, b)
                            * G
                        )
        return acc

    return one


def _make_clique_hessian_scatter(Payload, entries):
    """Combine the clique off-diagonal scatters for tiled assembly.

    The result has signature `(cs, env, lane, stride, row_hessian,
    hessian)` and atomically adds J_ci J_cj G_c to `hessian[env, i, j]` for
    i ≠ j, striding over rows. It runs after the tile store, since writing
    into the shared tile would be block-collective. It never touches the
    diagonal, so Jacobi scales read from it afterwards are unaffected.
    """

    @wp.func
    def noop(
        cs: Payload,
        env: int,
        lane: int,
        stride: int,
        row_hessian: wp.array2d[wp.float32],
        hessian: wp.array3d[wp.float32],
    ):
        pass

    def pair(prev, cur):
        @wp.func
        def both(
            cs: Payload,
            env: int,
            lane: int,
            stride: int,
            row_hessian: wp.array2d[wp.float32],
            hessian: wp.array3d[wp.float32],
        ):
            prev(cs, env, lane, stride, row_hessian, hessian)
            cur(cs, env, lane, stride, row_hessian, hessian)

        return both

    links = [_clique_scatter_link(Payload, c, offset) for c, offset in entries]
    return fold(noop, links, pair)


def _clique_scatter_link(Payload, c, offset):
    """One clique constraint's off-diagonal scatter, in its own scope."""
    K = int(c.rows())
    W = int(c.WIDTH)
    OFF = int(offset)
    clique_dof = c.make_clique_dof(Payload)
    clique_coef = c.make_clique_coef(Payload)

    @wp.func
    def one(
        cs: Payload,
        env: int,
        lane: int,
        stride: int,
        row_hessian: wp.array2d[wp.float32],
        hessian: wp.array3d[wp.float32],
    ):
        for k in range(lane, K, stride):
            G = row_hessian[env, OFF + k]
            if G != wp.float32(0.0):
                for a in range(W):
                    for b in range(W):
                        if a != b:
                            wp.atomic_add(
                                hessian,
                                env,
                                clique_dof(cs, env, k, a),
                                clique_dof(cs, env, k, b),
                                clique_coef(cs, env, k, a)
                                * clique_coef(cs, env, k, b)
                                * G,
                            )

    return one


def _make_clique_build_kernels(Payload, entries):
    """Build the kernels that clear and build every clique row.

    Each kernel runs one thread per (env, k), with k up to the largest row
    count; each constraint ignores k past its own rows. The third kernel
    fuses the first two for unrecorded steps.

    Returns:
        The clear, build, and fused clear-and-build kernels.
    """

    @wp.func
    def noop(ctx: DofBuildContext, cs: Payload, env: int, k: int):
        pass

    pair = _make_pair_void(Payload)
    clear = fold(noop, [c.make_clear_row(Payload) for c, _ in entries], pair)
    build = fold(noop, [c.make_build_row(Payload) for c, _ in entries], pair)

    @wp.kernel(module="unique", enable_backward=False)
    def clear_clique_rows(ctx: DofBuildContext, cs: Payload):
        env, k = wp.tid()
        clear(ctx, cs, env, k)

    @wp.kernel(module="unique", enable_backward=True)
    def build_clique_rows(ctx: DofBuildContext, cs: Payload):
        env, k = wp.tid()
        build(ctx, cs, env, k)

    @wp.kernel(module="unique", enable_backward=False)
    def clear_build_clique_rows(ctx: DofBuildContext, cs: Payload):
        env, k = wp.tid()
        clear(ctx, cs, env, k)
        build(ctx, cs, env, k)

    return clear_clique_rows, build_clique_rows, clear_build_clique_rows


__all__ = ["DofBuildContext", "DofConstraint", "DofConstraintSet"]
