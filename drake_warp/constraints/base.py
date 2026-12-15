"""The `Constraint` contract and the body-pair constraint family.

A constraint is one convex term ℓ_c(v_c) of the objective ℓ(v), with
v_c = J_c v + b_c. At a given v_c it supplies ℓ_c [J], the impulse γ_c and
the PSD curvature G_c (see `constraints/__init__.py`). `solve/`
accumulates ℓ_c, -J_cᵀ γ_c and J_cᵀ G_c J_c; a constraint writes only its own
rows and never the solver iterates.

Each constraint keeps its device data in its own `wp.struct` (`Data`). The
fused solver kernels take one aggregate payload struct with one member per
registered constraint (`make_payload_struct`), so each kernel is specialized
to the set of constraints the model has.
"""

from abc import ABC, abstractmethod

import warp as wp

from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.math.arrays import zero_many
from drake_warp.math.scalar import ScalarInput

wp.set_module_options({"enable_backward": False})


class Constraint(ABC):
    """One convex term ℓ_c of the objective; one subclass per type.

    Subclasses declare two class attributes:

        field:  the constraint's member name in the payload struct. A valid
                identifier, unique within the registered set, and written
                literally in the constraint's own Warp functions.
        Data:   its `wp.struct`, holding every array its kernels read or
                write.

    Lifecycle: construct against a model, `allocate` once, `build` once per
    step. Nothing is rebuilt per Newton iteration.
    """

    field: str
    Data: type

    @abstractmethod
    def rows(self) -> int:
        """Return the number of rows this constraint has per environment.

        Zero means the model has no instance of it. `DofConstraintSet` drops
        such a member; `BodyPairConstraintSet` keeps it with an empty slot
        range.
        """

    @abstractmethod
    def allocate(self, layout) -> None:
        """Allocate this constraint's arrays into `self.data`. Called once.

        Args:
            layout: The solve's `intake.maps.Layout` (environment count,
                DOFs and bodies per environment, device).
        """

    @abstractmethod
    def build(self, ctx) -> None:
        """Resolve this step's rows: activation, bias v̂, and R.

        Model arrays are read each step, not snapshotted at construction, so
        in-place edits (e.g. domain randomization) take effect.

        Args:
            ctx: The family's build context (`DofBuildContext` or
                `BodyPairBuildContext`).
        """


class BodyPairConstraint(Constraint):
    """A constraint on the relative motion of two bodies A and B.

    Its constraint velocity is v_c = V_ABcm_W with Jacobian
    J_c = J_B - Φ(p_AcmBcm_W) J_A, built implicitly from the body Jacobians
    in `DynamicsResult.body_jacobian` (`pairs.pair_jacobian_column`). Each
    row is one slot of the shared `BodyPairSlots`, and every member writes
    ℓ_c, Γ_BBcm_W, -Γ_AAcm_W and the 6x6 G_c into the shared
    `BodyPairPools`. `solve/` therefore accumulates contact and loop closures
    together, as one dense n x 6S by 6S x n contraction per environment.

    `rows()` is the member's slot count. Besides `rows`, `allocate` and
    `build`, a member implements:

        seat_slots(slots, base)      record the shared slots and its base
        evaluate(pools, active, dt)  write ℓ_c, Γ and G_c at the iterate
        make_ls_terms(Payload)       its `@wp.func` for the fused line search

    The lifecycle is `seat_slots`, `allocate`, then per step `build`, then
    `evaluate` at every Newton iterate.
    """

    #: Whether every slot of this constraint is a candidate every step. The
    #: one member that compacts its active slots to the front of its range
    #: (contact) sets this False and is placed last, so that
    #: `env_active_count` bounds a single active prefix.
    ALWAYS_ACTIVE = True

    @abstractmethod
    def seat_slots(self, slots, base: int) -> None:
        """Record the shared slot struct and this member's slot range.

        Called once, before `allocate`. The member owns slots
        `[base, base + rows())` and writes their topology in `build`.

        Args:
            slots: The family's `BodyPairSlots`.
            base: The first slot this member owns.
        """

    @abstractmethod
    def evaluate(self, pools, active, dt: ScalarInput) -> None:
        """Write each owned slot's ℓ_c, impulses and G_c at the iterate.

        Called once per Newton iterate. Reads `pools.V_WBcm_W`.

        Args:
            pools: The shared `BodyPairPools`.
            active: int [E]; 1 where the environment has not converged.
            dt: Time step h [s].
        """

    @abstractmethod
    def make_ls_terms(self, Payload):
        """Return this member's `@wp.func` for the fused line search.

        The function has signature `(pairs, cp, env, tid, stride, alpha, dt,
        V_WBcm_W, delta_V_WBcm_W, delta_V_ABcm_W) -> vec3` and returns
        `(dℓ_c/dα, d²ℓ_c/dα², ℓ_c)` at v + αΔv, summed over the rows
        `tid, tid + stride, ...`. `delta_V_WBcm_W` and `delta_V_ABcm_W` are
        the body and slot images of Δv. It reads its data as
        `cp.<field>`.

        Args:
            Payload: The family's payload struct type.
        """


class BodyPairConstraintSet:
    """A model's body-pair constraints, their shared slots and lifecycle.

    Lays out the members' slots, allocates them, builds them each step, and
    folds them into one payload struct and one line-search function. Unlike
    `DofConstraintSet`, it keeps members with zero rows, so a model without
    collision-eligible pairs still has seated contact data and launches
    sized for zero slots.

    Members own consecutive ranges `[base, base + rows())`: always-active
    members first, in registration order, then the single compacting member
    (contact), so that `env_active_count` bounds one active prefix.

    Args:
        constraints: The `BodyPairConstraint` members.
        dynamics: The `Dynamics` stage, which owns the body Jacobians.

    Raises:
        ValueError: If more than one member compacts its slots.
    """

    def __init__(self, constraints, dynamics):
        self.dynamics = dynamics
        layout = dynamics.layout
        self.layout = layout
        self.device = layout.device

        members = list(constraints)
        compacting = [c for c in members if not c.ALWAYS_ACTIVE]
        if len(compacting) > 1:
            raise ValueError(
                "At most one body-pair constraint may compact its active "
                "slots, because `env_active_count` is a single prefix over "
                "the shared slot range; got "
                f"{[type(c).__name__ for c in compacting]}."
            )
        # Stable partition: always-active members keep their order at the front,
        # the compacting one (if any) goes last.
        self.constraints = [c for c in members if c.ALWAYS_ACTIVE] + compacting

        bases = []
        base = 0
        for c in self.constraints:
            bases.append(base)
            base += int(c.rows())
        self.num_slots = base

        E = layout.num_envs
        S = max(self.num_slots, 1)
        dev = self.device
        self.slot_body_b_local = wp.zeros((E, S), dtype=int, device=dev)
        self.slot_body_a_local = wp.full((E, S), -1, dtype=int, device=dev)
        self.slot_p_AcmBcm_W = wp.zeros((E, S), dtype=wp.vec3, device=dev)
        self.slot_active = wp.zeros((E, S), dtype=int, device=dev)
        # Seeded with the whole range for a set with no compacting member;
        # contact overwrites it with its base plus its active count.
        self.env_active_count = wp.full(
            E, self.num_slots, dtype=int, device=dev
        )
        self.body_active = wp.zeros(layout.body_count, dtype=int, device=dev)

        slots = BodyPairSlots()
        slots.num_slots = int(self.num_slots)
        slots.bodies_per_env = int(layout.bodies_per_env)
        slots.body_b_local = self.slot_body_b_local
        slots.body_a_local = self.slot_body_a_local
        slots.p_AcmBcm_W = self.slot_p_AcmBcm_W
        slots.active = self.slot_active
        slots.env_active_count = self.env_active_count
        slots.body_active = self.body_active
        self.slots = slots

        # Seating precedes allocation: a member sizes its per-slot pools by the
        # shared slot count, which is known only after every `rows()` call.
        for c, b in zip(self.constraints, bases, strict=True):
            c.seat_slots(slots, b)
        for c in self.constraints:
            c.allocate(layout)

        # Flat view, so the per-step clear with `body_active` is one launch.
        self._active_flat = self.slot_active.reshape(E * S)

        self.Payload = make_payload_struct(
            self.constraints, name="BodyPairPayload"
        )
        self.payload = self.Payload()
        self.ls_terms = _make_pair_ls_terms(self.Payload, self.constraints)
        self._seat_payloads()

    def _seat_payloads(self) -> None:
        """Copy each constraint's data into the payload struct.

        Struct assignment copies scalar fields by value; array fields share
        storage. Re-seat after changing any host-side scalar.
        """
        for c in self.constraints:
            setattr(self.payload, c.field, c.data)

    def __bool__(self) -> bool:
        return bool(self.constraints)

    def __iter__(self):
        return iter(self.constraints)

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

    def build(self, ctx) -> None:
        """Build every member's slots for this step.

        Clears the family-wide `active` and `body_active` masks, lets each
        member build and flag its slots and bodies, then assembles the body
        Jacobians once for the flagged bodies. No `build` reads J.

        Args:
            ctx: The `BodyPairBuildContext` for this step.
        """
        zero_many(self._active_flat, self.body_active)
        for c in self.constraints:
            c.build(ctx)
        self._seat_payloads()
        self.dynamics.assemble_jacobian(self.body_active)

    def evaluate(self, pools, active, dt: ScalarInput) -> None:
        """Write every member's ℓ_c, impulses and G_c at the iterate."""
        for c in self.constraints:
            c.evaluate(pools, active, dt)


def make_payload_struct(constraints, name="ConstraintPayload"):
    """Build a `wp.struct` type with one member per constraint.

    Member `c.field` has type `c.Data`. Kernels compiled against the result
    are specialized to this set of constraints.

    Args:
        constraints: The registered constraints.
        name: The struct's type name.

    Returns:
        The new `wp.struct` type.

    Raises:
        ValueError: If two constraints share a `field`.
    """
    fields = {}
    for c in constraints:
        if c.field in fields:
            raise ValueError(
                f"Two constraints both claim the payload field {c.field!r}: "
                f"{fields[c.field]} and {type(c).__name__}. Each constraint's "
                "`field` names its own member of the payload struct and must "
                "be unique."
            )
        fields[c.field] = type(c).__name__
    annotations = {c.field: c.Data for c in constraints}
    cls = type(name, (), {"__annotations__": annotations})
    return wp.struct(cls)


def fold(zero, links, pair):
    """Compose Warp functions into one that combines all their results.

    Returns `pair(...pair(pair(zero, links[0]), links[1])..., links[-1])`.
    The caller supplies `pair` because Warp has no varargs, so the combining
    function can only be written where the signature is known.

    `pair` must define its inner `@wp.func` in a fresh scope per call. A
    function defined directly in the loop body would capture closure cells
    that later iterations reassign, and would end up calling itself.

    Args:
        zero: `@wp.func` returning the identity (or doing nothing).
        links: `@wp.func`s with the same signature as `zero`.
        pair: `pair(prev, cur)` returns a `@wp.func` that calls both and
            combines (sums, or runs in order) their results.

    Returns:
        The composed `@wp.func`.
    """
    acc = zero
    for link in links:
        acc = pair(acc, link)
    return acc


def _make_pair_ls_terms(Payload, constraints):
    """Sum every member's `make_ls_terms` function into one `@wp.func`.

    The result returns `(dℓ/dα, d²ℓ/dα², ℓ)` summed over all body-pair
    slots; see `BodyPairConstraint.make_ls_terms` for the signature. The
    line search evaluates all constraints inside one cooperative-tile block
    per environment, so it needs one function rather than one per type.
    """

    @wp.func
    def zero(
        pairs: BodyPairSlots,
        cp: Payload,
        env: int,
        tid: int,
        stride: int,
        alpha: wp.float32,
        dt: wp.float32,
        V_WBcm_W: wp.array[wp.spatial_vector],
        delta_V_WBcm_W: wp.array[wp.spatial_vector],
        delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
    ) -> wp.vec3:
        return wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

    def pair(prev, cur):
        @wp.func
        def summed(
            pairs: BodyPairSlots,
            cp: Payload,
            env: int,
            tid: int,
            stride: int,
            alpha: wp.float32,
            dt: wp.float32,
            V_WBcm_W: wp.array[wp.spatial_vector],
            delta_V_WBcm_W: wp.array[wp.spatial_vector],
            delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
        ) -> wp.vec3:
            return prev(
                pairs,
                cp,
                env,
                tid,
                stride,
                alpha,
                dt,
                V_WBcm_W,
                delta_V_WBcm_W,
                delta_V_ABcm_W,
            ) + cur(
                pairs,
                cp,
                env,
                tid,
                stride,
                alpha,
                dt,
                V_WBcm_W,
                delta_V_WBcm_W,
                delta_V_ABcm_W,
            )

        return summed

    links = [c.make_ls_terms(Payload) for c in constraints]
    return fold(zero, links, pair)


__all__ = [
    "BodyPairConstraint",
    "BodyPairConstraintSet",
    "Constraint",
    "fold",
    "make_payload_struct",
]
