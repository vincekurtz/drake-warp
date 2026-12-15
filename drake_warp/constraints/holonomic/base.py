"""Host lifecycle shared by the loop-closure constraints.

The base finds each member's joints, uploads the per-row joint and body
indices, and launches its build and evaluate kernels. A subclass supplies:

    JOINT_TYPE, NAME    the Newton joint type it reads; its name in messages
    field, Data         its payload member name and `wp.struct`
    build_kernel        per-step residual, v̂, R⁻¹ and slot topology
    eval_kernel         ℓ_c, impulse and curvature at the iterate
    allocate_state      allocation of its per-step arrays
    make_ls_terms       its line-search link
    select_rows         optional narrowing of joints of that type
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np
import warp as wp

from drake_warp.constraints.base import BodyPairConstraint
from drake_warp.intake.tree import loop_closure_joints
from drake_warp.math.scalar import scalar_input
from drake_warp.params import DrakeParams

wp.set_module_options({"enable_backward": False})


def _holonomic_rows(model, layout, joint_type, name: str, select=None):
    """Find the loop-closing joints of one type and their body pairs.

    Body B is the joint's child; body A is its parent, or -1 for the world.

    Args:
        model: The Newton model.
        layout: The solver's `Layout`.
        joint_type: The `newton.JointType` to select.
        name: Constraint name for error messages.
        select: Optional bool array over joints that further narrows the
            selection (used for D6 universal joints).

    Returns:
        `None` if there are no such joints, else three int32 arrays of shape
        [E, R]: global joint index, env-local B index, env-local A index.

    Raises:
        NotImplementedError: If a joint's bodies lie in different worlds or
            worlds have different numbers of rows.
    """
    joint_type_np = np.asarray(model.joint_type.numpy()).reshape(-1)
    closures = [
        c
        for c in loop_closure_joints(model)
        if int(joint_type_np[c.joint]) == int(joint_type)
        and (select is None or bool(select[c.joint]))
    ]
    if not closures:
        return None

    num_envs = int(layout.num_envs)
    bodies_per_env = int(layout.bodies_per_env)
    per_env: list[list[tuple[int, int, int]]] = [[] for _ in range(num_envs)]
    spanning: list[int] = []
    for c in closures:
        env = c.child // bodies_per_env
        if c.parent >= 0 and c.parent // bodies_per_env != env:
            spanning.append(c.joint)
            continue
        parent_local = -1 if c.parent < 0 else c.parent - env * bodies_per_env
        per_env[env].append(
            (c.joint, c.child - env * bodies_per_env, parent_local)
        )

    if spanning:
        raise NotImplementedError(
            "SolverDrake partitions bodies into equal-sized worlds, so a "
            f"joint's two bodies must live in the same one; {name} joints "
            f"{spanning} span two worlds."
        )

    counts = {len(rows) for rows in per_env}
    if len(counts) != 1:
        raise NotImplementedError(
            f"Every world must carry the same number of {name} constraints; "
            f"got {sorted(len(rows) for rows in per_env)}. DrakeWarp sizes "
            "every per-environment buffer alike, so an uneven set has no "
            "layout. Build the worlds from one `ModelBuilder` and replicate it."
        )

    rows_per_env = counts.pop()
    out = tuple(
        np.zeros((num_envs, rows_per_env), dtype=np.int32) for _ in range(3)
    )
    for env, rows in enumerate(per_env):
        for k, values in enumerate(rows):
            for array, value in zip(out, values, strict=True):
                array[env, k] = value
    return out


class HolonomicConstraint(BodyPairConstraint):
    """A body-pair constraint on the residual between frames P and Q.

    Rows are the model's loop-closing joints of type `JOINT_TYPE`, one per
    joint. The set of rows is fixed, so `ALWAYS_ACTIVE` is true.

    Args:
        dynamics: The solver's `Dynamics`.
        config: Solver parameters; `config.beta` sets β.

    Raises:
        TypeError: If `config` is not a `DrakeParams`.
    """

    #: The `newton.JointType` whose loop closures this constraint states.
    JOINT_TYPE: object
    #: The constraint's name in construction-time messages.
    NAME: str
    #: `@wp.kernel(dim=(E, R))` building this step's rows. Its arguments are
    #: `build_inputs` followed by `build_extra_inputs`.
    build_kernel: object
    #: `@wp.kernel(dim=(E, R))` writing ℓ_c, impulse and curvature.
    eval_kernel: object

    def __init__(
        self,
        dynamics,
        *,
        # No default: `DrakeParams` is the single definition of every
        # solver default.
        config: DrakeParams,
    ):
        if not isinstance(config, DrakeParams):
            raise TypeError(
                f"{type(self).__name__} requires a DrakeParams, got "
                f"{type(config).__name__}."
            )
        self.dynamics = dynamics
        self.model = dynamics.model
        self.device = dynamics.device
        self.free_motion = dynamics.free_motion
        self.layout = dynamics.layout
        self.num_envs = self.layout.num_envs
        self.bodies_per_env = self.layout.bodies_per_env
        self.config = config

        # Which joint each row comes from and which bodies it ties. Structural,
        # so read once; the build kernel re-reads the joint's two frames from
        # the model arrays every step.
        self._rows = _holonomic_rows(
            self.model,
            self.layout,
            self.JOINT_TYPE,
            self.NAME,
            self.select_rows(),
        )
        self.num_rows = 0 if self._rows is None else int(self._rows[0].shape[1])
        self._arrays: list = []

    def select_rows(self):
        """Return a bool mask over joints narrowing `JOINT_TYPE`, or `None`.

        `None` selects every loop closure of that type.
        """
        return None

    # -- Sizing and allocation ---------------------------------------------

    def rows(self) -> int:
        """Return the number of rows R per environment (0 if none)."""
        return int(self.num_rows)

    def seat_slots(self, slots, base: int) -> None:
        self.slots = slots
        self.slot_base = int(base)

    def seat(self, d, name: str, dtype) -> None:
        """Allocate a zeroed [E, R] array as both `d.<name>` and `self.<name>`.

        Kernels read the struct member and host code reads the attribute; both
        refer to the same storage.
        """
        array = wp.zeros(
            (self.num_envs, max(self.num_rows, 1)),
            dtype=dtype,
            device=self.device,
        )
        setattr(d, name, array)
        setattr(self, name, array)
        self._arrays.append(array)

    @abstractmethod
    def allocate_state(self, d) -> None:
        """Allocate the per-step arrays of `d` with `seat`."""

    def allocate(self, layout) -> None:
        d = self.Data()
        d.slot_base = int(self.slot_base)
        d.num_rows = int(self.num_rows)
        d.bodies_per_env = int(self.bodies_per_env)
        d.joint = self._upload(0)
        d.body_b_local = self._upload(1)
        d.body_a_local = self._upload(2)
        # Also named on the constraint: tests and the buffer report read them,
        # and a `wp.struct` member is not introspectable by name.
        self.joint = d.joint
        self.body_b_local = d.body_b_local
        self.body_a_local = d.body_a_local
        self.allocate_state(d)
        self.data = d

    def _upload(self, index):
        if self._rows is None:
            array = wp.full(
                (self.num_envs, max(self.num_rows, 1)),
                -1,
                dtype=int,
                device=self.device,
            )
        else:
            array = wp.array(self._rows[index], dtype=int, device=self.device)
        self._arrays.append(array)
        return array

    # -- Per-step build -----------------------------------------------------

    def build_inputs(self, ctx) -> list:
        """Return the leading arguments shared by every `build_kernel`.

        Model arrays are passed by reference, so in-place edits to joint
        frames or masses take effect on the next step.
        """
        return [
            self.data,
            self.slots,
            scalar_input(ctx.dt),
            scalar_input(self.config.beta),
            self.model.joint_X_p,
            self.model.joint_X_c,
            self.free_motion.body_q,
            self.model.body_com,
            self.model.body_mass,
            self.dynamics.body_cols,
        ]

    def build_extra_inputs(self) -> list:
        """Return extra model arrays this member's build kernel reads."""
        return []

    def build(self, ctx) -> None:
        """Compute this step's residual, v̂, R⁻¹ and slot topology.

        Must run after `Dynamics` has computed `body_q` for this step.

        Args:
            ctx: The `BodyPairBuildContext`; only `ctx.dt` (h) is read.
        """
        if self.num_rows == 0:
            return
        wp.launch(
            self.build_kernel,
            dim=(self.num_envs, self.num_rows),
            inputs=self.build_inputs(ctx) + self.build_extra_inputs(),
            device=self.device,
        )

    # -- Per-iteration contract ---------------------------------------------

    def evaluate(self, pools, active, dt: float) -> None:
        """Write each row's ℓ_c, impulse and curvature at the current iterate.

        Args:
            pools: The shared `BodyPairPools`.
            active: [E] per-environment Newton mask.
            dt: Unused; h enters only through v̂ and R⁻¹ at build time.
        """
        if self.num_rows == 0:
            return
        wp.launch(
            self.eval_kernel,
            dim=(self.num_envs, self.num_rows),
            inputs=[
                active,
                self.slots,
                self.data,
                pools.V_WBcm_W,
                pools.cost,
                pools.Gamma_BBcm_W,
                pools.minus_Gamma_AAcm_W,
                pools.G_ww,
                pools.G_wv,
                pools.G_vv,
            ],
            device=self.device,
        )


__all__ = ["HolonomicConstraint"]
