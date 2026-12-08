"""Index maps, world layout, and capability gates built from a Newton model.

Maps are built in NumPy at construction and uploaded as `wp.array`s;
nothing here runs per step.

Body Jacobians map v to V_WBcm_W. Each body owns six consecutive
[linear; angular] components per supporting tree DOF in Newton order.
The velocity view includes kinematic bodies. The constraint view empties
their blocks so constraint impulses do not act on prescribed DOFs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
from newton import BodyFlags, JointTargetMode, JointType

from drake_warp.intake.field_readers import (
    dof_has_authored_limit,
    dof_has_authored_velocity_limit,
)
from drake_warp.intake.tree import loop_closure_joints


@dataclass(frozen=True)
class DofIndexMaps:
    """Per-DOF maps into the model's coordinate arrays."""

    dof_coord_index: (
        wp.array
    )  # int [dof_count]: coordinate index of a PRISMATIC, REVOLUTE, or D6
    #   DOF; -1 for other joint types.
    limit_supported: wp.array  # int [dof_count]: 1 for a scalar-coordinate
    #   DOF, whether or not a limit is authored.


@dataclass(frozen=True)
class BodyDofMaps:
    """Per-body and per-articulation maps into the packed `J` and `M`.

    Per-body arrays are [body_count]; see the module docstring for the `J`
    layout. The unprefixed body fields are the constraint view, in which a
    kinematic body has an empty block (`body_src_row_start = -1`,
    `body_cols = 0`), so no impulse or Hessian term reaches it. The
    `velocity_` fields are the full layout, used to evaluate a kinematic
    body's prescribed velocity. The two views differ only on kinematic
    bodies.

    Articulation fields: `env_articulation_ids` [E, max_articulations_per_env]
    lists each environment's articulations (-1 padded),
    `env_articulation_count` [E] counts them, and
    `articulation_local_dof_start` [articulation_count] is each
    articulation's first env-local DOF.
    """

    body_src_row_start: wp.array
    body_local_dof_start: wp.array
    body_cols: wp.array
    velocity_src_row_start: wp.array
    velocity_cols: wp.array
    max_articulations_per_env: int
    env_articulation_ids: wp.array
    env_articulation_count: wp.array
    articulation_local_dof_start: wp.array
    # Per global DOF [dof_count], the DOF's row of the block-diagonal M: its
    # offset in free motion's packed `M`, the env-local DOF where its
    # articulation block starts, and the block width. A dummy DOF has
    # `dof_block_rows == 0`. Used to apply A row by row without a dense
    # [E, N, N] matrix.
    dof_m_row_start: wp.array
    dof_block_start: wp.array
    dof_block_rows: wp.array


@dataclass(frozen=True)
class Layout:
    """Sizes that dimension every stage.

    `num_envs` is E (Newton's `world_count`). The `*_count` fields are
    totals over all environments; the `*_per_env` fields are per
    environment. `device` is the model's Warp device.
    """

    num_envs: int
    body_count: int
    bodies_per_env: int
    dof_count: int
    dof_per_env: int
    device: object

    @classmethod
    def of(cls, model) -> Layout:
        num_envs = max(int(model.world_count), 1)
        body_count = int(model.body_count)
        dof_count = int(model.joint_dof_count)
        _check_world_layout(model, num_envs, body_count, dof_count)
        return cls(
            num_envs=num_envs,
            body_count=body_count,
            bodies_per_env=body_count // num_envs,
            dof_count=dof_count,
            dof_per_env=dof_count // num_envs,
            device=model.device,
        )


def _check_world_layout(
    model, num_envs: int, body_count: int, dof_count: int
) -> None:
    """Reject models whose worlds are not equal, contiguous replicas.

    Bodies, joints, articulations, and DOFs must split into E equal
    contiguous blocks in world order; joints may connect only bodies of
    their own world; and every world must share the same env-local joint
    topology, types, DOF layout, and articulation ranges.

    Raises:
        NotImplementedError: The layout is not replicated.
    """

    def reject(detail):
        raise NotImplementedError(
            "SolverDrake requires replicated worlds with equal contiguous "
            "body, joint, articulation and DOF blocks and matching topology: "
            + detail
        )

    if (
        body_count <= 0
        or dof_count <= 0
        or body_count % num_envs
        or dof_count % num_envs
    ):
        reject(
            "body and DOF counts must be positive and divisible by world_count."
        )
    bodies_per_env = body_count // num_envs
    dofs_per_env = dof_count // num_envs
    blocks = {}
    for kind, count in (
        ("body", body_count),
        ("joint", int(model.joint_count)),
        ("articulation", int(model.articulation_count)),
    ):
        if count % num_envs:
            reject(f"{kind} counts differ between worlds.")
        size = count // num_envs
        actual = np.asarray(
            getattr(model, f"{kind}_world").numpy(), dtype=np.int64
        )
        expected = np.repeat(np.arange(num_envs), size)
        # A single-world model may place any entry in global world -1.
        if num_envs == 1:
            actual = np.where(actual == -1, 0, actual)
        if not np.array_equal(actual, expected):
            reject(
                f"{kind}_world does not describe equal contiguous world blocks."
            )
        blocks[kind] = size

    joints_per_env = blocks["joint"]
    qd_start = np.asarray(model.joint_qd_start.numpy(), dtype=np.int64)
    dims = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int64)
    if not np.array_equal(np.diff(qd_start), dims.sum(axis=1)):
        reject("joint DOF offsets disagree with joint_dof_dim.")
    for env in range(num_envs):
        lo, hi = env * joints_per_env, (env + 1) * joints_per_env
        if (
            qd_start[lo] != env * dofs_per_env
            or qd_start[hi] != (env + 1) * dofs_per_env
        ):
            reject("joint DOF offsets do not match world blocks.")

    parent = np.asarray(model.joint_parent.numpy(), dtype=np.int64)
    child = np.asarray(model.joint_child.numpy(), dtype=np.int64)
    types = np.asarray(model.joint_type.numpy(), dtype=np.int64)
    art_start = np.asarray(model.articulation_start.numpy(), dtype=np.int64)
    arts_per_env = blocks["articulation"]
    reference = None
    for env in range(num_envs):
        lo, hi = env * joints_per_env, (env + 1) * joints_per_env
        body_lo, body_hi = env * bodies_per_env, (env + 1) * bodies_per_env
        p, c = parent[lo:hi], child[lo:hi]
        if np.any((c < body_lo) | (c >= body_hi)) or np.any(
            (p != -1) & ((p < body_lo) | (p >= body_hi))
        ):
            reject("joint topology connects bodies outside its world.")
        art_begin, art_end = env * arts_per_env, (env + 1) * arts_per_env
        a = art_start[art_begin : art_end + 1]
        if a.size == 0 or a[0] != lo or a[-1] != hi:
            reject("articulation topology does not match joint world blocks.")
        topology = (
            np.where(p == -1, -1, p - body_lo),
            c - body_lo,
            types[lo:hi],
            dims[lo:hi],
            qd_start[lo : hi + 1] - env * dofs_per_env,
            a - lo,
        )
        if reference is not None and any(
            not np.array_equal(x, y)
            for x, y in zip(reference, topology, strict=True)
        ):
            reject("joint or articulation topology differs between worlds.")
        reference = topology


def dof_index_maps(model, device) -> DofIndexMaps:
    """Build `DofIndexMaps` on `device`."""
    dof_coord_index, limit_supported = dof_index_arrays(model)
    return DofIndexMaps(
        dof_coord_index=wp.array(dof_coord_index, dtype=int, device=device),
        limit_supported=wp.array(limit_supported, dtype=int, device=device),
    )


def kinematic_body_flags(model) -> np.ndarray:
    """Return bool [body_count], True for bodies flagged `KINEMATIC`.

    A model without `body_flags` has only dynamic bodies.
    """
    body_count = max(int(model.body_count), 0)
    mask = np.zeros(body_count, dtype=bool)
    flags = getattr(model, "body_flags", None)
    if flags is None or body_count == 0:
        return mask
    values = np.asarray(flags.numpy(), dtype=np.int64).reshape(-1)[:body_count]
    mask[: values.size] = (values & int(BodyFlags.KINEMATIC)) != 0
    return mask


def kinematic_dof_flags(model) -> np.ndarray:
    """Return int [dof_count], 1 on DOFs of joints with a kinematic child.

    Since each connected tree is entirely kinematic or entirely dynamic, the
    flagged DOFs form whole articulations and A is block diagonal across the
    split. With no applied force and no constraint on these rows, the solve
    returns v_i = v_n,i exactly.
    """
    dof_count = int(model.joint_dof_count)
    flags = np.zeros(dof_count, dtype=np.int32)
    kinematic = kinematic_body_flags(model)
    if not kinematic.any() or dof_count <= 0:
        return flags
    joint_child = np.asarray(model.joint_child.numpy(), dtype=np.int64).reshape(
        -1
    )
    dof_start, dof_span = joint_dof_spans(model)
    for joint, child in enumerate(joint_child):
        if child < 0 or child >= kinematic.size or not kinematic[child]:
            continue
        start = int(dof_start[joint])
        stop = min(start + int(dof_span[joint]), dof_count)
        flags[start:stop] = 1
    return flags


def dof_index_arrays(model) -> tuple[np.ndarray, np.ndarray]:
    """Return the NumPy arrays behind `DofIndexMaps`.

    Returns:
        `(dof_coord_index, limit_supported)`, int32 [dof_count]. A DOF is
        scalar-coordinate when its joint is PRISMATIC, REVOLUTE, or D6 and
        has as many coordinates as DOFs.
    """
    dof_count = int(model.joint_dof_count)
    dof_coord_index = np.full(dof_count, -1, dtype=np.int32)
    limit_supported = np.zeros(dof_count, dtype=np.int32)

    joint_type = model.joint_type.numpy()
    joint_q_start = model.joint_q_start.numpy()
    joint_qd_start = model.joint_qd_start.numpy()
    joint_dof_dim = model.joint_dof_dim.numpy()
    supported_types = {
        int(JointType.PRISMATIC),
        int(JointType.REVOLUTE),
        int(JointType.D6),
    }

    joint_count = int(joint_type.shape[0])
    joint_q_start = np.asarray(joint_q_start, dtype=np.int64).reshape(-1)
    joint_qd_start = np.asarray(joint_qd_start, dtype=np.int64).reshape(-1)
    joint_dof_dim = np.asarray(joint_dof_dim, dtype=np.int64)
    axis_count = joint_dof_dim[:, 0] + joint_dof_dim[:, 1]
    coord_count = (
        joint_q_start[1 : joint_count + 1] - joint_q_start[:joint_count]
    )
    # A diagonal per-dof limit is exact only when each dof is the rate of
    # its own scalar coordinate (`qd_i = d/dt q_i`), which holds for the
    # three types above but not for BALL (quaternion coordinate) or
    # DISTANCE (limit on ||p||); `intake/support.py` refuses those. Gating
    # on the coordinate count rather than the type list keeps a new joint
    # type from inheriting the property.
    coords_are_per_dof = coord_count == axis_count

    # One entry per (supported joint, axis), vectorized over all joints.
    joints = np.flatnonzero(np.isin(joint_type, list(supported_types)))
    counts = axis_count[joints]
    owner = np.repeat(joints, counts)
    axis = np.arange(owner.size) - np.repeat(np.cumsum(counts) - counts, counts)
    dof = joint_qd_start[owner] + axis
    keep = (dof >= 0) & (dof < dof_count)
    dof, owner, axis = dof[keep], owner[keep], axis[keep]
    dof_coord_index[dof] = joint_q_start[owner] + axis
    limit_supported[dof] = coords_are_per_dof[owner]

    return dof_coord_index, limit_supported


def friction_supported_dofs(model) -> np.ndarray:
    """Return int [dof_count], 1 on DOFs that may carry joint dry friction
    or a passive spring.

    These are the scalar-coordinate DOFs of tree joints. FREE, BALL, and
    DISTANCE velocities are components of a spatial velocity, so a
    per-component friction bound would depend on the basis, and their
    coordinates are not per-DOF positions a scalar spring can act on.
    Loop-closing joints have only dummy DOFs.
    """
    _, supported = dof_index_arrays(model)
    joint_qd_start = np.asarray(model.joint_qd_start.numpy()).reshape(-1)
    for closure in loop_closure_joints(model):
        lo = int(joint_qd_start[closure.joint])
        hi = int(joint_qd_start[closure.joint + 1])
        supported[lo:hi] = 0
    return supported


def joint_dof_spans(model) -> tuple[np.ndarray, np.ndarray]:
    """Return `(start, count)`, int64 [joint_count], of each joint's DOFs."""
    joint_qd_start = np.asarray(
        model.joint_qd_start.numpy(), dtype=np.int64
    ).reshape(-1)
    joint_dof_dim = np.asarray(model.joint_dof_dim.numpy(), dtype=np.int64)
    counts = joint_dof_dim[:, 0] + joint_dof_dim[:, 1]
    return joint_qd_start, counts


def model_can_have_drive_terms(model) -> bool:
    """Return whether any DOF has a position or velocity target mode."""
    modes = model.joint_target_mode.numpy()
    return bool(
        np.isin(
            modes,
            [
                int(JointTargetMode.POSITION),
                int(JointTargetMode.VELOCITY),
                int(JointTargetMode.POSITION_VELOCITY),
            ],
        ).any()
    )


def model_can_have_limit_terms(model, limit_supported: wp.array) -> bool:
    """Return whether any DOF has an enforceable position limit.

    That is a scalar-coordinate DOF with `joint_limit_ke > 0` and at least
    one authored bound.
    """
    limit_supported = np.asarray(
        limit_supported.numpy(), dtype=np.int64
    ).reshape(-1)
    lower = np.asarray(
        model.joint_limit_lower.numpy(), dtype=np.float64
    ).reshape(-1)
    upper = np.asarray(
        model.joint_limit_upper.numpy(), dtype=np.float64
    ).reshape(-1)
    ke = np.asarray(model.joint_limit_ke.numpy(), dtype=np.float64).reshape(-1)
    count = min(limit_supported.size, lower.size, upper.size, ke.size)
    if count <= 0:
        return False
    active = (
        (limit_supported[:count] != 0)
        & (ke[:count] > 0.0)
        & dof_has_authored_limit(lower[:count], upper[:count])
    )
    return bool(np.any(active))


def model_can_have_velocity_limit_terms(
    model, limit_supported: wp.array
) -> bool:
    """Return whether any scalar-coordinate DOF has a velocity limit.

    Unlike position limits, this does not require `joint_limit_ke > 0`.
    """
    velocity_limit = getattr(model, "joint_velocity_limit", None)
    if velocity_limit is None:
        return False
    limit_supported = np.asarray(
        limit_supported.numpy(), dtype=np.int64
    ).reshape(-1)
    vmax = np.asarray(velocity_limit.numpy(), dtype=np.float64).reshape(-1)
    count = min(limit_supported.size, vmax.size)
    if count <= 0:
        return False
    active = (limit_supported[:count] != 0) & dof_has_authored_velocity_limit(
        vmax[:count]
    )
    return bool(np.any(active))


def _any_positive_on(values, supported: wp.array) -> bool:
    """Return whether a per-DOF array is positive on any supported DOF."""
    if values is None:
        return False
    supported = np.asarray(supported.numpy(), dtype=np.int64)
    values = np.asarray(values.numpy(), dtype=np.float64).reshape(-1)
    count = min(supported.size, values.size)
    return bool(np.any((supported[:count] != 0) & (values[:count] > 0.0)))


def model_can_have_friction_terms(model, friction_supported: wp.array) -> bool:
    """Return whether any supported DOF has positive `joint_friction`."""
    return _any_positive_on(
        getattr(model, "joint_friction", None), friction_supported
    )


def model_can_have_spring_terms(model, spring_supported: wp.array) -> bool:
    """Return whether any supported DOF has positive `joint_stiffness`."""
    if getattr(model, "joint_rest_q", None) is None:
        return False
    return _any_positive_on(
        getattr(model, "joint_stiffness", None), spring_supported
    )


def _constraint_view(
    model,
    velocity_src_row_start: np.ndarray,
    velocity_cols: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the velocity layout with each kinematic body's block emptied.

    A zero-width support interval excludes constraint responses. Both
    fields are cleared to keep the invariant
    `body_src_row_start < 0 <=> body_cols == 0`.
    """
    src = velocity_src_row_start.copy()
    cols = velocity_cols.copy()
    kinematic = kinematic_body_flags(model)
    src[kinematic] = -1
    cols[kinematic] = 0
    return src, cols


def refresh_kinematic_body_maps(maps: BodyDofMaps, model) -> None:
    """Recompute the constraint view of `maps` from the current body flags.

    Writes in place, so captured graphs that read these arrays observe the
    change. The velocity view is structural and unchanged.
    """
    src, cols = _constraint_view(
        model,
        maps.velocity_src_row_start.numpy(),
        maps.velocity_cols.numpy(),
    )
    maps.body_src_row_start.assign(src)
    maps.body_cols.assign(cols)


def body_dof_maps(model, free_motion, layout) -> BodyDofMaps:
    """Build `BodyDofMaps` from free motion's packed `J` and `M` layout.

    Args:
        model: The Newton model.
        free_motion: The `FreeMotion` that owns the packed `J` and `M`.
        layout: The model's `Layout`.

    Returns:
        The maps, on the layout's device.
    """
    offsets = free_motion.jacobian_offsets_np
    velocity_cols_np = free_motion.jacobian_span_np
    velocity_src_row_start_np = np.where(
        velocity_cols_np > 0, 6 * offsets[:-1], -1
    )
    body_src_row_start_np, body_cols_np = _constraint_view(
        model, velocity_src_row_start_np, velocity_cols_np
    )
    body_local_dof_start_np = (
        free_motion.jacobian_first_dof_np % layout.dof_per_env
    )
    articulation_dof_start = free_motion.articulation_dof_start.numpy()
    body_src_row_start = wp.array(
        body_src_row_start_np, dtype=int, device=layout.device
    )
    body_local_dof_start = wp.array(
        body_local_dof_start_np, dtype=int, device=layout.device
    )
    body_cols = wp.array(body_cols_np, dtype=int, device=layout.device)
    velocity_src_row_start = wp.array(
        velocity_src_row_start_np, dtype=int, device=layout.device
    )
    velocity_cols = wp.array(velocity_cols_np, dtype=int, device=layout.device)

    art_count = int(model.articulation_count)
    art_local_dof_start_np = np.zeros(art_count, dtype=np.int32)
    env_lists: list[list[int]] = [[] for _ in range(layout.num_envs)]
    for art_idx in range(art_count):
        dof_start = int(articulation_dof_start[art_idx])
        env = min(max(dof_start // layout.dof_per_env, 0), layout.num_envs - 1)
        art_local_dof_start_np[art_idx] = dof_start - env * layout.dof_per_env
        env_lists[env].append(art_idx)

    max_arts = max((len(v) for v in env_lists), default=1)
    max_arts = max(max_arts, 1)
    env_articulation_ids_np = np.full(
        (layout.num_envs, max_arts), -1, dtype=np.int32
    )
    env_articulation_count_np = np.zeros((layout.num_envs,), dtype=np.int32)
    for env, items in enumerate(env_lists):
        env_articulation_count_np[env] = len(items)
        for slot, art_idx in enumerate(items):
            env_articulation_ids_np[env, slot] = art_idx

    # The per-dof view of the same blocks, for the block-form row products.
    articulation_m_start = free_motion.articulation_M_start.numpy()
    articulation_m_rows = free_motion.articulation_M_rows.numpy()
    dof_m_row_start_np = np.full(layout.dof_count, -1, dtype=np.int32)
    dof_block_start_np = np.zeros(layout.dof_count, dtype=np.int32)
    dof_block_rows_np = np.zeros(layout.dof_count, dtype=np.int32)
    for art_idx in range(art_count):
        dof_start = int(articulation_dof_start[art_idx])
        rows = int(articulation_m_rows[art_idx])
        m_start = int(articulation_m_start[art_idx])
        local_start = int(art_local_dof_start_np[art_idx])
        for li in range(rows):
            g = dof_start + li
            dof_m_row_start_np[g] = m_start + li * rows
            dof_block_start_np[g] = local_start
            dof_block_rows_np[g] = rows

    max_articulations_per_env = int(max_arts)
    env_articulation_ids = wp.array(
        env_articulation_ids_np, dtype=int, device=layout.device
    )
    env_articulation_count = wp.array(
        env_articulation_count_np, dtype=int, device=layout.device
    )
    articulation_local_dof_start = wp.array(
        art_local_dof_start_np, dtype=int, device=layout.device
    )

    return BodyDofMaps(
        body_src_row_start=body_src_row_start,
        body_local_dof_start=body_local_dof_start,
        body_cols=body_cols,
        velocity_src_row_start=velocity_src_row_start,
        velocity_cols=velocity_cols,
        max_articulations_per_env=max_articulations_per_env,
        env_articulation_ids=env_articulation_ids,
        env_articulation_count=env_articulation_count,
        articulation_local_dof_start=articulation_local_dof_start,
        dof_m_row_start=wp.array(
            dof_m_row_start_np, dtype=int, device=layout.device
        ),
        dof_block_start=wp.array(
            dof_block_start_np, dtype=int, device=layout.device
        ),
        dof_block_rows=wp.array(
            dof_block_rows_np, dtype=int, device=layout.device
        ),
    )
