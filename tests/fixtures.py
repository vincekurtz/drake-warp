# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Newton `ModelBuilder` scenes used by the SolverDrake tests.

Each fixture builds one world, replicates it `num_worlds` times, optionally
adds a ground plane, and finalizes to a Newton `Model`. `Scene` carries the
finalized model with its `newton.State` and `newton.Control`, which the solver
stages take directly. `Scene.collision_pipeline()` returns a
`newton.CollisionPipeline` over the same model, and `make_contacts` builds a
`newton.Contacts` from an explicit contact list.

Tests generally overwrite `joint_q`/`joint_qd` themselves; the poses here only
need to be valid, non-degenerate starting configurations.
"""

from __future__ import annotations

from dataclasses import dataclass

import newton
import numpy as np
import warp as wp

from drake_warp.constraints.base import BodyPairConstraintSet
from drake_warp.constraints.contact.constraint import ContactConstraint
from drake_warp.constraints.holonomic import (
    BallConstraint,
    DistanceConstraint,
    HingeConstraint,
    UniversalConstraint,
    WeldConstraint,
)
from drake_warp.constraints.pairs import BodyPairBuildContext
from drake_warp.dynamics.stage import Dynamics
from drake_warp.intake.tree import loop_closure_joints

ShapeConfig = newton.ModelBuilder.ShapeConfig


@dataclass
class Scene:
    """A finalized Newton model plus the state and control the solver steps."""

    newton_model: newton.Model
    newton_state: newton.State
    newton_control: object
    rigid_contact_max: int

    def collision_pipeline(self) -> newton.CollisionPipeline:
        """Newton's collision pipeline sized for `rigid_contact_max`."""
        return newton.CollisionPipeline(
            self.newton_model, rigid_contact_max=self.rigid_contact_max
        )


def _finalize(
    world: newton.ModelBuilder,
    *,
    num_worlds: int,
    device,
    rigid_contact_max: int,
    ground: bool = True,
    spacing: tuple[float, float, float] = (1.0, 1.0, 0.0),
) -> Scene:
    """Replicate `world`, add a ground plane, and finalize.

    `world` is replicated `num_worlds` times.
    """
    scene = newton.ModelBuilder()
    scene.replicate(world, num_worlds, spacing=spacing)
    if ground:
        scene.add_ground_plane()
    model = scene.finalize(device=device)
    state = model.state()
    control = model.control()

    return Scene(
        newton_model=model,
        newton_state=state,
        newton_control=control,
        rigid_contact_max=rigid_contact_max,
    )


def _xf(x: float, y: float, z: float) -> wp.transform:
    """A translation-only transform."""
    return wp.transform(wp.vec3(x, y, z), wp.quat_identity())


def _box(
    builder: newton.ModelBuilder,
    *,
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    density: float = 1000.0,
    mu: float = 1.0,
    ke: float = 1.0e4,
    collide: bool = True,
    free: bool = True,
) -> int:
    """A box, free-floating or articulated. Returns the body/link index.

    `add_body` implicitly creates a free joint and its own articulation;
    `add_link` does not, so articulated parts must be joined and registered with
    `add_articulation` by the caller.
    """
    xform = wp.transform(wp.vec3(*pos), wp.quat_identity())
    body = (
        builder.add_body(xform=xform) if free else builder.add_link(xform=xform)
    )
    hx, hy, hz = half_extents
    builder.add_shape_box(
        body,
        hx=hx,
        hy=hy,
        hz=hz,
        cfg=ShapeConfig(
            density=density, mu=mu, ke=ke, has_shape_collision=collide
        ),
    )
    return body


def two_cubes(
    *,
    num_worlds: int = 2,
    leading_cube: bool = False,
    device=None,
    rigid_contact_max: int = 64,
) -> Scene:
    """Two free cubes per world (upper stacked on lower) plus a ground plane.

    Exercises the two-dynamic-body patch path, where neither body of a contact
    patch is anchored. `leading_cube=True` first adds a separate resting cube
    to each world, so the stacked pair carries local indices 1 and 2.
    """
    w = newton.ModelBuilder()
    if leading_cube:
        _box(
            w,
            pos=(0.5, 0.0, 0.02),
            half_extents=(0.02, 0.02, 0.02),
            density=1000.0,
        )
    lower = dict(
        pos=(0.0, 0.0, 0.02),
        half_extents=(0.02, 0.02, 0.02),
        density=1500.0,
        mu=0.5,
    )
    upper = dict(
        pos=(0.0, 0.0, 0.06),
        half_extents=(0.02, 0.02, 0.02),
        density=800.0,
        mu=0.3,
    )
    for cube in (lower, upper):
        _box(w, **cube)
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
    )


def cube_on_static_table(
    *,
    table: bool = True,
    num_worlds: int = 2,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """A free cube per world, optionally over a per-world body-less collider.

    A collider with no rigid body binds to body -1 and is therefore a world
    shape even when replicated once per world. `table=False` leaves only the
    shared ground plane, so a test can compare the two patch tables.
    """
    w = newton.ModelBuilder()
    _box(
        w, pos=(0.0, 0.0, 0.12), half_extents=(0.02, 0.02, 0.02), density=1500.0
    )
    if table:
        w.add_shape_box(
            -1, hx=0.3, hy=0.3, hz=0.02, cfg=ShapeConfig(density=0.0)
        )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
    )


def free_cube(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 256
) -> Scene:
    """A single free cube above the ground, spinning and translating."""
    w = newton.ModelBuilder()
    _box(
        w,
        pos=(0.35, 0.0, 0.12),
        half_extents=(0.02, 0.02, 0.02),
        density=1500.0,
        mu=0.5,
    )
    scene = _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
    )

    # Spin and release: linear (0.5, 0.2, 0.3) m/s, angular (2, 1, 6) rad/s.
    qd = scene.newton_state.joint_qd.numpy()
    for env in range(num_worlds):
        qd[env * 6 : env * 6 + 6] = [0.5, 0.2, 0.3, 2.0, 1.0, 6.0]
    scene.newton_state.joint_qd.assign(qd)
    return scene


def gravity_compensated_cube(
    *,
    fraction: float,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """A free-falling cube with MuJoCo's `gravcomp` attribute, no ground.

    `fraction` is the per-body `mujoco:gravcomp`: the solver cancels that share
    of the body's weight, so the cube falls under (1 - fraction)·g and hovers at
    1.0. Registering the attribute puts the `mujoco` namespace on the finalized
    model; without it the kernels take the null-array path.
    """
    w = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(w)
    body = _box(
        w, pos=(0.0, 0.0, 1.0), half_extents=(0.02, 0.02, 0.02), collide=False
    )

    attr = w.custom_attributes["mujoco:gravcomp"]
    if attr.values is None:
        attr.values = {}
    attr.values[body] = float(fraction)

    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def offset_com_body(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 8
) -> Scene:
    """A free body whose COM is far from its body origin, tumbling, no ground.

    Two boxes of different density welded into one body put the COM off the
    origin with a non-diagonal inertia, which distinguishes a COM-referenced
    convention from a body-origin one.
    """
    w = newton.ModelBuilder()
    body = w.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity())
    )
    w.add_shape_box(
        body,
        hx=0.02,
        hy=0.02,
        hz=0.02,
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
        cfg=ShapeConfig(density=500.0, mu=0.5, has_shape_collision=False),
    )
    w.add_shape_box(
        body,
        hx=0.03,
        hy=0.015,
        hz=0.01,
        xform=wp.transform(wp.vec3(0.11, 0.07, -0.05), wp.quat_identity()),
        cfg=ShapeConfig(density=6000.0, mu=0.5, has_shape_collision=False),
    )
    scene = _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )
    # A pose that is not axis aligned, and a tumble that mixes all six dofs.
    q = scene.newton_state.joint_q.numpy()
    qd = scene.newton_state.joint_qd.numpy()
    rot = wp.quat_rpy(0.4, -0.3, 0.9)
    for env in range(num_worlds):
        q[env * 7 : env * 7 + 7] = [
            0.1,
            -0.2,
            0.5,
            rot[0],
            rot[1],
            rot[2],
            rot[3],
        ]
        qd[env * 6 : env * 6 + 6] = [0.5, 0.2, 0.3, 2.0, 1.0, 6.0]
    scene.newton_state.joint_q.assign(q)
    scene.newton_state.joint_qd.assign(qd)
    newton.eval_fk(
        scene.newton_model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )
    return scene


def pendulum_pd(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 8
) -> Scene:
    """A revolute pendulum with PD position control and joint limits, no ground.

    No contacts, so the solve runs purely on per-DOF constraints.
    """
    w = newton.ModelBuilder()
    anchor = _box(
        w,
        pos=(0.0, 0.0, 1.0),
        half_extents=(0.02, 0.02, 0.02),
        collide=False,
        free=False,
    )
    arm = _box(
        w,
        pos=(0.0, 0.0, 0.75),
        half_extents=(0.02, 0.02, 0.25),
        collide=False,
        free=False,
    )
    j_anchor = w.add_joint_fixed(
        parent=-1,
        child=anchor,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    j_hinge = w.add_joint_revolute(
        parent=anchor,
        child=arm,
        axis=wp.vec3(1.0, 0.0, 0.0),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        limit_lower=-1.2,
        limit_upper=1.2,
        limit_ke=1000.0,
        limit_kd=10.0,
        target_ke=60.0,
        target_kd=8.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    w.add_articulation([j_anchor, j_hinge], label="pendulum")
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def floating_base_pd(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 8
) -> Scene:
    """A free-floating base with a PD-driven revolute arm, no gravity.

    The FREE joint has 7 coordinates against 6 DOFs, so the hinge's slot in
    `joint_target_q` is one past its DOF index; this exercises the drive's
    coordinate lookup. Gravity is off so the closed loop settles at exactly
    `q_target`.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = _box(
        w,
        pos=(0.0, 0.0, 1.0),
        half_extents=(0.1, 0.1, 0.1),
        collide=False,
        free=False,
    )
    arm = _box(
        w,
        pos=(0.0, 0.0, 0.75),
        half_extents=(0.02, 0.02, 0.25),
        collide=False,
        free=False,
    )
    j_free = w.add_joint_free(child=base)
    j_hinge = w.add_joint_revolute(
        parent=base,
        child=arm,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.25), wp.quat_identity()),
        target_ke=60.0,
        target_kd=8.0,
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    w.add_articulation([j_free, j_hinge], label="floating_base_pd")
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def multi_joints(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 32
) -> Scene:
    """Mixed joints: revolute arm, limited prismatic arm, two free boxes.

    Covers revolute, prismatic, fixed and free joints in one model, for DOF-map
    and limit handling.
    """
    w = newton.ModelBuilder()
    cfg = {"density": 1000.0, "mu": 0.75, "ke": 5.0e5}

    a_rev = _box(
        w,
        pos=(0.0, -3.0, 2.1875),
        half_extents=(0.1, 0.1, 0.1875),
        free=False,
        **cfg,
    )
    b_rev = _box(
        w,
        pos=(0.0, -3.0, 1.25),
        half_extents=(0.1, 0.1, 0.75),
        free=False,
        **cfg,
    )
    j_rev_anchor = w.add_joint_fixed(
        parent=-1,
        child=a_rev,
        parent_xform=wp.transform(
            wp.vec3(0.0, -3.0, 2.1875), wp.quat_identity()
        ),
    )
    j_rev = w.add_joint_revolute(
        parent=a_rev,
        child=b_rev,
        axis=wp.vec3(1.0, 0.0, 0.0),
        parent_xform=wp.transform(
            wp.vec3(0.0, 0.0, -0.1875), wp.quat_identity()
        ),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity()),
        limit_ke=100.0,
        limit_kd=10.0,
    )
    w.add_articulation([j_rev_anchor, j_rev], label="revolute_arm")

    a_pri = _box(
        w,
        pos=(0.0, 0.0, 2.1875),
        half_extents=(0.1, 0.1, 0.1875),
        free=False,
        **cfg,
    )
    b_pri = _box(
        w,
        pos=(0.0, 0.0, 1.25),
        half_extents=(0.1, 0.1, 0.75),
        free=False,
        **cfg,
    )
    j_pri_anchor = w.add_joint_fixed(
        parent=-1,
        child=a_pri,
        parent_xform=wp.transform(
            wp.vec3(0.0, 0.0, 2.1875), wp.quat_identity()
        ),
    )
    j_pri = w.add_joint_prismatic(
        parent=a_pri,
        child=b_pri,
        axis=wp.vec3(0.0, 0.0, 1.0),
        parent_xform=wp.transform(
            wp.vec3(0.0, 0.0, -0.1875), wp.quat_identity()
        ),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 0.75), wp.quat_identity()),
        limit_lower=-0.3,
        limit_upper=0.3,
        limit_ke=100.0,
        limit_kd=10.0,
    )
    w.add_articulation([j_pri_anchor, j_pri], label="prismatic_arm")

    _box(
        w,
        pos=(0.0, -2.0, 3.2),
        half_extents=(0.5, 0.5, 0.5),
        density=10.0,
        mu=0.75,
        ke=5.0e5,
    )
    _box(
        w,
        pos=(0.0, -1.5, 0.6),
        half_extents=(0.5, 0.5, 0.5),
        density=10.0,
        mu=0.75,
        ke=5.0e5,
    )

    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
    )


def d6_pendulums(
    *,
    limit: float = 0.5,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """One pendulum on a 1-axis REVOLUTE joint, one on a 2-axis D6 joint.

    Both carry the same limit and inertia, so under an equal torque they must
    stop at the same place. Dof 0 is the revolute, dofs 1-2 the D6's two
    angular axes; `joint_q[0]` and `joint_q[1]` are the two limited coordinates.
    """
    w = newton.ModelBuilder()
    inertia = wp.mat33(np.eye(3) * 0.01)

    def angular_axis(axis):
        return newton.ModelBuilder.JointDofConfig(
            axis=axis,
            limit_lower=-limit,
            limit_upper=limit,
            limit_ke=1.0e4,
            limit_kd=1.0e1,
        )

    revolute_body = w.add_link(mass=1.0, inertia=inertia)
    w.add_shape_sphere(revolute_body, radius=0.05)
    w.add_articulation(
        [
            w.add_joint_revolute(
                parent=-1,
                child=revolute_body,
                axis=(0.0, 0.0, 1.0),
                limit_lower=-limit,
                limit_upper=limit,
                limit_ke=1.0e4,
                limit_kd=1.0e1,
            )
        ],
        label="revolute_pendulum",
    )

    d6_body = w.add_link(mass=1.0, inertia=inertia)
    w.add_shape_sphere(d6_body, radius=0.05)
    w.add_articulation(
        [
            w.add_joint_d6(
                parent=-1,
                child=d6_body,
                angular_axes=[
                    angular_axis((0.0, 0.0, 1.0)),
                    angular_axis((0.0, 1.0, 0.0)),
                ],
            )
        ],
        label="d6_pendulum",
    )

    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def velocity_limited_pendulum(
    *,
    velocity_limit: float | None = 2.0,
    position_limit: float | None = None,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """A revolute pendulum under gravity with velocity and position limits.

    With `position_limit=None` the model's `joint_limit_lower/upper` stay at
    Newton's +/-MAXVAL sentinel and `model_can_have_limit_terms` is False, so
    only `joint_velocity_limit` can arm the constraint. Released from
    horizontal, the unlimited arm reaches about 6 rad/s at the bottom of its
    swing, well past the 2 rad/s default. `velocity_limit=None` leaves Newton's
    1e6 default, which must not arm anything.
    """
    w = newton.ModelBuilder()
    body = w.add_link(mass=1.0, inertia=wp.mat33(np.eye(3) * 0.01))
    w.add_shape_sphere(
        body, radius=0.05, cfg=newton.ModelBuilder.ShapeConfig(density=0.0)
    )
    kwargs = {}
    if position_limit is not None:
        kwargs = {
            "limit_lower": -position_limit,
            "limit_upper": position_limit,
            "limit_ke": 1.0e4,
            "limit_kd": 1.0e1,
        }
    if velocity_limit is not None:
        kwargs["velocity_limit"] = velocity_limit
    w.add_articulation(
        [
            w.add_joint_revolute(
                parent=-1,
                child=body,
                axis=(0.0, 1.0, 0.0),
                child_xform=wp.transform(
                    wp.vec3(0.5, 0.0, 0.0), wp.quat_identity()
                ),
                **kwargs,
            )
        ],
        label="velocity_limited_pendulum",
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def d6_three_axis(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 8
) -> Scene:
    """A free root carrying a 3-axis D6 joint, all three axes limited.

    Three angular axes is where Newton's coordinates differ most from plain
    angles (`compute_3d_rotational_dofs`), so it pins v_i = dq_i/dt. The free
    root places the D6 anchor at a non-identity, rotating pose.
    """
    w = newton.ModelBuilder()
    inertia = wp.mat33(np.eye(3) * 0.02)

    def angular_axis(axis):
        return newton.ModelBuilder.JointDofConfig(
            axis=axis,
            limit_lower=-0.4,
            limit_upper=0.4,
            limit_ke=1.0e4,
            limit_kd=1.0e1,
        )

    root = w.add_link(mass=2.0, inertia=inertia)
    w.add_shape_box(root, hx=0.2, hy=0.2, hz=0.1)
    child = w.add_link(mass=1.0, inertia=inertia)
    w.add_shape_sphere(child, radius=0.08)
    w.add_articulation(
        [
            w.add_joint_free(child=root),
            w.add_joint_d6(
                parent=root,
                child=child,
                parent_xform=wp.transform(
                    wp.vec3(0.0, 0.0, -0.3), wp.quat_identity()
                ),
                angular_axes=[
                    angular_axis((1.0, 0.0, 0.0)),
                    angular_axis((0.0, 1.0, 0.0)),
                    angular_axis((0.0, 0.0, 1.0)),
                ],
            ),
        ],
        label="d6_three_axis",
    )

    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def branching_tree(
    *,
    depth: int = 3,
    branch: int = 4,
    num_worlds: int = 2,
    device=None,
    rigid_contact_max: int = 32,
) -> Scene:
    """A free root with `branch` revolute chains of `depth` links each.

    Branching gives each tree level more than one joint for the level-parallel
    forward kinematics, and the non-identity `child_xform` on every revolute
    joint exercises the child-body-origin velocity transport in
    `newton.eval_fk`.
    """
    w = newton.ModelBuilder()
    cfg = ShapeConfig(density=400.0, mu=0.7)
    root = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.2), wp.quat_identity())
    )
    w.add_shape_box(root, hx=0.08, hy=0.08, hz=0.04, cfg=cfg)
    joints = [w.add_joint_free(child=root)]
    for b in range(branch):
        parent = root
        for d in range(depth):
            link = w.add_link(
                xform=wp.transform(
                    wp.vec3(0.1 * b, 0.0, 1.2 - 0.12 * (d + 1)),
                    wp.quat_identity(),
                )
            )
            w.add_shape_box(link, hx=0.03, hy=0.03, hz=0.05, cfg=cfg)
            joints.append(
                w.add_joint_revolute(
                    parent=parent,
                    child=link,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(
                        wp.vec3(0.0, 0.0, -0.06), wp.quat_identity()
                    ),
                    child_xform=wp.transform(
                        wp.vec3(0.0, 0.0, 0.06), wp.quat_identity()
                    ),
                )
            )
            parent = link
    w.add_articulation(joints, label="tree")
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        spacing=(2.0, 2.0, 0.0),
    )


def kinematic_platform(
    *,
    kinematic: bool = True,
    box_height: float = 0.30,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 64,
) -> Scene:
    """A box dropped onto a slab flagged KINEMATIC, above a ground plane.

    A solver that treats the slab as a free body drops both to the floor, so
    honouring and ignoring the flag differ by the box height rather than by a
    tolerance. Body 0 is the slab (dofs 0-5), body 1 the box (dofs 6-11).
    """
    w = newton.ModelBuilder()
    slab = w.add_body(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.20), wp.quat_identity()),
        is_kinematic=kinematic,
    )
    w.add_shape_box(
        slab,
        hx=0.30,
        hy=0.30,
        hz=0.02,
        cfg=ShapeConfig(density=1000.0, mu=0.8, ke=1.0e5),
    )
    _box(
        w,
        pos=(0.0, 0.0, box_height),
        half_extents=(0.03, 0.03, 0.03),
        density=1000.0,
        mu=0.8,
        ke=1.0e5,
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
    )


def kinematic_slider(
    *, speed: float = 0.25, device=None, rigid_contact_max: int = 64
) -> Scene:
    """A kinematic stage on a prismatic joint to the world, carrying a box.

    A body on a scalar joint is not floating, so its spatial velocity must come
    from a `J v` product rather than from the cleared constraint block. Body 0
    is the stage (dof 0), body 1 the box (dofs 1-6).
    """
    w = newton.ModelBuilder()
    stage = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.20), wp.quat_identity()),
        is_kinematic=True,
    )
    joint = w.add_joint_prismatic(
        -1,
        stage,
        axis=(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.20), wp.quat_identity()),
    )
    w.add_shape_box(
        stage,
        hx=0.60,
        hy=0.30,
        hz=0.02,
        cfg=ShapeConfig(density=1000.0, mu=0.9, ke=1.0e5),
    )
    w.add_articulation([joint])
    w.joint_qd[w.joint_qd_start[joint]] = speed
    _box(
        w,
        pos=(0.0, 0.0, 0.25),
        half_extents=(0.03, 0.03, 0.03),
        density=1000.0,
        mu=0.9,
        ke=1.0e5,
    )
    return _finalize(
        w,
        num_worlds=1,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def vertical_slider(
    *,
    mass: float = 2.0,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 8,
) -> Scene:
    """A body on a world-anchored PRISMATIC joint along gravity, no ground.

    The joint's one DOF is the body's height [m]; gravity is the only applied
    force, -9.81·mass [N] along the DOF, and the body has no armature.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        mass=mass,
        inertia=wp.mat33(np.eye(3) * 0.01),
    )
    joint = w.add_joint_prismatic(
        -1,
        link,
        axis=(0.0, 0.0, 1.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    w.add_articulation([joint], label="slider")
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def kinematic_mixed_articulation(*, device=None) -> newton.Model:
    """A kinematic root carrying a dynamic link, which DrakeWarp refuses.

    Newton allows a kinematic articulation root, but the arm's motion would
    depend on dofs DrakeWarp removes from the constraint system.
    """
    w = newton.ModelBuilder()
    base = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        is_kinematic=True,
    )
    root = w.add_joint_free(base)
    w.add_shape_box(
        base, hx=0.1, hy=0.1, hz=0.02, cfg=ShapeConfig(density=1000.0)
    )
    arm = w.add_link()
    joint = w.add_joint_revolute(
        base, arm, axis=(0.0, 1.0, 0.0), parent_xform=wp.transform_identity()
    )
    w.add_shape_box(
        arm, hx=0.1, hy=0.02, hz=0.02, cfg=ShapeConfig(density=800.0)
    )
    w.add_articulation([root, joint])
    return w.finalize(device=device)


def kinematic_mimic_model(*, device=None) -> newton.Model:
    """A mimic led by a kinematic body's joint, which DrakeWarp refuses.

    The leader slides on a prismatic joint to the world so that it has a scalar
    coordinate; only the kinematic flag makes the coupler unrepresentable, since
    a bilateral constraint would push a body that responds to no force. Newton
    requires a kinematic body to be a root and a mimic pair to share an
    articulation, so the one articulation holds two world-rooted joints. Bodies
    are leader 0, palm 1, follower 2.
    """
    w = newton.ModelBuilder()
    leader_link = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        is_kinematic=True,
    )
    leader = w.add_joint_prismatic(
        -1,
        leader_link,
        axis=(1.0, 0.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    w.add_shape_box(
        leader_link,
        hx=0.05,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(density=1000.0, has_shape_collision=False),
    )

    palm = w.add_link(
        xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity())
    )
    fixed = w.add_joint_fixed(
        -1,
        palm,
        parent_xform=wp.transform(wp.vec3(1.0, 0.0, 1.0), wp.quat_identity()),
    )
    w.add_shape_box(
        palm,
        hx=0.05,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(density=0.0, has_shape_collision=False),
    )
    follower_link = w.add_link()
    follower = w.add_joint_prismatic(
        palm,
        follower_link,
        axis=(1.0, 0.0, 0.0),
        parent_xform=wp.transform_identity(),
    )
    w.add_shape_box(
        follower_link,
        hx=0.05,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(density=1000.0, has_shape_collision=False),
    )
    w.add_articulation([leader, fixed, follower])

    w.set_joint_mimic(follower, leader)
    return w.finalize(device=device)


def mimic_gripper(
    *,
    mimic: bool = True,
    coef0: float = 0.0,
    coef1: float = 1.0,
    leader_gain: float = 0.0,
    follower_gain: float = 0.0,
    num_worlds: int = 1,
    device=None,
    rigid_contact_max: int = 16,
    leader_limit: float | None = None,
) -> Scene:
    """A fixed palm with two prismatic fingers, the second mimicking the first.

    The follower's actuator carries no gain by default, so the mimic alone moves
    it, and no joint carries a limit, so `dof_hdiag` holds only the coupler's
    contribution. Dof 0 is the leader, dof 1 the follower.
    """
    w = newton.ModelBuilder()
    palm = w.add_link()
    joints = [
        w.add_joint_fixed(
            -1,
            palm,
            parent_xform=wp.transform(
                wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()
            ),
        )
    ]
    w.add_shape_box(
        palm,
        hx=0.05,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(density=0.0, has_shape_collision=False),
    )
    for sign, gain in ((1.0, leader_gain), (-1.0, follower_gain)):
        finger = w.add_link()
        joints.append(
            w.add_joint_prismatic(
                palm,
                finger,
                axis=(sign, 0.0, 0.0),
                parent_xform=wp.transform(
                    wp.vec3(sign * 0.06, 0.0, 0.0), wp.quat_identity()
                ),
                target_ke=gain,
                target_kd=0.1 * gain,
                **(
                    {}
                    if leader_limit is None or sign < 0.0
                    else dict(
                        limit_lower=-leader_limit, limit_upper=leader_limit
                    )
                ),
            )
        )
        w.add_shape_box(
            finger,
            hx=0.01,
            hy=0.01,
            hz=0.03,
            cfg=ShapeConfig(density=1000.0, has_shape_collision=False),
        )
    w.add_articulation(joints)
    if mimic:
        w.set_joint_mimic(joints[2], joints[1], coeffs=(coef0, coef1))
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def mimic_chain(
    *, coef1: float = 1.0, num_worlds: int = 1, device=None
) -> newton.Model:
    """Two revolute links in a chain, the second mimicking the first.

    The chain swings under gravity through a large arc, so the coupler carries
    a reaction torque against a configuration-dependent mass matrix.
    """
    w = newton.ModelBuilder()
    upper = w.add_link()
    j0 = w.add_joint_revolute(
        -1,
        upper,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
    )
    w.add_shape_box(
        upper,
        hx=0.15,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(density=800.0, has_shape_collision=False),
    )
    lower = w.add_link()
    j1 = w.add_joint_revolute(
        upper,
        lower,
        axis=(0.0, 1.0, 0.0),
        parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
    )
    w.add_shape_box(
        lower,
        hx=0.15,
        hy=0.02,
        hz=0.02,
        cfg=ShapeConfig(density=800.0, has_shape_collision=False),
    )
    w.add_articulation([j0, j1])
    w.set_joint_mimic(j1, j0, coeffs=(0.0, coef1))

    scene = newton.ModelBuilder()
    scene.replicate(w, num_worlds, spacing=(1.0, 1.0, 0.0))
    return scene.finalize(device=device)


def make_contacts(device, capacity, entries, stiffness=None):
    """A `newton.Contacts` holding exactly `entries`.

    Each entry is `(shape0, shape1, p0_local, p1_local, normal)`. The optional
    `stiffness` [N/m] is written into `rigid_contact_stiffness` for every active
    contact, as Newton's hydroelastic pipeline supplies it (area · pressure /
    depth per face).
    """
    n = len(entries)
    shape0 = np.full(capacity, -1, dtype=np.int32)
    shape1 = np.full(capacity, -1, dtype=np.int32)
    p0 = np.zeros((capacity, 3), dtype=np.float32)
    p1 = np.zeros((capacity, 3), dtype=np.float32)
    nrm = np.zeros((capacity, 3), dtype=np.float32)
    for i, (s0, s1, x0, x1, nv) in enumerate(entries):
        shape0[i], shape1[i] = s0, s1
        p0[i], p1[i], nrm[i] = x0, x1, nv

    with wp.ScopedDevice(device):
        contacts = newton.Contacts(
            rigid_contact_max=capacity,
            soft_contact_max=0,
            per_contact_shape_properties=stiffness is not None,
        )
    contacts.rigid_contact_count.assign(np.array([n], dtype=np.int32))
    contacts.rigid_contact_shape0.assign(shape0)
    contacts.rigid_contact_shape1.assign(shape1)
    contacts.rigid_contact_point0.assign(p0)
    contacts.rigid_contact_point1.assign(p1)
    contacts.rigid_contact_normal.assign(nrm)
    contacts.rigid_contact_margin0.zero_()
    contacts.rigid_contact_margin1.zero_()
    if stiffness is not None:
        sv = np.zeros(capacity, dtype=np.float32)
        sv[:n] = stiffness
        contacts.rigid_contact_stiffness.assign(sv)
    return contacts


def revolute_chain(num_links: int, *, filter_self: bool, device):
    """A serial revolute chain, optionally with self-collision filtered out."""
    w = newton.ModelBuilder()
    cfg = newton.ModelBuilder.ShapeConfig(density=500.0, mu=0.8)
    parent = -1
    shapes, joints = [], []
    for i in range(num_links):
        link = w.add_link(
            xform=wp.transform(
                wp.vec3(0.0, 0.0, 0.4 + 0.1 * i), wp.quat_identity()
            )
        )
        shapes.append(w.add_shape_box(link, hx=0.04, hy=0.04, hz=0.04, cfg=cfg))
        if parent < 0:
            joints.append(w.add_joint_free(child=link))
        else:
            joints.append(
                w.add_joint_revolute(
                    parent=parent,
                    child=link,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(
                        wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()
                    ),
                )
            )
        parent = link
    w.add_articulation(joints, label="chain")
    if filter_self:
        # Filtering is expressed on shapes, not bodies.
        for i in range(num_links):
            for j in range(i + 1, num_links):
                w.add_shape_collision_filter_pair(shapes[i], shapes[j])

    scene = newton.ModelBuilder()
    scene.replicate(w, 1, spacing=(1.0, 1.0, 0.0))
    scene.add_ground_plane()
    return scene.finalize(device=device)


def find_shapes(model):
    """Return `(ground shape index, {body index: shape index})`."""
    shape_body = np.asarray(model.shape_body.numpy()).reshape(-1)
    ground_shapes = np.nonzero(shape_body < 0)[0]
    cube_shapes = {
        int(shape_body[s]): int(s) for s in np.nonzero(shape_body >= 0)[0]
    }
    assert len(ground_shapes) >= 1
    return int(ground_shapes[0]), cube_shapes


# ---------------------------------------------------------------------------
# Models `drake_warp.intake.support` is expected to refuse, and
# the near-misses it must accept. These return a bare `newton.Model` rather
# than a `Scene`, since only solver construction is under test.
# ---------------------------------------------------------------------------

_UNIT_INERTIA = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))


def _sphere_link(builder: newton.ModelBuilder, *, mass: float = 1.0) -> int:
    link = builder.add_link(mass=mass, inertia=wp.mat33(_UNIT_INERTIA))
    builder.add_shape_sphere(link, radius=0.05)
    return link


def ball_joint_model(
    *, limit: float | None = None, device=None
) -> newton.Model:
    """A single BALL joint, limited on all three axes when `limit` is given.

    `limit=None` goes through `add_joint_ball`, which leaves the limits at
    Newton's +/-MAXVAL sentinel, the unlimited case that must still build.
    """
    w = newton.ModelBuilder()
    body = _sphere_link(w)
    if limit is None:
        joint = w.add_joint_ball(parent=-1, child=body)
    else:
        axes = [
            newton.ModelBuilder.JointDofConfig(
                axis=axis, limit_lower=-limit, limit_upper=limit
            )
            for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ]
        joint = w.add_joint(newton.JointType.BALL, -1, body, angular_axes=axes)
    w.add_articulation([joint], label="ball")
    return w.finalize(device=device)


def distance_joint_model(*, limited: bool = True, device=None) -> newton.Model:
    """A free body with a DISTANCE joint hanging off it.

    Newton reads a negative min/max as "no limit", which is how `limited=False`
    produces a distance joint that carries no authored range.
    """
    w = newton.ModelBuilder()
    parent = _sphere_link(w)
    child = _sphere_link(w)
    # Negative bounds are Newton's "no limit" spelling for a distance joint;
    # the `add_joint_distance` default of (-1.0, 1.0) is a real 1 m ceiling.
    bounds = (
        {"min_distance": 0.2, "max_distance": 0.5}
        if limited
        else {"min_distance": -1.0, "max_distance": -1.0}
    )
    w.add_articulation(
        [
            w.add_joint_free(child=parent),
            w.add_joint_distance(parent=parent, child=child, **bounds),
        ],
        label="distance",
    )
    return w.finalize(device=device)


def free_joint_limited_model(*, device=None) -> newton.Model:
    """A FREE joint with an authored linear limit, which DrakeWarp refuses."""
    w = newton.ModelBuilder()
    body = _sphere_link(w)
    limited = newton.ModelBuilder.JointDofConfig(
        axis=(1.0, 0.0, 0.0), limit_lower=-0.5, limit_upper=0.5
    )
    unlimited = [
        newton.ModelBuilder.JointDofConfig.create_unlimited(axis)
        for axis in (newton.Axis.Y, newton.Axis.Z)
    ]
    angular = [
        newton.ModelBuilder.JointDofConfig.create_unlimited(axis)
        for axis in (newton.Axis.X, newton.Axis.Y, newton.Axis.Z)
    ]
    joint = w.add_joint(
        newton.JointType.FREE,
        -1,
        body,
        linear_axes=[limited, *unlimited],
        angular_axes=angular,
    )
    w.add_articulation([joint], label="free_limited")
    return w.finalize(device=device)


def loop_closure_model(*, closure: str = "fixed", device=None) -> newton.Model:
    """Two free bodies tied by a loop-closing joint of the given type.

    Body 1 is the child of both its own free joint and the closure, the
    duplicate-`joint_child` condition `intake.tree.loop_closure_joints` detects.
    `fixed`, `revolute`, `ball`, `universal` and `distance` map to members of
    `constraints/holonomic/`; `d6` (a linear axis) and `universal_parallel` (a
    vacuous twist row) are the two closures DrakeWarp refuses.
    """
    w = newton.ModelBuilder()
    first = _sphere_link(w)
    second = _sphere_link(w)
    w.add_articulation([w.add_joint_free(child=first)], label="first")
    w.add_articulation([w.add_joint_free(child=second)], label="second")
    _add_closure(
        w,
        closure,
        parent=first,
        child=second,
        parent_xform=wp.transform(wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()),
    )
    return w.finalize(device=device)


def standalone_root_model(*, device=None) -> newton.Model:
    """An articulated body plus a free body added with no `add_articulation`.

    The second joint is outside every articulation (`joint_articulation == -1`)
    but owns its child outright, so it is a standalone root, not a loop closure.
    `articulation_start` sweeps it into the neighbouring articulation, where it
    simulates correctly, so it must not be refused.
    """
    w = newton.ModelBuilder()
    articulated = _sphere_link(w)
    w.add_articulation(
        [w.add_joint_free(child=articulated)], label="articulated"
    )
    standalone = _sphere_link(w)
    w.add_joint_free(child=standalone)
    return w.finalize(device=device)


def unarticulated_model(*, device=None) -> newton.Model:
    """Two links and a joint, with `add_articulation` never called.

    Joints exist, `articulation_count` is 0, and no tree sweep covers any body,
    which `_check_every_body_is_swept` refuses. `skip_validation_joints=True`
    bypasses Newton's own orphan-joint check, as `example_kamino_robot_dr_legs`
    does.
    """
    w = newton.ModelBuilder()
    base = _sphere_link(w)
    arm = _sphere_link(w)
    w.add_joint_revolute(parent=base, child=arm, axis=(0.0, 0.0, 1.0))
    return w.finalize(device=device, skip_validation_joints=True)


def in_tree_fixed_model(*, device=None) -> newton.Model:
    """A revolute arm with a welded tip: a FIXED joint that is a tree edge.

    Zero dofs, one child body, handled entirely by forward kinematics;
    `pendulum_pd` uses the same construction for its world anchor.
    """
    w = newton.ModelBuilder()
    arm = _sphere_link(w)
    tip = _sphere_link(w)
    w.add_articulation(
        [
            w.add_joint_revolute(parent=-1, child=arm, axis=(0.0, 0.0, 1.0)),
            w.add_joint_fixed(
                parent=arm,
                child=tip,
                parent_xform=wp.transform(
                    wp.vec3(1.0, 0.0, 0.0), wp.quat_identity()
                ),
            ),
        ],
        label="welded_arm",
    )
    return w.finalize(device=device)


# --- Reaction-force scenes ---------------------------------------------------
#
# `body_parent_f` and `body_qdd` are solver observables that the caller
# allocates with `SolverDrake.observables()`, so these return the finalized
# model and leave the state and the container to the caller.


# Scene of newton/tests/test_parent_force.py `_setup_pendulum`.
def parent_force_pendulum(
    *,
    joint_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    child_offset: tuple[float, float, float] = (0.0, 0.0, 1.0),
    parent_xform: wp.transform | None = None,
    device=None,
) -> newton.Model:
    """One box on a world-anchored revolute, with gravity along -Z.

    The scene `newton/tests/test_parent_force.py` builds for its analytic
    reaction cases, so the same reference values apply. Gravity is stated
    explicitly because the reaction is checked in world axes.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link = w.add_link()
    w.add_shape_box(link, hx=0.1, hy=0.1, hz=0.1)
    joint = w.add_joint_revolute(
        -1,
        link,
        parent_xform=parent_xform
        if parent_xform is not None
        else wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(*child_offset), wp.quat_identity()),
        axis=wp.vec3(*joint_axis),
    )
    w.add_articulation([joint], label="pendulum")
    return w.finalize(device=device)


# Scene of newton/tests/test_parent_force.py `test_apply_body_f`.
def parent_force_two_link(*, device=None) -> newton.Model:
    """A world-anchored two-link chain, both joints revolute about +Y.

    Joint 0 is at the origin with link 0's COM at (0, 0, -1); joint 1 at
    (0, 0, -2) with link 1's COM at (0, 0, -3). A wrench applied to link 1 in a
    direction neither joint can rotate away must appear whole at the base.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link0 = w.add_link()
    w.add_shape_box(link0, hx=0.1, hy=0.1, hz=0.1)
    joint0 = w.add_joint_revolute(
        -1,
        link0,
        parent_xform=wp.transform_identity(),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    link1 = w.add_link()
    w.add_shape_box(link1, hx=0.1, hy=0.1, hz=0.1)
    joint1 = w.add_joint_revolute(
        link0,
        link1,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, -1.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        axis=wp.vec3(0.0, 1.0, 0.0),
    )
    w.add_articulation([joint0, joint1], label="two_link")
    return w.finalize(device=device)


def sliding_box_on_ground(*, device=None) -> newton.Model:
    """A box on a world-anchored vertical PRISMATIC joint, dropped to ground.

    The joint's one dof is along gravity, so at rest the ground carries all of
    the weight and the joint none; the contact term of `body_parent_f` accounts
    for the whole difference, through a single anchored-A patch.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, -9.81), up_axis=newton.Axis.Z)
    link = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.5), wp.quat_identity())
    )
    w.add_shape_box(
        link, hx=0.1, hy=0.1, hz=0.1, cfg=ShapeConfig(density=1000.0, mu=1.0)
    )
    joint = w.add_joint_prismatic(-1, link, axis=wp.vec3(0.0, 0.0, 1.0))
    w.add_articulation([joint], label="slider")
    w.add_ground_plane()
    return w.finalize(device=device)


def d6_tumbling(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 8
) -> Scene:
    """A free-floating base carrying an unlimited 3-axis D6 arm, no gravity.

    No external forces act, so momentum and kinetic energy are conserved and any
    dynamics error appears as drift. The D6's stacked angular axes make its
    motion subspace vary in the joint frame (a nonzero time derivative when two
    axes turn at once), and the child's COM is off the joint anchor.
    """
    w = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    base = _box(
        w,
        pos=(0.0, 0.0, 0.0),
        half_extents=(0.1, 0.1, 0.05),
        collide=False,
        free=False,
    )
    arm = _box(
        w,
        pos=(0.0, 0.0, -0.5),
        half_extents=(0.03, 0.05, 0.2),
        collide=False,
        free=False,
    )
    w.add_articulation(
        [
            w.add_joint_free(child=base),
            w.add_joint_d6(
                parent=base,
                child=arm,
                parent_xform=wp.transform(
                    wp.vec3(0.0, 0.0, -0.05), wp.quat_identity()
                ),
                child_xform=wp.transform(
                    wp.vec3(0.0, 0.0, 0.2), wp.quat_identity()
                ),
                angular_axes=[
                    newton.ModelBuilder.JointDofConfig(axis=axis)
                    for axis in (
                        (1.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0),
                        (0.0, 0.0, 1.0),
                    )
                ],
            ),
        ],
        label="d6_tumbling",
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


# --- holonomic constraints (loop closures) -----------------------------------
#
# DrakeWarp states a kinematic loop closure as a holonomic constraint
# (`constraints/holonomic/`); Newton records one as a joint left out of the
# `joint_list` passed to `add_articulation()`. The closing joint's type picks
# the constraint: FIXED a weld, REVOLUTE a hinge, BALL a ball, DISTANCE a
# bounded separation, and a two-angular-axis D6 a universal.


def _add_closure(builder, closure, **kwargs):
    """Add one loop-closing joint of the named type. `kwargs` are the frames.

    `"none"` adds nothing, so a caller can build the otherwise-identical model
    with no closure at all as a reference.
    """
    if closure == "none":
        return None
    if closure == "fixed":
        return builder.add_joint_fixed(**kwargs)
    if closure == "ball":
        return builder.add_joint_ball(**kwargs)
    if closure == "distance":
        min_distance, max_distance = kwargs.pop("limits", (-1.0, 1.0))
        return builder.add_joint_distance(
            min_distance=min_distance, max_distance=max_distance, **kwargs
        )
    if closure == "revolute":
        return builder.add_joint_revolute(
            axis=newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
            **kwargs,
        )
    if closure == "universal":
        # Two angular axes and no linear axis: the D6 shape
        # `intake.field_readers.joint_is_universal` accepts.
        return builder.add_joint_d6(
            angular_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
            ],
            **kwargs,
        )
    if closure == "universal_parallel":
        # The same dof counts with parallel axes, so `u = a_B x a_A` is zero
        # and the twist row is vacuous; refused for that reason.
        return builder.add_joint_d6(
            angular_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X),
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X),
            ],
            **kwargs,
        )
    if closure == "d6":
        # One linear axis, a freedom no holonomic member leaves;
        # `intake/support.py` refuses it.
        return builder.add_joint_d6(
            linear_axes=[
                newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X)
            ],
            **kwargs,
        )
    raise ValueError(f"unknown closure type {closure!r}")


def closed_boxes(
    *,
    num_worlds: int = 1,
    device=None,
    offset: float = 0.4,
    closure: str = "fixed",
    limits: tuple[float, float] = (-1.0, 1.0),
) -> Scene:
    """Two free boxes side by side along x, tied by one loop-closing joint.

    The joint ties the first box's `(offset, 0, 0)` frame to the second box's
    origin; the boxes are otherwise unconstrained, so the closure alone holds
    their relative pose. `closure` picks the constraint, including the `d6` one
    DrakeWarp refuses. `limits` is the DISTANCE joint's `(min, max)` [m]; a
    negative bound means unlimited.
    """
    w = newton.ModelBuilder()
    half = (0.1, 0.1, 0.1)
    first = _box(w, pos=(0.0, 0.0, 1.0), half_extents=half, collide=False)
    second = _box(w, pos=(offset, 0.0, 1.0), half_extents=half, collide=False)
    # A DISTANCE joint bounds the separation of its two anchors, so it alone
    # anchors at the bodies' own origins.
    kwargs = {
        "label": "pair",
        "parent": first,
        "child": second,
        "parent_xform": wp.transform_identity()
        if closure == "distance"
        else wp.transform(wp.vec3(offset, 0.0, 0.0), wp.quat_identity()),
        "child_xform": wp.transform_identity(),
    }
    if closure == "distance":
        kwargs["limits"] = limits
    _add_closure(w, closure, **kwargs)
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )


def hinged_boxes_tree(
    *, num_worlds: int = 1, device=None, offset: float = 0.4
) -> Scene:
    """`closed_boxes(closure="revolute")` built as a tree instead of a loop.

    The second box hangs off the first through a REVOLUTE tree edge: one
    generalized coordinate, no closure, no holonomic row. This is the
    minimal-coordinate reference the hinge closure's 5-row penalty over twelve
    DOFs must reproduce, including in the free direction.
    """
    w = newton.ModelBuilder()
    half = (0.1, 0.1, 0.1)
    first = _box(
        w, pos=(0.0, 0.0, 1.0), half_extents=half, collide=False, free=False
    )
    second = _box(
        w, pos=(offset, 0.0, 1.0), half_extents=half, collide=False, free=False
    )
    w.add_articulation(
        [
            w.add_joint_free(child=first),
            w.add_joint_revolute(
                parent=first,
                child=second,
                parent_xform=wp.transform(
                    wp.vec3(offset, 0.0, 0.0), wp.quat_identity()
                ),
                child_xform=wp.transform_identity(),
                axis=newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
            ),
        ],
        label="hinged_pair",
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )


def universal_boxes_tree(
    *, num_worlds: int = 1, device=None, offset: float = 0.4
) -> Scene:
    """`closed_boxes(closure="universal")` built as a tree instead of a loop.

    The second box hangs off the first through a two-angular-axis D6 tree
    edge: two generalized coordinates, no closure, no holonomic row. This is the
    minimal-coordinate reference the universal's four rows must reproduce
    without driving the freedoms they permit.
    """
    w = newton.ModelBuilder()
    half = (0.1, 0.1, 0.1)
    first = _box(
        w, pos=(0.0, 0.0, 1.0), half_extents=half, collide=False, free=False
    )
    second = _box(
        w, pos=(offset, 0.0, 1.0), half_extents=half, collide=False, free=False
    )
    w.add_articulation(
        [
            w.add_joint_free(child=first),
            w.add_joint_d6(
                parent=first,
                child=second,
                parent_xform=wp.transform(
                    wp.vec3(offset, 0.0, 0.0), wp.quat_identity()
                ),
                child_xform=wp.transform_identity(),
                angular_axes=[
                    newton.ModelBuilder.JointDofConfig(axis=newton.Axis.X),
                    newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
                ],
            ),
        ],
        label="universal_pair",
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )


def anchored_closures(
    *, num_worlds: int = 1, device=None, closure: str = "fixed"
) -> Scene:
    """A two-link chain pinned back to the world, plus a rider tied to its root.

    Two closures per world, covering both shapes of a holonomic row: one with
    the world as body A (`body_a_local == -1`, no A-side Jacobian and no
    `p_AcmBcm_W`), one with a real body. The chain is
    `world --free--> root --fixed--> tip`, with the closure pinning `tip` to the
    world so that the closing joint is not parallel to a body's own free joint.
    """
    w = newton.ModelBuilder()
    half = (0.08, 0.08, 0.08)
    root = _box(
        w, pos=(0.0, 0.0, 1.0), half_extents=half, collide=False, free=False
    )
    tip = _box(
        w, pos=(0.3, 0.0, 1.0), half_extents=half, collide=False, free=False
    )
    w.add_articulation(
        [
            w.add_joint_free(child=root),
            w.add_joint_fixed(
                parent=root,
                child=tip,
                parent_xform=wp.transform(
                    wp.vec3(0.3, 0.0, 0.0), wp.quat_identity()
                ),
                child_xform=wp.transform_identity(),
            ),
        ],
        label="chain",
    )
    rider = _box(
        w, pos=(0.0, 0.3, 1.0), half_extents=half, collide=False, free=False
    )
    w.add_articulation([w.add_joint_free(child=rider)], label="rider")

    # Both closures come after every tree joint, where Newton places a loop
    # closure.
    _add_closure(
        w,
        closure,
        label="anchor",
        parent=-1,
        child=tip,
        parent_xform=wp.transform(wp.vec3(0.3, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform_identity(),
    )
    _add_closure(
        w,
        closure,
        label="rider_tie",
        parent=root,
        child=rider,
        parent_xform=wp.transform(wp.vec3(0.0, 0.3, 0.0), wp.quat_identity()),
        child_xform=wp.transform_identity(),
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )


def mixed_closures(*, num_worlds: int = 1, device=None) -> Scene:
    """Six pairs of free boxes, one per holonomic closure shape.

    The closures are a weld, a hinge, a ball, a universal and two distance rows
    (one against each bound). With every member in one model, a member that
    reads another's slot range shows up.

    The distance bounds are violated by 2 mm at the initial separation. That
    keeps the active side active under a finite-difference perturbation and
    keeps v̂ in a range a float32 central difference resolves.
    """
    w = newton.ModelBuilder()
    half = (0.1, 0.1, 0.1)
    pairs = (
        ("fixed", (-1.0, 1.0)),
        ("revolute", (-1.0, 1.0)),
        ("ball", (-1.0, 1.0)),
        ("universal", (-1.0, 1.0)),
        ("distance", (0.402, 1.0)),  # s = 0.4 is just below the floor
        ("distance", (-1.0, 0.398)),  # s = 0.4 is just above the ceiling
    )
    for row, (closure, limits) in enumerate(pairs):
        y = 0.6 * float(row)
        first = _box(w, pos=(0.0, y, 1.0), half_extents=half, collide=False)
        second = _box(w, pos=(0.4, y, 1.0), half_extents=half, collide=False)
        kwargs = {
            "parent": first,
            "child": second,
            # As in `closed_boxes`: a distance row's anchors are the two body
            # origins, 0.4 m apart, while a weld's and a ball's coincide.
            "parent_xform": wp.transform_identity()
            if closure == "distance"
            else wp.transform(wp.vec3(0.4, 0.0, 0.0), wp.quat_identity()),
            "child_xform": wp.transform_identity(),
        }
        if closure == "distance":
            kwargs["limits"] = limits
        _add_closure(w, closure, **kwargs)
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )


def closure_onto_a_branching_body(*, num_worlds: int = 1, device=None) -> Scene:
    """A parallelogram loop whose closure lands on a body that carries a joint.

    Four bars R-C-D-A close a parallelogram and a fifth bar B hangs off A.
    Body A is the child of both its tree joint and the closure and still has a
    tree child, so `model.joint_ancestor` would name the closure as that
    child's parent joint; `intake.tree.tree_joint_ancestor` resolves this. A
    closure onto a leaf body cannot show it.
    """
    w = newton.ModelBuilder()
    Y = newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y)

    def bar(pos, half):
        return _box(w, pos=pos, half_extents=half, collide=False, free=False)

    flat, tall = (0.2, 0.02, 0.02), (0.02, 0.02, 0.1)
    R = bar((0.2, 0.0, 0.5), flat)
    C = bar((0.4, 0.0, 0.4), tall)
    D = bar((0.2, 0.0, 0.3), flat)
    A = bar((0.0, 0.0, 0.4), tall)
    B = bar((0.0, 0.0, 0.6), tall)
    w.add_articulation(
        [
            w.add_joint_revolute(
                parent=-1,
                child=R,
                axis=Y,
                parent_xform=_xf(0.2, 0.0, 0.5),
                child_xform=_xf(0.0, 0.0, 0.0),
            ),
            w.add_joint_revolute(
                parent=R,
                child=C,
                axis=Y,
                parent_xform=_xf(0.2, 0.0, 0.0),
                child_xform=_xf(0.0, 0.0, 0.1),
            ),
            w.add_joint_revolute(
                parent=C,
                child=D,
                axis=Y,
                parent_xform=_xf(0.0, 0.0, -0.1),
                child_xform=_xf(0.2, 0.0, 0.0),
            ),
            w.add_joint_revolute(
                parent=R,
                child=A,
                axis=Y,
                parent_xform=_xf(-0.2, 0.0, 0.0),
                child_xform=_xf(0.0, 0.0, 0.1),
            ),
            # The joint past the closure: its parent body is A, so
            # `model.joint_ancestor` misnames its ancestor.
            w.add_joint_revolute(
                parent=A,
                child=B,
                axis=Y,
                parent_xform=_xf(0.0, 0.0, 0.1),
                child_xform=_xf(0.0, 0.0, -0.1),
            ),
        ],
        label="parallelogram",
    )
    # The closure, last in the joint range and in no articulation. Both frames
    # are the corner at (0, 0, 0.3), so it starts satisfied.
    w.add_joint_revolute(
        label="closure",
        parent=D,
        child=A,
        axis=Y,
        parent_xform=_xf(-0.2, 0.0, 0.0),
        child_xform=_xf(0.0, 0.0, -0.1),
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )


def welded_branches(
    *, num_worlds: int = 1, tilt: float = 0.3, device=None
) -> Scene:
    """Two two-link branches off the world, their tips closed by a FIXED joint.

    Each articulation has a depth chain whose joints follow a loop closure in
    the joint array, so a joint's index does not equal its child body's;
    conflating the two gets the second world wrong.
    """
    w = newton.ModelBuilder()
    hinge = newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y)
    tips = []
    for sign in (-1.0, 1.0):
        upper = _box(
            w,
            pos=(sign * 0.15, 0.0, 0.4),
            half_extents=(0.02, 0.02, 0.1),
            collide=False,
            free=False,
        )
        root = w.add_joint_revolute(
            parent=-1,
            child=upper,
            axis=hinge,
            parent_xform=wp.transform(
                wp.vec3(sign * 0.15, 0.0, 0.5), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(0.0, 0.0, 0.1), wp.quat_identity()
            ),
        )
        lower = _box(
            w,
            pos=(sign * 0.075, 0.0, 0.3),
            half_extents=(0.075, 0.02, 0.02),
            collide=False,
            free=False,
        )
        elbow = w.add_joint_revolute(
            parent=upper,
            child=lower,
            axis=hinge,
            parent_xform=wp.transform(
                wp.vec3(0.0, 0.0, -0.1), wp.quat_identity()
            ),
            child_xform=wp.transform(
                wp.vec3(sign * 0.075, 0.0, 0.0), wp.quat_identity()
            ),
        )
        w.add_articulation([root, elbow])
        tips.append(lower)
    # The closure, added after both articulations and belonging to neither. Both
    # frames are the inner end of their branch's lower link, so it starts
    # satisfied and the linkage is a parallelogram with one degree of freedom.
    w.add_joint_fixed(
        label="splice",
        parent=tips[0],
        child=tips[1],
        parent_xform=wp.transform(wp.vec3(0.075, 0.0, 0.0), wp.quat_identity()),
        child_xform=wp.transform(wp.vec3(-0.075, 0.0, 0.0), wp.quat_identity()),
    )
    scene = _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=8,
        ground=False,
    )
    # Released from a tilt, so the linkage swings its one degree of freedom;
    # rotating both branches the same way and undoing it at the elbows keeps the
    # parallelogram closed, so the closure starts satisfied.
    model = scene.newton_model
    joint_q = model.joint_q.numpy()
    joint_q[:] = np.tile([tilt, -tilt, tilt, -tilt], num_worlds)
    model.joint_q.assign(joint_q)
    scene.newton_state.joint_q.assign(joint_q)
    newton.eval_fk(
        model,
        scene.newton_state.joint_q,
        scene.newton_state.joint_qd,
        scene.newton_state,
    )
    return scene


def loop_joint_index(model) -> int:
    """The model's single loop-closing joint, for tests that edit its frames."""
    closures = loop_closure_joints(model)
    assert len(closures) >= 1
    return int(closures[-1].joint)


def _pendulum_bar(builder, *, length, pos, free):
    """A slender bar along +x, its body frame at the end nearest the pivot."""
    xform = wp.transform(wp.vec3(*pos), wp.quat_identity())
    body = (
        builder.add_body(xform=xform) if free else builder.add_link(xform=xform)
    )
    builder.add_shape_box(
        body,
        hx=0.5 * length,
        hy=0.02,
        hz=0.02,
        xform=wp.transform(wp.vec3(0.5 * length, 0.0, 0.0), wp.quat_identity()),
        cfg=ShapeConfig(density=1000.0, has_shape_collision=False),
    )
    return body


def pendulum_one_bar(*, length: float = 0.4, device=None) -> Scene:
    """A rigid bar hinged to the world about y.

    The closed-form reference for `pendulum_welded_halves`.
    """
    w = newton.ModelBuilder()
    bar = _pendulum_bar(w, length=length, pos=(0.0, 0.0, 1.0), free=False)
    joint = w.add_joint_revolute(
        parent=-1,
        child=bar,
        axis=newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform_identity(),
    )
    w.add_articulation([joint])
    return _finalize(
        w, num_worlds=1, device=device, rigid_contact_max=8, ground=False
    )


def pendulum_welded_halves(*, length: float = 0.4, device=None) -> Scene:
    """The same bar, cut in half and closed back up with a FIXED loop joint.

    The inboard half is hinged at the world; the outboard half is a free body
    held only by the closure. Together the halves have the single bar's mass
    and inertia, so `pendulum_one_bar` is the closed-form reference.
    """
    w = newton.ModelBuilder()
    inner = _pendulum_bar(
        w, length=0.5 * length, pos=(0.0, 0.0, 1.0), free=False
    )
    joint = w.add_joint_revolute(
        parent=-1,
        child=inner,
        axis=newton.ModelBuilder.JointDofConfig(axis=newton.Axis.Y),
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 1.0), wp.quat_identity()),
        child_xform=wp.transform_identity(),
    )
    w.add_articulation([joint])
    outer = _pendulum_bar(
        w, length=0.5 * length, pos=(0.5 * length, 0.0, 1.0), free=True
    )
    w.add_joint_fixed(
        label="splice",
        parent=inner,
        child=outer,
        parent_xform=wp.transform(
            wp.vec3(0.5 * length, 0.0, 0.0), wp.quat_identity()
        ),
        child_xform=wp.transform_identity(),
    )
    return _finalize(
        w, num_worlds=1, device=device, rigid_contact_max=8, ground=False
    )


def build_patches(model, config):
    """A `BodyPairConstraintSet` on its own `Dynamics`, as in `SolverDrake`.

    `Dynamics` holds free motion, the per-body Jacobian layout and the per-world
    momentum operator A. The set owns the slot topology and the Jacobian
    assembly for every body-pair constraint; contact is one member.
    """
    dynamics = Dynamics(model)
    return BodyPairConstraintSet(
        [
            WeldConstraint(dynamics, config=config),
            HingeConstraint(dynamics, config=config),
            BallConstraint(dynamics, config=config),
            UniversalConstraint(dynamics, config=config),
            DistanceConstraint(dynamics, config=config),
            ContactConstraint(dynamics, config=config),
        ],
        dynamics,
    )


def compute_patches(pairs, state, contacts, *, control=None, dt=0.0):
    """Run this step's dynamics, then build every body-pair constraint's slots.

    Returns `(contact_data, dynamics_result)`. The Jacobian is assembled inside
    the set's build, once every constraint has marked the bodies it touches.
    """
    pairs.dynamics.compute(state, control, float(dt))
    pairs.build(BodyPairBuildContext(contacts=contacts, dt=float(dt)))
    return pairs["contact"].data, pairs.dynamics.result()


def animated_base_platform(
    *, num_worlds: int = 1, device=None, rigid_contact_max: int = 64
) -> Scene:
    """A plate welded to the world by a FIXED root joint, carrying a free box.

    The shape of `example_robot_allegro_hand`: a fixed-base articulation whose
    motion the caller prescribes by rewriting the root joint's `joint_X_p`
    between steps. The state carries no velocity for that motion, so the box
    rides along only if the solver infers the root's velocity from the rewrite
    (`dynamics/prescribed.py`).

    Body 0 is the plate (no dofs), body 1 the box (dofs 0-5); the plate's root
    joint is joint 0 and its top is at z = 0.22.
    """
    w = newton.ModelBuilder()
    plate = w.add_link(
        xform=wp.transform(wp.vec3(0.0, 0.0, 0.20), wp.quat_identity())
    )
    root = w.add_joint_fixed(
        -1,
        plate,
        parent_xform=wp.transform(wp.vec3(0.0, 0.0, 0.20), wp.quat_identity()),
    )
    w.add_shape_box(
        plate,
        hx=0.60,
        hy=0.30,
        hz=0.02,
        cfg=ShapeConfig(density=1000.0, mu=0.9, ke=1.0e5),
    )
    w.add_articulation([root])
    _box(
        w,
        pos=(0.0, 0.0, 0.25),
        half_extents=(0.03, 0.03, 0.03),
        density=1000.0,
        mu=0.9,
        ke=1.0e5,
    )
    return _finalize(
        w,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=rigid_contact_max,
        ground=False,
    )


def _physical_dof_ranges(fm):
    first = fm.tree_articulation_first_np
    stop = first + fm.tree_articulation_joints_np
    qd = fm.model.joint_qd_start.numpy()
    return qd[first], qd[stop] - qd[first]


def dense_articulation_jacobians(free_motion):
    """Unpack the solver's body Jacobians in Newton joint and DOF order."""
    fm = free_motion
    values = fm.J.numpy().reshape(-1, 6)
    columns = fm.jacobian_dof.numpy()
    offsets = fm.jacobian_offsets_np
    child = fm.model.joint_child.numpy()
    blocks = []
    for first, joints, dof, width in zip(
        fm.tree_articulation_first_np,
        fm.tree_articulation_joints_np,
        *_physical_dof_ranges(fm),
        strict=True,
    ):
        block = np.zeros((joints, 6, width), dtype=np.float64)
        for j in range(joints):
            b = child[first + j]
            entries = slice(offsets[b], offsets[b + 1])
            block[j][:, columns[entries] - dof] = values[entries].T
        blocks.append(block.reshape(6 * joints, width))
    return blocks


def dense_mass_blocks(fm):
    """Expand each packed physical mass block in Newton DOF order."""
    values = fm.M.numpy()
    n = fm.model.joint_dof_count // len(values)
    dense = np.zeros((len(values), n, n), dtype=np.float64)
    i, j = fm.mass_pairs.numpy().T
    dense[:, i, j] = values
    dense[:, j, i] = values
    blocks = []
    for start, width in zip(
        *_physical_dof_ranges(fm),
        strict=True,
    ):
        if width == 0:
            blocks.append(np.empty((0, 0)))
            continue
        env, first = divmod(int(start), n)
        ix = slice(first, first + width)
        blocks.append(dense[env, ix, ix])
    return blocks
