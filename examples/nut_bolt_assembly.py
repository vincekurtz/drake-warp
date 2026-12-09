"""A Franka arm threads a nut onto a bolt, then carries the assembly away.

The Franka FR3 grasps an M20 nut and turns it in 300° strokes on a standing
bolt. Each return stroke aligns the gripper with the next pair of flats.
The arm then lifts the assembly by the nut and places it bolt-head down.
The thread friction coefficient is 0.3.

The FR3 comes from `newton-assets`. Signed distance fields from the
IsaacGymEnvs Factory meshes model thread contact. Joint-space PD tracks
an inverse-kinematics trajectory with gravity compensation through
`joint_f`. Only the finger pads collide with the parts.

With `--world-count N`, each world places the nut, the bolt, and the goal at
its own positions and yaws, so the arms take different paths and thread from
different starting phases. World 0 matches the single-world run.

Run with:
    uv run examples/nut_bolt_assembly.py --headless --test [--world-count 4]

Headless runs print timing at the end, with the task controller and its
inverse kinematics reported separately.
"""

import tempfile
from pathlib import Path
from typing import NamedTuple

import newton
import newton.examples
import newton.ik as ik
import newton.utils
import numpy as np
import trimesh
import warp as wp
from frame_timer import FrameTimer
from solver_choice import add_solver_arg, make_solver

from drake_warp import DrakeParams

# ---- Parts -----------------------------------------------------------------
FACTORY_REPO = "https://github.com/isaac-sim/IsaacGymEnvs.git"
FACTORY_FOLDER = "assets/factory/mesh/factory_nut_bolt"
BOLT_FILE = "factory_bolt_m20_loose.obj"
NUT_FILE = "factory_nut_m20_loose_subdiv_3x.obj"
SDF_CACHE = Path(tempfile.gettempdir()) / "newton_sdf_cache"

STEEL_DENSITY = 8000.0  # [kg/m³]
MU_STEEL = 0.3  # nut and bolt [-]
MU_PAD = 1.0  # table and finger pads [-]
BOLT_LENGTH = 0.065  # head underside to tip [m]
NUT_HALF_HEIGHT = 0.008  # [m]
NUT_SEATED_Z = 0.028  # nut centre in the mesh files' assembled frame [m]
CONTACT_GAP = 1.0e-3  # contact detection gap of every shape [m]

# ---- Layout: table top at z = 0, robot base at the origin [m] --------------
TABLE_CENTER = (0.3, 0.0)  # [m]
TABLE_HALF = (0.5, 0.6, 0.025)  # half-extents; the table stands on the floor
WORLD_SPACING = 1.5  # display-only pitch of the worlds' grid [m]
NUT_START = (0.45, -0.18)
NUT_START_YAW = 0.3  # [rad]
BOLT_START = (0.50, 0.05)
BOLT_GOAL = (0.35, 0.30)
# Worlds after the first move each of these positions by up to this much
# along x and y, and turn the nut and bolt to uniformly random yaws.
LAYOUT_JITTER = 0.05  # [m]
SEED = 0

# ---- Robot -----------------------------------------------------------------
ARM_KE = (1500.0, 1500.0, 1200.0, 1200.0, 400.0, 400.0, 200.0)  # [N·m/rad]
ARM_KD = (60.0, 60.0, 50.0, 50.0, 15.0, 15.0, 8.0)  # [N·m·s/rad]
ARM_ARMATURE = (0.3, 0.3, 0.3, 0.3, 0.11, 0.11, 0.11)  # [kg·m²]
HOME_Q = (0.0, -0.3, 0.0, -2.3, 0.0, 2.0, 0.785)  # [rad]
FINGER_OPEN = 0.04  # per-finger opening [m]
FINGER_KE = 5000.0  # [N/m]
FINGER_KD = 50.0  # [N·s/m]
FINGER_ARMATURE = 0.15  # [kg]
GRIP_FORCE = 30.0  # per-finger effort limit, so the squeeze on the nut [N]

# ---- Task ------------------------------------------------------------------
GRASP_HEIGHT = 2.5e-3  # tool point above the nut centre when grasping [m]
APPROACH_HEIGHT = 0.06  # clearance for moves over the parts [m]
CARRY_HEIGHT = 0.15  # bolt underside above the table while carried [m]
STROKE = 5.0 * np.pi / 3.0  # tool turn per threading stroke [rad]
STROKE_RATE = 2.5  # tool yaw rate while threading [rad/s]
Q7_START = -2.5  # joint 7 is wound back to here before threading [rad]
Q7_MAX = 2.9  # a stroke ends early if joint 7 reaches this [rad]
PRELOAD = 0.5e-3  # tool commanded this far below the nut while threading [m]
ENGAGED = 8.0e-3  # threaded depth that ends threading [m]
MAX_STROKES = 6

# ---- Collision budgets, per world ------------------------------------------
# Newton's contact and triangle-pair buffers are shared by all worlds, so each
# is sized as its per-world budget times the world count. Newton's own
# triangle-pair estimate does not grow with the world count, and an overflow
# drops thread contacts. Threading peaks near 540 contacts and 233k mesh
# triangle pairs per world.
CONTACTS_PER_WORLD = 700
TRIANGLE_PAIRS_PER_WORLD = 300_000


def _load_part(name: str, offset_z: float = 0.0) -> newton.Mesh:
    """Load a Factory mesh, shift it along z [m], and cook its SDF."""
    folder = newton.examples.download_external_git_folder(
        FACTORY_REPO, FACTORY_FOLDER
    )
    data = trimesh.load(folder / name, force="mesh")
    vertices = np.asarray(data.vertices, dtype=np.float32)
    vertices[:, 2] += offset_z
    mesh = newton.Mesh(vertices, np.asarray(data.faces, np.int32).ravel())
    mesh.build_sdf(
        max_resolution=512,
        narrow_band_range=(-0.005, 0.005),
        margin=0.005,
        cache_dir=SDF_CACHE,
    )
    return mesh


def _rotation(q) -> np.ndarray:
    """Rotation matrix of an xyzw quaternion."""
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _tool_down(yaw: float) -> np.ndarray:
    """xyzw quaternion of Rz(yaw)·Rx(π): tool z down, tool x at `yaw`."""
    return np.array([np.cos(0.5 * yaw), np.sin(0.5 * yaw), 0.0, 0.0])


def _yaw(X) -> float:
    """Heading of a pose's x axis in the table plane [rad]."""
    R = _rotation(X[3:7])
    return float(np.arctan2(R[1, 0], R[0, 0]))


def _tool_position(held, target, yaw: float) -> np.ndarray:
    """Tool position at `yaw` that puts a held point at `target` [m].

    Args:
        held: The point in the tool frame [m], shape [3].
        target: Where the point should be, in the world frame [m], shape [3].
        yaw: The tool yaw [rad].
    """
    return np.asarray(target) - _rotation(_tool_down(yaw)) @ held


def _smooth(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s * s * (3.0 - 2.0 * s)


class _Layout(NamedTuple):
    """One world's part placement on the table: (x, y) [m] and yaw [rad]."""

    nut: tuple[float, float]
    nut_yaw: float
    bolt: tuple[float, float]
    bolt_yaw: float
    goal: tuple[float, float]  # where the bolt is placed


def _layouts(count: int) -> list[_Layout]:
    """The default layout for world 0, then `count - 1` seeded draws."""
    rng = np.random.default_rng(SEED)

    def near(xy):
        offset = rng.uniform(-LAYOUT_JITTER, LAYOUT_JITTER, size=2)
        return tuple(float(v) for v in np.add(xy, offset))

    def turn():
        return float(rng.uniform(-np.pi, np.pi))

    layouts = [_Layout(NUT_START, NUT_START_YAW, BOLT_START, 0.0, BOLT_GOAL)]
    for _ in range(1, count):
        layouts.append(
            _Layout(
                near(NUT_START),
                turn(),
                near(BOLT_START),
                turn(),
                near(BOLT_GOAL),
            )
        )
    return layouts


class _Tool:
    """One world's commanded tool position [m], yaw [rad], and opening [m]."""

    def __init__(self, pos, yaw: float):
        self.pos = np.array(pos, dtype=float)
        self.yaw = float(yaw)
        self.width = FINGER_OPEN


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 2
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = args.world_count if args else 1
        self.timer = FrameTimer(
            args, self.frame_dt, self.sim_substeps, self.world_count
        )

        robot = self._build_robot()
        self.tcp = robot.body_label.index("fr3/fr3_hand_tcp")
        self.robot_bodies = robot.body_count
        self.ik_model = robot.finalize()

        # The worlds share one robot and one pair of meshes and differ only
        # in where the parts start and where the bolt goes. The nut mesh is
        # authored seated on the bolt; move its origin to its centre.
        bolt_mesh = _load_part(BOLT_FILE)
        nut_mesh = _load_part(NUT_FILE, offset_z=-NUT_SEATED_Z)
        self.layouts = _layouts(self.world_count)
        builder = newton.ModelBuilder()
        for layout in self.layouts:
            world = newton.ModelBuilder()
            world.rigid_gap = CONTACT_GAP
            world.add_builder(robot)
            self.nut, self.bolt = self._add_parts(
                world, nut_mesh, bolt_mesh, layout
            )
            self._add_table(world)
            builder.add_world(world)
        self.bodies_per_world = world.body_count
        self.model = builder.finalize()

        self.solver = make_solver(
            self.model,
            args,
            DrakeParams(max_rigid_contacts=CONTACTS_PER_WORLD),
        )
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(
            self.model,
            reduce_contacts=True,
            rigid_contact_max=CONTACTS_PER_WORLD * self.world_count,
            max_triangle_pairs=TRIANGLE_PAIRS_PER_WORLD * self.world_count,
        )
        self.contacts = self.collision_pipeline.contacts()

        # Gravity compensation g(q) [N·m or N] for the arm; the parts are
        # their own articulations and are masked out.
        root = self.model.joint_child.numpy()[
            self.model.articulation_start.numpy()[:-1]
        ]
        self.arm_mask = wp.array(
            root % self.bodies_per_world < self.robot_bodies, dtype=bool
        )
        self.gravity_force = wp.zeros_like(self.control.joint_f)

        self._setup_ik()
        self._setup_tasks()

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((WORLD_SPACING, WORLD_SPACING, 0.0))
        self.viewer.set_camera(wp.vec3(1.0, -0.5, 0.45), -25.0, 135.0)
        self.capture()

    # ---- Scene -------------------------------------------------------------

    def _build_robot(self) -> newton.ModelBuilder:
        robot = newton.ModelBuilder()
        robot.rigid_gap = CONTACT_GAP
        robot.add_urdf(
            newton.utils.download_asset("franka_emika_panda")
            / "urdf/fr3_franka_hand.urdf",
            floating=False,
            enable_self_collisions=False,
            joint_damping_mode="passive",
        )
        fingers = {
            robot.body_label.index(f"fr3/fr3_{side}finger")
            for side in ("left", "right")
        }
        collide = int(newton.ShapeFlags.COLLIDE_SHAPES)
        for s in range(robot.shape_count):
            if robot.shape_body[s] in fingers:
                robot.shape_material_mu[s] = MU_PAD
            else:
                robot.shape_flags[s] &= ~collide

        position = int(newton.JointTargetMode.POSITION)
        robot.joint_q[:9] = [*HOME_Q, FINGER_OPEN, FINGER_OPEN]
        robot.joint_target_q[:9] = robot.joint_q[:9]
        for i in range(7):
            robot.joint_target_ke[i] = ARM_KE[i]
            robot.joint_target_kd[i] = ARM_KD[i]
            robot.joint_armature[i] = ARM_ARMATURE[i]
            robot.joint_target_mode[i] = position
        for i in (7, 8):
            robot.joint_target_ke[i] = FINGER_KE
            robot.joint_target_kd[i] = FINGER_KD
            robot.joint_effort_limit[i] = GRIP_FORCE
            robot.joint_armature[i] = FINGER_ARMATURE
            robot.joint_target_mode[i] = position
        # The URDF's <mimic> is not imported. Couple the fingers so the grasp
        # centres the nut between them.
        left, right = (
            robot.joint_label.index(f"fr3/fr3_finger_joint{i}") for i in (1, 2)
        )
        robot.set_joint_mimic(right, left)
        return robot

    @staticmethod
    def _add_table(world: newton.ModelBuilder) -> None:
        """Add the table, top at z = 0, standing on the floor."""
        hx, hy, hz = TABLE_HALF
        world.add_shape_box(
            body=-1,
            xform=wp.transform(wp.vec3(*TABLE_CENTER, -hz)),
            hx=hx,
            hy=hy,
            hz=hz,
            cfg=newton.ModelBuilder.ShapeConfig(mu=MU_PAD),
        )
        world.add_ground_plane(height=-2.0 * hz)

    @staticmethod
    def _add_parts(
        world: newton.ModelBuilder,
        nut_mesh: newton.Mesh,
        bolt_mesh: newton.Mesh,
        layout: _Layout,
    ) -> tuple[int, int]:
        """Stand the nut and bolt on the table; return their body indices.

        The bolt's origin is the centre of its head's underside, and the nut's
        is its centre.
        """
        steel = newton.ModelBuilder.ShapeConfig(
            mu=MU_STEEL, density=STEEL_DENSITY, margin=0.0
        )
        z = wp.vec3(0.0, 0.0, 1.0)
        nut = world.add_body(
            xform=wp.transform(
                wp.vec3(*layout.nut, NUT_HALF_HEIGHT + 1.0e-4),
                wp.quat_from_axis_angle(z, layout.nut_yaw),
            ),
            label="nut",
        )
        world.add_shape_mesh(
            nut, mesh=nut_mesh, cfg=steel, color=(0.75, 0.6, 0.2)
        )
        bolt = world.add_body(
            xform=wp.transform(
                wp.vec3(*layout.bolt, 1.0e-4),
                wp.quat_from_axis_angle(z, layout.bolt_yaw),
            ),
            label="bolt",
        )
        world.add_shape_mesh(
            bolt, mesh=bolt_mesh, cfg=steel, color=(0.55, 0.57, 0.6)
        )
        return nut, bolt

    # ---- Inverse kinematics ------------------------------------------------

    def _setup_ik(self):
        E = self.world_count
        X_WT = self.state_0.body_q.numpy()[self.tcp]
        self.pos_obj = ik.IKObjectivePosition(
            link_index=self.tcp,
            link_offset=wp.vec3(0.0, 0.0, 0.0),
            target_positions=wp.array([X_WT[:3]] * E, dtype=wp.vec3),
        )
        self.rot_obj = ik.IKObjectiveRotation(
            link_index=self.tcp,
            link_offset_rotation=wp.quat_identity(),
            target_rotations=wp.array([X_WT[3:7]] * E, dtype=wp.vec4),
        )
        limits = ik.IKObjectiveJointLimit(
            joint_limit_lower=wp.array(
                np.tile(self.ik_model.joint_limit_lower.numpy(), E),
                dtype=wp.float32,
            ),
            joint_limit_upper=wp.array(
                np.tile(self.ik_model.joint_limit_upper.numpy(), E),
                dtype=wp.float32,
            ),
        )
        # IK solution per world, shape [E, 9]: 7 arm joints, then fingers.
        self.ik_q = wp.array(
            np.tile(self.ik_model.joint_q.numpy(), (E, 1)), dtype=wp.float32
        )
        self.ik_solver = ik.IKSolver(
            model=self.ik_model,
            n_problems=E,
            objectives=[self.pos_obj, self.rot_obj, limits],
            lambda_initial=0.1,
            jacobian_mode=ik.IKJacobianType.ANALYTIC,
        )
        # Finger position targets per world [m], shape [E, 2].
        self.finger_target = wp.zeros((E, 2), dtype=wp.float32)

    # ---- Task --------------------------------------------------------------

    def _setup_tasks(self):
        self.body_q = self.state_0.body_q.numpy()
        X_WT = self.body_q[self.tcp]
        self.tools = [
            _Tool(X_WT[:3], _yaw(X_WT)) for _ in range(self.world_count)
        ]
        self.ik_q7 = np.full(self.world_count, HOME_Q[6])
        self.done = [False] * self.world_count
        self.log = [{} for _ in range(self.world_count)]
        self.tasks = [self._task(w) for w in range(self.world_count)]

    def _pose(self, w: int, body: int) -> np.ndarray:
        """World pose [p, q_xyzw] of a body in world `w`, as last read."""
        return self.body_q[w * self.bodies_per_world + body]

    def _offset(self, w: int, body: int) -> np.ndarray:
        """Origin of `body` in the measured tool frame [m]."""
        X_WT = self._pose(w, self.tcp)
        return _rotation(X_WT[3:7]).T @ (self._pose(w, body)[:3] - X_WT[:3])

    def _carry(self, w: int, held, target) -> np.ndarray:
        """Tool position at the current yaw that puts `held` at `target`."""
        return _tool_position(held, target, self.tools[w].yaw)

    def _axial_gap(self, w: int) -> float:
        """Nut centre above the bolt origin, along the bolt axis [m]."""
        X_bolt = self._pose(w, self.bolt)
        axis = _rotation(X_bolt[3:7])[:, 2]
        return float(axis @ (self._pose(w, self.nut)[:3] - X_bolt[:3]))

    def _depth(self, w: int) -> float:
        """Threaded depth: the bolt tip above the nut's underside [m]."""
        return BOLT_LENGTH - (self._axial_gap(w) - NUT_HALF_HEIGHT)

    def _grasp_yaw(self, w: int, near: float) -> float:
        """The tool yaw nearest `near` that puts the fingers on two flats.

        The fingers close along the tool y axis, at yaw - 90°. The nut's
        flat normals lie along its x axis and every 60° from it.
        """
        flat = _yaw(self._pose(w, self.nut)) + np.pi / 6.0
        step = np.pi / 3.0
        return flat + step * np.round((near - flat) / step)

    def _move(self, w, pos=None, yaw=None, width=None, duration=1.0):
        """Blend world `w`'s tool command to a new one, a frame per step."""
        tool = self.tools[w]
        p0, y0, g0 = tool.pos.copy(), tool.yaw, tool.width
        p1 = p0 if pos is None else np.asarray(pos, dtype=float)
        y1 = y0 if yaw is None else yaw
        g1 = g0 if width is None else width
        steps = max(1, round(duration / self.frame_dt))
        for k in range(1, steps + 1):
            s = _smooth(k / steps)
            tool.pos = p0 + s * (p1 - p0)
            tool.yaw = y0 + s * (y1 - y0)
            tool.width = g0 + s * (g1 - g0)
            yield

    def _hold(self, duration):
        for _ in range(max(1, round(duration / self.frame_dt))):
            yield

    def _task(self, w: int):
        """World `w`'s pick, thread, carry, and place, a frame per step."""
        up = np.array([0.0, 0.0, 1.0])
        tool = self.tools[w]

        # Pick the nut off the table.
        nut = self._pose(w, self.nut)[:3]
        above = nut + (APPROACH_HEIGHT + GRASP_HEIGHT) * up
        yaw = self._grasp_yaw(w, near=tool.yaw)
        yield from self._move(w, above, yaw, duration=1.5)
        yield from self._move(w, nut + GRASP_HEIGHT * up, duration=1.0)
        yield from self._move(w, width=0.0, duration=0.5)
        yield from self._hold(0.3)
        yield from self._move(w, above, duration=1.0)
        held = self._offset(w, self.nut)

        # Stand the nut on the bolt's tip, with joint 7 wound back to the
        # start of its travel. Joints 1 and 5 take part of any tool yaw, so
        # wind by feedback on the IK solution rather than by a fixed angle.
        axis = self._pose(w, self.bolt)[:3].copy()
        tip = axis + (BOLT_LENGTH + NUT_HALF_HEIGHT) * up
        hover = tip + APPROACH_HEIGHT * up
        yield from self._move(w, self._carry(w, held, hover), duration=2.0)
        while self.ik_q7[w] > Q7_START:
            tool.yaw += STROKE_RATE * self.frame_dt
            tool.pos = self._carry(w, held, hover)
            yield
        yield from self._move(w, self._carry(w, held, tip), duration=1.0)
        yield from self._hold(0.3)

        # Thread the nut down. A stroke turns the tool about the bolt axis
        # and holds it PRELOAD below the nut's current height, which keeps
        # the push light even when the thread binds.
        for stroke in range(MAX_STROKES):
            held = self._offset(w, self.nut)
            yaw0 = tool.yaw
            while tool.yaw > yaw0 - STROKE and self.ik_q7[w] < Q7_MAX:
                tool.yaw = max(
                    tool.yaw - STROKE_RATE * self.frame_dt, yaw0 - STROKE
                )
                axis[2] = self._pose(w, self.nut)[2] - PRELOAD
                tool.pos = self._carry(w, held, axis)
                yield
            yield from self._hold(0.2)
            self.log[w][f"depth after stroke {stroke}"] = self._depth(w)
            if self._depth(w) >= ENGAGED:
                break
            # Let go, turn back a stroke, and grip the next pair of flats.
            yield from self._move(w, width=FINGER_OPEN, duration=0.4)
            yaw = self._grasp_yaw(w, near=tool.yaw + STROKE)
            nut = self._pose(w, self.nut)[:3]
            yield from self._move(w, nut + GRASP_HEIGHT * up, yaw, None, 1.5)
            yield from self._move(w, width=0.0, duration=0.4)
            yield from self._hold(0.2)

        # Lift the assembly by the nut. Joint 7 unwinds on the way up so the
        # swing to the goal does not run it into its limit.
        goal = np.array([*self.layouts[w].goal, 0.0])
        lift = tool.pos + CARRY_HEIGHT * up
        yield from self._move(w, lift, tool.yaw + np.pi, duration=2.0)
        yield from self._hold(0.3)
        self.log[w]["gap lifted"] = self._axial_gap(w)
        held = self._offset(w, self.bolt)
        carry = self._carry(w, held, goal + CARRY_HEIGHT * up)
        yield from self._move(w, carry, duration=2.0)
        yield from self._hold(0.5)
        self.log[w]["gap carried"] = self._axial_gap(w)
        self.log[w]["bolt height carried"] = float(self._pose(w, self.bolt)[2])

        # Stand the bolt on its head and let go.
        place = self._carry(w, held, goal + 2.0e-3 * up)
        yield from self._move(w, place, duration=1.5)
        yield from self._move(w, width=FINGER_OPEN, duration=0.5)
        yield from self._move(w, tool.pos + 0.1 * up, duration=1.0)
        self.done[w] = True
        while True:
            yield

    # ---- Simulation --------------------------------------------------------

    def capture(self):
        self.graph = None
        self.ik_graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph
            with wp.ScopedCapture() as capture:
                self._solve_ik()
            self.ik_graph = capture.graph

    def simulate(self):
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            newton.eval_inverse_dynamics_passive(
                self.model,
                self.state_0,
                gravity_force=self.gravity_force,
                mask=self.arm_mask,
            )
            wp.copy(self.control.joint_f, self.gravity_force)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def _solve_ik(self):
        """Solve IK from the last solution and write the joint targets."""
        self.ik_solver.step(self.ik_q, self.ik_q, iterations=24)
        targets = self.control.joint_target_q.reshape((self.world_count, -1))
        wp.copy(dest=targets[:, :7], src=self.ik_q[:, :7])
        wp.copy(dest=targets[:, 7:9], src=self.finger_target)

    def _command(self):
        """Advance every world's task a frame and send its tool command."""
        self.body_q = self.state_0.body_q.numpy()
        for task in self.tasks:
            next(task)
        self.pos_obj.set_target_positions(
            wp.array([t.pos for t in self.tools], dtype=wp.vec3)
        )
        self.rot_obj.set_target_rotations(
            wp.array([_tool_down(t.yaw) for t in self.tools], dtype=wp.vec4)
        )
        self.finger_target.assign(
            np.array([[t.width, t.width] for t in self.tools], np.float32)
        )
        if self.ik_graph:
            wp.capture_launch(self.ik_graph)
        else:
            self._solve_ik()
        self.ik_q7 = self.ik_q.numpy()[:, 6]

    def step(self):
        with self.timer.host("task and IK"):
            self._command()
        with self.timer.physics():
            if self.graph:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()

    # ---- Checks ------------------------------------------------------------

    def test_final(self):
        """Each bolt hung from its nut and now stands threaded at the goal."""
        self.body_q = self.state_0.body_q.numpy()
        for w in range(self.world_count):
            log = self.log[w]
            if not self.done[w]:
                raise ValueError(f"world {w} did not finish the task: {log}")
            if not log["bolt height carried"] > 0.5 * CARRY_HEIGHT:
                raise ValueError(f"world {w}: the bolt was not lifted: {log}")
            # Creep of the bolt out of the nut while it hung from it.
            slip = log["gap carried"] - log["gap lifted"]
            if not abs(slip) < 2.0e-4:
                raise ValueError(f"world {w}: bolt slid {slip:.2e} m in nut")
            X_bolt = self._pose(w, self.bolt)
            miss = np.linalg.norm(X_bolt[:2] - np.array(self.layouts[w].goal))
            if not miss < 0.01:
                raise ValueError(f"world {w}: bolt {miss:.3f} m from goal")
            if not abs(X_bolt[2]) < 1.0e-3:
                raise ValueError(f"world {w}: bolt base at z={X_bolt[2]:.4f}")
            tilt = np.arccos(np.clip(_rotation(X_bolt[3:7])[2, 2], -1.0, 1.0))
            if not tilt < np.deg2rad(2.0):
                raise ValueError(f"world {w}: bolt tilted {tilt:.3f} rad")
            if not self._depth(w) >= ENGAGED:
                raise ValueError(
                    f"world {w}: only {self._depth(w):.4f} m threaded: {log}"
                )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        add_solver_arg(parser)
        parser.set_defaults(num_frames=2400)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    example.timer.print()
