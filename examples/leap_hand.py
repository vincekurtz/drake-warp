"""LEAP hands flail at random around a cube.

The LEAP hand comes from MuJoCo Menagerie, with its own finger drives. Each
finger joint tracks a smooth random target about a curled pose, so the
fingers knock the cube about without grasping it. The palm faces up, tipped
so the cube rests against the curled fingers, with the thumb behind it. A
cube that falls out of its hand is dropped back in.

Run with:
    uv run examples/leap_hand.py --headless --test [--world-count 4]

Headless runs print timing at the end.
"""

import newton
import newton.examples
import numpy as np
import warp as wp
from frame_timer import FrameTimer
from solver_choice import add_solver_arg, make_solver

MENAGERIE_REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"
MENAGERIE_COMMIT = "526cc497b73413ecd990200b926be9357c6e6b26"
MODEL_FOLDER = "leap_hand"
MODEL_FILE = "right_hand.xml"

# Mean finger pose [rad] and the amplitude of the motion about it [rad], by
# joint name: flexion at the knuckle (mcp), spread (rot), and flexion of the
# two outer joints (pip, dip); the thumb's four joints, base first.
CAGE_Q = {"mcp": 0.9, "rot": 0.0, "pip": 0.6, "dip": 0.6}
THUMB_CAGE_Q = {"cmc": 1.0, "axl": 0.6, "mcp": 0.3, "ipl": 0.6}
AMPLITUDE = {"mcp": 0.45, "rot": 0.2, "pip": 0.6, "dip": 0.6}
THUMB_AMPLITUDE = {"cmc": 0.2, "axl": 0.2, "mcp": 0.6, "ipl": 0.8}
FREQUENCY = (0.5, 2.0)  # range of the motion's frequencies [Hz]
SEED = 0

# The hand model has its palm facing up, with the fingers along +x and the
# thumb opposite them. HAND_PITCH turns it about the world y axis, through
# the cube's start, to tip the fingertips down [rad].
HAND_PITCH = 0.65
CUBE_START = (-0.045, 0.035, 0.17)  # in the untilted hand's frame [m]
CUBE_HALF_WIDTH = 0.025  # [m]
CUBE_DENSITY = 500.0  # [kg/m³]
CUBE_MU = 0.5  # [-]
CUBE_COLOR = (0.9, 0.45, 0.1)
SPAWN_LIFT = 0.03  # respawned cubes drop from this high above the start [m]
DROPPED = 0.15  # a cube this far from its spawn point has dropped [m]
CONTACT_GAP = 0.002  # [m]
TIP_COLOR = (0.9, 0.9, 0.9)
# Visual faces this close to a fingertip pad's collider are shown white [m].
TIP_TOLERANCE = 1.2e-3
WORLD_SPACING = 0.4  # display-only pitch between worlds [m]


@wp.kernel(enable_backward=False)
def _flail(
    seed: int,
    clock: wp.array[wp.float32],
    finger_coord: wp.array[wp.int32],
    cage_q: wp.array[wp.float32],
    amplitude: wp.array[wp.float32],
    frequency_low: float,
    frequency_high: float,
    target_q: wp.array2d[wp.float32],
):
    """Move each finger target smoothly and at random about `cage_q`.

    Thread (w, i) handles finger joint i of world w, at coordinate
    `finger_coord[i]` of `target_q` viewed per world. The target is
    `cage_q + amplitude·(sin(2π f₁ t + φ₁) + sin(2π f₂ t + φ₂))/2` at time
    t = `clock[0]` [s], with frequencies and phases drawn once per (w, i).
    """
    w, i = wp.tid()
    rng = wp.rand_init(seed, w * finger_coord.shape[0] + i)
    t = clock[0]
    s = float(0.0)
    for _ in range(2):
        f = wp.randf(rng, frequency_low, frequency_high)
        phase = wp.randf(rng, 0.0, 2.0 * wp.pi)
        s += 0.5 * wp.sin(2.0 * wp.pi * f * t + phase)
    target_q[w, finger_coord[i]] = cage_q[i] + amplitude[i] * s


@wp.kernel(enable_backward=False)
def _tick(dt: float, clock: wp.array[wp.float32]):
    clock[0] = clock[0] + dt


@wp.kernel(enable_backward=False)
def _respawn_dropped(
    cube_body: int,
    cube_coord: int,
    cube_dof: int,
    cube_articulation: int,
    articulations_per_world: int,
    spawn_q: wp.array[wp.float32],
    dropped_distance: float,
    body_q: wp.array2d[wp.transform],
    joint_q: wp.array2d[wp.float32],
    joint_qd: wp.array2d[wp.float32],
    world_reset: wp.array[wp.bool],
    articulation_reset: wp.array[wp.bool],
    drops: wp.array[wp.int32],
):
    """Put each dropped cube back at its spawn pose, at rest.

    Thread w handles world w. `body_q`, `joint_q`, and `joint_qd` are viewed
    per world, and the cube's body, coordinates, and DOFs start at the given
    world-local indices. `spawn_q` is the cube's free-joint pose
    [p, q_xyzw]. A respawn flags the cube's world in `world_reset` and its
    articulation in `articulation_reset`, and counts in `drops`.
    """
    w = wp.tid()
    p_spawn = wp.vec3(spawn_q[0], spawn_q[1], spawn_q[2])
    p = wp.transform_get_translation(body_q[w, cube_body])
    dropped = wp.length(p - p_spawn) > dropped_distance
    world_reset[w] = dropped
    a = w * articulations_per_world + cube_articulation
    articulation_reset[a] = dropped
    if not dropped:
        return
    drops[w] = drops[w] + 1
    for i in range(7):
        joint_q[w, cube_coord + i] = spawn_q[i]
    for i in range(6):
        joint_qd[w, cube_dof + i] = 0.0


def _faces(mesh: newton.Mesh) -> np.ndarray:
    """The mesh's triangle corners, shape [faces, 3, 3]."""
    return mesh.vertices[np.asarray(mesh.indices).reshape(-1, 3)]


def _flat_shaded(corners: np.ndarray, color) -> newton.Mesh:
    """Make a visual mesh with unshared triangles, for one normal each."""
    normals = np.cross(
        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    )
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(length, 1.0e-12)
    return newton.Mesh(
        corners.reshape(-1, 3),
        np.arange(corners.shape[0] * 3, dtype=np.int32),
        normals=np.repeat(normals, 3, axis=0),
        compute_inertia=False,
        color=color,
    )


def _on_pad(corners, X_BV, pad, X_BT) -> np.ndarray:
    """Flag the visual faces that lie on a convex fingertip pad.

    `corners` are the visual mesh's faces in its shape frame V, and `pad` is
    the pad's collider mesh in its shape frame T, both on body B.
    """
    T_from_V = wp.transform_multiply(wp.transform_inverse(X_BT), X_BV)
    R = np.array(wp.quat_to_matrix(T_from_V.q)).reshape(3, 3)
    centers = corners.mean(axis=1) @ R.T + np.array(T_from_V.p)
    planes = _faces(pad)
    normals = np.cross(planes[:, 1] - planes[:, 0], planes[:, 2] - planes[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    offsets = np.einsum("fi,fi->f", normals, planes[:, 0])
    # Orient each plane outward, away from the pad's centroid.
    inward = normals @ pad.vertices.mean(axis=0) > offsets
    normals[inward] *= -1.0
    offsets[inward] *= -1.0
    distance = centers @ normals.T - offsets  # [faces, planes]
    return distance.max(axis=1) < TIP_TOLERANCE


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = args.world_count if args else 1
        self.timer = FrameTimer(
            args, self.frame_dt, self.sim_substeps, self.world_count
        )

        hand = self._build_hand()
        tilt = wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), HAND_PITCH)
        p_cube = wp.vec3(*CUBE_START)
        xform = wp.transform(p_cube - wp.quat_rotate(tilt, p_cube), tilt)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(self.world_count):
            builder.add_world(hand, xform=xform)
        builder.add_ground_plane(
            cfg=newton.ModelBuilder.ShapeConfig(gap=CONTACT_GAP)
        )
        self.model = builder.finalize()

        # Respawned cubes drop in from above where they start.
        start = self.model.joint_q.numpy()[
            self.cube_coord : self.cube_coord + 7
        ]
        start[2] += SPAWN_LIFT
        self.spawn_q = wp.array(start, dtype=wp.float32)

        self.solver = make_solver(self.model, args)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        E = self.world_count
        self.clock = wp.zeros(1, dtype=wp.float32)  # [s]
        # Worlds and articulations whose cube respawned this frame. The
        # world mask has the shape [E + 1] that `SolverDrake.reset` takes;
        # the last entry, the global world, stays False.
        self.world_reset = wp.zeros(E + 1, dtype=wp.bool)
        self.articulation_reset = wp.zeros(
            self.model.articulation_count, dtype=wp.bool
        )
        self.drops = wp.zeros(E, dtype=wp.int32)
        self.cube_turn = np.zeros(E)  # total cube rotation, for checks [rad]

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((WORLD_SPACING, WORLD_SPACING, 0.0))
        self.viewer.set_camera(wp.vec3(0.22, -0.3, 0.38), -35.0, 125.0)
        self.capture()

    def _build_hand(self) -> newton.ModelBuilder:
        """Load a hand, set its finger targets, and add a cube above it."""
        hand = newton.ModelBuilder(up_axis=newton.Axis.Z)
        hand.default_shape_cfg.gap = CONTACT_GAP
        folder = newton.examples.download_external_git_folder(
            MENAGERIE_REPO, MODEL_FOLDER, ref=MENAGERIE_COMMIT
        )
        hand.add_mjcf(str(folder / MODEL_FILE), enable_self_collisions=False)

        # The visual meshes have sharp edges that smooth normals blur, so
        # they are shaded by face. The white fingertip pads are colliders
        # only, so the faces of the fingertip meshes that lie on a pad are
        # moved to a white copy.
        labels = list(hand.shape_label)
        pads = {
            hand.shape_body[i]: i
            for i, label in enumerate(labels)
            if label.endswith("_tip")
        }
        for i, label in enumerate(labels):
            if not label.endswith("_visual"):
                continue
            mesh = hand.shape_source[i]
            corners = _faces(mesh)
            pad = pads.get(hand.shape_body[i])
            white = np.zeros(len(corners), dtype=bool)
            if pad is not None:
                white = _on_pad(
                    corners,
                    hand.shape_transform[i],
                    hand.shape_source[pad],
                    hand.shape_transform[pad],
                )
                hand.add_shape_mesh(
                    hand.shape_body[i],
                    xform=hand.shape_transform[i],
                    mesh=_flat_shaded(corners[white], TIP_COLOR),
                    cfg=newton.ModelBuilder.ShapeConfig(
                        density=0.0,
                        has_shape_collision=False,
                        has_particle_collision=False,
                    ),
                    color=TIP_COLOR,
                )
            hand.shape_source[i] = _flat_shaded(corners[~white], mesh.color)

        # Finger joints are labelled `<finger>_<joint>`, the thumb `th`.
        coords, cage, amplitude = [], [], []
        for j in range(hand.joint_count):
            if hand.joint_type[j] != newton.JointType.REVOLUTE:
                continue
            finger, joint = hand.joint_label[j].rsplit("/", 1)[-1].split("_")
            thumb = finger == "th"
            q = (THUMB_CAGE_Q if thumb else CAGE_Q)[joint]
            coord = hand.joint_q_start[j]
            hand.joint_q[coord] = q
            hand.joint_target_q[coord] = q
            coords.append(coord)
            cage.append(q)
            amplitude.append((THUMB_AMPLITUDE if thumb else AMPLITUDE)[joint])
        self.finger_coord = wp.array(coords, dtype=wp.int32)
        self.cage_q = wp.array(cage, dtype=wp.float32)
        self.amplitude = wp.array(amplitude, dtype=wp.float32)

        # The cube is the last body, on the last joint, a free joint, and
        # is its own articulation.
        self.cube_body = hand.add_body(
            xform=wp.transform(wp.vec3(*CUBE_START)), label="cube"
        )
        h = CUBE_HALF_WIDTH
        hand.add_shape_box(
            self.cube_body,
            hx=h,
            hy=h,
            hz=h,
            cfg=newton.ModelBuilder.ShapeConfig(
                density=CUBE_DENSITY, mu=CUBE_MU, gap=CONTACT_GAP
            ),
            color=CUBE_COLOR,
        )
        cube_joint = hand.joint_count - 1
        self.cube_coord = hand.joint_q_start[cube_joint]
        self.cube_dof = hand.joint_qd_start[cube_joint]
        self.cube_articulation = hand.articulation_count - 1
        self.articulations_per_world = hand.articulation_count
        return hand

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def _control(self):
        """Respawn dropped cubes and move the finger targets."""
        E = self.world_count
        wp.launch(
            _respawn_dropped,
            dim=E,
            inputs=[
                self.cube_body,
                self.cube_coord,
                self.cube_dof,
                self.cube_articulation,
                self.articulations_per_world,
                self.spawn_q,
                DROPPED,
                self.state_0.body_q.reshape((E, -1)),
                self.state_0.joint_q.reshape((E, -1)),
                self.state_0.joint_qd.reshape((E, -1)),
                self.world_reset,
                self.articulation_reset,
                self.drops,
            ],
        )
        self.solver.reset(
            self.state_0,
            world_mask=self.world_reset,
            flags=newton.StateFlags.NONE,
        )
        newton.eval_fk(
            self.model,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.state_0,
            mask=self.articulation_reset,
        )
        wp.launch(
            _flail,
            dim=(E, self.finger_coord.shape[0]),
            inputs=[
                SEED,
                self.clock,
                self.finger_coord,
                self.cage_q,
                self.amplitude,
                *FREQUENCY,
                self.control.joint_target_q.reshape((E, -1)),
            ],
        )
        wp.launch(_tick, dim=1, inputs=[self.frame_dt, self.clock])

    def simulate(self):
        self._control()
        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()
            self.viewer.apply_forces(self.state_0)
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.solver.step(
                self.state_0,
                self.state_1,
                self.control,
                self.contacts,
                self.sim_dt,
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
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

    def test_post_step(self):
        """Accumulate how far each cube has turned."""
        body_qd = self.state_0.body_qd.numpy()
        omega = body_qd.reshape(self.world_count, -1, 6)[:, self.cube_body, 3:]
        self.cube_turn += np.linalg.norm(omega, axis=1) * self.frame_dt

    def test_final(self):
        """Cubes seldom fall out, and every one is knocked about.

        Over the default 20 s, hands drop their cubes about 0.45 times each,
        and each cube turns 2.5 to 12 revolutions.
        """
        drops = int(self.drops.numpy().sum())
        allowed = 1 + self.world_count
        if not drops <= allowed:
            raise ValueError(f"{drops} cubes dropped, more than {allowed}")
        if not np.all(np.isfinite(self.state_0.body_q.numpy())):
            raise ValueError("the simulation diverged")
        turns = self.cube_turn / (2.0 * np.pi)
        w = int(turns.argmin())
        if not turns[w] > 2.0:
            raise ValueError(f"world {w}'s cube turned only {turns[w]:.1f} rev")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        add_solver_arg(parser)
        parser.set_defaults(num_frames=1200)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    example.timer.print()
