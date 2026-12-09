"""Unitree G1 humanoids walk at random under a pretrained policy.

The G1 model comes from mjlab and its velocity-tracking policy from the
`robomotic/mjlab-policies` repository on Hugging Face, which trained it in
mjlab on that model. Every 10 ms the policy reads the pelvis IMU, the gravity
direction, the joint positions and velocities, its last action, and a
velocity command, and returns joint position targets for PD drives.

Each robot starts facing a random way and every few seconds draws a new
forward, lateral, and turning velocity command. A robot that falls is stood
back up where it lies. The commands, the policy, and the recovery run on the
device for all worlds at once, captured in the same CUDA graph as the
physics.

Run with:
    uv run examples/g1_locomotion.py --headless --test [--world-count 4]

Headless runs print timing at the end.
"""

import hashlib
import re
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import newton
import newton.examples
import numpy as np
import onnx
import warp as wp
from frame_timer import FrameTimer
from solver_choice import add_solver_arg, make_solver
from warp_nn.runtime import OnnxRuntime

# The model at the mjlab commit the policy was trained on.
MJLAB_REPO = "https://github.com/mujocolab/mjlab.git"
MJLAB_COMMIT = "e710cead240b4c0f6f52afaa4f4b2a22c734082c"
MODEL_FOLDER = "src/mjlab/asset_zoo/robots/unitree_g1/xmls"
MODEL_FILE = "g1.xml"
POLICY_URL = (
    "https://huggingface.co/robomotic/mjlab-policies/resolve/"
    "f277ca88cd8defb034d38cf0dab658de2b1f4950/"
    "g1_velocity/2026-04-26_20-11-37/policy.onnx"
)
POLICY_SHA256 = (
    "614e6866d72a4ffbb9786ac9d81c41761f3eae61e0f8815a45b7c6bc7db793c1"
)

# Actuators as mjlab models them, by joint name: rotor inertia reflected
# through the gearbox [kg·m²] and torque limit [N·m]. The ankles and the
# waist pitch and roll are each driven by two 5020 motors through a linkage.
ACTUATORS = (
    (r".*_(elbow|shoulder_\w+|wrist_roll)_joint", 0.003609725, 25.0),
    (r".*_hip_(pitch|yaw)_joint|waist_yaw_joint", 0.010177520, 88.0),
    (r".*_(hip_roll|knee)_joint", 0.025101925, 139.0),
    (r".*_wrist_(pitch|yaw)_joint", 0.00425, 5.0),
    (r".*_ankle_\w+_joint|waist_(pitch|roll)_joint", 0.00721945, 50.0),
)

# Only the foot capsules have friction, as in training.
FOOT_COLLIDER = r".*_foot\d_collision"
MU = 0.6  # friction of the feet and the ground [-]

BASE_HEIGHT = 0.76  # pelvis height when standing up [m]
IMU_SITE = "imu_in_pelvis"

# Velocity commands, drawn uniformly per world: forward [m/s], lateral
# [m/s], and turning [rad/s] in the pelvis frame, each held for a time drawn
# from COMMAND_HOLD [s].
COMMAND_LOW = (-0.5, -0.4, -0.5)
COMMAND_HIGH = (1.0, 0.4, 0.5)
COMMAND_HOLD = (2.0, 5.0)
SEED = 0

# A robot has fallen once its pelvis is below FALLEN_HEIGHT [m] or its
# pelvis z axis has tipped more than 60° from vertical.
FALLEN_HEIGHT = 0.5
FALLEN_UPRIGHTNESS = 0.5  # cosine of the tip angle [-]

WORLD_SPACING = 3.0  # display-only pitch between worlds [m]


@wp.kernel(enable_backward=False)
def _draw_commands(
    seed: int,
    frame_dt: float,
    command_low: wp.vec3,
    command_high: wp.vec3,
    hold_low: float,
    hold_high: float,
    draws: wp.array[wp.int32],
    hold: wp.array[wp.float32],
    command: wp.array[wp.vec3],
):
    """Count down each world's command and draw a new one when it expires.

    Thread w handles world w. `hold` is the time left on the command [s],
    and `draws` counts the world's draws so that each draw is fresh.
    """
    w = wp.tid()
    hold[w] = hold[w] - frame_dt
    if hold[w] > 0.0:
        return
    rng = wp.rand_init(seed, w * 65536 + draws[w])
    draws[w] = draws[w] + 1
    command[w] = wp.vec3(
        wp.randf(rng, command_low[0], command_high[0]),
        wp.randf(rng, command_low[1], command_high[1]),
        wp.randf(rng, command_low[2], command_high[2]),
    )
    hold[w] = wp.randf(rng, hold_low, hold_high)


@wp.kernel(enable_backward=False)
def _stand_up_fallen(
    default_q: wp.array[wp.float32],
    base_height: float,
    fallen_height: float,
    fallen_uprightness: float,
    joint_q: wp.array2d[wp.float32],
    joint_qd: wp.array2d[wp.float32],
    last_action: wp.array2d[wp.float32],
    fallen: wp.array[wp.bool],
    falls: wp.array[wp.int32],
):
    """Stand each fallen robot up where it lies, facing the same way.

    Thread w handles world w. `joint_q` and `joint_qd` are viewed per world,
    shapes [E, 7 + n] and [E, 6 + n], with the floating base first. A fallen
    robot returns to `default_q` at rest, keeping its position across the
    ground and its heading, and its last action is cleared. `fallen` marks
    the worlds reset this frame, and `falls` counts each world's falls.
    """
    w = wp.tid()
    q_WB = wp.quat(joint_q[w, 3], joint_q[w, 4], joint_q[w, 5], joint_q[w, 6])
    up = wp.quat_rotate(q_WB, wp.vec3(0.0, 0.0, 1.0))
    down = joint_q[w, 2] < fallen_height or up[2] < fallen_uprightness
    fallen[w] = down
    if not down:
        return
    falls[w] = falls[w] + 1

    forward = wp.quat_rotate(q_WB, wp.vec3(1.0, 0.0, 0.0))
    yaw = wp.atan2(forward[1], forward[0])
    q_heading = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), yaw)
    joint_q[w, 2] = base_height
    for i in range(4):
        joint_q[w, 3 + i] = q_heading[i]
    for i in range(default_q.shape[0]):
        joint_q[w, 7 + i] = default_q[i]
    for i in range(joint_qd.shape[1]):
        joint_qd[w, i] = 0.0
    for i in range(last_action.shape[1]):
        last_action[w, i] = 0.0


@wp.kernel(enable_backward=False)
def _observe(
    body_q: wp.array2d[wp.transform],
    body_qd: wp.array2d[wp.spatial_vector],
    body_com: wp.array2d[wp.vec3],
    p_BoImu_B: wp.vec3,
    joint_q: wp.array2d[wp.float32],
    joint_qd: wp.array2d[wp.float32],
    default_q: wp.array[wp.float32],
    last_action: wp.array2d[wp.float32],
    command: wp.array[wp.vec3],
    obs: wp.array2d[wp.float32],
):
    """Assemble each world's policy observation.

    Thread w handles world w. The body arrays are viewed per world, shape
    [E, bodies], with the pelvis B first, and the joint arrays as in
    `_stand_up_fallen`. The observation, shape [E, 12 + 3n], holds the
    velocity and angular velocity of the pelvis IMU and the gravity
    direction, all in the pelvis frame, then the joint offsets from
    `default_q`, the joint velocities, the last action, and the command.
    """
    w = wp.tid()
    X_WB = body_q[w, 0]
    q_WB = wp.transform_get_rotation(X_WB)
    V_WBcm_W = body_qd[w, 0]
    w_WB_W = wp.spatial_bottom(V_WBcm_W)
    p_BcmImu_W = wp.quat_rotate(q_WB, p_BoImu_B - body_com[w, 0])
    v_WImu_W = wp.spatial_top(V_WBcm_W) + wp.cross(w_WB_W, p_BcmImu_W)
    v_WImu_B = wp.quat_rotate_inv(q_WB, v_WImu_W)
    w_WB_B = wp.quat_rotate_inv(q_WB, w_WB_W)
    down_B = wp.quat_rotate_inv(q_WB, wp.vec3(0.0, 0.0, -1.0))
    for i in range(3):
        obs[w, i] = v_WImu_B[i]
        obs[w, 3 + i] = w_WB_B[i]
        obs[w, 6 + i] = down_B[i]
    n = default_q.shape[0]
    for i in range(n):
        obs[w, 9 + i] = joint_q[w, 7 + i] - default_q[i]
        obs[w, 9 + n + i] = joint_qd[w, 6 + i]
        obs[w, 9 + 2 * n + i] = last_action[w, i]
    for i in range(3):
        obs[w, 9 + 3 * n + i] = command[w][i]


@wp.kernel(enable_backward=False)
def _act(
    action: wp.array2d[wp.float32],
    default_q: wp.array[wp.float32],
    action_scale: wp.array[wp.float32],
    target_q: wp.array2d[wp.float32],
    last_action: wp.array2d[wp.float32],
):
    """Set the joint targets `default_q + action_scale·action`.

    Thread (w, i) handles joint i after the floating base, which takes no
    target, in world w. `target_q` is viewed per world, shape [E, 7 + n].
    The action is kept for the next observation.
    """
    w, i = wp.tid()
    a = action[w, i]
    target_q[w, 7 + i] = default_q[i] + action_scale[i] * a
    last_action[w, i] = a


def _floats(metadata, key) -> list[float]:
    """Read a comma-separated list from the policy's metadata."""
    return [float(x) for x in metadata[key].split(",")]


def _download_policy() -> Path:
    """Download the policy once and cache it with a batch-sized input.

    The published model fixes its batch size at one. The cached copy leaves
    the batch size free, so one call runs the policy for every world.
    """
    cache = Path(newton.config.cache_dir_assets or tempfile.gettempdir())
    path = cache / f"mjlab_g1_velocity_{POLICY_SHA256[:16]}.onnx"
    if path.exists():
        return path
    with urllib.request.urlopen(POLICY_URL, timeout=60) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != POLICY_SHA256:
        raise ValueError(f"{POLICY_URL} does not match its known hash")
    policy = onnx.load_from_string(data)
    for value in (*policy.graph.input, *policy.graph.output):
        value.type.tensor_type.shape.dim[0].dim_param = "batch"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    onnx.save(policy, partial)
    partial.replace(path)
    return path


class Example:
    def __init__(self, viewer, args=None):
        self.fps = 50
        self.frame_dt = 1.0 / self.fps
        self.policy_steps = 2  # per frame, as the policy runs at 100 Hz
        self.sim_substeps = 4
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0
        self.viewer = viewer
        self.world_count = args.world_count if args else 1
        self.timer = FrameTimer(
            args, self.frame_dt, self.sim_substeps, self.world_count
        )

        policy_path = _download_policy()
        metadata = {
            p.key: p.value for p in onnx.load(policy_path).metadata_props
        }
        model_folder = newton.examples.download_external_git_folder(
            MJLAB_REPO, MODEL_FOLDER, ref=MJLAB_COMMIT
        )
        robot = self._build_robot(model_folder / MODEL_FILE, metadata)
        rng = np.random.default_rng(SEED)
        up = wp.vec3(0.0, 0.0, 1.0)
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for _ in range(self.world_count):
            yaw = float(rng.uniform(-np.pi, np.pi))
            heading = wp.quat_from_axis_angle(up, yaw)
            builder.add_world(robot, xform=wp.transform(wp.vec3(), heading))
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=MU))
        self.model = builder.finalize()

        self.solver = make_solver(self.model, args)
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()

        self._setup_policy(policy_path, metadata)
        self._setup_checks()

        self.viewer.set_model(self.model)
        self.viewer.set_world_offsets((WORLD_SPACING, WORLD_SPACING, 0.0))
        self.viewer.set_camera(wp.vec3(3.0, -3.0, 1.5), -15.0, 135.0)
        self.capture()

    def _build_robot(self, path, metadata) -> newton.ModelBuilder:
        """Load the G1 standing in the policy's default pose.

        The drives take the policy's gains and mjlab's actuator models.
        """
        robot = newton.ModelBuilder(up_axis=newton.Axis.Z)
        robot.add_mjcf(str(path), enable_self_collisions=False)
        for i, label in enumerate(robot.shape_label):
            foot = re.fullmatch(FOOT_COLLIDER, label.rsplit("/", 1)[-1])
            robot.shape_material_mu[i] = MU if foot else 0.0

        names = [label.rsplit("/", 1)[-1] for label in robot.joint_label[1:]]
        if names != metadata["joint_names"].split(","):
            raise ValueError("the G1 model's joints differ from the policy's")
        site = ET.parse(path).getroot().find(f".//site[@name='{IMU_SITE}']")
        self.p_BoImu_B = wp.vec3(*map(float, site.get("pos").split()))

        robot.joint_q[:7] = [0.0, 0.0, BASE_HEIGHT, 0.0, 0.0, 0.0, 1.0]
        position = int(newton.JointTargetMode.POSITION)
        for i, (name, q, ke, kd) in enumerate(
            zip(
                names,
                _floats(metadata, "default_joint_pos"),
                _floats(metadata, "joint_stiffness"),
                _floats(metadata, "joint_damping"),
                strict=True,
            )
        ):
            armature, effort = next(
                (armature, effort)
                for pattern, armature, effort in ACTUATORS
                if re.fullmatch(pattern, name)
            )
            robot.joint_q[7 + i] = q
            robot.joint_target_q[7 + i] = q
            robot.joint_target_ke[6 + i] = ke
            robot.joint_target_kd[6 + i] = kd
            robot.joint_armature[6 + i] = armature
            robot.joint_effort_limit[6 + i] = effort
            robot.joint_target_mode[6 + i] = position
        return robot

    def _setup_policy(self, path, metadata):
        E = self.world_count
        default_q = _floats(metadata, "default_joint_pos")
        n = len(default_q)
        self.default_q = wp.array(default_q, dtype=wp.float32)
        self.action_scale = wp.array(
            _floats(metadata, "action_scale"), dtype=wp.float32
        )
        self.obs = wp.zeros((E, 12 + 3 * n), dtype=wp.float32)
        self.last_action = wp.zeros((E, n), dtype=wp.float32)
        self.policy = OnnxRuntime(str(path), device=self.model.device)
        self.policy_input = self.policy.inputs[0].name
        self.policy_output = self.policy.outputs[0].name
        self.policy.prepare({self.policy_input: self.obs})

        self.command = wp.zeros(E, dtype=wp.vec3)
        self.command_hold = wp.zeros(E, dtype=wp.float32)
        self.command_draws = wp.zeros(E, dtype=wp.int32)
        # Worlds stood up this frame, shape [E + 1] as `SolverDrake.reset`
        # takes it; the last entry, the global world, stays False.
        self.fallen = wp.zeros(E + 1, dtype=wp.bool)
        self.falls = wp.zeros(E, dtype=wp.int32)

    def capture(self):
        self.graph = None
        if wp.get_device().is_cuda:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def _recover_and_command(self):
        """Stand fallen robots up and update the commands."""
        E = self.world_count
        wp.launch(
            _stand_up_fallen,
            dim=E,
            inputs=[
                self.default_q,
                BASE_HEIGHT,
                FALLEN_HEIGHT,
                FALLEN_UPRIGHTNESS,
                self.state_0.joint_q.reshape((E, -1)),
                self.state_0.joint_qd.reshape((E, -1)),
                self.last_action,
                self.fallen,
                self.falls,
            ],
        )
        self.solver.reset(
            self.state_0,
            world_mask=self.fallen,
            flags=newton.StateFlags.NONE,
        )
        # Each world holds one articulation, the robot, so the world mask
        # also serves as the articulation mask.
        newton.eval_fk(
            self.model,
            self.state_0.joint_q,
            self.state_0.joint_qd,
            self.state_0,
            mask=self.fallen[:E],
        )
        wp.launch(
            _draw_commands,
            dim=E,
            inputs=[
                SEED,
                self.frame_dt,
                wp.vec3(*COMMAND_LOW),
                wp.vec3(*COMMAND_HIGH),
                *COMMAND_HOLD,
                self.command_draws,
                self.command_hold,
                self.command,
            ],
        )

    def _run_policy(self):
        """Set the joint targets from the current state."""
        E = self.world_count
        wp.launch(
            _observe,
            dim=E,
            inputs=[
                self.state_0.body_q.reshape((E, -1)),
                self.state_0.body_qd.reshape((E, -1)),
                self.model.body_com.reshape((E, -1)),
                self.p_BoImu_B,
                self.state_0.joint_q.reshape((E, -1)),
                self.state_0.joint_qd.reshape((E, -1)),
                self.default_q,
                self.last_action,
                self.command,
                self.obs,
            ],
        )
        action = self.policy({self.policy_input: self.obs})[self.policy_output]
        wp.launch(
            _act,
            dim=self.last_action.shape,
            inputs=[
                action,
                self.default_q,
                self.action_scale,
                self.control.joint_target_q.reshape((E, -1)),
                self.last_action,
            ],
        )

    def simulate(self):
        self._recover_and_command()
        for _ in range(self.policy_steps):
            self._run_policy()
            for _ in range(self.sim_substeps // self.policy_steps):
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

    # ---- Checks ------------------------------------------------------------

    def _setup_checks(self):
        E = self.world_count
        self.tracking_error = [[] for _ in range(E)]  # per command [m/s]
        self.settled_at = np.zeros(E)  # when tracking is next scored [s]
        self.last_command = np.zeros((E, 3))
        self.velocity_sum = np.zeros((E, 2))  # [m/s]
        self.velocity_count = np.zeros(E, dtype=int)

    def _score(self, worlds):
        """Score the mean planar velocity of each world's last command."""
        for w in worlds:
            if self.velocity_count[w] > 0:
                v = self.velocity_sum[w] / self.velocity_count[w]
                error = np.linalg.norm(v - self.last_command[w, :2])
                self.tracking_error[w].append(error)
        self.velocity_sum[worlds] = 0.0
        self.velocity_count[worlds] = 0

    def test_post_step(self):
        """Accumulate each world's planar velocity under its command.

        The velocity is taken in the pelvis heading frame and averaged over
        each command, leaving out the first second of the command and any
        command interrupted by a fall.
        """
        settle = 1.0  # [s]
        E = self.world_count
        joint_q = self.state_0.joint_q.numpy().reshape(E, -1)
        joint_qd = self.state_0.joint_qd.numpy().reshape(E, -1)
        command = self.command.numpy()
        fallen = self.fallen.numpy()[:E]
        self.velocity_count[fallen] = 0
        changed = np.flatnonzero(
            np.any(command != self.last_command, axis=1) | fallen
        )
        self._score(changed)
        self.settled_at[changed] = self.sim_time + settle
        self.last_command = command
        for w in np.flatnonzero(self.sim_time >= self.settled_at):
            x, y, z, qw = joint_q[w, 3:7]
            yaw = np.arctan2(
                2.0 * (qw * z + x * y), 1.0 - 2.0 * (y * y + z * z)
            )
            c, s = np.cos(yaw), np.sin(yaw)
            vx, vy = joint_qd[w, :2]
            self.velocity_sum[w] += (c * vx + s * vy, -s * vx + c * vy)
            self.velocity_count[w] += 1

    def test_final(self):
        """Robots rarely fall, and each one walks as commanded.

        The policy undershoots its commands, lateral ones most: in MuJoCo
        and here alike it walks at about 86% of the forward command and 60%
        of the lateral one, for a mean error near 0.15 m/s. A robot that
        stands still has a mean error near 0.5 m/s.
        """
        self._score(np.arange(self.world_count))
        falls = int(self.falls.numpy().sum())
        allowed = 1 + self.world_count // 16
        if not falls <= allowed:
            raise ValueError(f"{falls} falls, more than {allowed}")
        for w, errors in enumerate(self.tracking_error):
            if not errors:
                raise ValueError(f"world {w} never settled on a command")
            error = float(np.mean(errors))
            if not error < 0.3:
                raise ValueError(
                    f"world {w} missed its commanded velocity by"
                    f" {error:.3f} m/s on average"
                )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        add_solver_arg(parser)
        parser.set_defaults(num_frames=1000)
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    example.timer.print()
