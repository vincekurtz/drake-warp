"""Run Pollen Robotics' 50 Hz MicroDuck policies on flat ground.

    uv run --extra examples examples/microduck.py --viewer null \
        --mode implicit --world-count 4 --num-frames 150 --test

Multiple worlds wander independently by default. Set --speed to run
the straight-line sprint in every world, or --wander for a single walker.

Modes implicit and explicit use DrakeWarp. Mode mjwarp uses the same explicit
XL330 controller with Newton's SolverMuJoCo. Device timing includes batched
ONNX inference, delayed servo updates, and physics.
"""

import math
import tempfile
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import newton
import newton.examples
import numpy as np
import onnx
import warp as wp
from asset_cache import fetch
from frame_timer import FrameTimer
from newton.solvers import SolverMuJoCo
from warp_nn.runtime import OnnxRuntime

from drake_warp import BamActuator, DrakeParams, SolverDrake

wp.set_module_options({"enable_backward": False})

MODEL_URL = (
    "https://raw.githubusercontent.com/pollen-robotics/microduck_rl/"
    "981a279c6bcec2c1d849af6afe29470337674c31/src/mjlab_microduck/"
    "robot/microduck/"
)
POLICY_URL = (
    "https://huggingface.co/pollen-robotics/microduck-sprint-2m-reference/"
    "resolve/62afcc461f1d4a5ac22bfbff55ce4900c1afba32/policy.onnx"
)
POLICY_SHA = "adbc1594ccfcafa93ecb3872ab985498207b73e4445a36c5b4f58d9d8701b924"
WALK_URL = (
    "https://huggingface.co/pollen-robotics/microduck-policies/"
    "resolve/236d1835b03ac7b45d962efbf2fe3a6940206112/alpha_walking.onnx"
)
WALK_SHA = "e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c"
GRID_SPACING = 1.6  # display offset between world origins [m]
MODEL_SHA = "80fc4424ed71e430ec4919110dfdb5c714dc1c4e1138e1832a16865cf31eb8c8"

# Servo order in the checkpoint and robot_walk.xml. Angles in radians.
LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")
JOINTS = (
    *(f"left_{name}" for name in LEG),
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    *(f"right_{name}" for name in LEG),
)
HOME = np.array(
    [
        0.0,
        -0.0873,
        -0.4579,
        -0.0049,
        0.453,
        0.3491,
        0.3491,
        0.0,
        0.0,
        0.0,
        0.0873,
        0.4579,
        0.0049,
        -0.453,
    ],
    dtype=np.float32,
)

# Rhoban BAM xl330/m6.json at 62bd8ce1 and Isaac Lab's MicroDuck firmware.
KT = 0.36601349688984386  # N·m/A
RESISTANCE = 2.8113923539223227  # ohm
PWM_GAIN = 200.0 * 0.0028773775022263564  # duty/rad
CURRENT = 1.75  # A
EMF = KT * KT / RESISTANCE  # N·m·s/rad
STALL = 8.2 * KT / RESISTANCE  # N·m at maximum supply
KV = 0.005359668274599504
KC = 0.004771183165566
KCS = 0.004676345799486616
VS = 2.890372094130307
ALPHA = 8.683259907618984
KM = 0.2667860954283698
KE = 8.515871897059342e-06
KMS = 1.0722918395099123e-05
KES = 0.08077928978935671
KMQ = 0.009972471242139415
KEQ = 0.004902565732332559


def _robot(folder, implicit):
    xml = fetch(
        MODEL_URL + "robot_walk.xml", folder / "robot_walk.xml", MODEL_SHA
    )
    root = ET.parse(xml).getroot()

    def mesh(node):
        name = "assets/" + node.attrib["file"]
        fetch(MODEL_URL + name, folder / name)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(mesh, root.findall("asset/mesh")))
    root.find("compiler").set("meshdir", str((folder / "assets").resolve()))
    # Remove the original position servos before Newton imports MJCF.
    for tag in ("actuator", "sensor"):
        root.remove(root.find(tag))
    robot = newton.ModelBuilder()
    robot.rigid_gap = 0.002
    robot.add_mjcf(
        ET.tostring(root, encoding="unicode"),
        parse_sites=False,
        ignore_classes=["self_collision_only"],
    )
    # MJWarp collides convex hulls. Give Newton the same sole geometry
    # instead of creating a contact manifold for every triangle.
    feet = [
        i
        for i, flags in enumerate(robot.shape_flags)
        if flags & newton.ShapeFlags.COLLIDE_SHAPES
    ]
    robot.approximate_meshes(
        "convex_hull", shape_indices=feet, raise_on_failure=True
    )
    names = tuple(label.split("/")[-1] for label in robot.joint_label[1:])
    if names != JOINTS or len(robot.joint_q) != 21:
        raise ValueError(f"Unexpected MicroDuck joint layout {names}")
    robot.joint_q[2] = 0.125
    robot.joint_q[7:] = HOME.tolist()
    for j in range(6, 20):
        robot.joint_armature[j] = 0.0018077432831600838
        robot.joint_damping[j] = 0.0 if implicit else KV
        # Seed nonzero rows so both explicit backends allocate friction.
        robot.joint_friction[j] = 0.0 if implicit else KC
        robot.joint_target_mode[j] = int(
            newton.JointTargetMode.POSITION
            if implicit
            else newton.JointTargetMode.NONE
        )
        robot.joint_target_ke[j] = (
            PWM_GAIN * 7.4 * KT / RESISTANCE if implicit else 0.0
        )
        robot.joint_target_kd[j] = EMF if implicit else 0.0
        robot.joint_effort_limit[j] = KT * CURRENT if implicit else STALL
    return robot


@wp.kernel
def _wander(
    seed: int,
    remaining: wp.array[int],
    draws: wp.array[int],
    twist: wp.array[wp.vec3],
):
    """One thread per walker draws a body-frame twist every 1–3 s.

    Hold times count 50 Hz policy frames. Independent random streams keep
    the same command sequence for a world across solver modes.
    """
    w = wp.tid()
    if remaining[w] == 0:
        rng = wp.rand_init(seed + w, draws[w])
        draws[w] += 1
        twist[w] = wp.vec3(
            wp.randf(rng, -0.10, 0.28),
            wp.randf(rng, -0.10, 0.10),
            wp.randf(rng, -0.95, 0.95),
        )
        remaining[w] = wp.randi(rng, 50, 151)
    remaining[w] -= 1


@wp.kernel
def _observe(
    q: wp.array[float],
    v: wp.array[float],
    home: wp.array[float],
    twist: wp.array[wp.vec3],
    wander: int,
    last_velocity: wp.array2d[float],
    obs: wp.array2d[float],
):
    """One thread per world packs the 61 inputs of the actor.

    The last action persists in columns 34–47. The twist occupies columns
    48–50 [m/s, m/s, rad/s]. Head and body pose commands stay zero.
    """
    w = wp.tid()
    p = 21 * w
    d = 20 * w
    rotation = wp.quat(q[p + 3], q[p + 4], q[p + 5], q[p + 6])
    omega = wp.quat_rotate_inv(rotation, wp.vec3(v[d + 3], v[d + 4], v[d + 5]))
    gravity = wp.quat_rotate_inv(rotation, wp.vec3(0.0, 0.0, -1.0))
    for i in range(3):
        obs[w, i] = omega[i]
        obs[w, 3 + i] = gravity[i]
    for i in range(14):
        obs[w, 6 + i] = q[p + 7 + i] - home[i]
        # Training delays encoder velocity by one 20 ms control period.
        obs[w, 20 + i] = last_velocity[w, i]
        last_velocity[w, i] = v[d + 6 + i]
    velocity = twist[w]
    if wander != 0:
        # Near the edge of the display cell, blend toward walking back to
        # the world origin. Only the policy command changes.
        offset = wp.vec3(q[p], q[p + 1], 0.0)
        radius = wp.length(offset)
        if radius > 0.32:
            local = wp.quat_rotate_inv(rotation, -offset / radius)
            inward = wp.vec3(0.20 * local[0], 0.15 * local[1], velocity[2])
            velocity = wp.lerp(
                velocity, inward, wp.min(1.0, (radius - 0.32) / 0.25)
            )
    for i in range(3):
        obs[w, 48 + i] = velocity[i]


@wp.kernel
def _act(
    action: wp.array2d[float],
    home: wp.array[float],
    obs: wp.array2d[float],
    command: wp.array2d[float],
):
    """One thread per servo saves the action and sets its target [rad]."""
    w, i = wp.tid()
    obs[w, 34 + i] = action[w, i]
    command[w, i] = home[i] + action[w, i]


def _load_policy(folder, observations, wander):
    """Allow one inference call for all worlds in the batch."""
    if wander:
        path = fetch(WALK_URL, folder / "alpha_walking.onnx", WALK_SHA)
    else:
        path = fetch(POLICY_URL, folder / "policy.onnx", POLICY_SHA)
    model = onnx.load(path)
    for value in (*model.graph.input, *model.graph.output):
        value.type.tensor_type.shape.dim[0].dim_param = "batch"
    with tempfile.TemporaryDirectory() as tmp:
        batched = Path(tmp) / "batched.onnx"
        onnx.save(model, batched)
        policy = OnnxRuntime(str(batched), device=observations.device)
    policy.prepare({"obs": observations})
    return policy


@wp.kernel
def _supply(motor: wp.array[float], voltage: wp.array[float]):
    """One thread per battery computes sag from previous motor torques."""
    w = wp.tid()
    load = wp.float32(0.0)
    for j in range(14):
        load += wp.abs(motor[w * 20 + 6 + j])
    voltage[w] = wp.max(6.0, 7.4 - 0.1 * load)


@wp.kernel
def _servos(
    implicit: int,
    lag: int,
    voltage: wp.array[float],
    command: wp.array2d[float],
    history: wp.array3d[float],
    count: wp.array2d[int],
    q: wp.array[float],
    v: wp.array[float],
    load: wp.array[float],
    motor: wp.array[float],
    target: wp.array[float],
    kp: wp.array[float],
    force: wp.array[float],
    friction: wp.array[float],
):
    """One thread per servo delays its target and writes drive inputs.

    Explicit mode follows Isaac Lab's Newton DriveBam. Compute PWM subject
    to the current window, then use the previous applied effort and external
    load for M6. The quadratic term uses the smaller torque's magnitude.
    """
    w, i = wp.tid()
    j = w * 20 + 6 + i
    k = w * 21 + 7 + i
    goal = command[w, i]
    if lag > 0:
        # The oldest slot is also the next write. Hold the first command
        # until a complete delay interval has elapsed.
        step = count[w, i]
        slot = step % lag
        if step > 0:
            goal = history[w, i, wp.max(0, step - lag) % lag]
        history[w, i, slot] = command[w, i]
        count[w, i] = step + 1
    vin = voltage[w]
    if implicit != 0:
        target[k] = goal
        kp[j] = PWM_GAIN * vin * KT / RESISTANCE
        return
    center = KT * v[j] / vin
    span = RESISTANCE * CURRENT / vin
    duty = wp.clamp(PWM_GAIN * (goal - q[k]), center - span, center + span)
    torque = KT * vin * wp.clamp(duty, -1.0, 1.0) / RESISTANCE - EMF * v[j]
    previous = force[j]
    external = load[j]
    quad = KMQ * previous * previous
    if wp.abs(previous) > wp.abs(external):
        quad = KEQ * external * external
    s = wp.exp(-wp.pow(wp.abs(v[j]) / VS, ALPHA))
    friction[j] = (
        KC
        + wp.abs(KM * previous - KE * external)
        + s * (KCS + wp.abs(KMS * previous - KES * external) + quad)
    )
    motor[j] = torque
    force[j] = wp.clamp(torque, -STALL, STALL)


@wp.kernel
def _mj_load(
    mapping: wp.array2d[int],
    bias: wp.array2d[float],
    constraint: wp.array2d[float],
    n: wp.array[int],
    kind: wp.array2d[int],
    index: wp.array2d[int],
    force: wp.array2d[float],
    dry: int,
    load: wp.array[float],
):
    """One thread per MJWarp DOF removes its own dry friction from load."""
    w, j = wp.tid()
    dof = mapping[w, j]
    if dof >= 0 and dof % 20 >= 6:
        value = constraint[w, j] - bias[w, j]
        for r in range(n[w]):
            if kind[w, r] == dry and index[w, r] == j:
                value -= force[w, r]
        load[dof] = value


@wp.kernel
def _mj_friction(
    mapping: wp.array2d[int], budget: wp.array[float], loss: wp.array2d[float]
):
    """Publish each Newton servo budget into its MJWarp friction row."""
    w, j = wp.tid()
    dof = mapping[w, j]
    if dof >= 0 and dof % 20 >= 6:
        loss[w, j] = budget[dof]


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        if args.substeps < 1 or args.world_count < 1:
            raise ValueError("substeps and world-count must be positive")
        self.wander = args.wander or (
            args.speed is None and args.world_count > 1
        )
        self.seed = args.seed
        self.speed = 0.4 if args.speed is None else args.speed
        self.mode = args.mode
        self.worlds = n = args.world_count
        self.sim_time = 0.0
        self.max_displacement = 0.0
        self.substeps = args.substeps
        self.dt = 0.02 / self.substeps
        if not math.isfinite(args.delay) or args.delay < 0:
            raise ValueError("delay must be finite and nonnegative [s]")
        # Sample the delayed, zero-order-held policy at physics step starts.
        self.lag = math.ceil(args.delay / 0.02 * self.substeps)
        self.test_commands = deque(maxlen=1 + self.lag // self.substeps)

        self.timer = FrameTimer(args, 0.02, self.substeps, n)
        folder = args.cache
        self.home = wp.array(HOME, dtype=float)
        self.observations = wp.zeros((n, 61), dtype=float)
        self.last_velocity = wp.zeros((n, 14), dtype=float)
        self.twist = wp.full(n, wp.vec3(self.speed, 0.0, 0.0), dtype=wp.vec3)
        self.remaining = wp.zeros(n, dtype=int)
        self.draws = wp.zeros(n, dtype=int)
        self.policy = _load_policy(folder, self.observations, self.wander)
        implicit = self.mode == "implicit"
        robot = _robot(folder / "model", implicit)
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.002
        if self.wander:
            rng = np.random.default_rng(self.seed)
            for yaw in rng.uniform(-np.pi, np.pi, n):
                heading = wp.quat_from_axis_angle(
                    wp.vec3(0.0, 0.0, 1.0), float(yaw)
                )
                builder.add_world(robot, xform=wp.transform(wp.vec3(), heading))
        else:
            builder.replicate(robot, n)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
        self.model = m = builder.finalize()
        self.control = m.control()
        self.state, self.out = m.state(), m.state()
        newton.eval_fk(m, self.state.joint_q, self.state.joint_qd, self.state)
        self.command = wp.zeros((n, 14), dtype=float)
        self.history = wp.zeros((n, 14, max(1, self.lag)), dtype=float)
        self.count = wp.zeros((n, 14), dtype=int)
        self.voltage = wp.zeros(n, dtype=float)
        self.motor = wp.zeros_like(m.joint_qd)
        self.load = wp.zeros_like(m.joint_qd)
        self.obs = None
        if self.mode == "mjwarp":
            import mujoco

            self.solver = SolverMuJoCo(
                m, use_mujoco_cpu=False, njmax=128, nconmax=32
            )
            self.dry = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
            self.mapping = self.solver.mjc_dof_to_newton_dof
            mj = self.solver.mjw_model
            if mj.dof_frictionloss.shape[0] != n:
                raise RuntimeError("MJWarp needs per-world friction storage")
            for array, value in (
                (mj.dof_solref, (-5e4, -200.0)),
                (mj.dof_solimp, (0.99, 0.9999, 0.001, 0.5, 2.0)),
            ):
                data = array.numpy().copy()
                data[self.mapping.numpy() % 20 >= 6] = value
                array.assign(data)
        else:
            bam = ()
            if implicit:
                bam = tuple(
                    BamActuator(
                        dof=w * 20 + 6 + i,
                        time_constant=args.time_constant,
                        kv=KV,
                        kc=KC,
                        kcs=KCS,
                        velocity_scale=VS,
                        alpha=ALPHA,
                        km=KM,
                        ke=KE,
                        kms=KMS,
                        kes=KES,
                        kmq=KMQ,
                        keq=KEQ,
                    )
                    for w in range(n)
                    for i in range(14)
                )
            self.solver = SolverDrake(
                m,
                config=DrakeParams(
                    bam=bam, use_shape_materials=True, max_rigid_contacts=64
                ),
            )
            self.pipeline = newton.CollisionPipeline(m)
            self.contacts = self.pipeline.contacts()
            if implicit:
                self.motor = self.solver.bam_motor_state
            else:
                self.obs = self.solver.observables(
                    {SolverDrake.ObservableKind.JOINT_EXTERNAL_F}
                )
                self.load = self.obs.joint_external_f
        viewer.set_model(m)
        viewer.set_world_offsets((GRID_SPACING, GRID_SPACING, 0.0))
        if self.wander or n > 1:
            span = GRID_SPACING * np.ceil(np.sqrt(n))
            viewer.set_camera(
                wp.vec3(0.0, -0.75 * span, 0.95 * span), -50.0, 90.0
            )
        else:
            viewer.set_camera(wp.vec3(0.5, -1.1, 0.4), -14.0, 90.0)
        self.graph = None
        # An even step count returns the state to the same buffer on replay.
        if wp.get_device().is_cuda and self.substeps % 2 == 0:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
        if self.wander:
            wp.launch(
                _wander,
                self.worlds,
                inputs=[self.seed, self.remaining, self.draws, self.twist],
            )
        wp.launch(
            _observe,
            self.worlds,
            inputs=[
                self.state.joint_q,
                self.state.joint_qd,
                self.home,
                self.twist,
                int(self.wander),
                self.last_velocity,
                self.observations,
            ],
        )
        action = self.policy({"obs": self.observations})["actions"]
        wp.launch(
            _act,
            self.command.shape,
            inputs=[action, self.home, self.observations, self.command],
        )
        m = self.model
        c = self.control
        for _ in range(self.substeps):
            self.state.clear_forces()
            self.viewer.apply_forces(self.state)
            wp.launch(_supply, self.worlds, inputs=[self.motor, self.voltage])
            wp.launch(
                _servos,
                (self.worlds, 14),
                inputs=[
                    int(self.mode == "implicit"),
                    self.lag,
                    self.voltage,
                    self.command,
                    self.history,
                    self.count,
                    self.state.joint_q,
                    self.state.joint_qd,
                    self.load,
                    self.motor,
                    c.joint_target_q,
                    m.joint_target_ke,
                    c.joint_f,
                    m.joint_friction,
                ],
            )
            if self.mode == "mjwarp":
                wp.launch(
                    _mj_friction,
                    self.mapping.shape,
                    inputs=[
                        self.mapping,
                        m.joint_friction,
                        self.solver.mjw_model.dof_frictionloss,
                    ],
                )
                self.solver.step(self.state, self.out, c, None, self.dt)
                d = self.solver.mjw_data
                wp.launch(
                    _mj_load,
                    self.mapping.shape,
                    inputs=[
                        self.mapping,
                        d.qfrc_bias,
                        d.qfrc_constraint,
                        d.nefc,
                        d.efc.type,
                        d.efc.id,
                        d.efc.force,
                        self.dry,
                        self.load,
                    ],
                )
            else:
                self.pipeline.collide(self.state, self.contacts)
                self.solver.step(
                    self.state,
                    self.out,
                    c,
                    self.contacts,
                    self.dt,
                    observables=self.obs,
                )
            self.state, self.out = self.out, self.state

    def step(self):
        with self.timer.physics():
            if self.graph:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
        self.sim_time += 0.02

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        self.viewer.end_frame()

    def test_post_step(self):
        """Check the delayed drive target and record walker displacement."""
        if self.mode == "implicit":
            # At the last substep only complete policy frames of lag
            # remain. The first command fills any missing history.
            self.test_commands.append(self.command.numpy().copy())
            target = self.control.joint_target_q.numpy().reshape(-1, 21)
            np.testing.assert_array_equal(target[:, 7:], self.test_commands[0])
        # Walkers may return to their origin before the final frame.
        if self.wander:
            q = self.state.joint_q.numpy().reshape(-1, 21)
            self.max_displacement = max(
                self.max_displacement, np.linalg.norm(q[:, :2], axis=1).max()
            )

    def test_final(self):
        """Check balance in both tasks and forward progress in the sprint."""
        q = self.state.joint_q.numpy().reshape(-1, 21)
        upright = 1.0 - 2.0 * np.sum(q[:, 3:5] ** 2, axis=1)
        if (
            not np.isfinite(q).all()
            or np.any(q[:, 2] < 0.06)
            or np.any(upright < 0.5)
        ):
            raise ValueError(f"Unstable MicroDuck pose {q[:, :7]}")

        if self.wander:
            if self.sim_time >= 1.0 and self.max_displacement <= 0.01:
                raise ValueError(
                    "No walker moved away from its starting position"
                )
        elif (
            self.sim_time >= 1.0 and self.speed > 0.0 and np.any(q[:, 0] <= 0.0)
        ):
            raise ValueError(f"Failed to advance along x [m] {q[:, 0]}")

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        newton.examples.add_world_count_arg(parser)
        parser.set_defaults(world_count=1, num_frames=150)
        parser.add_argument(
            "--mode",
            choices=("implicit", "explicit", "mjwarp"),
            default="implicit",
        )
        task = parser.add_mutually_exclusive_group()
        task.add_argument(
            "--speed",
            type=float,
            help="Straight sprint [m/s], default 0.4 for one world",
        )
        task.add_argument(
            "--wander",
            action="store_true",
            help="Random walking commands (default with multiple worlds)",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=0,
            help="Random headings and walking commands",
        )
        parser.add_argument(
            "--substeps",
            type=int,
            default=4,
            help="Physics steps per 20 ms policy frame",
        )
        parser.add_argument(
            "--delay",
            type=float,
            default=0.02,
            help="Delay [s], rounded up to a physics step (default 0.02)",
        )
        parser.add_argument(
            "--time-constant",
            type=float,
            default=0.001,
            help="Implicit motor response time [s]",
        )
        parser.add_argument(
            "--cache",
            type=Path,
            default=Path.home()
            / ".cache"
            / "drake_warp"
            / "microduck-981a279c6",
        )
        return parser


if __name__ == "__main__":
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    newton.examples.run(example, args)
    q = example.state.joint_q.numpy().reshape(-1, 21)
    travel = (
        f"mean displacement {np.linalg.norm(q[:, :2], axis=1).mean():.3f} m"
        if example.wander
        else f"mean x {q[:, 0].mean():.3f} m"
    )
    print(
        f"{args.mode} after {example.sim_time:.2f} s"
        f" {travel},"
        f" minimum height {q[:, 2].min():.3f} m"
    )
    example.timer.print()
