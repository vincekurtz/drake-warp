"""Run Pollen Robotics' 50 Hz MicroDuck sprint policy on flat ground.

    uv run --extra examples --with torch examples/microduck.py --viewer null \
        --mode implicit --world-count 4 --num-frames 150 --test

Modes implicit and explicit use DrakeWarp. Mode mjwarp uses the same explicit
XL330 controller with Newton's SolverMuJoCo. The policy runs on the CPU once
per frame. Device timing includes the delayed servo updates and physics.
"""

import hashlib
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import newton
import newton.examples
import numpy as np
import torch
import warp as wp
from frame_timer import FrameTimer
from newton.solvers import SolverMuJoCo

from drake_warp import BamActuator, DrakeParams, SolverDrake

wp.set_module_options({"enable_backward": False})

MODEL_URL = (
    "https://raw.githubusercontent.com/pollen-robotics/microduck_rl/"
    "981a279c6bcec2c1d849af6afe29470337674c31/src/mjlab_microduck/"
    "robot/microduck/"
)
POLICY_URL = (
    "https://huggingface.co/pollen-robotics/microduck-sprint-2m-reference/"
    "resolve/62afcc461f1d4a5ac22bfbff55ce4900c1afba32/checkpoint.pt"
)
POLICY_SHA = "77056975196186fae7291ec68f3fd575c866818cb42c3f915743589f2f40b456"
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


def _fetch(url, path, digest=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(data)
        Path(tmp.name).replace(path)
    if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch for {path}")
    return path


def _robot(folder, implicit):
    xml = _fetch(
        MODEL_URL + "robot_walk.xml", folder / "robot_walk.xml", MODEL_SHA
    )
    root = ET.parse(xml).getroot()

    def mesh(node):
        name = "assets/" + node.attrib["file"]
        _fetch(MODEL_URL + name, folder / name)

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


class Policy:
    """RSL-RL actor with the normalization used by the published export."""

    def __init__(self, folder, worlds, speed):
        path = _fetch(POLICY_URL, folder / "checkpoint.pt", POLICY_SHA)
        weights = torch.load(path, map_location="cpu", weights_only=True)[
            "actor_state_dict"
        ]
        self.mean = weights["obs_normalizer._mean"]
        # The exported RSL-RL normalizer adds 0.01 to the standard deviation.
        self.scale = weights["obs_normalizer._std"] + 0.01
        self.layers = [
            (weights[f"mlp.{i}.weight"], weights[f"mlp.{i}.bias"])
            for i in (0, 2, 4, 6)
        ]
        self.obs = torch.zeros(worlds, 61)
        self.last_velocity = torch.zeros(worlds, 14)
        self.obs[:, 48] = speed
        self.gravity = torch.tensor([[0.0, 0.0, -1.0]]).expand(worlds, 3)
        self.home = torch.from_numpy(HOME)

    @torch.inference_mode()
    def __call__(self, state):
        q = torch.from_numpy(state.joint_q.numpy().reshape(-1, 21))
        v = torch.from_numpy(state.joint_qd.numpy().reshape(-1, 20))
        # Rotate world angular velocity and gravity into the trunk.
        axis = q[:, 3:6]

        def local(x):
            t = 2 * torch.linalg.cross(axis, x)
            return x - q[:, 6:7] * t + torch.linalg.cross(axis, t)

        self.obs[:, :3] = local(v[:, 3:6])
        self.obs[:, 3:6] = local(self.gravity)
        self.obs[:, 6:20] = q[:, 7:] - self.home
        # Training delays encoder velocity by one 20 ms control period.
        self.obs[:, 20:34] = self.last_velocity
        self.last_velocity.copy_(v[:, 6:])
        x = (self.obs - self.mean) / self.scale
        for w, b in self.layers[:-1]:
            x = torch.nn.functional.elu(torch.nn.functional.linear(x, w, b))
        action = torch.nn.functional.linear(x, *self.layers[-1])
        self.obs[:, 34:48] = action
        return (self.home + action).numpy()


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
    step = count[w, i]
    rng = wp.rand_init(w * 14 + i, step)
    lag = wp.randi(rng, 3, 7)
    goal = command[w, i]
    if step > 0:
        goal = history[w, i, wp.max(0, step - lag) % 6]
    history[w, i, step % 6] = command[w, i]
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
        self.speed = args.speed
        self.mode = args.mode
        self.worlds = n = args.world_count
        self.sim_time = 0.0
        self.substeps = args.substeps
        self.dt = 0.02 / self.substeps
        self.timer = FrameTimer(args, 0.02, self.substeps, n)
        folder = args.cache
        torch.set_num_threads(1)
        self.policy = Policy(folder, n, args.speed)
        implicit = self.mode == "implicit"
        robot = _robot(folder / "model", implicit)
        builder = newton.ModelBuilder()
        builder.rigid_gap = 0.002
        builder.replicate(robot, n)
        builder.add_ground_plane(cfg=newton.ModelBuilder.ShapeConfig(mu=1.0))
        self.model = m = builder.finalize()
        self.control = m.control()
        self.state, self.out = m.state(), m.state()
        newton.eval_fk(m, self.state.joint_q, self.state.joint_qd, self.state)
        self.command = wp.zeros((n, 14), dtype=float)
        self.history = wp.zeros((n, 14, 6), dtype=float)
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
        viewer.set_world_offsets((0.0, 0.5, 0.0))
        viewer.set_camera(wp.vec3(0.5, -1.1, 0.4), -14.0, 90.0)
        self.graph = None
        # An even step count returns the state to the same buffer on replay.
        if wp.get_device().is_cuda and self.substeps % 2 == 0:
            with wp.ScopedCapture() as capture:
                self.simulate()
            self.graph = capture.graph

    def simulate(self):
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
        with self.timer.host("policy"):
            self.command.assign(self.policy(self.state))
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

    def test_final(self):
        """Every sprint should finish upright and make forward progress."""
        q = self.state.joint_q.numpy().reshape(-1, 21)
        upright = 1.0 - 2.0 * np.sum(q[:, 3:5] ** 2, axis=1)
        if (
            not np.isfinite(q).all()
            or np.any(q[:, 2] < 0.06)
            or np.any(upright < 0.5)
        ):
            raise ValueError(f"Unstable MicroDuck pose {q[:, :7]}")

        if self.sim_time >= 1.0 and self.speed > 0.0 and np.any(q[:, 0] <= 0.0):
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
        parser.add_argument(
            "--speed", type=float, default=0.4, help="Forward command [m/s]"
        )
        parser.add_argument(
            "--substeps",
            type=int,
            default=4,
            help="Physics steps per 20 ms policy frame",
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
    print(
        f"{args.mode} after {example.sim_time:.2f} s"
        f" mean x {q[:, 0].mean():.3f} m,"
        f" minimum height {q[:, 2].min():.3f} m"
    )
    example.timer.print()
