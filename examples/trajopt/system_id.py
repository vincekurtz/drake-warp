"""Identify a tossed block's mass and friction from noisy position tracks.

Run with `uv run --extra examples python -m examples.trajopt.system_id`.
A known force applied at the COM excites translation. Different starting
attitudes and spins produce face, edge and corner impacts. The same two
parameters must explain every throw.

Each 50 ms clip starts at a sampled pose and velocity. This keeps late
impacts informative even when a small change in the first bounce would
otherwise change the entire tumble. Playback runs continuously from launch.
"""

import newton
import newton.examples
import numpy as np
import warp as wp

from drake_warp import SolverDrake, SolveStatus

from .impact import Rollout

HALF = (0.08, 0.05, 0.03)  # block half extents [m]
H = 0.005  # s
STEPS = 200
CLIP = 10
FIT = 110
PUSH = 10
TRUE = np.array([0.5, 0.35])  # kg, dimensionless
GUESS = np.array([0.8, 0.60])
NOISE = 0.0005  # position standard deviation [m]

# Rotation vector [rad], initial angular velocity [rad/s], launch force [N].
THROWS = (
    ("Flat slide", (0, 0, 0), (0, 0, 0), (30, 0, 8)),
    ("End over end", (0.2, 0.7, -0.1), (2, 22, 3), (24, 1, 13)),
    ("Corner strike", (1.1, -0.3, 0.6), (18, -11, 10), (25, -1, 11)),
    ("Corkscrew", (-0.5, 0.8, 1.4), (-16, 23, 19), (23, 2, 15)),
)
N = len(THROWS)


def make_model(worlds):
    world = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(world)
    body = world.add_body()
    world.add_shape_box(
        body,
        hx=HALF[0],
        hy=HALF[1],
        hz=HALF[2],
        color=(1.0, 0.42, 0.08),
        custom_attributes={
            "drake:hydroelastic_modulus": 1.0e5,
            "drake:contact_dissipation": 0.2,
        },
    )
    world.add_ground_plane()
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    builder.replicate(world, worlds)
    return builder.finalize()


class Tosses(Rollout):
    """One free body per world, with a common mass and isotropic friction."""

    def __init__(self, *, clips):
        worlds = N * (FIT // CLIP if clips else 1)
        model = make_model(worlds)
        super().__init__(
            model,
            CLIP if clips else STEPS,
            H,
            requires_grad=clips,
            contact_stiction_tolerance=0.01,
        )
        self.unit_inertia = (
            model.body_inertia.numpy().copy() / model.body_mass.numpy()[0]
        )
        if clips:
            for field in (
                model.body_mass,
                model.body_inertia,
                model.shape_material_mu,
            ):
                field.requires_grad = True

        # Worlds are ordered by clip, then throw. Only the first clip
        # of each throw receives a push. All later clips coast freely.
        push = model.control()
        forces = np.zeros((worlds, 6), dtype=np.float32)
        forces[:N, :3] = [throw[3] for throw in THROWS]
        push.joint_f.assign(forces.ravel())
        self.controls[:PUSH] = [push] * PUSH

    def assign(self, x):
        # Uniform box of known dimensions. The unknown density scales
        # mass and inertia together. Equal surface coefficients mix to μ.
        mass, mu = np.exp(x)
        self.model.body_mass.fill_(float(mass))
        self.model.body_inertia.assign(
            (mass * self.unit_inertia).astype(np.float32)
        )
        self.model.shape_material_mu.fill_(float(mu))
        self.solver.notify_model_changed(
            newton.ModelFlags.BODY_PROPERTIES
            | newton.ModelFlags.SHAPE_PROPERTIES
        )
        self.params = np.array([mass, mu])

    def gradient(self):
        m = self.model
        dm = m.body_mass.grad.numpy().sum(dtype=float)
        dm += np.sum(
            m.body_inertia.grad.numpy() * self.unit_inertia, dtype=float
        )
        dmu = m.shape_material_mu.grad.numpy().sum(dtype=float)
        return self.params * [dm, dmu]

    def launch(self, params):
        """Simulate all throws continuously from release.

        Args:
            params: Mass [kg] and shared friction coefficient.

        Returns:
            Poses [step, throw, 7] and twists [step, throw, 6] in SI units.
        """
        self.assign(np.log(params))
        x = self.states[0]
        poses = np.empty((N, 7), dtype=np.float32)
        twists = np.zeros((N, 6), dtype=np.float32)
        for i, (_, rotation, spin, _) in enumerate(THROWS):
            v = wp.vec3(*rotation)
            q = wp.quat_from_axis_angle(wp.normalize(v), wp.length(v))
            poses[i, :3] = (-0.85, 0.0, 0.31)
            poses[i, 3:] = q
            twists[i, 3:] = spin
        x.joint_q.assign(poses.ravel())
        x.joint_qd.assign(twists.ravel())
        self.solver.reset_runtime_state()
        self.simulate()
        self.check_status(SolveStatus)
        return (
            np.stack([s.body_q.numpy() for s in self.states]),
            np.stack([s.body_qd.numpy() for s in self.states]),
        )


class Calibration(Tosses):
    parameters = ("Log mass", "Log friction")
    # Larger mass perturbations can change the active contact faces.
    fd_step = 0.0005

    def __init__(self):
        super().__init__(clips=True)
        self.initial = np.log(GUESS)
        self.bounds = np.log([(0.25, 1.2), (0.1, 0.9)])
        self.flight = Tosses(clips=False)
        self.reference, twists = self.flight.launch(TRUE)
        self.states[0].joint_q.assign(self.reference[:FIT:CLIP].ravel())
        self.states[0].joint_qd.assign(twists[:FIT:CLIP].ravel())
        observed = self.reference[1 : FIT + 1, :, :3].copy()
        observed += np.random.default_rng(7).normal(0, NOISE, observed.shape)
        # [clip, sample, throw, xyz] → [sample, world, xyz].
        targets = observed.reshape(-1, CLIP, N, 3).swapaxes(0, 1)
        self.targets = wp.array(targets.reshape(CLIP, -1, 3), dtype=wp.vec3)

    def report(self):
        self.estimate = np.exp(self.solution)
        self.baseline, _ = self.flight.launch(GUESS)
        self.prediction, _ = self.flight.launch(self.estimate)
        for i, name in enumerate(("Mass [kg]", "Friction")):
            print(
                f"{name}  true {TRUE[i]:.4f}  initial {GUESS[i]:.4f}  "
                f"fit {self.estimate[i]:.4f}"
            )

        def forecast_error(poses):
            delta = poses[FIT + 1 :, :, :3] - self.reference[FIT + 1 :, :, :3]
            return 1000 * np.sqrt(np.mean(np.sum(delta**2, axis=2)))

        self.before = forecast_error(self.baseline)
        self.after = forecast_error(self.prediction)
        print(
            f"Held-out position RMSE {self.before:.2f} -> {self.after:.2f} mm"
        )

    def check_result(self):
        np.testing.assert_allclose(self.estimate, TRUE, rtol=0.02)
        np.testing.assert_array_less(self.after, self.before)


def display_model():
    """A marked landing strip and one striped block for slow-motion replay."""
    builder = newton.ModelBuilder()
    body = builder.add_body()

    def box(parent, center, half, color):
        builder.add_shape_box(
            parent,
            xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
            hx=half[0],
            hy=half[1],
            hz=half[2],
            color=color,
        )

    ink = (0.045, 0.085, 0.14)
    white = (0.97, 0.95, 0.84)
    box(body, (0, 0, 0), HALF, (1.0, 0.32, 0.045))
    for x, width, color in ((0.042, 0.009, ink), (0.062, 0.004, white)):
        box(body, (x, 0, 0), (width, HALF[1] + 0.001, HALF[2] + 0.001), color)

    box(-1, (0, 0, -0.025), (1.35, 0.44, 0.025), ink)
    for y in (-0.39, 0.39):
        box(-1, (0, y, 0), (1.3, 0.002, 0.0005), (0.35, 0.52, 0.65))
    for i in range(-12, 13):
        length = 0.03 if i % 5 == 0 else 0.014
        box(-1, (i * 0.1, -0.39 + length, 0), (0.002, length, 0.0005), white)
    return builder.finalize()


class TossPlayback:
    """Replay each launch twice with the same translucent reference."""

    frames = STEPS // 2 + 20  # Hold the last pose for a third of a second.

    def __init__(self, viewer, task):
        self.viewer = viewer
        self.task = task
        model = display_model()
        self.state = model.state()
        viewer.set_model(model)
        viewer.set_camera(wp.vec3(0.05, -2.65, 1.05), -18.0, 90.0)
        self.frame = 0
        self.clock = 0
        self.paths = [
            wp.array(poses.swapaxes(0, 1).copy(), dtype=wp.transform)
            for poses in (task.baseline, task.prediction, task.reference)
        ]
        blue = wp.vec3(0.35, 0.84, 1.0)
        self.color = wp.full(1, blue, dtype=wp.vec3)
        self.opacity = wp.full(1, 0.40, dtype=float)
        samples = task.reference[::5, :, :3].swapaxes(0, 1).copy()
        self.dots = wp.array(samples, dtype=wp.vec3)
        self.colors = wp.full(samples.shape[1], blue, dtype=wp.vec3)
        self.radii = wp.full(samples.shape[1], 0.005, dtype=float)

    def step(self):
        if self.clock:
            self.frame = (self.frame + 1) % (2 * N * self.frames)
        self.clock += 1

    def current(self):
        run, frame = divmod(self.frame, self.frames)
        throw, fitted = divmod(run, 2)
        return throw, fitted, min(2 * frame, STEPS)

    def gui(self, ui):
        i, fitted, t = self.current()
        mass, mu = self.task.estimate if fitted else GUESS
        ui.separator()
        ui.text(f"{i + 1} / {N}   {THROWS[i][0]}    {t * H:.2f} s")
        ui.text("Identified" if fitted else "Initial guess")
        ui.text(f"Mass {mass:.4f} kg    Friction {mu:.4f}")
        ui.text("Orange simulation   /   Blue recording")
        if ui.button("Compare"):
            self.frame += (-1 if fitted else 1) * self.frames
        ui.same_line()
        if ui.button("Next throw"):
            self.frame = 2 * ((i + 1) % N) * self.frames

    def render(self):
        i, fitted, t = self.current()
        self.state.body_q.assign(self.paths[fitted][i, t : t + 1])
        self.viewer.begin_frame(self.clock / 60.0)
        self.viewer.log_state(self.state)
        self.viewer.log_shapes(
            "/recording",
            newton.GeoType.BOX,
            HALF,
            self.paths[2][i, t : t + 1],
            colors=self.color,
            opacities=self.opacity,
        )
        self.viewer.log_points(
            "/track", self.dots[i], radii=self.radii, colors=self.colors
        )
        self.viewer.end_frame()

    def test_final(self):
        self.task.check_result()


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument("--iterations", type=int, default=15)
    parser.set_defaults(render_fps=60, num_frames=2 * N * TossPlayback.frames)
    viewer, args = newton.examples.init(parser)
    task = Calibration()
    if args.test:
        task.check_gradient()
    task.optimize(args.iterations)
    newton.examples.run(TossPlayback(viewer, task), args)
