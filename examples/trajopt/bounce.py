# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Run Newton's diffsim_ball with DrakeWarp hydroelastic impacts."""

import logging
import time

import newton
import newton.examples
import numpy as np
import warp as wp
from newton.examples.diffsim import example_diffsim_ball as ball
from scipy.spatial.transform import Rotation

from drake_warp import SolverDrake
from examples.trajopt.impact import Rollout

wp.set_module_options({"enable_backward": False})

WALL = 1.75  # near face of Newton’s box [m]
H = 0.0004  # s
STEPS = 64
SPIN = 12.0  # initial guess [rad/s] about Y

logger = logging.getLogger(__name__)


def _impact_model(radius, mass, *, wall):
    """Put the contact plane at the local origin to resolve small overlaps."""
    b = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(b)
    body = b.add_body(
        mass=mass,
        inertia=wp.mat33(np.eye(3) * (0.4 * mass * radius**2)),
    )
    cfg = b.ShapeConfig(mu=0.1, density=0.0)
    b.add_shape_sphere(
        body,
        radius=radius,
        cfg=cfg,
        custom_attributes={
            "drake:hydroelastic_modulus": 1.0e6,
            "drake:hydroelastic_resolution_hint": radius,
            "drake:contact_dissipation": 0.0,
        },
    )
    if wall:
        b.add_shape_plane(plane=(0.0, -1.0, 0.0, 0.0), cfg=cfg)
    else:
        b.add_ground_plane(cfg=cfg)
    return b.finalize()


@wp.func
def fly(p: wp.vec3, v: wp.vec3, g: float, t: float):
    return p + v * t + wp.vec3(0.0, 0.0, 0.5 * g * t * t)


@wp.func
def spin(omega: wp.vec3, t: float):
    return wp.quat_from_axis_angle(wp.normalize(omega), wp.length(omega) * t)


@wp.func
def set_initial(
    p: wp.vec3,
    v: wp.vec3,
    r: wp.quat,
    omega: wp.vec3,
    q: wp.array[float],
    qd: wp.array[float],
):
    for i in range(3):
        q[i] = p[i]
        qd[i] = v[i]
    for i in range(4):
        q[i + 3] = r[i]
    for i in range(3):
        qd[i + 3] = omega[i]


@wp.kernel(enable_backward=True)
def launch(
    p: wp.array[wp.vec3],
    v: wp.array[wp.vec3],
    initial_spin: wp.array[wp.vec3],
    g: float,
    radius: float,
    q: wp.array[float],
    qd: wp.array[float],
    time: wp.array[float],
):
    """Advance the particle to first touch with the floor."""
    vz = v[0][2]
    t = (-vz - wp.sqrt(vz * vz - 2.0 * g * (p[0][2] - radius))) / g
    time[0] = t
    omega = initial_spin[0]
    set_initial(
        fly(p[0], v[0], g, t),
        v[0] + wp.vec3(0.0, 0.0, g * t),
        spin(omega, t),
        omega,
        q,
        qd,
    )


@wp.kernel(enable_backward=True)
def transfer(
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    g: float,
    wall: float,
    q: wp.array[float],
    qd: wp.array[float],
    time: wp.array[float],
):
    """Advance from the end of the floor rebound to the wall."""
    p = wp.transform_get_translation(pose[0])
    v = wp.spatial_top(twist[0])
    t = (wall - p[1]) / v[1]
    time[0] = t
    omega = wp.spatial_bottom(twist[0])
    set_initial(
        fly(p, v, g, t) - wp.vec3(0.0, WALL, 0.0),
        v + wp.vec3(0.0, 0.0, g * t),
        spin(omega, t) * wp.transform_get_rotation(pose[0]),
        omega,
        q,
        qd,
    )


@wp.kernel(enable_backward=True)
def finish(
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    g: float,
    duration: float,
    first: wp.array[float],
    second: wp.array[float],
    target: wp.array[wp.vec3],
):
    """Coast for the time left after both impact windows."""
    t = duration - first[0] - second[0]
    target[0] = wp.vec3(0.0, WALL, 0.0) + fly(
        wp.transform_get_translation(pose[0]), wp.spatial_top(twist[0]), g, t
    )


class MarkedBall:
    """Delegate Newton's rendering and add body-fixed surface markers."""

    def __init__(self, viewer, radius):
        self.viewer = viewer
        # Spread dots over the sphere using a Fibonacci lattice.
        n = 18
        i = np.arange(n)
        z = 1 - (2 * i + 1) / n
        phi = i * np.pi * (3 - np.sqrt(5))
        r = np.sqrt(1 - z * z)
        self.offsets = radius * np.column_stack(
            (r * np.cos(phi), r * np.sin(phi), z)
        )
        self.colors = wp.full(n, wp.vec3(0.025, 0.035, 0.06), dtype=wp.vec3)
        self.radii = wp.full(n, 0.1 * radius, dtype=float)
        self.dots = {}
        self.frame_period = 0.0
        self.last_frame = 0.0

    def __getattr__(self, name):
        return getattr(self.viewer, name)

    def begin_frame(self, sim_time):
        # Newton renders a whole shot inside one call to render(), so
        # the outer loop's FPS limit alone cannot pace individual frames.
        if self.frame_period:
            delay = self.last_frame + self.frame_period - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            self.last_frame = time.perf_counter()
        self.viewer.begin_frame(sim_time)

    def log_state(self, state):
        self.viewer.log_state(state)
        self.viewer.log_points(
            "/spin", self.dots[state], radii=self.radii, colors=self.colors
        )


class Example(ball.Example):
    """Use Newton's particle as the launch parameter and display state.

    This shot has two isolated impacts in a known order. Solve the free
    flights analytically and differentiate both arrival times. Resolve
    each impact with small steps until the ball has separated again.
    """

    def __init__(self, viewer, args):
        super().__init__(viewer, args)
        if getattr(args, "slow_motion", False):
            # Display every particle state at 60 Hz. The shot duration and
            # the two DrakeWarp impact integrations stay unchanged.
            self.sim_steps *= self.sim_substeps
            self.frame_dt = self.sim_dt
            self.sim_substeps = 1
            if args.viewer != "null":
                self.viewer.frame_period = 1.0 / (args.render_fps or self.fps)

    @staticmethod
    def create_parser():
        parser = ball.Example.create_parser()
        parser.add_argument(
            "--slow-motion",
            action="store_true",
            help="Show every substep at 60 fps (1/8 speed) or --render-fps.",
        )
        return parser

    def capture(self):
        """Build the rigid models once Newton has set up its particle scene."""
        self.radius = float(self.model.particle_radius.numpy()[0])
        self.g = float(self.model.gravity.numpy()[0, 2])
        mass = float(self.model.particle_mass.numpy()[0])
        m = _impact_model(self.radius, mass, wall=False)
        self.floor = Rollout(m, STEPS, H)
        self.wall = Rollout(
            _impact_model(self.radius, mass, wall=True), STEPS, H
        )
        # Start faster toward the wall to compensate for floor friction.
        self.states[0].particle_qd.fill_(wp.vec3(0.0, 7.5, -5.0))
        self.initial_spin = wp.array(
            [[0.0, SPIN, 0.0]], dtype=wp.vec3, requires_grad=True
        )
        self.first = wp.zeros(1, requires_grad=True)
        self.second = wp.zeros(1, requires_grad=True)
        self.viewer = MarkedBall(self.viewer, self.radius)
        self.graph = None
        if m.device.is_cuda and m.device.is_mempool_enabled:
            super().capture()

    def forward(self):
        """Return Newton’s squared miss distance [m²] on the active tape."""
        x = self.states[0]
        a = self.floor.states[0]
        wp.launch(
            launch,
            1,
            [
                x.particle_q,
                x.particle_qd,
                self.initial_spin,
                self.g,
                self.radius,
                a.joint_q,
                a.joint_qd,
                self.first,
            ],
        )
        self.floor.solver.reset_runtime_state()
        self.floor.simulate()
        a = self.floor.states[-1]
        b = self.wall.states[0]
        wp.launch(
            transfer,
            1,
            [
                a.body_q,
                a.body_qd,
                self.g,
                WALL - self.radius,
                b.joint_q,
                b.joint_qd,
                self.second,
            ],
        )
        self.wall.solver.reset_runtime_state()
        self.wall.simulate()
        b = self.wall.states[-1]
        y = self.states[-1].particle_q
        wp.launch(
            finish,
            1,
            [
                b.body_q,
                b.body_qd,
                self.g,
                self.sim_steps * self.frame_dt - 2 * STEPS * H,
                self.first,
                self.second,
                y,
            ],
        )
        wp.launch(ball.loss_kernel, 1, [y, self.target, self.loss])
        return self.loss

    def step(self):
        """Update the launch velocity and spin from one recorded shot."""
        if self.graph:
            wp.capture_launch(self.graph)
        else:
            self.forward_backward()

        velocity = self.states[0].particle_qd
        omega = self.initial_spin
        loss = float(self.loss.numpy()[0])
        if self.verbose:
            logger.info(
                "Train iter: %s Loss: %g  v [m/s] %s  ω [rad/s] %s",
                self.train_iter,
                loss,
                velocity.numpy()[0],
                omega.numpy()[0],
            )
        # Scale angular velocity by the surface speed Rω. Use a smaller
        # step in that variable since spin also changes the impact pose.
        spin_rate = 0.1 * self.train_rate / self.radius**2
        for x, rate in ((velocity, self.train_rate), (omega, spin_rate)):
            wp.launch(ball.step_kernel, 1, [x, x.grad, rate])
        self.tape.zero()
        self.train_iter += 1
        self.loss_history.append(loss)

    def check_grad(self):
        """Compare all six launch derivatives with central differences.

        Returns:
            Numeric and analytic loss gradients in [v, ω] order.
        """
        params = (self.states[0].particle_qd, self.initial_spin)
        numeric = np.empty((2, 3))
        for row, (x, eps) in enumerate(
            zip(params, (0.001, 0.003), strict=True)
        ):
            start = x.numpy().copy()
            try:
                for axis, delta in enumerate(eps * np.eye(3, dtype=np.float32)):
                    x.assign(start + delta)
                    plus = float(self.forward().numpy()[0])
                    x.assign(start - delta)
                    minus = float(self.forward().numpy()[0])
                    numeric[row, axis] = (plus - minus) / (2 * eps)
            finally:
                x.assign(start)

        with wp.Tape() as tape:
            loss = self.forward()
        tape.backward(loss)
        analytic = np.concatenate([x.grad.numpy()[0] for x in params])
        tape.zero()
        logger.info(
            "Numeric gradient %s, analytic %s", numeric.ravel(), analytic
        )
        return numeric.ravel(), analytic

    def render(self):
        # Newton displays the first shot, every 16th and paused steps.
        paused = self.viewer.is_paused()
        if (paused and self.train_iter != self.rendered_iter) or (
            not paused and (self.frame == 0 or self.train_iter % 16 == 0)
        ):
            self.sample_frames()
        super().render()

    def sample_frames(self):
        """Sample the rigid trajectory at Newton's particle frame times."""
        first = float(self.first.numpy()[0])
        second = first + STEPS * H + float(self.second.numpy()[0])
        # The optimizer already changed particle_qd for the next shot.
        # Reconstruct this launch from the velocity at first touch.
        gravity = np.array([0.0, 0.0, self.g])
        incoming = self.floor.states[0].body_qd.numpy()[0]
        v0 = incoming[:3] - first * gravity
        p0 = self.states[0].particle_q.numpy()[0]
        # Several frames can share the same post-impact device state.
        previous = None
        for i in range(self.sim_steps + 1):
            state = self.states[i * self.sim_substeps]
            t = i * self.frame_dt
            if t < first:
                p = p0 + t * v0 + 0.5 * t * t * gravity
                rotation = Rotation.from_rotvec(incoming[3:] * t)
            else:
                wall = t >= second
                impact = self.wall if wall else self.floor
                elapsed = t - (second if wall else first)
                j = min(int(elapsed / H), STEPS)
                x = impact.states[j]
                if previous is not x:
                    pose = x.body_q.numpy()[0]
                    twist = x.body_qd.numpy()[0]
                    previous = x
                dt = elapsed - j * H
                p = pose[:3] + dt * twist[:3] + 0.5 * dt * dt * gravity
                if wall:
                    p[1] += WALL
                rotation = Rotation.from_rotvec(
                    dt * twist[3:]
                ) * Rotation.from_quat(pose[3:])
            if 0 < i < self.sim_steps:
                state.particle_q.assign(p.reshape(1, 3).astype(np.float32))
            self.viewer.dots[state] = wp.array(
                p + rotation.apply(self.viewer.offsets), dtype=wp.vec3
            )


def main():
    viewer, args = newton.examples.init(Example.create_parser())
    example = Example(viewer, args)
    example.check_grad()
    newton.examples.run(example, args)


if __name__ == "__main__":
    main()
