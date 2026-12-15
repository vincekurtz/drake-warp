"""Aim a hydroelastic ball through a floor bounce and a wall rebound."""

import newton
import newton.examples
import numpy as np
import warp as wp

from drake_warp import SolverDrake

from .impact import Rollout

RADIUS = 0.18  # m
WALL = 0.55  # m
H = 0.0008  # s
STEPS = 350
TARGET = np.array([-0.34, 0.0, 0.94])  # m


def make_model():
    builder = newton.ModelBuilder()
    SolverDrake.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(mu=0.0, density=0.0)
    mass = 0.45
    ball = builder.add_body(
        xform=wp.transform(wp.vec3(-0.4, 0.0, 0.36), wp.quat_identity()),
        mass=mass,
        inertia=wp.mat33(np.eye(3) * (0.4 * mass * RADIUS**2)),
    )
    builder.add_shape_sphere(
        ball,
        radius=RADIUS,
        cfg=cfg,
        color=(1.0, 0.34, 0.06),
        custom_attributes={
            "drake:hydroelastic_modulus": 5.0e4,
            "drake:hydroelastic_resolution_hint": RADIUS,
            "drake:contact_dissipation": 0.0,
        },
    )
    builder.add_ground_plane(cfg=cfg)
    builder.add_shape_plane(
        xform=wp.transform(
            wp.vec3(WALL, 0.0, 0.8),
            wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -np.pi / 2),
        ),
        width=1.6,
        length=1.4,
        cfg=cfg,
        color=(0.12, 0.25, 0.42),
    )
    return builder.finalize()


class Bounce(Rollout):
    parameters = ("Horizontal velocity", "Vertical velocity")

    def __init__(self):
        super().__init__(make_model(), STEPS, H)
        self.initial = np.array([4.8, -3.0])
        self.history = []
        self.bounds = [(4.0, 7.0), (-6.0, -2.0)]
        self.targets = wp.array(TARGET.reshape(1, 1, 3), dtype=wp.vec3)

    def assign(self, x):
        self.states[0].joint_qd.assign(
            np.array([x[0], 0, x[1], 0, 0, 0], dtype=np.float32)
        )

    def gradient(self):
        return self.states[0].joint_qd.grad.numpy()[[0, 2]].astype(float)

    def evaluate(self, x, *, backward=True):
        result = super().evaluate(x, backward=backward)
        # Keep improving shots, excluding the finite-difference probes.
        if backward and (not self.history or result[0] < self.history[-1][0]):
            poses = wp.empty(STEPS + 1, dtype=wp.transform)
            for t, state in enumerate(self.states):
                wp.copy(poses, state.body_q, dest_offset=t)
            self.history.append((result[0], poses))
        return result

    def report(self):
        self.error = np.linalg.norm(
            self.states[-1].body_q.numpy()[0, :3] - TARGET
        )
        self.rebound = -self.states[-1].joint_qd.numpy()[0] / self.solution[0]
        print(f"Launch [vx, vz] {self.solution.round(4)} m/s")
        print(f"Wall normal speed retained {self.rebound:.1%}")
        print(f"Target error {1000 * self.error:.4f} mm")

    def check_result(self):
        path = self.positions()[:, 0]
        floor = path[:, 2].argmin()
        wall = path[:, 0].argmax()
        np.testing.assert_array_less(floor, wall)
        np.testing.assert_array_less(path[floor, 2], RADIUS)
        np.testing.assert_array_less(WALL - path[wall, 0], RADIUS)
        np.testing.assert_array_less(0.8, self.rebound)
        np.testing.assert_array_less(self.rebound, 1.0)
        np.testing.assert_array_less(self.error, 0.001)


class Replay:
    """Show successive improvements, keeping previous shots in view."""

    frames = STEPS // 5 + 20

    def __init__(self, viewer, task):
        self.viewer = viewer
        self.task = task
        self.frame = 0
        self.state = task.model.state()
        viewer.set_model(task.model)
        viewer.set_camera(wp.vec3(-0.8, -2.65, 1.0), -9.0, 74.0)
        angle = np.linspace(0, 2 * np.pi, 81)
        ring = TARGET + 1.1 * RADIUS * np.stack(
            (np.cos(angle), np.zeros_like(angle), np.sin(angle)), axis=1
        )
        self.ring = wp.array(ring, dtype=wp.vec3)
        self.green = wp.full(
            len(ring) - 1, wp.vec3(0.2, 1.0, 0.45), dtype=wp.vec3
        )
        self.paths = [
            wp.array(poses.numpy()[::5, :3], dtype=wp.vec3)
            for _, poses in task.history
        ]
        self.active = wp.full(
            STEPS // 5, wp.vec3(1.0, 0.9, 0.58), dtype=wp.vec3
        )
        self.previous = wp.full(
            STEPS // 5, wp.vec3(0.26, 0.55, 0.82), dtype=wp.vec3
        )

    def step(self):
        self.frame += 1

    def current(self):
        shot, frame = divmod(max(0, self.frame - 1), self.frames)
        return shot % len(self.paths), min(5 * frame, STEPS)

    def gui(self, ui):
        shot, _ = self.current()
        loss = self.task.history[shot][0]
        ui.text(f"Shot {shot + 1} / {len(self.paths)}")
        ui.text(f"Target error {10 * np.sqrt(loss):.3f} mm")

    def render(self):
        shot, t = self.current()
        poses = self.task.history[shot][1]
        self.state.body_q.assign(poses[t : t + 1])
        self.viewer.begin_frame(self.frame / 60.0)
        self.viewer.log_state(self.state)
        self.viewer.log_lines(
            "/target", self.ring[:-1], self.ring[1:], colors=self.green
        )
        for i, path in enumerate(self.paths):
            self.viewer.log_lines(
                f"/shot_{i}",
                path[:-1],
                path[1:],
                colors=self.active if i == shot else self.previous,
                hidden=i > shot,
            )
        self.viewer.end_frame()

    def test_final(self):
        self.task.check_result()


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument("--iterations", type=int, default=12)
    parser.set_defaults(render_fps=60)
    viewer, args = newton.examples.init(parser)
    task = Bounce()
    if args.test:
        task.check_gradient()
    task.optimize(args.iterations)
    newton.examples.run(Replay(viewer, task), args)
