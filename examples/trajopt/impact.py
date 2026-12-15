"""Batched differentiable rollouts and two-ball playback.

The orange striker and blue ball float in zero gravity. Only the striker
is actuated. Both spheres have a piecewise linear pressure field, so moving
the patch redistributes the normal force over the intersecting tetrahedra.
"""

import newton
import newton.examples
import numpy as np
import warp as wp
from scipy.optimize import minimize

from drake_warp import (
    DrakeParams,
    GradientStatus,
    HydroelasticPipeline,
    SolverDrake,
    SolveStatus,
)

wp.set_module_options({"enable_backward": False})

H = 0.004  # s
STEPS = 24
RADIUS = 0.05  # m
HEIGHT = 0.15  # m
MASS = 0.4  # nominal mass of each body [kg]


def make_model():
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    SolverDrake.register_custom_attributes(builder)
    cfg = builder.ShapeConfig(density=0.0, mu=0.0)
    for x, angle, color in (
        (-0.112, 0.34, (1.0, 0.45, 0.1)),
        (0.0, -0.22, (0.15, 0.45, 0.9)),
    ):
        body = builder.add_body(
            xform=wp.transform(wp.vec3(x, 0.0, HEIGHT), wp.quat_identity()),
            mass=MASS,
            inertia=wp.mat33(np.eye(3) * (0.4 * MASS * RADIUS**2)),
        )
        # Rotate the meshes away from coincident tessellation edges.
        axis = wp.normalize(wp.vec3(1.0, 2.0, 3.0))
        builder.add_shape_sphere(
            body,
            radius=RADIUS,
            xform=wp.transform(wp.vec3(), wp.quat_from_axis_angle(axis, angle)),
            color=color,
            cfg=cfg,
            custom_attributes={
                "drake:hydroelastic_modulus": 1.0e6,
                "drake:hydroelastic_resolution_hint": 0.025,
                "drake:contact_dissipation": 1.0,
            },
        )
    return builder.finalize()


@wp.kernel(enable_backward=True)
def position_loss(
    poses: wp.array[wp.transform],
    targets: wp.array2d[wp.vec3],
    t: int,
    scale: float,
    loss: wp.array[float],
):
    """One thread per tracked body adds its scaled squared error [cm²]."""
    body = wp.tid() + poses.shape[0] - targets.shape[1]
    error = wp.transform_get_translation(poses[body]) - targets[t, wp.tid()]
    wp.atomic_add(loss, 0, scale * wp.dot(error, error))


class Rollout:
    """Fit parameter pairs to one or more batched trajectories.

    Subclasses bind optimizer variables with `assign` and return the matching
    scaled array gradients with `gradient`. The objective is mean squared
    position error in cm². Every evaluation regenerates all contact faces.
    """

    fd_step = float(np.cbrt(np.finfo(np.float32).eps))

    def __init__(self, model, steps, h, *, requires_grad=True, **settings):
        self.model = m = model
        self.h = h
        self.hydro = HydroelasticPipeline(m)
        self.solver = SolverDrake(
            m,
            config=DrakeParams(
                max_rigid_contacts=self.hydro.max_contacts_per_world,
                require_stationarity=True,
                **settings,
            ),
        )
        self.states = [
            m.state(requires_grad=requires_grad) for _ in range(steps + 1)
        ]
        self.contacts = [
            self.hydro.contacts(requires_grad=requires_grad)
            for _ in range(steps)
        ]
        self.controls = [None] * steps
        self.loss = wp.zeros(1, requires_grad=True)
        self.status = wp.zeros((steps, m.world_count), dtype=int)
        self.graph = None

    def positions(self):
        """World positions [step, body, xyz] in m after each step."""
        return np.stack([s.body_q.numpy()[:, :3] for s in self.states[1:]])

    def simulate(self):
        statuses = []
        x = self.states[0]
        newton.eval_fk(self.model, x.joint_q, x.joint_qd, x)
        for t, c in enumerate(self.contacts):
            y = self.states[t + 1]
            self.hydro.collide(x, c)
            self.solver.step(x, y, self.controls[t], c, self.h)
            if self.solver.last_gradient_status is None:
                wp.copy(self.status[t], self.solver.last_solve_result.ls_status)
            else:
                statuses.append(self.solver.last_gradient_status)
            x = y
        return statuses

    def rollout(self):
        # Match the last K states and last B bodies to targets[K, B].
        statuses = self.simulate()
        k, bodies = self.targets.shape
        for t, state in enumerate(self.states[-k:]):
            wp.launch(
                position_loss,
                bodies,
                inputs=[
                    state.body_q,
                    self.targets,
                    t,
                    1.0 / (k * bodies * 0.01**2),
                    self.loss,
                ],
            )

        return statuses

    def differentiate(self):
        with wp.Tape() as tape:
            statuses = self.rollout()
        tape.zero()
        tape.backward(self.loss)
        for t, status in enumerate(statuses):
            wp.copy(self.status[t], status)
        self.tape = tape  # Keep snapshots alive for graph replay.

    def evaluate(self, x, *, backward=True):
        self.assign(x)
        self.solver.reset_runtime_state()
        self.loss.zero_()
        device = self.model.device
        if not backward:
            self.rollout()
        elif device.is_cuda and device.is_mempool_enabled:
            if self.graph is None:
                with wp.ScopedCapture(device) as capture:
                    self.differentiate()
                self.graph = capture.graph
            wp.capture_launch(self.graph)
        else:
            self.differentiate()
        value = float(self.loss.numpy()[0])
        self.check_status(GradientStatus if backward else SolveStatus)
        return (value, self.gradient()) if backward else value

    def check_status(self, codes):
        status = self.status.numpy()
        if (status < 0).any():
            t, world = np.argwhere(status < 0)[-1]
            code = codes(status[t, world]).name
            raise FloatingPointError(
                f"Step {t}, world {world} failed with {code}"
            )

    def check_gradient(self):
        x = self.initial
        _, grad = self.evaluate(x)
        # Check each parameter type separately so the sensitivity to the
        # impact direction cannot be hidden by a larger axial response.
        for i, name in enumerate(self.parameters):
            direction = np.zeros_like(x)
            direction[i::2] = 1.0
            direction /= np.linalg.norm(direction)
            # Balance float32 roundoff and central difference truncation.
            eps = self.fd_step
            plus = self.evaluate(x + eps * direction, backward=False)
            minus = self.evaluate(x - eps * direction, backward=False)
            fd = (plus - minus) / (2 * eps)
            print(
                f"{name} derivative {grad @ direction:.6g}, "
                f"finite difference {fd:.6g}"
            )
            np.testing.assert_allclose(grad @ direction, fd, rtol=0.02)

    def optimize(self, iterations):
        start = self.evaluate(self.initial, backward=False)
        result = minimize(
            self.evaluate,
            self.initial,
            jac=True,
            method="L-BFGS-B",
            bounds=self.bounds,
            options={"maxiter": iterations, "ftol": 1e-7},
        )
        end = self.evaluate(result.x, backward=False)
        print(f"{result.nit} iterations, loss {start:.6g} -> {end:.6g} cm²")
        if not end < start:
            raise RuntimeError(
                f"Optimization failed to improve. {result.message}"
            )
        self.solution = result.x
        self.report()


class Playback:
    def __init__(self, viewer, task):
        self.task = task
        self.viewer = viewer
        viewer.set_model(task.model)
        viewer.set_camera(wp.vec3(-0.025, -0.52, 0.22), -7.0, 90.0)
        self.frame = 0
        # Project tracks and samples onto the same plane in front of
        # the balls so they remain visible throughout the impact.
        target = task.targets.numpy().copy()
        target[:, :, 1] = -1.25 * RADIUS
        self.markers = wp.array(target.reshape(-1, 3), dtype=wp.vec3)
        # GL uploads one RGB triple per point. Reuse the static display
        # arrays across frames for both the single goal and the recording.
        self.marker_colors = wp.full_like(self.markers, wp.vec3(0.2, 0.95, 0.4))
        self.marker_radii = wp.full(len(self.markers), 0.0015, dtype=float)
        path = task.positions()[:, -target.shape[1] :]
        path[:, :, 1] = -1.25 * RADIUS
        self.starts = wp.array(path[:-1].reshape(-1, 3), dtype=wp.vec3)
        self.ends = wp.array(path[1:].reshape(-1, 3), dtype=wp.vec3)
        self.line_colors = wp.full_like(self.starts, wp.vec3(1.0, 1.0, 1.0))

    def step(self):
        self.frame += 1

    def render(self):
        self.viewer.begin_frame(self.frame / 60.0)
        self.viewer.log_state(self.task.states[(self.frame // 3) % (STEPS + 1)])
        self.viewer.log_lines(
            "/prediction", self.starts, self.ends, colors=self.line_colors
        )
        self.viewer.log_points(
            "/targets",
            self.markers,
            radii=self.marker_radii,
            colors=self.marker_colors,
        )
        self.viewer.end_frame()

    def test_final(self):
        self.task.check_result()


def run(task_type, playback=Playback, **defaults):
    """Optimize a task, then replay it in a Newton viewer.

    Args:
        task_type: A `Rollout` subclass constructed without arguments.
        playback: The viewer adapter, called as `playback(viewer, task)`.
        **defaults: Overrides of Newton's example parser defaults.
    """
    parser = newton.examples.create_parser()
    parser.add_argument("--iterations", type=int, default=15)
    parser.set_defaults(**defaults)
    viewer, args = newton.examples.init(parser)
    task = task_type()
    if args.test:
        task.check_gradient()
    task.optimize(args.iterations)
    newton.examples.run(playback(viewer, task), args)
