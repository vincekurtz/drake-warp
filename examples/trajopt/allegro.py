"""Reorient a free cube in a palm-up, 16-joint Allegro left hand.

All finger targets start at the neutral grasp. Bounded trajectory optimization
minimizes pose error over the last 60 ms of a single 0.7 s rollout.
Run with `uv run --extra examples python -m examples.trajopt.allegro`.
"""

import newton
import newton.examples
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from drake_warp import SolverDrake

from .impact import Rollout

wp.set_module_options({"enable_backward": False})

CUBE_HALF = 0.025  # m
POSITION_TOLERANCE = 0.008  # m
ANGLE_TOLERANCE = np.radians(8)
KNOTS = 8
KNOT_STEPS = 10
HOLD_STEPS = 50
STEPS = KNOT_STEPS * (1 + KNOTS) + HOLD_STEPS

DEFAULT_POSITION = (-0.036, -0.124, 0.537)  # m
DEFAULT_RPY = (0.0, -170.0, 0.0)  # degrees


@wp.kernel(enable_backward=True)
def set_targets(
    knots: wp.array2d[float],
    grasp: wp.array[float],
    coords: wp.array[int],
    left: int,
    right: int,
    blend: float,
    targets: wp.array[float],
):
    """One thread per joint writes the interpolated drive target [rad]."""
    j = wp.tid()
    targets[coords[j]] = grasp[j] + wp.lerp(
        knots[left, j], knots[right, j], blend
    )


@wp.kernel(enable_backward=True)
def cube_cost(
    body: wp.array[wp.transform],
    cube: int,
    target: wp.transform,
    weight: float,
    cost: wp.array[float],
):
    """One thread adds squared position (in 35 mm units) and angle [rad]."""
    current = body[cube]
    displacement = (
        wp.transform_get_translation(current)
        - wp.transform_get_translation(target)
    ) / 0.035
    rotation = wp.quat_inverse(
        wp.transform_get_rotation(target)
    ) * wp.transform_get_rotation(current)
    # The geodesic angle is invariant to the quaternion sign.
    vector = wp.vec3(rotation[0], rotation[1], rotation[2])
    position_sq = wp.length_sq(displacement)
    angle = 2.0 * wp.atan2(wp.length(vector), wp.abs(rotation[3]))
    angular_sq = angle * angle
    wp.atomic_add(cost, 0, weight * (position_sq + angular_sq))


class Allegro(Rollout):
    def __init__(self, position=DEFAULT_POSITION, rpy=DEFAULT_RPY):
        b = newton.ModelBuilder()
        SolverDrake.register_custom_attributes(b)
        asset = newton.utils.download_asset("wonik_allegro")
        b.add_usd(
            str(asset / "usd" / "allegro_left_hand_with_cube.usda"),
            enable_self_collisions=False,
            ignore_paths=[".*Dummy", ".*CollisionPlane"],
            hide_collision_shapes=True,
            load_static_visual_shapes=False,
        )
        grasp = []
        bounds = []
        coords = []
        for j, kind in enumerate(b.joint_type):
            if kind != newton.JointType.REVOLUTE:
                continue
            k = b.joint_qd_start[j]
            name = b.joint_label[j].split("/")[-1]
            digit, _, axis = name.split("_")
            home = (
                (1.1, 0.60, 0.45, 0.70)
                if digit == "thumb"
                else (0.0, 0.42, 0.45, 0.35)
            )[int(axis)]
            b.joint_q[b.joint_q_start[j]] = home
            b.joint_target_ke[k] = 2.5
            b.joint_target_kd[k] = 0.1
            b.joint_effort_limit[k] = 0.6
            b.joint_armature[k] = 0.002
            coords.append(b.joint_q_start[j])
            grasp.append(home)
            bounds.append(
                (
                    max(-1.4, b.joint_limit_lower[k] - home),
                    min(1.4, b.joint_limit_upper[k] - home),
                )
            )
        self.cube = next(
            i
            for i, name in enumerate(b.body_label)
            if name.endswith("/DexCube")
        )
        # A 50 mm cube can traverse the palm in two quarter turns.
        scale = CUBE_HALF / 0.036
        for i, body in enumerate(b.shape_body):
            if body == self.cube:
                b.shape_scale[i] = tuple(scale * np.asarray(b.shape_scale[i]))
        b.body_mass[self.cube] *= scale**3
        b.body_inv_mass[self.cube] /= scale**3
        b.body_inertia[self.cube] *= scale**5
        b.body_inv_inertia[self.cube] /= scale**5
        initial_pose = wp.transform(
            wp.vec3(0.040, -0.163, 0.560), wp.quat_identity()
        )
        b.body_q[self.cube] = initial_pose
        cube_q = b.joint_q_start[b.joint_child.index(self.cube)]
        b.joint_q[cube_q : cube_q + 7] = list(initial_pose)
        self.grasp = wp.array(grasp, dtype=float)
        self.coords = wp.array(coords, dtype=int)
        self.knots = wp.zeros((KNOTS + 1, len(grasp)), requires_grad=True)
        self.initial = np.zeros(KNOTS * len(grasp))
        self.bounds = bounds * KNOTS
        self.target = wp.transform(
            wp.vec3(*position), wp.quat_rpy(*np.radians(rpy))
        )
        self.hold_steps = tuple(STEPS - offset for offset in (12, 6, 0))
        # Preserve link inertia, visual meshes and USD collision filtering.
        # Fit a box in each collision mesh's local frame for hydroelastic
        # contact. The fixed mount is outside the workspace.
        for i, body in enumerate(b.shape_body):
            if not b.shape_flags[i] & newton.ShapeFlags.COLLIDE_SHAPES:
                continue
            if b.body_label[body].endswith("/allegro_mount"):
                continue
            if body != self.cube:
                v = b.shape_source[i].vertices.reshape(-1, 3) * b.shape_scale[i]
                center = (v.min(0) + v.max(0)) / 2
                b.shape_transform[i] = b.shape_transform[i] * wp.transform(
                    wp.vec3(*center), wp.quat_identity()
                )
                b.shape_type[i] = newton.GeoType.BOX
                b.shape_scale[i] = tuple(np.ptp(v, axis=0) / 2)
                b.shape_source[i] = None
            b.custom_attributes["drake:hydroelastic_modulus"].values[i] = 1e5
            b.custom_attributes["drake:contact_dissipation"].values[i] = 15.0
        self.draw_target(b)
        super().__init__(
            b.finalize(),
            STEPS,
            0.005,
            newton_tolerance=5e-5,
            contact_stiction_tolerance=0.02,
        )
        self.controls = [
            self.model.control(requires_grad=True) for _ in range(STEPS)
        ]

    def draw_target(self, builder):
        # Thin edges leave the simulated cube visible inside the target.
        half = CUBE_HALF
        visual = builder.ShapeConfig(density=0, has_shape_collision=False)
        # Mark the positive corner to disambiguate half turns.
        corner = wp.transform(wp.vec3(half, half, half), wp.quat_identity())
        for body, pose in ((-1, self.target * corner), (self.cube, corner)):
            builder.add_shape_sphere(
                body,
                xform=pose,
                radius=0.0025,
                color=(1.0, 0.75, 0.05),
                cfg=visual,
            )
        for axis, color in enumerate(
            ((0.95, 0.28, 0.12), (0.2, 0.82, 0.35), (0.24, 0.55, 1.0))
        ):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for a in (-half, half):
                for b in (-half, half):
                    center = [0.0, 0.0, 0.0]
                    center[u], center[v] = a, b
                    size = [0.00055] * 3
                    size[axis] = half
                    local = wp.transform(wp.vec3(*center), wp.quat_identity())
                    builder.add_shape_box(
                        -1,
                        xform=self.target * local,
                        hx=size[0],
                        hy=size[1],
                        hz=size[2],
                        color=color,
                        cfg=visual,
                    )
                    if a == half and b == half:
                        builder.add_shape_box(
                            self.cube,
                            xform=local,
                            hx=size[0],
                            hy=size[1],
                            hz=size[2],
                            color=color,
                            cfg=visual,
                        )

    def assign(self, x):
        # The knots only enter the ordinary Warp kernel, so tape.zero()
        # before the first backward pass has no entry for them yet.
        self.knots.grad.zero_()
        self.knots.assign(
            np.vstack((np.zeros(len(self.grasp)), x.reshape(KNOTS, -1)))
        )

    def gradient(self):
        return self.knots.grad.numpy()[1:].flatten().astype(float)

    def rollout(self):
        for t, ctrl in enumerate(self.controls):
            knot, step = divmod(t, KNOT_STEPS)
            u = step / KNOT_STEPS
            wp.launch(
                set_targets,
                len(self.grasp),
                inputs=[
                    self.knots,
                    self.grasp,
                    self.coords,
                    min(KNOTS, max(0, knot - 1)),
                    min(KNOTS, knot),
                    u * u * (3 - 2 * u),
                    ctrl.joint_target_q,
                ],
            )
        statuses = self.simulate()
        for step in self.hold_steps:
            wp.launch(
                cube_cost,
                1,
                inputs=[
                    self.states[step].body_q,
                    self.cube,
                    self.target,
                    1.0 / len(self.hold_steps),
                    self.loss,
                ],
            )
        return statuses

    def errors(self):
        """Return net rotation and worst pose errors over the final samples."""
        poses = np.array(
            [self.states[t].body_q.numpy()[self.cube] for t in self.hold_steps]
        )
        dist = np.linalg.norm(poses[:, :3] - np.asarray(self.target.p), axis=1)
        rotations = Rotation.from_quat(poses[:, 3:])
        target = Rotation.from_quat(self.target.q)
        angles = (target.inv() * rotations).magnitude()
        # The initial orientation is identity.
        return rotations[-1].magnitude(), dist.max(), angles.max()

    def report(self):
        rotation, distance, angle = self.errors()
        return (
            f"Rotation {np.degrees(rotation):.1f}°. "
            f"Max hold error {distance * 1000:.1f} mm, "
            f"{np.degrees(angle):.1f}°."
        )

    def success(self, margin=1.0):
        _, distance, angle = self.errors()
        return (
            distance < margin * POSITION_TOLERANCE
            and angle < margin * ANGLE_TOLERANCE
        )

    def check_gradient(self):
        _, grad = self.evaluate(self.initial)
        # Replaying a graph must not accumulate gradients across shots.
        _, again = self.evaluate(self.initial)
        np.testing.assert_allclose(again, grad, atol=1e-3, rtol=1e-3)
        direction = np.zeros_like(grad)
        direction[-len(self.grasp) :] = grad[-len(self.grasp) :]
        direction /= np.linalg.norm(direction)
        eps = 0.0005
        plus = self.evaluate(self.initial + eps * direction, backward=False)
        minus = self.evaluate(self.initial - eps * direction, backward=False)
        fd = (plus - minus) / (2 * eps)
        print(
            f"Final knot derivative {grad @ direction:.5g}, "
            f"finite difference {fd:.5g}"
        )
        np.testing.assert_allclose(grad @ direction, fd, rtol=0.02)

    def optimize(self, iterations, every=10):
        """Run to completion when no intermediate frames are needed."""
        for _ in self.previews(iterations, every, playback=False):
            pass

    def previews(self, iterations, every, *, playback=True):
        """Pause with the best rollout in `states` at each progress report."""
        if every < 0:
            raise ValueError("--playback-every must be nonnegative")
        if iterations < 1:
            raise ValueError("--iterations must be positive")
        x = self.initial.copy()
        lo, hi = np.array(self.bounds).T
        m, v = np.zeros_like(x), np.zeros_like(x)
        best = np.inf
        rate = 0.032
        count = 0
        for i in range(iterations + 1):
            loss, g = self.evaluate(x)
            if not np.isfinite(loss) or not np.isfinite(g).all():
                raise FloatingPointError("Nonfinite loss or gradient")
            if i == 0:
                start = loss
            if loss < best:
                best = loss
                self.solution = x.copy()
                last = i
                report = self.report()
                # Leave room for roundoff on a fresh forward rollout.
                if self.success(margin=0.95):
                    break
            if i == iterations:
                break
            if i % (every or 10) == 0:
                print(
                    f"Iteration {i}, best loss {best:.5g}. {report}", flush=True
                )
                if every and playback:
                    if loss > best:
                        # Reuse the captured graph. The current gradient is
                        # already copied to the host for the next update.
                        self.evaluate(self.solution)
                    yield i
            if i - last >= 15:
                x = self.solution.copy()
                m.fill(0)
                v.fill(0)
                rate *= 0.65
                count = 0
                last = i
                continue
            # Changes early in the motion propagate through multiple contact
            # transitions. Refine the final grasp with smaller early updates.
            ratio = np.clip((best / (0.2 * start)) ** 2.5, 0.0002, 1.0)
            scale = np.geomspace(ratio, 1, KNOTS).repeat(len(self.grasp))
            g /= max(1, np.linalg.norm(g) / 3)
            count += 1
            # Round the normalized gradient to reduce sensitivity to
            # parallel reduction order.
            mantissa, exponent = np.frexp(g)
            g = np.ldexp(np.rint(4 * mantissa) / 4, exponent)
            m = 0.85 * m + 0.15 * g
            v = 0.97 * v + 0.03 * g * g
            direction = (m / (1 - 0.85**count)) / (
                np.sqrt(v / (1 - 0.97**count)) + 1e-4
            )
            x = np.clip(x - rate * scale * direction, lo, hi)
        end = self.evaluate(self.solution, backward=False)
        print(f"Iteration {i}, loss {start:.5g} -> {end:.5g}. {self.report()}")


class Playback:
    def __init__(self, viewer, task, previews=None):
        self.viewer = viewer
        self.task = task
        viewer.set_model(task.model)
        viewer.set_camera(wp.vec3(0.15, -0.425, 0.765), -35.0, 119.5)
        self.frame = -1
        self.previews = previews
        self.index = -1
        self.advance()

    def advance(self):
        if self.previews is not None and next(self.previews, None) is None:
            self.previews = None

    def step(self):
        self.frame += 1
        self.index += 1
        # Hold the last pose only when looping the finished solution.
        length = STEPS + 1 if self.previews is not None else STEPS + 30
        if self.index == length:
            self.advance()
            self.index = 0

    def render(self):
        self.viewer.begin_frame(max(0, self.frame) / 60.0)
        index = min(STEPS, max(0, self.index))
        self.viewer.log_state(self.task.states[index])
        self.viewer.end_frame()

    def test_final(self):
        task = self.task
        low, high = np.asarray(task.bounds).T
        if np.any(task.solution < low) or np.any(task.solution > high):
            raise AssertionError("Finger targets exceeded their bounds")
        # The cube is free. Check for support at every hold sample.
        for t in task.hold_steps:
            contacts = task.contacts[t - 1]
            if not contacts.rigid_contact_count.numpy()[0]:
                raise AssertionError(f"No hand contact at step {t - 1}")
        if not task.success():
            raise AssertionError(task.report())


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument(
        "--goal-position",
        nargs=3,
        type=float,
        default=DEFAULT_POSITION,
        metavar=("X", "Y", "Z"),
        help="Cube center in world coordinates (meters).",
    )
    parser.add_argument(
        "--goal-rpy",
        nargs=3,
        type=float,
        default=DEFAULT_RPY,
        metavar=("ROLL", "PITCH", "YAW"),
        help="World-frame target orientation (degrees).",
    )
    parser.add_argument("--iterations", type=int, default=350)
    parser.add_argument(
        "--playback-every",
        type=int,
        default=10,
        metavar="N",
        help="Report and replay the best trajectory every N iterations "
        "(default 10). Use 0 for final playback only.",
    )
    parser.set_defaults(render_fps=60.0)
    viewer, args = newton.examples.init(parser)
    task = Allegro(args.goal_position, args.goal_rpy)
    if args.test:
        task.check_gradient()
    if args.viewer == "null" or args.playback_every == 0:
        task.optimize(args.iterations, args.playback_every)
        previews = None
    else:
        previews = task.previews(args.iterations, args.playback_every)
    newton.examples.run(Playback(viewer, task, previews), args)
