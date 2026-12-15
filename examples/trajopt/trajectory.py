"""Steer a free ball to a target using only forces on the striker.

Run with `uv run --extra examples python -m examples.trajopt.trajectory`.
The target is the blue ball's center at the end of the rollout. The
optimizer chooses four piecewise constant forces in the x-z plane.
"""

import numpy as np
import warp as wp

from .impact import HEIGHT, STEPS, H, Rollout, make_model, run

GOAL = np.array([0.045, 0.0, HEIGHT + 0.010])  # m
FORCE = 10.0  # N per unit optimization variable
HOLD = 3  # steps per force


class Shot(Rollout):
    parameters = ("Horizontal force", "Vertical force")

    def __init__(self):
        super().__init__(make_model(), STEPS, H)
        self.targets = wp.array(GOAL.reshape(1, 1, 3), dtype=wp.vec3)
        self.initial = np.tile([0.65, 0.0], 4)
        self.bounds = [(-2.0, 2.0)] * len(self.initial)
        self.knots = [self.model.control(requires_grad=True) for _ in range(4)]
        for i, control in enumerate(self.knots):
            self.controls[i * HOLD : (i + 1) * HOLD] = [control] * HOLD

    def assign(self, x):
        for control, force in zip(self.knots, x.reshape(-1, 2), strict=True):
            # Two free joints. The first three entries are the force on
            # the striker at its COM, expressed in world coordinates.
            f = np.zeros(12, dtype=np.float32)
            f[[0, 2]] = FORCE * force
            control.joint_f.assign(f)

    def gradient(self):
        # Steps sharing a control accumulate into the same adjoint.
        return FORCE * np.concatenate(
            [u.joint_f.grad.numpy()[[0, 2]] for u in self.knots]
        ).astype(float)

    def report(self):
        self.error = np.linalg.norm(self.positions()[-1, 1] - GOAL)
        print("Striker forces [Fx, Fz] in N")
        print((FORCE * self.solution.reshape(-1, 2)).round(3))
        print(f"Final target error {1000 * self.error:.3f} mm")

    def check_result(self):
        np.testing.assert_array_less(self.error, 0.001)


if __name__ == "__main__":
    run(Shot)
