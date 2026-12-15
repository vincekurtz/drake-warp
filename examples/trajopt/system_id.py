"""Fit striker mass and the blue ball's collision shell attachment.

Run with `uv run --extra examples python -m examples.trajopt.system_id`.
A known force acts on the striker. Its acceleration reveals its mass,
while the direction of the impact reveals the blue shell's vertical offset
from the body origin. We observe both body origins with Gaussian noise.
"""

import newton
import numpy as np
import warp as wp

from .impact import MASS, Impact, run

SCALE = np.array([MASS, 0.01])  # kg and m per unit optimization variable
TRUE = np.array([0.36, 0.008])  # kg, m
NOISE = 0.0001  # position standard deviation [m]


class Calibration(Impact):
    parameters = ("Mass", "Offset")

    def __init__(self):
        super().__init__()
        m = self.model
        m.body_mass.requires_grad = True
        m.shape_transform.requires_grad = True
        self.mass = m.body_mass.numpy().copy()
        self.shells = m.shape_transform.numpy().copy()
        push = m.control()
        force = np.zeros(12, dtype=np.float32)
        force[0] = 8.0  # N
        push.joint_f.assign(force)
        self.controls[:12] = [push] * 12
        self.initial = np.array([0.45, -0.002]) / SCALE
        self.bounds = [(0.7, 1.3), (-1.5, 1.5)]

        # Make a reproducible recording without a tape. The optimizer
        # only receives noisy positions, never velocities or impulses.
        self.assign(TRUE / SCALE)
        self.simulate()
        observed = self.positions()
        observed += np.random.default_rng(7).normal(0, NOISE, observed.shape)
        self.targets = wp.array(observed, dtype=wp.vec3)

    def assign(self, x):
        # Vary ballast at the striker COM, keeping rotational inertia fixed.
        self.mass[0], self.shells[1, 2] = x * SCALE
        self.model.body_mass.assign(self.mass)
        self.model.shape_transform.assign(self.shells)
        self.solver.notify_model_changed(
            newton.ModelFlags.BODY_PROPERTIES
            | newton.ModelFlags.SHAPE_PROPERTIES
        )

    def gradient(self):
        m = self.model
        return SCALE * np.array(
            [
                m.body_mass.grad.numpy()[0],
                m.shape_transform.grad.numpy()[1, 2],
            ]
        )

    def report(self):
        mass, offset = self.solution * SCALE
        print(f"Striker mass {mass:.5f} kg (true {TRUE[0]} kg)")
        print(f"Shell offset {1000 * offset:.3f} mm (true {1000 * TRUE[1]} mm)")

    def check_result(self):
        np.testing.assert_allclose(self.solution * SCALE, TRUE, rtol=0.03)


if __name__ == "__main__":
    run(Calibration)
