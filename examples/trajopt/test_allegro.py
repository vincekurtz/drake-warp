"""Small CPU checks for the hand objective and control parameterization.

The full asset and optimization are exercised by allegro.py --test.
"""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import warp as wp

from .allegro import KNOTS, STEPS, Allegro, Playback, cube_cost, set_targets


class TestAllegro(unittest.TestCase):
    def test_preview_schedule(self):
        task = Mock(
            initial=np.zeros(KNOTS), bounds=[(-1, 1)] * KNOTS, grasp=[0.0]
        )
        task.success.return_value = False

        def evaluate(x, *, backward=True):
            # The second update overshoots, so the preview must restore
            # the best trajectory despite the worse current iterate.
            value = (x[0] + 0.032) ** 2
            task.states = [(value, t) for t in range(STEPS + 1)]
            return (value, np.ones(KNOTS)) if backward else value

        task.evaluate.side_effect = evaluate
        viewer = Mock()
        with patch("builtins.print") as progress:
            playback = Playback(viewer, task, Allegro.previews(task, 3, 2))
            for _ in range(2 * (STEPS + 1) + 1):
                playback.step()
                playback.render()
        self.assertEqual(
            [call.args[0].split(",")[0] for call in progress.call_args_list],
            ["Iteration 0", "Iteration 2", "Iteration 3"],
        )
        frames = [c.args[0] for c in viewer.log_state.call_args_list]
        self.assertEqual(
            [t for _, t in frames], list(range(STEPS + 1)) * 2 + [0]
        )
        self.assertLess(frames[STEPS + 1][0], frames[0][0])
        self.assertEqual(frames[STEPS + 1], frames[-1])
        self.assertIsNone(playback.previews)

    def test_interpolated_targets(self):
        with wp.ScopedDevice("cpu"):
            knots = wp.array(
                [[0.2, -0.1], [0.6, 0.3]], dtype=float, requires_grad=True
            )
            grasp = wp.array([0.4, 0.5], dtype=float)
            coords = wp.array([2, 0], dtype=int)
            targets = wp.zeros(3, requires_grad=True)
            with wp.Tape() as tape:
                wp.launch(
                    set_targets,
                    2,
                    inputs=[knots, grasp, coords, 0, 1, 0.25, targets],
                )
            np.testing.assert_allclose(targets.numpy(), [0.5, 0.0, 0.7])
            tape.backward(
                grads={targets: wp.array([2.0, 0.0, -1.0], dtype=float)}
            )
            np.testing.assert_allclose(
                knots.grad.numpy(), [[-0.75, 1.5], [-0.25, 0.5]]
            )

    def test_half_turn_cost(self):
        # Rotating the cube by 180° preserves its occupied volume but
        # moves the marked corner. Both quaternion signs represent that turn.
        with wp.ScopedDevice("cpu"):
            for sign in (-1.0, 1.0):
                pose = wp.transform(
                    wp.vec3(0.0, 0.0, 0.035), wp.quat(0.0, sign, 0.0, 0.0)
                )
                poses = wp.array([pose], dtype=wp.transform)
                loss = wp.zeros(1)
                wp.launch(
                    cube_cost,
                    1,
                    inputs=[poses, 0, wp.transform_identity(), 0.5, loss],
                )
                self.assertAlmostEqual(
                    loss.numpy()[0], 0.5 * (1 + np.pi**2), places=5
                )
