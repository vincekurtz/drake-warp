"""Headless playback checks. Run with the examples extra installed."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import warp as wp

from .bounce import SPIN, Example
from .impact import STEPS, Playback
from .system_id import STEPS as TOSS_STEPS
from .system_id import THROWS, N, TossPlayback


class TestPlayback(unittest.TestCase):
    def test_marker_upload(self):
        with wp.ScopedDevice("cpu"):
            for shape in ((1, 1), (STEPS, 2)):
                with self.subTest(targets=shape):
                    viewer = Mock()
                    task = SimpleNamespace(
                        model=None,
                        targets=wp.zeros(shape, dtype=wp.vec3),
                        states=[None] * (STEPS + 1),
                        positions=lambda: np.zeros((STEPS, 2, 3)),
                    )
                    playback = Playback(viewer, task)
                    playback.render()
                    call = viewer.log_points.call_args
                    count = len(call.args[1])
                    self.assertEqual(count, np.prod(shape))
                    # The GL upload reads one RGB triple per instance.
                    colors = call.kwargs["colors"].numpy()
                    np.testing.assert_allclose(
                        colors, np.tile([0.2, 0.95, 0.4], (count, 1))
                    )

    def test_toss_comparison(self):
        with wp.ScopedDevice("cpu"):
            reference = np.zeros((TOSS_STEPS + 1, N, 7), dtype=np.float32)
            reference[:, :, 6] = 1
            reference[:, :, 0] = np.arange(N)
            task = SimpleNamespace(
                reference=reference,
                baseline=reference.copy(),
                prediction=reference.copy(),
                estimate=(0.5, 0.35),
            )
            task.baseline[:, :, 1] = 1
            viewer = Mock()
            playback = TossPlayback(viewer, task)
            ui = Mock()
            for i, _ in enumerate(THROWS):
                playback.step()
                playback.render()
                initial = playback.state.body_q.numpy().copy()
                self.assertEqual(initial[0, 1], 1)
                ui.button.side_effect = [True, False]
                playback.gui(ui)
                playback.render()
                ghost = viewer.log_shapes.call_args
                np.testing.assert_array_equal(
                    playback.state.body_q.numpy(), ghost.args[3].numpy()
                )
                self.assertEqual(ghost.args[3].numpy()[0, 0], i)
                self.assertEqual(ghost.kwargs["colors"].numpy().shape, (1, 3))
                dots = viewer.log_points.call_args
                self.assertEqual(
                    dots.kwargs["colors"].numpy().shape,
                    dots.args[1].numpy().shape,
                )
                ui.button.side_effect = [False, True]
                playback.gui(ui)
            self.assertEqual(playback.current(), (0, 0, 0))

    def test_newton_ball(self):
        with wp.ScopedDevice("cpu"):
            viewer = Mock()
            viewer.is_paused.return_value = False
            example = Example(viewer, SimpleNamespace(verbose=False))
            velocity = example.states[0].particle_qd
            v0 = velocity.numpy().copy()
            spin0 = example.initial_spin.numpy().copy()
            example.step()
            self.assertTrue(np.all(velocity.numpy() != v0))
            self.assertTrue(np.all(example.initial_spin.numpy() != spin0))
            # Replay the shot that generated the gradient, even after
            # the optimizer has changed both launch parameters.
            example.render()
            frames = example.sim_steps + 1
            self.assertEqual(viewer.log_shapes.call_count, frames)
            self.assertEqual(viewer.log_shapes.call_args.args[0], "/target")
            self.assertEqual(viewer.log_scalar.call_count, frames)
            self.assertEqual(viewer.log_points.call_count, frames)
            offsets = []
            for i, call in enumerate(viewer.log_points.call_args_list):
                state = example.states[i * example.sim_substeps]
                dots = call.args[1].numpy()
                offsets.append(dots - state.particle_q.numpy()[0])
                self.assertEqual(
                    call.kwargs["colors"].numpy().shape, dots.shape
                )
            np.testing.assert_allclose(
                np.linalg.norm(offsets, axis=2), example.radius, atol=1e-6
            )
            # The free sphere rotates around Y before impact.
            a = SPIN * example.frame_dt
            c, s = np.cos(a), np.sin(a)
            np.testing.assert_allclose(
                offsets[1],
                offsets[0] @ [[c, 0, -s], [0, 1, 0], [s, 0, c]],
                atol=1e-6,
            )
            self.assertGreater(
                example.floor.states[-1].body_qd.numpy()[0, 2], 0
            )
            self.assertLess(example.wall.states[-1].body_qd.numpy()[0, 1], 0)
            for impact in (example.floor, example.wall):
                np.testing.assert_allclose(
                    impact.model.shape_material_mu.numpy(), 0.1
                )
                self.assertEqual(
                    int(impact.contacts[-1].rigid_contact_count.numpy()[0]), 0
                )
            example.forward()
            np.testing.assert_allclose(
                example.floor.states[0].body_qd.numpy()[:, 3:],
                example.initial_spin.numpy(),
            )
            self.assertLess(
                float(example.loss.numpy()[0]), example.loss_history[0]
            )

    def test_ball_slow_motion(self):
        with wp.ScopedDevice("cpu"):
            args = Example.create_parser().parse_args(["--slow-motion"])
            example = Example(Mock(), args)
            self.assertEqual(example.sim_substeps, 1)
            self.assertEqual(example.sim_steps + 1, len(example.states))
            self.assertAlmostEqual(example.sim_steps * example.frame_dt, 0.6)
            self.assertAlmostEqual(
                example.sim_steps * example.viewer.frame_period, 4.8
            )
