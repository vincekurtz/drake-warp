"""Headless playback checks. Run with the examples extra installed."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import warp as wp

from .bounce import STEPS as BOUNCE_STEPS
from .bounce import Replay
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

    def test_bounce_history(self):
        with wp.ScopedDevice("cpu"):
            poses = wp.zeros(BOUNCE_STEPS + 1, dtype=wp.transform)
            state = SimpleNamespace(body_q=wp.empty(1, dtype=wp.transform))
            viewer = Mock()
            task = SimpleNamespace(
                model=SimpleNamespace(state=lambda: state),
                history=[(1.0, poses), (0.0, poses)],
            )
            replay = Replay(viewer, task)
            for frame, hidden in [(1, True), (Replay.frames + 1, False)]:
                replay.frame = frame
                replay.render()
                self.assertEqual(
                    viewer.log_lines.call_args.kwargs["hidden"], hidden
                )
                for call in viewer.log_lines.call_args_list:
                    count = len(call.args[1])
                    self.assertEqual(count, len(call.args[2]))
                    self.assertEqual(
                        call.kwargs["colors"].numpy().shape, (count, 3)
                    )
