"""Headless playback checks. Run with the examples extra installed."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import warp as wp

from .impact import STEPS, Playback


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
