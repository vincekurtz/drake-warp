"""Per-frame wall-clock timing for the headless examples.

The physics section of each frame is bracketed by `wp.synchronize_device`, so
its time covers all device work the frame launched. Host sections, such as a
controller that runs between frames, are timed separately.

If the environment variable `DRAKE_WARP_TIMING_JSON` names a file, `print`
also writes the frame times there as JSON; `benchmarks/run.py` uses this.
"""

import contextlib
import json
import os
import time
from pathlib import Path

import numpy as np
import warp as wp


class FrameTimer:
    """Collect frame times and print throughput at the end of a run.

    Timing is enabled only for headless runs (`--viewer null` or
    `--headless`). The first `warmup` frames are not timed, since they may
    compile kernels.

    Args:
        args: Parsed example arguments, or None to disable timing.
        frame_dt: Simulated time per frame [s].
        substeps: Solver steps per frame.
        world_count: Number of simulated worlds.
        warmup: Untimed leading frames.
    """

    def __init__(self, args, frame_dt, substeps, world_count, warmup=1):
        self.enabled = args is not None and (
            args.viewer == "null" or args.headless
        )
        self.frame_dt = frame_dt
        self.substeps = substeps
        self.world_count = world_count
        self.warmup = warmup
        self.frame_count = 0
        self.physics_seconds = []  # per timed frame [s]
        self.host_seconds = {}  # section name -> per timed frame [s]

    def _timed(self):
        return self.enabled and self.frame_count >= self.warmup

    @contextlib.contextmanager
    def physics(self):
        """Time the frame's device work, then count the frame."""
        timed = self._timed()
        if timed:
            wp.synchronize_device()
            start = time.perf_counter()
        yield
        if timed:
            wp.synchronize_device()
            self.physics_seconds.append(time.perf_counter() - start)
        self.frame_count += 1

    @contextlib.contextmanager
    def host(self, name):
        """Time a host-side section of the current frame."""
        timed = self._timed()
        if timed:
            start = time.perf_counter()
        yield
        if timed:
            self.host_seconds.setdefault(name, []).append(
                time.perf_counter() - start
            )

    @staticmethod
    def _distribution(seconds):
        ms = 1.0e3 * np.asarray(seconds)
        return (
            f"mean {ms.mean():.2f}, median {np.median(ms):.2f},"
            f" p95 {np.percentile(ms, 95.0):.2f},"
            f" min {ms.min():.2f}, max {ms.max():.2f}"
        )

    def print(self):
        """Print physics throughput and the host sections' frame times.

        Throughput and real-time rate count only the physics sections: each
        frame advances every world by `substeps` solver steps.
        """
        if not self.enabled or not self.physics_seconds:
            return
        frames = len(self.physics_seconds)
        wall = float(np.sum(self.physics_seconds))
        steps = frames * self.substeps
        sim = frames * self.frame_dt
        n = self.world_count
        device = wp.get_device()
        print(
            f"\n"
            f"Timing on {device.alias} ({device.name}): {frames} frames"
            f" ({steps} steps, {sim:.3f} s) x {n} worlds in {wall:.3f} s,"
            f" excluding {self.warmup} warmup frame(s)"
        )
        print(
            "  frame time [ms]:   " + self._distribution(self.physics_seconds)
        )
        print(f"  frames per second: {frames / wall:.1f} FPS")
        print(
            f"  total throughput:  {steps * n / wall:.1f} world-steps/s"
            f" ({steps / wall:.1f} steps/s)"
        )
        print(
            f"  real-time rate:    {sim / wall:.2f}x per world,"
            f" {sim * n / wall:.2f}x across all worlds"
        )
        for name, seconds in self.host_seconds.items():
            print(
                f"  {name} (host, excluded above) [ms]: "
                + self._distribution(seconds)
            )
        if path := os.environ.get("DRAKE_WARP_TIMING_JSON"):
            record = {
                "device": device.name,
                "world_count": n,
                "frames": frames,
                "steps": steps,
                "warmup_frames": self.warmup,
                "sim_seconds": sim,
                "physics_seconds": self.physics_seconds,
                "host_seconds": self.host_seconds,
            }
            Path(path).write_text(json.dumps(record))
