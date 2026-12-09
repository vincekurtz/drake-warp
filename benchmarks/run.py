"""Time each example headless at several world counts and save the results.

Run with:
    uv run benchmarks/run.py [--worlds 1 2 4] [--examples clutter strandbeest]

Each (example, world count) runs in its own process, one at a time. The run
is saved to `benchmarks/results/<time>-<commit>.json`; plot it with
`benchmarks/plot.py`. `benchmarks/README.md` describes the results.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "benchmarks" / "results"
EXAMPLES = (
    "clutter",
    "g1_locomotion",
    "leap_hand",
    "nut_bolt_assembly",
    "stewart_platform",
    "strandbeest",
)


def _git(*args):
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument(
        "--examples", nargs="+", choices=EXAMPLES, default=EXAMPLES
    )
    parser.add_argument(
        "--solver",
        help="passed to each example as --solver (for example, mujoco)",
    )
    opts = parser.parse_args()

    run = {
        "date": datetime.datetime.now().astimezone().isoformat(),
        "commit": _git("rev-parse", "HEAD"),
        "subject": _git("show", "-s", "--format=%s"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "solver": opts.solver or "drake",
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("drake-warp", "newton", "warp-lang")
        },
        "results": [],
    }
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        timing = Path(tmp) / "timing.json"
        for example in opts.examples:
            for worlds in opts.worlds:
                print(f"{example}, {worlds} worlds", flush=True)
                timing.unlink(missing_ok=True)
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(REPO / "examples" / f"{example}.py"),
                        "--viewer",
                        "null",
                        "--world-count",
                        str(worlds),
                        *(["--solver", opts.solver] if opts.solver else []),
                    ],
                    env={**os.environ, "DRAKE_WARP_TIMING_JSON": str(timing)},
                    capture_output=True,
                    text=True,
                )
                if proc.returncode or not timing.exists():
                    print(proc.stdout + proc.stderr, file=sys.stderr)
                    print(f"  failed (exit {proc.returncode})")
                    failed.append(f"{example} x {worlds}")
                    continue
                record = json.loads(timing.read_text())
                wall = sum(record["physics_seconds"])
                print(
                    f"  {wall:.2f} s,"
                    f" {record['steps'] * worlds / wall:.0f} world-steps/s"
                )
                run["results"].append({"example": example, **record})

    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"-{opts.solver}" if opts.solver else ""
    out = RESULTS / f"{stamp}-{run['commit'][:8]}{tag}.json"
    out.write_text(json.dumps(run, indent=1))
    print(f"wrote {out.relative_to(REPO)}")
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
