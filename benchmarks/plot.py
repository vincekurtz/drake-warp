"""Plot the runs that `benchmarks/run.py` saved.

Run with:
    uv run benchmarks/plot.py [RUN.json ...] [--last N] [--output plot.png]

With no files, plots the latest `--last` runs (default 1) in
`benchmarks/results/`, and prints the same numbers as a table.
`benchmarks/README.md` describes the plot.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatter

RESULTS = Path(__file__).resolve().parent / "results"

# Categorical colors in fixed order, one per run, each with its own marker.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
COLORS += ("#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")

# Axis label and key of each row, top to bottom.
ROWS = (
    ("wall time [s]\n(total physics time)", "wall"),
    ("real-time rate\n(h / step wall time)", "realtime"),
    ("throughput [world-steps/s]\n(worlds × steps / wall)", "throughput"),
)
PERCENTILES = (5.0, 50.0, 95.0)


class _PlainLogFormatter(LogFormatter):
    """Label the ticks `LogFormatter` would, as plain numbers.

    Minor ticks are labeled only on axes spanning less than a decade.
    """

    def __init__(self):
        super().__init__(minor_thresholds=(1, 0.4))

    def __call__(self, x, pos=None):
        return f"{x:g}" if super().__call__(x, pos) else ""


def _label(run):
    dirty = "+" if run["dirty"] else ""
    device = {r["device"] for r in run["results"]}
    solver = run.get("solver", "drake")
    return (
        f"[{solver}] {run['commit'][:8]}{dirty} {run['subject'][:40]}"
        f"\n({run['date'][:16]}, {', '.join(sorted(device))})"
    )


def _series(run):
    """Map example -> {worlds: {"realtime": per-frame samples, "wall",
    "throughput": totals}}.

    A frame's real-time rate is its simulated time over its physics wall
    time, which equals h over the wall time of one of its steps.
    """
    out = {}
    for r in run["results"]:
        n = r["world_count"]
        frame = np.asarray(r["physics_seconds"])  # [s] per timed frame
        wall = frame.sum()
        out.setdefault(r["example"], {})[n] = {
            "realtime": r["sim_seconds"] / r["frames"] / frame,
            "wall": wall,
            "throughput": n * r["steps"] / wall,
        }
    return out


def _print_table(runs, series, examples):
    for i, run in enumerate(runs):
        print(f"[{i}] {_label(run)}")
    for example in examples:
        print(f"\n{example}")
        print(
            f"  run {'worlds':>6}  {'real-time rate [5%, 95%]':>26}"
            f"  {'wall [s]':>9}  {'world-steps/s':>13}"
        )
        for i, s in enumerate(series):
            for n, q in sorted(s.get(example, {}).items()):
                lo, mid, hi = np.percentile(q["realtime"], PERCENTILES)
                rate = f"{mid:.3g} [{lo:.3g}, {hi:.3g}]"
                print(
                    f"  [{i}] {n:>6}  {rate:>26}  {q['wall']:>9.3f}"
                    f"  {q['throughput']:>13.0f}"
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--last", type=int, default=1)
    parser.add_argument("--output", type=Path, help="save instead of showing")
    opts = parser.parse_args()

    paths = opts.runs or sorted(RESULTS.glob("*.json"))[-opts.last :]
    if not paths:
        raise SystemExit(f"no runs in {RESULTS}; run benchmarks/run.py")
    if len(paths) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} runs")
    runs = [json.loads(p.read_text()) for p in paths]
    series = [_series(run) for run in runs]
    examples = sorted({e for s in series for e in s})
    _print_table(runs, series, examples)

    fig, axes = plt.subplots(
        len(ROWS),
        len(examples),
        figsize=(3.2 * len(examples), 2.8 * len(ROWS) + 0.4 * len(runs)),
        squeeze=False,
        constrained_layout=True,
    )
    handles = {}  # run index -> a legend handle
    for c, example in enumerate(examples):
        for i, s in enumerate(series):
            if example not in s:
                continue
            worlds = sorted(s[example])
            # Spread the runs slightly along x so their bars do not overlap.
            x = np.array(worlds) * 2.0 ** (0.06 * (i - (len(runs) - 1) / 2))
            style = {
                "color": COLORS[i],
                "marker": MARKERS[i],
                "markersize": 6,
                "linewidth": 2,
            }
            q = [s[example][n] for n in worlds]
            for row, (_, key) in enumerate(ROWS):
                ax = axes[row, c]
                if key != "realtime":
                    ax.plot(x, [p[key] for p in q], **style)
                    continue
                lo, mid, hi = np.array(
                    [np.percentile(p[key], PERCENTILES) for p in q]
                ).T
                handles[i] = ax.errorbar(
                    x,
                    mid,
                    yerr=(mid - lo, hi - mid),
                    elinewidth=1.5,
                    capsize=3,
                    **style,
                )
        axes[0, c].set_title(example, fontsize=11)
        axes[-1, c].set_xlabel("worlds")
    for row, (name, _) in enumerate(ROWS):
        axes[row, 0].set_ylabel(name)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.xaxis.set_major_formatter("{x:g}")
        ax.yaxis.set_major_formatter(_PlainLogFormatter())
        ax.yaxis.set_minor_formatter(_PlainLogFormatter())
        ax.grid(True, which="both", color="#e6e6e6", linewidth=0.6)
        ax.tick_params(labelsize=8, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(
        [handles[i] for i in sorted(handles)],
        [_label(runs[i]) for i in sorted(handles)],
        loc="outside lower center",
        frameon=False,
    )
    if opts.output:
        fig.savefig(opts.output, dpi=150)
        print(f"\nwrote {opts.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
