"""Replay a physical Dynamixel XL330 pendulum recording with DrakeWarp.

    uv run --extra examples examples/bam_pendulum.py --trajectory steps

The two worlds use the same voltage law, armature and M6 gearbox. One
evaluates motor effort at the input state and the other solves it implicitly.
The encoder trajectory is used only for initialization and error measurement.
All angles are in radians, times in seconds, and torques in N·m.
"""

import argparse
import json
import zipfile
from pathlib import Path

import newton
import numpy as np
import warp as wp
from asset_cache import fetch

from drake_warp import BamActuator, DrakeParams, SolverDrake

# BAM's physical XL330 data and matching fit. All selected runs use the
# same 40 g tip mass, 17 cm arm, firmware gain 200 and continuous power.
RAW = "https://huggingface.co/buckets/Gregwar/bam_data/resolve/xl330_raw.zip"
FIT = (
    "https://raw.githubusercontent.com/Rhoban/bam/"
    "a3d02daa3d97c0af5736bc9f47b3209537db7141/bam/params/xl330/m6.json"
)
LOGS = {
    "steps": "15h34m33",
    "sin_sin": "15h33m52",
    "up_and_down": "15h34m08",
    "half_sine": "15h34m26",
    "sin_time_square": "15h34m15",
}
MODES = ("implicit", "explicit")


def recording(cache, trajectory):
    archive = fetch(
        RAW + "?download=true",
        cache / "xl330_raw.zip",
        "d308d126585235264cd4045b4702e35992fe36a9bb6b4a280987ba6ae5f09546",
    )
    params = fetch(
        FIT,
        cache / "m6.json",
        "ec14fa0571495ffd086e52167b5f6732debdc6d28d4f294d1100798bdafa6e1c",
    )
    with zipfile.ZipFile(archive) as z:
        log = json.loads(
            z.read(f"data_raw_2/2026-07-20_{LOGS[trajectory]}.json")
        )
    return log, json.loads(params.read_text())


def _rig(log, fit, device, modes):
    """A uniform rod and point load represented by a single rigid link."""
    m, arm, L = log["mass"], log["arm-mass"], log["length"]
    length_com = L * (m + arm / 2) / (m + arm)
    inertia = (m + arm / 3) * L**2 - (m + arm) * length_com**2
    world = newton.ModelBuilder(gravity=(0.0, 0.0, -9.80665))
    body = world.add_link(
        mass=m + arm,
        com=wp.vec3(0.0, 0.0, -length_com),
        inertia=wp.diag(wp.vec3(inertia, inertia, inertia)),
    )
    joint = world.add_joint_revolute(
        parent=-1,
        child=body,
        axis=wp.vec3(1.0, 0.0, 0.0),
        armature=fit["armature"],
        actuator_mode=newton.JointTargetMode.POSITION,
    )
    world.add_articulation([joint])
    start = log["entries"][0]
    # q_offset is the rig zero error. Only gravity sees the physical angle.
    world.joint_q[0] = start["position"] + fit["q_offset"]
    world.joint_qd[0] = start["speed"]
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, -9.80665))
    builder.replicate(world, len(modes))
    model = builder.finalize(device=device)
    model.joint_target_kd.assign(
        np.array(
            [
                fit["kt"] ** 2 / fit["R"] if mode == "implicit" else 0.0
                for mode in modes
            ],
            np.float32,
        )
    )
    bam = tuple(
        BamActuator(
            dof=i,
            kv=fit["friction_viscous"],
            kc=fit["friction_base"],
            kcs=fit["friction_stribeck"],
            velocity_scale=fit["dtheta_stribeck"],
            alpha=fit["alpha"],
            km=fit["load_friction_motor"],
            ke=fit["load_friction_external"],
            kms=fit["load_friction_motor_stribeck"],
            kes=fit["load_friction_external_stribeck"],
            kmq=fit["load_friction_motor_quad"],
            keq=fit["load_friction_external_quad"],
        )
        for i in range(len(modes))
    )
    solver = SolverDrake(
        model, config=DrakeParams(bam=bam, max_rigid_contacts=1)
    )
    return model, solver


def replay(log, fit, device, steps, modes=MODES):
    """Return encoder predictions interpolated to the raw sample times."""
    model, solver = _rig(log, fit, device, modes)
    control = model.control()
    t, goal, measured = np.array(
        [
            (e["timestamp"], e["goal_position"], e["position"])
            for e in log["entries"]
        ]
    ).T
    t -= t[0]
    # XL330 firmware converts position error to PWM using encoder counts.
    duty_gain = log["kp"] * 4096 / (2 * np.pi * 256 * 885)
    stall = fit["kt"] * log["vin"] / fit["R"]
    damping = fit["kt"] ** 2 / fit["R"]
    offset = fit["q_offset"]
    predictions = {}
    gain = np.zeros(len(modes), dtype=np.float32)
    feedforward = np.zeros_like(gain)
    for h in steps:
        state = model.state()
        solver.reset_runtime_state()
        times = np.arange(int(np.ceil(t[-1] / h)) + 1) * h
        # Use the same delayed continuous input for every discretization.
        targets = np.interp(times[:-1] - fit["command_delay"], t, goal)
        angles = np.empty((len(times), len(modes)))
        angles[0] = measured[0]
        errors = 0
        for k, target in enumerate(targets):
            duty = duty_gain * (target - angles[k])
            # Freeze the PWM branch. In saturation only back-EMF depends
            # on velocity. The explicit world gets a pure feedforward effort.
            gain.fill(0)
            feedforward.fill(0)
            for i, mode in enumerate(modes):
                if mode == "explicit":
                    v = state.joint_qd.numpy()[i]
                    feedforward[i] = (
                        stall * np.clip(duty[i], -1.0, 1.0) - damping * v
                    )
                elif abs(duty[i]) >= 1:
                    feedforward[i] = stall * np.sign(duty[i])
                else:
                    gain[i] = stall * duty_gain
            model.joint_target_ke.assign(gain)
            control.joint_target_q.fill_(float(target + offset))
            control.joint_act.assign(feedforward)
            solver.step(state, state, control, None, float(h))
            errors += np.count_nonzero(
                solver.last_solve_result.ls_status.numpy()
            )
            angles[k + 1] = state.joint_q.numpy() - offset
        if errors or not np.isfinite(angles).all():
            raise RuntimeError(
                f"Invalid rollout at h={h} s ({errors} solver failures)"
            )
        for mode, angle in zip(modes, angles.T, strict=True):
            predictions[h, mode] = np.interp(t, times, angle)
    return t, goal, measured, predictions


def report(result, output, trajectory, modes):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t, goal, measured, predictions = result
    output.mkdir(parents=True, exist_ok=True)
    series = {"time_s": t, "goal_rad": goal, "encoder_rad": measured}
    fig, axes = plt.subplots(
        len(modes),
        1,
        figsize=(11, 3.5 * len(modes)),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    print("Motor       h [ms]    Encoder RMSE [rad]    Max error [rad]")
    for mode, ax in zip(modes, axes[:, 0], strict=True):
        ax.plot(t, goal, "--", color="0.55", label="Command")
        ax.plot(t, measured, color="black", lw=2, label="Encoder")
        for (h, name), angle in predictions.items():
            if name != mode:
                continue
            error = angle - measured
            print(
                f"{mode:10s} {h * 1000:7g} {np.mean(error**2) ** 0.5:21.5f}"
                f" {np.max(abs(error)):18.5f}"
            )
            series[f"{mode}_{h * 1000:g}ms_rad"] = angle
            ax.plot(t, angle, label=f"{h * 1000:g} ms", lw=1.2)
        ax.set_title(f"XL330  /  {trajectory}  /  {mode} motor", loc="left")
        ax.set_ylabel("Angle [rad]")
        ax.grid(alpha=0.2)
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    ax.set_xlabel("Time [s]")
    base = output / f"xl330_{trajectory}"
    fig.savefig(base.with_suffix(".png"), dpi=160)
    plt.close(fig)
    np.savetxt(
        base.with_suffix(".csv"),
        np.column_stack(list(series.values())),
        delimiter=",",
        header=",".join(series),
        comments="",
    )
    print(f"Saved {base}.png and {base}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--trajectory", choices=LOGS, default="steps")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument(
        "--dt-ms", nargs="+", type=float, default=[5, 10, 20, 40, 80, 120]
    )
    parser.add_argument(
        "--cache", type=Path, default=Path.home() / ".cache/drake_warp/xl330"
    )
    parser.add_argument("--output", type=Path, default=Path("output/bam"))
    args = parser.parse_args()
    if not all(np.isfinite(x) and x > 0 for x in args.dt_ms):
        parser.error("dt-ms must be positive and finite")
    modes = MODES if args.mode == "both" else (args.mode,)
    log, fit = recording(args.cache, args.trajectory)
    result = replay(log, fit, args.device, np.array(args.dt_ms) * 0.001, modes)
    report(result, args.output, args.trajectory, modes)
