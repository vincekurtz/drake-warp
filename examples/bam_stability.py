"""Measure motor stability on a linear, unloaded DrakeWarp hinge.

    uv run --extra examples examples/bam_stability.py
    uv run --extra examples examples/bam_stability.py --time-constant-ms 1

For inertia J, motor effort z and response time T, the shared model is
q̇ = v, J v̇ = z, T ż = −kp q − kd v − z. T = 0 gives an algebraic drive.
Disable saturation, gravity and gearbox friction to isolate integration.
One solver step on each basis state gives the entire linear update matrix.
Its spectral radius measures asymptotic growth without simulating overflow.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import newton
import numpy as np
import warp as wp
from scipy.linalg import expm

from drake_warp import BamActuator, DrakeParams, SolverDrake

MODES = ("implicit", "explicit")


def continuous(J, kp, kd, T):
    """Continuous-time generator on [q, v] or [q, v, z] in SI units."""
    if T == 0:
        return np.array([[0.0, 1.0], [-kp / J, -kd / J]])
    return np.array(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 1 / J], [-kp / T, -kd / T, -1 / T]]
    )


def transitions(cases, kd, T, steps, device):
    """Measure both methods in one batch, one world per matrix column.

    The explicit motor applies z_n and, for T > 0, advances it by forward
    Euler. Both modes use DrakeWarp's semi-implicit position update.
    """
    size = 3 if T else 2
    builder = newton.ModelBuilder()
    actuators = []
    basis = np.eye(size)
    for (J, kp), mode in product(cases, MODES):
        implicit = mode == "implicit"
        world = newton.ModelBuilder()
        body = world.add_link(mass=1.0, inertia=wp.diag(wp.vec3(J, J, J)))
        joint = world.add_joint_revolute(
            parent=-1,
            child=body,
            axis=wp.vec3(1.0, 0.0, 0.0),
            actuator_mode=newton.JointTargetMode.POSITION,
            target_ke=kp if implicit else 0.0,
            target_kd=kd if implicit else 0.0,
            armature=0.0,
        )
        world.add_articulation([joint])
        for state in basis:
            world.joint_q[0], world.joint_qd[0] = state[:2]
            builder.add_world(world)
            actuators.append(
                BamActuator(
                    dof=len(actuators), time_constant=T if implicit else 0.0
                )
            )
    m = builder.finalize(device=device)
    solver = SolverDrake(
        m, config=DrakeParams(bam=tuple(actuators), max_rigid_contacts=1)
    )
    control = m.control()
    start, end = m.state(), m.state()
    # [case, mode, basis column]. Zero effort bias on implicit rows.
    effort = np.zeros((len(cases), 2, size), dtype=np.float32)
    for i, (_, kp) in enumerate(cases):
        effort[i, 1] = [0.0, 0.0, 1.0] if T else [-kp, -kd]
    control.joint_act.assign(effort.ravel())
    for h in steps:
        solver.reset_runtime_state()
        if T:
            solver.bam_motor_state.assign(
                np.tile(basis[:, 2], 2 * len(cases)).astype(np.float32)
            )
        solver.step(start, end, control, None, float(h))
        if np.any(solver.last_solve_result.ls_status.numpy()):
            raise RuntimeError(f"Solver did not converge at h={h} s")
        rows = [end.joint_q.numpy(), end.joint_qd.numpy()]
        if T:
            z = solver.bam_motor_state.numpy().copy().reshape(effort.shape)
            for i, (_, kp) in enumerate(cases):
                z[i, 1] = [-kp * h / T, -kd * h / T, 1.0 - h / T]
            rows.append(z.ravel())
        yield (
            h,
            np.stack(rows, axis=1)
            .astype(float)
            .reshape(len(cases), 2, size, size)
            .swapaxes(-1, -2),
        )


def check_step(A, h, mode, B):
    """Compare the measured update with the float64 discrete equations."""
    identity = np.eye(len(A))
    if mode == "implicit":
        expected = np.linalg.solve(identity - h * A, identity)
    else:
        expected = identity + h * A
        # Only q uses the new velocity in explicit motor mode.
        expected[0] = identity[0] + h * expected[1]
    np.testing.assert_allclose(B, expected, rtol=2e-5, atol=2e-6)


def sweep(cases, kd, T, steps, device, check=False):
    """Compare free decay from q=0.1 rad and v=z=0 over one second.

    The float64 matrix exponential gives the exact continuous solution at
    each sample. Skip error accumulation for growing modes.
    """
    for h, matrices in transitions(cases, kd, T, steps, device):
        for (J, kp), pair in zip(cases, matrices, strict=True):
            A = continuous(J, kp, kd, T)
            exact = expm(h * A)
            for mode, B in zip(MODES, pair, strict=True):
                if check:
                    check_step(A, h, mode, B)
                rho = max(abs(np.linalg.eigvals(B)))
                rmse = np.nan
                if rho <= 1:
                    x = np.zeros(len(A))
                    x[0] = 0.1
                    reference = x.copy()
                    errors = []
                    for _ in range(max(1, round(1 / h))):
                        x = B @ x
                        reference = exact @ reference
                        errors.append(x[0] - reference[0])
                    rmse = np.mean(np.square(errors)) ** 0.5
                yield J, kp, kd, T, h, mode, rho, rmse


def report(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    with (output / "stability.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "inertia_kg_m2",
                "kp_Nm_rad",
                "kd_Nms_rad",
                "T_s",
                "h_s",
                "mode",
                "spectral_radius",
                "angle_rmse_rad",
            )
        )
        writer.writerows(rows)
    inertias = sorted({r[0] for r in rows})
    gains = sorted({r[1] for r in rows})
    steps = sorted({r[4] for r in rows})
    fig, axes = plt.subplots(
        len(inertias),
        2,
        squeeze=False,
        figsize=(10, 2.6 * len(inertias) + 1),
        layout="constrained",
    )
    data = {(J, kp, h, mode): rho for J, kp, _, _, h, mode, rho, _ in rows}
    for J, axis in zip(inertias, axes, strict=True):
        print(f"J = {J:g} kg·m²     spectral radius by step [ms]")
        print("Motor         kp", *(f"{h * 1000:8g}" for h in steps))
        for mode, ax in zip(MODES, axis, strict=True):
            values = np.array(
                [[data[J, kp, h, mode] for h in steps] for kp in gains]
            )
            ax.imshow(
                np.log2(np.maximum(values, 1e-10)),
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                aspect="auto",
            )
            for i, kp in enumerate(gains):
                print(f"{mode:10} {kp:5g}", *(f"{v:8.3f}" for v in values[i]))
                for j, v in enumerate(values[i]):
                    ax.text(
                        j,
                        i,
                        f"{v:.2f}",
                        ha="center",
                        va="center",
                        color="white" if v < 0.65 or v > 1.6 else "black",
                    )
            ax.set_xticks(range(len(steps)), [f"{h * 1000:g}" for h in steps])
            ax.set_yticks(range(len(gains)), [f"{k:g}" for k in gains])
            ax.set(
                xlabel="Step [ms]",
                ylabel="Stiffness [N·m/rad]",
                title=f"{mode.capitalize()}    J = {J:g} kg·m²",
            )
    fig.suptitle(
        "Spectral radius    ·    below 1 decays, above 1 grows"
        f"    ·    T = {rows[0][3] * 1000:g} ms"
    )
    fig.savefig(output / "stability.png", dpi=160)
    plt.close(fig)
    print(f"Results in {output}/stability.csv and stability.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--test",
        action="store_true",
        help="Check each measured matrix against the discrete equations",
    )
    parser.add_argument("--output", type=Path, default=Path("output/bam"))
    parser.add_argument(
        "--inertia",
        type=float,
        nargs="+",
        default=[0.0018, 0.003, 0.01],
        help="Total inertia [kg·m²]",
    )
    parser.add_argument(
        "--stiffness",
        type=float,
        nargs="+",
        default=[0.55, 5.0, 20.0, 40.0],
        help="Position gain [N·m/rad]",
    )
    parser.add_argument(
        "--damping", type=float, default=0.048, help="Velocity gain [N·m·s/rad]"
    )
    parser.add_argument("--time-constant-ms", type=float, default=0.0)
    parser.add_argument(
        "--dt-ms", type=float, nargs="+", default=[1, 2, 5, 10, 20, 40, 80]
    )
    args = parser.parse_args()
    if not all(
        np.isfinite(x) and x > 0
        for x in [*args.dt_ms, *args.inertia, *args.stiffness, args.damping]
    ):
        parser.error(
            "Timesteps, gains and inertias must be finite and positive"
        )
    T = args.time_constant_ms * 0.001
    if not np.isfinite(T) or T < 0 or T * max(args.stiffness) >= args.damping:
        parser.error("Use T ≥ 0 and T kp < kd for a stable continuous motor")
    cases = list(product(args.inertia, args.stiffness))
    rows = list(
        sweep(
            cases,
            args.damping,
            T,
            np.array(args.dt_ms) * 0.001,
            args.device,
            args.test,
        )
    )
    report(rows, args.output)
