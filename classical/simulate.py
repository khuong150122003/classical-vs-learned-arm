"""Run the classical-control experiments and export plots, GIFs and a CSV to results/.

Usage: python -m classical.simulate [--out results] [--no-gifs]
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from classical.controller import (
    ControllerConfig,
    Episode,
    TargetFn,
    circle_target,
    run_episode,
    static_target,
)
from classical.kinematics import elbow_position, fk, ik_analytic, ik_iterative

REACH_Q0 = np.array([-0.5, 1.5])
REACH_TARGET = np.array([0.5, 1.3])
REACH_DURATION = 3.0

OUTSIDE_Q0 = np.array([0.2, 1.0])
OUTSIDE_TARGET = np.array([2.5, 1.0])
OUTSIDE_DURATION = 4.0
DLS_DAMPING = 0.2

CIRCLE_CENTER = np.array([1.0, 0.6])
CIRCLE_RADIUS = 0.4
CIRCLE_OMEGA = 2.0
TRACKING_KP = 5.0

SUMMARY_FIELDS = [
    "experiment",
    "variant",
    "final_error",
    "settle_time_s",
    "max_abs_qdot",
    "stopped",
]


def summarize(experiment: str, variant: str, episode: Episode) -> dict[str, str]:
    settle = episode.settle_time()
    return {
        "experiment": experiment,
        "variant": variant,
        "final_error": f"{episode.final_error:.5f}",
        "settle_time_s": "-" if settle is None else f"{settle:.2f}",
        "max_abs_qdot": f"{np.abs(episode.qdot).max():.2f}",
        "stopped": episode.stop_reason or "",
    }


def save_arm_gif(
    episode: Episode,
    path: Path,
    title: str,
    stride: int = 4,
    fps: int = 25,
    limit: float = 2.8,
) -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.6), dpi=80)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.add_patch(plt.Circle((0, 0), 2.0, fill=False, ls="--", color="0.6", lw=0.8))
    ax.set_title(title, fontsize=9)

    (trail,) = ax.plot([], [], color="tab:blue", lw=1, alpha=0.5)
    (arm,) = ax.plot([], [], "o-", color="tab:gray", lw=3, ms=5, mfc="k")
    (target,) = ax.plot([], [], "x", color="tab:red", ms=10, mew=2)
    clock = ax.text(0.03, 0.95, "", transform=ax.transAxes, fontsize=8, va="top")
    fig.tight_layout()

    frames: list[Image.Image] = []
    indices = list(range(0, len(episode.t), stride))
    if indices[-1] != len(episode.t) - 1:
        indices.append(len(episode.t) - 1)
    for i in indices:
        q = episode.q[i]
        elbow, hand = elbow_position(q), episode.p[i]
        arm.set_data([0.0, elbow[0], hand[0]], [0.0, elbow[1], hand[1]])
        trail.set_data(episode.p[: i + 1, 0], episode.p[: i + 1, 1])
        target.set_data([episode.p_ref[i, 0]], [episode.p_ref[i, 1]])
        clock.set_text(f"t = {episode.t[i]:.2f} s   |e| = {episode.error[i]:.3f}")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB").quantize(colors=64))
    plt.close(fig)

    hold = [frames[-1]] * fps
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:] + hold,
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )


def oscillates(episode: Episode) -> bool:
    """True if the error vector flips direction between consecutive steps."""
    error = episode.p_ref - episode.p
    alignment = np.sum(error[1:] * error[:-1], axis=1)
    return bool(np.any(alignment < -1e-12))


def find_critical_gains(dt: float) -> tuple[float, float]:
    """Smallest gains that make the reach oscillate and go unstable."""
    first_oscillation, first_unstable = float("nan"), float("nan")
    for kp in np.arange(10.0, 300.0, 10.0):
        episode = run_episode(
            REACH_Q0, static_target(REACH_TARGET), ControllerConfig(kp=kp, dt=dt), REACH_DURATION
        )
        if oscillates(episode) and np.isnan(first_oscillation):
            first_oscillation = float(kp)
        if episode.stop_reason and np.isnan(first_unstable):
            first_unstable = float(kp)
            break
    return first_oscillation, first_unstable


def gain_sweep(out: Path, gifs: bool) -> list[dict[str, str]]:
    dt = ControllerConfig().dt
    oscillation_kp, unstable_kp = find_critical_gains(dt)
    print(f"  oscillation starts at kp = {oscillation_kp:g} (kp*dt = {oscillation_kp * dt:.2f})")
    print(f"  unstable from kp = {unstable_kp:g} (kp*dt = {unstable_kp * dt:.2f})")

    gains = [0.5, 5.0, 50.0, 150.0, 250.0]
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for kp in gains:
        episode = run_episode(
            REACH_Q0, static_target(REACH_TARGET), ControllerConfig(kp=kp), REACH_DURATION
        )
        rows.append(summarize("gain_sweep", f"kp={kp:g}", episode))
        label = f"kp = {kp:g}"
        if episode.stop_reason:
            label += f" (stopped at {episode.t[-1]:.2f} s)"
        ax.semilogy(episode.t, np.maximum(episode.error, 1e-12), label=label)
        if gifs:
            save_arm_gif(episode, out / f"gain_sweep_kp{kp:g}.gif", f"P control, kp = {kp:g}")

    ax.set_xlabel("time [s]")
    ax.set_ylabel("|p* - p(q)|  [m]")
    ax.set_title(f"Gain sweep, dt = {dt} s: oscillates for kp*dt > 1, unstable for kp*dt > 2")
    ax.set_ylim(1e-10, 10)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gain_sweep.png", dpi=120)
    plt.close(fig)
    return rows


def singularity(out: Path, gifs: bool) -> list[dict[str, str]]:
    variants = {
        "pseudo-inverse": ControllerConfig(kp=5.0),
        f"DLS lambda={DLS_DAMPING:g}": ControllerConfig(kp=5.0, damping=DLS_DAMPING),
    }
    best_reach = np.linalg.norm(OUTSIDE_TARGET) - 2.0
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for name, config in variants.items():
        episode = run_episode(OUTSIDE_Q0, static_target(OUTSIDE_TARGET), config, OUTSIDE_DURATION)
        rows.append(summarize("outside_workspace", name, episode))
        label = name + (" (watchdog stop)" if episode.stop_reason else "")
        axes[0].plot(episode.t, episode.error, label=label)
        axes[1].plot(episode.t, np.abs(episode.qdot).max(axis=1), label=label)
        axes[2].plot(episode.t, episode.q[:, 1], label=label)
        if gifs:
            slug = "pinv" if config.damping == 0.0 else "dls"
            save_arm_gif(episode, out / f"singularity_{slug}.gif", f"Target outside reach: {name}")

    axes[0].axhline(best_reach, color="k", ls=":", lw=1, label="best possible")
    axes[0].set_ylabel("|p* - p(q)|  [m]")
    axes[1].axhline(ControllerConfig().qdot_max, color="k", ls=":", lw=1, label="qdot_max")
    axes[1].set_ylabel("max |qdot|  [rad/s]")
    axes[2].set_ylabel("theta2  [rad]  (0 = singular)")
    for ax in axes:
        ax.set_xlabel("time [s]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Target {OUTSIDE_TARGET.tolist()} is outside the workspace (|p*| > 2l)")
    fig.tight_layout()
    fig.savefig(out / "singularity.png", dpi=120)
    plt.close(fig)
    return rows


def tracking(out: Path, gifs: bool) -> list[dict[str, str]]:
    target: TargetFn = circle_target(CIRCLE_CENTER, CIRCLE_RADIUS, CIRCLE_OMEGA)
    q0 = ik_analytic(target(0.0)[0])[1]
    duration = 2.0 * 2.0 * np.pi / CIRCLE_OMEGA
    expected_lag = CIRCLE_RADIUS * CIRCLE_OMEGA / np.hypot(TRACKING_KP, CIRCLE_OMEGA)

    rows = []
    fig, (ax_err, ax_xy) = plt.subplots(1, 2, figsize=(11, 4))
    for feedforward in (False, True):
        name = "feedback + feedforward" if feedforward else "feedback only"
        config = ControllerConfig(kp=TRACKING_KP, feedforward=feedforward)
        episode = run_episode(q0, target, config, duration)
        rows.append(summarize("circle_tracking", name, episode))
        ax_err.plot(episode.t, episode.error, label=name)
        ax_xy.plot(episode.p[:, 0], episode.p[:, 1], label=name)
        if gifs and feedforward:
            save_arm_gif(episode, out / "tracking_feedforward.gif", f"Circle tracking, {name}")
        if gifs and not feedforward:
            save_arm_gif(episode, out / "tracking_feedback_only.gif", f"Circle tracking, {name}")

    ax_err.axhline(
        expected_lag, color="k", ls=":", lw=1, label="theory: r*omega / sqrt(kp^2 + omega^2)"
    )
    ax_err.set_xlabel("time [s]")
    ax_err.set_ylabel("|p* - p(q)|  [m]")
    ax_err.set_title(f"Tracking error, kp = {TRACKING_KP:g}")
    ax_err.legend(fontsize=8)
    ax_err.grid(alpha=0.3)

    reference = np.array([target(t)[0] for t in np.linspace(0, duration, 400)])
    ax_xy.plot(reference[:, 0], reference[:, 1], "k--", lw=1, label="reference")
    ax_xy.set_aspect("equal")
    ax_xy.set_title("End-effector path")
    ax_xy.legend(fontsize=8)
    ax_xy.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "tracking.png", dpi=120)
    plt.close(fig)
    return rows


def ik_comparison(out: Path) -> None:
    targets = [np.array(p) for p in ([1.2, 0.8], [0.0, 1.5], [-1.0, 0.3], [0.5, -1.4], [1.9, 0.1])]
    guesses = [np.array([0.3, 0.3]), np.array([0.3, -0.3])]
    with open(out / "ik_comparison.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "target_x",
                "target_y",
                "elbow_up_q",
                "elbow_down_q",
                "initial_guess",
                "iterative_q",
                "iterations",
                "iterative_error",
                "matches",
            ]
        )
        for p in targets:
            up, down = ik_analytic(p)
            assert np.allclose(fk(up), p) and np.allclose(fk(down), p)
            for guess in guesses:
                result = ik_iterative(p, guess)
                distances = [np.linalg.norm(result.q - up), np.linalg.norm(result.q - down)]
                writer.writerow(
                    [
                        f"{p[0]:.2f}",
                        f"{p[1]:.2f}",
                        np.round(up, 4).tolist(),
                        np.round(down, 4).tolist(),
                        guess.tolist(),
                        np.round(result.q, 4).tolist(),
                        result.iterations,
                        f"{result.error:.1e}",
                        "elbow_up" if distances[0] < distances[1] else "elbow_down",
                    ]
                )


def write_summary(rows: list[dict[str, str]], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict[str, str]]) -> None:
    widths = {k: max(len(k), *(len(r[k]) for r in rows)) for k in SUMMARY_FIELDS}
    print("  ".join(k.ljust(widths[k]) for k in SUMMARY_FIELDS))
    for row in rows:
        print("  ".join(row[k].ljust(widths[k]) for k in SUMMARY_FIELDS))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--no-gifs", action="store_true")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    gifs = not args.no_gifs

    start = time.perf_counter()
    rows: list[dict[str, str]] = []
    print("[1/4] gain sweep")
    rows += gain_sweep(args.out, gifs)
    print("[2/4] target outside the workspace")
    rows += singularity(args.out, gifs)
    print("[3/4] circle tracking")
    rows += tracking(args.out, gifs)
    print("[4/4] IK comparison")
    ik_comparison(args.out)

    write_summary(rows, args.out / "classical_summary.csv")
    print()
    print_table(rows)
    print(f"\nDone in {time.perf_counter() - start:.1f} s, outputs in {args.out}/")


if __name__ == "__main__":
    main()
