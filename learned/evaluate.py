"""Offline evaluation of the trained MLP policies on held-out episodes.

Usage: python -m learned.evaluate [--checkpoints checkpoints] [--out results]

Reports MSE per joint in the dataset's units for the action at time t, compared with two baselines
that need no learning, plus the error of each step of the predicted chunk.
"""

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray

from learned.dataset import (
    WINDOWS,
    EpisodeArrays,
    WindowDataset,
    load_episode_arrays,
    make_delta_timestamps,
)
from learned.train import load_policy

WINDOW_LABELS = {
    "single": "a) current state -> 1 action",
    "history": "b) 3-step state history -> 1 action",
    "chunk": "c) current state -> 4-action chunk",
}


def predict(checkpoint: dict[str, Any], arrays: EpisodeArrays) -> tuple[NDArray, NDArray, NDArray]:
    """Return predictions, targets (both unnormalized, shape N x H x D) and the padding mask."""
    model, normalizer = load_policy(checkpoint)
    delta_timestamps = make_delta_timestamps(checkpoint["config"]["window"], checkpoint["fps"])
    dataset = WindowDataset(arrays, delta_timestamps, checkpoint["fps"], normalizer)
    obs = torch.stack([dataset[i]["obs"] for i in range(len(dataset))])
    with torch.no_grad():
        prediction = model(obs).numpy()
    windows = [dataset.window(i) for i in range(len(dataset))]
    target = np.stack([w["action"] for w in windows])
    is_pad = np.stack([w["action_is_pad"] for w in windows])
    return normalizer.unnormalize_action(prediction), normalizer.unnormalize_action(target), is_pad


def mse_per_joint(prediction: NDArray, target: NDArray) -> NDArray:
    return np.mean((prediction - target) ** 2, axis=0)


def evaluate_checkpoints(
    checkpoints: dict[str, dict[str, Any]], arrays: EpisodeArrays
) -> tuple[list[dict[str, Any]], dict[str, NDArray]]:
    rows: list[dict[str, Any]] = []
    predictions: dict[str, NDArray] = {}
    val_episodes = next(iter(checkpoints.values()))["val_episodes"]
    val = arrays.select(val_episodes)
    train = arrays.select(next(iter(checkpoints.values()))["train_episodes"])

    rows.append(
        {"model": "baseline: action = current state", **_row(mse_per_joint(val.state, val.action))}
    )
    mean_action = np.broadcast_to(train.action.mean(axis=0), val.action.shape)
    rows.append(
        {"model": "baseline: mean training action", **_row(mse_per_joint(mean_action, val.action))}
    )

    for window, checkpoint in checkpoints.items():
        if checkpoint["val_episodes"] != val_episodes:
            raise ValueError("all checkpoints must share the same validation episodes")
        prediction, target, _ = predict(checkpoint, val)
        predictions[window] = prediction
        rows.append(
            {
                "model": f"MLP {WINDOW_LABELS[window]}",
                **_row(mse_per_joint(prediction[:, 0], target[:, 0])),
            }
        )
    return rows, predictions


def chunk_horizon_rows(checkpoint: dict[str, Any], arrays: EpisodeArrays) -> list[dict[str, Any]]:
    """MSE of each step of the chunk, against holding the current state for the whole chunk."""
    val = arrays.select(checkpoint["val_episodes"])
    prediction, target, is_pad = predict(checkpoint, val)
    offsets = make_delta_timestamps("chunk", checkpoint["fps"])["action"]
    rows = []
    for step, offset in enumerate(offsets):
        valid = ~is_pad[:, step]
        model_mse = np.mean((prediction[valid, step] - target[valid, step]) ** 2)
        hold_mse = np.mean((val.state[valid] - target[valid, step]) ** 2)
        rows.append(
            {
                "offset_s": f"{offset:.2f}",
                "mlp_chunk_mse": f"{model_mse:.2f}",
                "hold_current_state_mse": f"{hold_mse:.2f}",
            }
        )
    return rows


def _row(per_joint: NDArray) -> dict[str, Any]:
    return {"per_joint": per_joint, "overall": float(per_joint.mean())}


def write_results(rows: list[dict[str, Any]], joint_names: list[str], out: Path) -> list[list[str]]:
    header = ["model", *joint_names, "overall MSE", "overall RMSE"]
    table = [header]
    for row in rows:
        table.append(
            [
                row["model"],
                *[f"{v:.2f}" for v in row["per_joint"]],
                f"{row['overall']:.2f}",
                f"{np.sqrt(row['overall']):.2f}",
            ]
        )
    with open(out / "learned_results.csv", "w", newline="") as f:
        csv.writer(f).writerows(table)
    lines = [
        "| " + " | ".join(table[0]) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(header) - 1)) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in table[1:]]
    (out / "learned_results.md").write_text("\n".join(lines) + "\n")
    return table


def print_table(table: list[list[str]]) -> None:
    widths = [max(len(r[i]) for r in table) for i in range(len(table[0]))]
    for r in table:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)))


def plot_val_episode(
    arrays: EpisodeArrays,
    predictions: dict[str, NDArray],
    episode: int,
    joint_names: list[str],
    fps: int,
    path: Path,
) -> None:
    val_episodes = sorted(arrays.bounds)
    val = arrays.select(val_episodes)
    start, end = val.bounds[episode]
    t = np.arange(end - start) / fps
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharex=True)
    for j, (ax, name) in enumerate(zip(axes.flat, joint_names, strict=False)):
        ax.plot(t, val.action[start:end, j], color="k", lw=2, label="ground-truth action")
        ax.plot(t, val.state[start:end, j], color="0.6", lw=1, ls=":", label="observation.state")
        for window, prediction in predictions.items():
            ax.plot(t, prediction[start:end, 0, j], lw=1, label=f"MLP {window}")
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=8)
    fig.suptitle(f"Validation episode {episode}: predicted action at t vs ground truth")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_training_curves(checkpoints: dict[str, dict[str, Any]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for window, checkpoint in checkpoints.items():
        history = checkpoint["history"]
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        (line,) = ax.plot(epochs, history["train_loss"], ls="--", lw=1)
        ax.plot(epochs, history["val_loss"], color=line.get_color(), label=WINDOW_LABELS[window])
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MSE on normalized actions")
    ax.set_title("Training (dashed) and validation (solid) loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    checkpoints = {
        window: torch.load(args.checkpoints / f"mlp_{window}.pt", weights_only=False)
        for window in WINDOWS
        if (args.checkpoints / f"mlp_{window}.pt").exists()
    }
    if not checkpoints:
        raise SystemExit(f"No checkpoints in {args.checkpoints}, run learned.train first.")

    first = next(iter(checkpoints.values()))
    used = sorted(first["train_episodes"] + first["val_episodes"])
    arrays, meta = load_episode_arrays(first["config"]["repo_id"], used)
    joint_names = [n.removesuffix(".pos") for n in meta.features["action"]["names"]]

    print(f"Validation episodes: {first['val_episodes']}")
    rows, predictions = evaluate_checkpoints(checkpoints, arrays)
    print("\nMSE of the action at time t on validation episodes (dataset units):")
    print_table(write_results(rows, joint_names, args.out))

    if "chunk" in checkpoints:
        horizon = chunk_horizon_rows(checkpoints["chunk"], arrays)
        with open(args.out / "learned_chunk_horizon.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(horizon[0]))
            writer.writeheader()
            writer.writerows(horizon)
        print("\nChunk: MSE per predicted step (averaged over joints):")
        print_table([list(horizon[0])] + [list(r.values()) for r in horizon])

    plot_val_episode(
        arrays.select(first["val_episodes"]),
        predictions,
        first["val_episodes"][0],
        joint_names,
        meta.fps,
        args.out / "learned_val_episode.png",
    )
    plot_training_curves(checkpoints, args.out / "learned_training_curves.png")
    print(f"\nPlots and tables written to {args.out}/")


if __name__ == "__main__":
    main()
