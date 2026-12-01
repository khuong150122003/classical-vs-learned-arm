"""Explore the SO-101 pick-and-place dataset: metadata, trajectories, action stats, camera frames.

Usage: python -m data.explore_dataset [--episodes 10] [--backend auto|streaming|standard]
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

REPO_ID = "lerobot/svla_so101_pickplace"
STATE_KEY = "observation.state"
ACTION_KEY = "action"
FRAME_FRACTIONS = (0.0, 0.33, 0.66, 1.0)


@dataclass
class EpisodeData:
    index: int
    timestamp: NDArray[np.float32]
    state: NDArray[np.float32]
    action: NDArray[np.float32]


@dataclass
class Subset:
    backend: str
    episodes: list[EpisodeData]
    frames: dict[tuple[str, int], NDArray[np.uint8]] = field(default_factory=dict)


def load_metadata(repo_id: str = REPO_ID) -> Any:
    from lerobot.datasets import LeRobotDatasetMetadata

    return LeRobotDatasetMetadata(repo_id)


def metadata_summary(meta: Any) -> dict[str, Any]:
    features = {
        key: {
            "dtype": value["dtype"],
            "shape": list(value["shape"]),
            "names": value.get("names") if value["dtype"] != "video" else None,
        }
        for key, value in meta.features.items()
    }
    lengths = np.asarray(meta.episodes["length"])
    return {
        "repo_id": meta.repo_id,
        "robot_type": meta.robot_type,
        "codebase_version": meta.info.codebase_version,
        "total_episodes": meta.total_episodes,
        "total_frames": meta.total_frames,
        "fps": meta.fps,
        "episode_length_frames": {
            "min": int(lengths.min()),
            "mean": round(float(lengths.mean()), 1),
            "max": int(lengths.max()),
        },
        "camera_keys": list(meta.camera_keys),
        "tasks": list(meta.tasks.index),
        "features": features,
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(f"Dataset        {summary['repo_id']}  (format {summary['codebase_version']})")
    print(f"Robot          {summary['robot_type']}")
    print(f"Episodes       {summary['total_episodes']}")
    print(f"Frames         {summary['total_frames']}")
    print(f"FPS            {summary['fps']}")
    lengths = summary["episode_length_frames"]
    low, mean, high = lengths["min"], lengths["mean"], lengths["max"]
    print(f"Episode length {low} / {mean} / {high} frames (min/mean/max)")
    print(f"Cameras        {', '.join(summary['camera_keys'])}")
    print(f"Tasks          {summary['tasks']}")
    print("Features")
    for key, value in summary["features"].items():
        names = f"  {value['names']}" if value["names"] else ""
        print(f"  {key:<26} {value['dtype']:<8} {str(value['shape']):<15}{names}")


def frame_positions(length: int, fractions: tuple[float, ...] = FRAME_FRACTIONS) -> list[int]:
    return [min(int(round(f * (length - 1))), length - 1) for f in fractions]


def to_uint8_image(tensor: Any) -> NDArray[np.uint8]:
    array = np.asarray(tensor, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] in (1, 3):
        array = np.transpose(array, (1, 2, 0))
    if array.max() <= 1.0:
        array = array * 255.0
    return np.clip(array, 0, 255).astype(np.uint8)


def split_by_episode(
    episode_index: NDArray[np.int64],
    timestamp: NDArray[np.float32],
    state: NDArray[np.float32],
    action: NDArray[np.float32],
) -> list[EpisodeData]:
    episodes = []
    for index in np.unique(episode_index):
        mask = episode_index == index
        order = np.argsort(timestamp[mask])
        episodes.append(
            EpisodeData(
                index=int(index),
                timestamp=timestamp[mask][order],
                state=state[mask][order],
                action=action[mask][order],
            )
        )
    return episodes


def load_standard(meta: Any, episodes: list[int]) -> Subset:
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset(meta.repo_id, episodes=episodes)
    table = dataset.hf_dataset.with_format("numpy")
    subset = Subset(
        backend="LeRobotDataset",
        episodes=split_by_episode(
            np.asarray(table["episode_index"]),
            np.asarray(table["timestamp"]),
            np.asarray(table[STATE_KEY]),
            np.asarray(table[ACTION_KEY]),
        ),
    )

    first = episodes[0]
    start = int(meta.episodes[first]["dataset_from_index"])
    length = int(meta.episodes[first]["length"])
    offset = dataset.absolute_to_relative_idx[start] if dataset.absolute_to_relative_idx else start
    for position in frame_positions(length):
        item = dataset[offset + position]
        for camera in meta.camera_keys:
            subset.frames[(camera, position)] = to_uint8_image(item[camera])
    return subset


def load_streaming(meta: Any, episodes: list[int]) -> Subset:
    from lerobot.datasets import StreamingLeRobotDataset

    dataset = StreamingLeRobotDataset(meta.repo_id, episodes=episodes, shuffle=False)
    first = episodes[0]
    wanted = set(frame_positions(int(meta.episodes[first]["length"])))

    columns: dict[str, list[Any]] = {"episode": [], "timestamp": [], "state": [], "action": []}
    frames: dict[tuple[str, int], NDArray[np.uint8]] = {}
    for item in dataset:
        episode = int(item["episode_index"])
        position = int(item["frame_index"])
        columns["episode"].append(episode)
        columns["timestamp"].append(float(item["timestamp"]))
        columns["state"].append(np.asarray(item[STATE_KEY]))
        columns["action"].append(np.asarray(item[ACTION_KEY]))
        if episode == first and position in wanted:
            for camera in meta.camera_keys:
                frames[(camera, position)] = to_uint8_image(item[camera])

    return Subset(
        backend="StreamingLeRobotDataset",
        episodes=split_by_episode(
            np.asarray(columns["episode"]),
            np.asarray(columns["timestamp"], dtype=np.float32),
            np.stack(columns["state"]),
            np.stack(columns["action"]),
        ),
        frames=frames,
    )


def load_subset(meta: Any, episodes: list[int], backend: str = "auto") -> Subset:
    if backend == "standard":
        return load_standard(meta, episodes)
    try:
        return load_streaming(meta, episodes)
    except Exception as error:
        if backend == "streaming":
            raise
        reason = str(error).strip().splitlines()[-1][:160]
        print(f"Streaming failed ({type(error).__name__}: {reason})")
        print("Falling back to LeRobotDataset with a subset of episodes")
        return load_standard(meta, episodes)


def plot_trajectories(
    episodes: list[EpisodeData], joint_names: list[str], path: Path, fps: int
) -> None:
    rows = (len(joint_names) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.4 * rows), sharex=True)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for j, (ax, name) in enumerate(zip(axes.flat, joint_names, strict=False)):
        for k, episode in enumerate(episodes):
            color = colors[k % len(colors)]
            ax.plot(episode.timestamp, episode.state[:, j], color=color, lw=1.2)
            ax.plot(episode.timestamp, episode.action[:, j], color=color, lw=1.0, ls="--")
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time [s]")
    handles = [
        plt.Line2D([], [], color=colors[k % len(colors)], label=f"episode {e.index}")
        for k, e in enumerate(episodes)
    ]
    handles += [
        plt.Line2D([], [], color="k", lw=1.2, label="observation.state"),
        plt.Line2D([], [], color="k", lw=1.0, ls="--", label="action"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8)
    fig.suptitle(f"Joint state vs commanded action ({fps} fps)")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_action_distribution(
    actions: NDArray[np.float32],
    joint_names: list[str],
    stats: dict[str, NDArray[np.float64]],
    path: Path,
    num_episodes: int,
) -> None:
    rows = (len(joint_names) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(11, 2.8 * rows))
    for j, (ax, name) in enumerate(zip(axes.flat, joint_names, strict=False)):
        ax.hist(actions[:, j], bins=40, color="tab:blue", alpha=0.75)
        mean, std = float(stats["mean"][j]), float(stats["std"][j])
        ax.axvline(mean, color="k", lw=1)
        ax.axvspan(mean - std, mean + std, color="k", alpha=0.08)
        ax.set_title(name, fontsize=9)
        ax.grid(alpha=0.3)
    fig.suptitle(
        f"Action distribution over {num_episodes} episodes "
        "(line and band: mean and std from meta/stats.json, all episodes)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_frame_grid(
    frames: dict[tuple[str, int], NDArray[np.uint8]],
    cameras: list[str],
    fps: int,
    episode: int,
    path: Path,
) -> None:
    positions = sorted({position for _, position in frames})
    fig, axes = plt.subplots(
        len(cameras), len(positions), figsize=(3 * len(positions), 2.4 * len(cameras))
    )
    axes = np.atleast_2d(axes)
    for r, camera in enumerate(cameras):
        for c, position in enumerate(positions):
            ax = axes[r, c]
            ax.imshow(frames[(camera, position)])
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"t = {position / fps:.1f} s", fontsize=9)
            if c == 0:
                ax.set_ylabel(camera.removeprefix("observation.images."), fontsize=9)
    fig.suptitle(f"Episode {episode}: both cameras from start to end")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--episodes", type=int, default=10, help="episodes to load")
    parser.add_argument("--plot-episodes", type=int, default=3)
    parser.add_argument("--backend", choices=["auto", "streaming", "standard"], default="auto")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    meta = load_metadata(args.repo_id)
    summary = metadata_summary(meta)
    print_summary(summary)
    (args.out / "dataset_summary.json").write_text(json.dumps(summary, indent=2))

    episodes = list(range(min(args.episodes, meta.total_episodes)))
    print(f"\nLoading episodes {episodes[0]}..{episodes[-1]}")
    subset = load_subset(meta, episodes, args.backend)
    frames_loaded = sum(len(e.timestamp) for e in subset.episodes)
    print(f"Backend: {subset.backend}, {frames_loaded} frames")

    joint_names = [n.removesuffix(".pos") for n in meta.features[ACTION_KEY]["names"]]
    plot_trajectories(
        subset.episodes[: args.plot_episodes],
        joint_names,
        args.out / "dataset_trajectories.png",
        meta.fps,
    )
    plot_action_distribution(
        np.concatenate([e.action for e in subset.episodes]),
        joint_names,
        meta.stats[ACTION_KEY],
        args.out / "dataset_action_distribution.png",
        len(subset.episodes),
    )
    plot_frame_grid(
        subset.frames,
        list(meta.camera_keys),
        meta.fps,
        episodes[0],
        args.out / "dataset_camera_frames.png",
    )

    tracking_gap = np.concatenate([np.abs(e.action - e.state) for e in subset.episodes])
    print("\nMean |action - state| per joint (how far the leader is ahead of the follower):")
    for name, gap in zip(joint_names, tracking_gap.mean(axis=0), strict=True):
        print(f"  {name:<14} {gap:6.2f}")
    print(f"\nDone in {time.perf_counter() - start:.1f} s, outputs in {args.out}/")


if __name__ == "__main__":
    main()
