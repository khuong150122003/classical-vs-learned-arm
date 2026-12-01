"""Low-dimensional behavioral-cloning data built from a LeRobotDataset.

Temporal windows are defined with LeRobot's ``delta_timestamps`` and resolved with LeRobot's own
helpers (``get_delta_indices`` and ``delta_window``), so frames outside an episode are padded and
flagged exactly like ``LeRobotDataset.__getitem__`` does. The difference is that the windows are
gathered from in-memory state and action arrays, so no video is decoded.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

REPO_ID = "lerobot/svla_so101_pickplace"
STATE_KEY = "observation.state"
ACTION_KEY = "action"

WINDOWS: dict[str, dict[str, list[float]]] = {
    "single": {STATE_KEY: [0.0], ACTION_KEY: [0.0]},
    "history": {STATE_KEY: [-0.2, -0.1, 0.0], ACTION_KEY: [0.0]},
    "chunk": {STATE_KEY: [0.0], ACTION_KEY: [0.0, 0.1, 0.2, 0.3]},
}


def make_delta_timestamps(window: str, fps: int) -> dict[str, list[float]]:
    """Snap the window offsets to whole frames of the dataset."""
    return {
        key: [round(t * fps) / fps for t in offsets] for key, offsets in WINDOWS[window].items()
    }


def split_episodes(
    episodes: list[int], val_fraction: float, seed: int = 0
) -> tuple[list[int], list[int]]:
    """Split by episode, never by frame, so no validation frame has a neighbour in training."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(episodes).tolist()
    num_val = max(1, int(round(len(episodes) * val_fraction)))
    return sorted(shuffled[num_val:]), sorted(shuffled[:num_val])


@dataclass(frozen=True)
class Normalizer:
    state_mean: NDArray[np.float32]
    state_std: NDArray[np.float32]
    action_mean: NDArray[np.float32]
    action_std: NDArray[np.float32]

    @classmethod
    def from_stats(cls, stats: dict[str, dict[str, Any]]) -> "Normalizer":
        def get(key: str, field: str) -> NDArray[np.float32]:
            return np.asarray(stats[key][field], dtype=np.float32)

        return cls(
            state_mean=get(STATE_KEY, "mean"),
            state_std=np.maximum(get(STATE_KEY, "std"), 1e-6),
            action_mean=get(ACTION_KEY, "mean"),
            action_std=np.maximum(get(ACTION_KEY, "std"), 1e-6),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {name: getattr(self, name).tolist() for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, list[float]]) -> "Normalizer":
        return cls(**{name: np.asarray(v, dtype=np.float32) for name, v in data.items()})

    def state(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return (x - self.state_mean) / self.state_std

    def action(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return (x - self.action_mean) / self.action_std

    def unnormalize_action(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        return x * self.action_std + self.action_mean


@dataclass(frozen=True)
class EpisodeArrays:
    """State and action rows sorted by absolute frame index, plus episode boundaries."""

    state: NDArray[np.float32]
    action: NDArray[np.float32]
    episode_index: NDArray[np.int64]
    bounds: dict[int, tuple[int, int]]

    def select(self, episodes: list[int]) -> "EpisodeArrays":
        mask = np.isin(self.episode_index, episodes)
        rows = np.nonzero(mask)[0]
        bounds, cursor = {}, 0
        for episode in sorted(episodes):
            length = int(np.sum(self.episode_index[rows] == episode))
            bounds[episode] = (cursor, cursor + length)
            cursor += length
        return EpisodeArrays(self.state[rows], self.action[rows], self.episode_index[rows], bounds)


def load_episode_arrays(
    repo_id: str, episodes: list[int] | None = None
) -> tuple[EpisodeArrays, Any]:
    """Read the tabular columns of a LeRobotDataset (no video download, no decoding)."""
    from lerobot.datasets import LeRobotDataset

    dataset = LeRobotDataset(repo_id, episodes=episodes, download_videos=False)
    table = dataset.hf_dataset.with_format("numpy")
    order = np.argsort(np.asarray(table["index"]))
    episode_index = np.asarray(table["episode_index"])[order]
    arrays = EpisodeArrays(
        state=np.asarray(table[STATE_KEY], dtype=np.float32)[order],
        action=np.asarray(table[ACTION_KEY], dtype=np.float32)[order],
        episode_index=episode_index,
        bounds={},
    )
    return arrays.select(sorted(np.unique(episode_index).tolist())), dataset.meta


class WindowDataset(Dataset):
    """Samples (normalized state window, normalized action window, action padding mask)."""

    def __init__(
        self,
        arrays: EpisodeArrays,
        delta_timestamps: dict[str, list[float]],
        fps: int,
        normalizer: Normalizer,
    ) -> None:
        from lerobot.datasets.feature_utils import check_delta_timestamps, get_delta_indices

        check_delta_timestamps(delta_timestamps, fps, tolerance_s=1e-4)
        self.delta_indices = get_delta_indices(delta_timestamps, fps)
        self.arrays = arrays
        self.state = normalizer.state(arrays.state).astype(np.float32)
        self.action = normalizer.action(arrays.action).astype(np.float32)

    def __len__(self) -> int:
        return len(self.state)

    def window(self, row: int) -> dict[str, NDArray[Any]]:
        from lerobot.datasets.utils import delta_window

        start, end = self.arrays.bounds[int(self.arrays.episode_index[row])]
        state_rows, state_pad = delta_window(row, self.delta_indices[STATE_KEY], start, end)
        action_rows, action_pad = delta_window(row, self.delta_indices[ACTION_KEY], start, end)
        return {
            "state": self.state[state_rows],
            "action": self.action[action_rows],
            "state_is_pad": state_pad.numpy(),
            "action_is_pad": action_pad.numpy(),
        }

    def __getitem__(self, row: int) -> dict[str, torch.Tensor]:
        item = self.window(row)
        return {
            "obs": torch.from_numpy(item["state"].reshape(-1)),
            "action": torch.from_numpy(item["action"]),
            "action_is_pad": torch.from_numpy(item["action_is_pad"]),
        }

    @property
    def obs_dim(self) -> int:
        return len(self.delta_indices[STATE_KEY]) * self.state.shape[1]

    @property
    def horizon(self) -> int:
        return len(self.delta_indices[ACTION_KEY])

    @property
    def action_dim(self) -> int:
        return self.action.shape[1]
