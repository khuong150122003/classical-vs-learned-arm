from pathlib import Path

import numpy as np
import pytest

from data.explore_dataset import (
    ACTION_KEY,
    REPO_ID,
    STATE_KEY,
    frame_positions,
    load_metadata,
    metadata_summary,
    plot_action_distribution,
    plot_frame_grid,
    plot_trajectories,
    split_by_episode,
    to_uint8_image,
)

JOINTS = ["a", "b", "c", "d", "e", "f"]


def test_frame_positions_cover_start_and_end() -> None:
    assert frame_positions(100) == [0, 33, 65, 99]
    assert frame_positions(1) == [0, 0, 0, 0]


def test_to_uint8_image_converts_chw_float() -> None:
    chw = np.full((3, 4, 5), 0.5, dtype=np.float32)
    image = to_uint8_image(chw)
    assert image.shape == (4, 5, 3)
    assert image.dtype == np.uint8
    assert image[0, 0, 0] == 127


def test_split_by_episode_groups_and_sorts() -> None:
    episode_index = np.array([1, 0, 1, 0])
    timestamp = np.array([0.1, 0.1, 0.0, 0.0], dtype=np.float32)
    state = np.arange(4, dtype=np.float32)[:, None].repeat(6, axis=1)
    episodes = split_by_episode(episode_index, timestamp, state, state + 1)
    assert [e.index for e in episodes] == [0, 1]
    np.testing.assert_array_equal(episodes[1].state[:, 0], [2, 0])
    np.testing.assert_array_equal(episodes[0].action[:, 0], [4, 2])


def test_plots_render_with_synthetic_data(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    t = np.linspace(0, 2, 60, dtype=np.float32)
    state = rng.normal(size=(60, 6)).astype(np.float32)
    episodes = split_by_episode(np.zeros(60, dtype=np.int64), t, state, state)
    stats = {"mean": np.zeros(6), "std": np.ones(6)}
    frames = {(cam, p): np.zeros((8, 8, 3), np.uint8) for cam in ("x", "y") for p in (0, 30)}

    plot_trajectories(episodes, JOINTS, tmp_path / "traj.png", fps=30)
    plot_action_distribution(state, JOINTS, stats, tmp_path / "dist.png", num_episodes=1)
    plot_frame_grid(frames, ["x", "y"], fps=30, episode=0, path=tmp_path / "frames.png")

    for name in ("traj.png", "dist.png", "frames.png"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.dataset
def test_metadata_has_expected_features() -> None:
    pytest.importorskip("lerobot.datasets")
    summary = metadata_summary(load_metadata(REPO_ID))
    assert summary["fps"] == 30
    assert summary["total_episodes"] == 50
    assert summary["features"][STATE_KEY]["shape"] == [6]
    assert summary["features"][ACTION_KEY]["shape"] == [6]
    assert len(summary["camera_keys"]) == 2
