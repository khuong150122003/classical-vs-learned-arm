from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("lerobot")

from learned.dataset import (  # noqa: E402
    ACTION_KEY,
    REPO_ID,
    STATE_KEY,
    EpisodeArrays,
    Normalizer,
    WindowDataset,
    load_episode_arrays,
    make_delta_timestamps,
    split_episodes,
)
from learned.model import MLPPolicy, masked_mse  # noqa: E402
from learned.train import TrainConfig, load_policy, train  # noqa: E402

FPS = 30


def synthetic_arrays(lengths: tuple[int, ...] = (40, 50, 30)) -> EpisodeArrays:
    rng = np.random.default_rng(0)
    episode_index = np.concatenate([np.full(n, i) for i, n in enumerate(lengths)])
    state = np.cumsum(rng.normal(size=(len(episode_index), 6)), axis=0).astype(np.float32)
    action = np.roll(state, -3, axis=0)
    arrays = EpisodeArrays(state, action, episode_index, {})
    return arrays.select(list(range(len(lengths))))


def identity_normalizer() -> Normalizer:
    zeros, ones = np.zeros(6, np.float32), np.ones(6, np.float32)
    return Normalizer(zeros, ones, zeros, ones)


def test_delta_timestamps_snap_to_frames() -> None:
    assert make_delta_timestamps("chunk", 30)[ACTION_KEY] == pytest.approx([0.0, 0.1, 0.2, 0.3])
    assert make_delta_timestamps("history", 12)[STATE_KEY] == pytest.approx([-2 / 12, -1 / 12, 0.0])


def test_split_is_by_episode_and_deterministic() -> None:
    train_eps, val_eps = split_episodes(list(range(50)), 0.2, seed=0)
    assert len(val_eps) == 10
    assert set(train_eps).isdisjoint(val_eps)
    assert sorted(train_eps + val_eps) == list(range(50))
    assert split_episodes(list(range(50)), 0.2, seed=0) == (train_eps, val_eps)


def test_normalizer_round_trip() -> None:
    stats = {
        STATE_KEY: {"mean": [1.0] * 6, "std": [2.0] * 6},
        ACTION_KEY: {"mean": [3.0] * 6, "std": [4.0] * 6},
    }
    normalizer = Normalizer.from_dict(Normalizer.from_stats(stats).to_dict())
    x = np.arange(6, dtype=np.float32)
    np.testing.assert_allclose(normalizer.unnormalize_action(normalizer.action(x)), x, rtol=1e-6)


def test_select_rebuilds_episode_bounds() -> None:
    subset = synthetic_arrays().select([0, 2])
    assert subset.bounds == {0: (0, 40), 2: (40, 70)}


def test_window_pads_inside_episode_only() -> None:
    arrays = synthetic_arrays()
    dataset = WindowDataset(
        arrays, make_delta_timestamps("history", FPS), FPS, identity_normalizer()
    )
    first = dataset.window(40)
    assert first["state_is_pad"].tolist() == [True, True, False]
    np.testing.assert_array_equal(first["state"][0], arrays.state[40])

    chunk = WindowDataset(arrays, make_delta_timestamps("chunk", FPS), FPS, identity_normalizer())
    last = chunk.window(89)
    assert last["action_is_pad"].tolist() == [False, True, True, True]
    np.testing.assert_array_equal(last["action"][-1], arrays.action[89])
    assert chunk[0]["obs"].shape == (6,)
    assert chunk[0]["action"].shape == (4, 6)


def test_policy_output_shape() -> None:
    model = MLPPolicy(obs_dim=18, action_dim=6, horizon=4)
    assert model(torch.zeros(5, 18)).shape == (5, 4, 6)


def test_masked_mse_ignores_padded_steps() -> None:
    prediction = torch.zeros(1, 2, 3)
    target = torch.tensor([[[1.0, 1.0, 1.0], [100.0, 100.0, 100.0]]])
    is_pad = torch.tensor([[False, True]])
    assert masked_mse(prediction, target, is_pad).item() == pytest.approx(1.0)


def test_training_reduces_validation_loss(tmp_path: Path) -> None:
    arrays = synthetic_arrays((60, 60, 60, 60, 60))
    stats = {
        STATE_KEY: {"mean": arrays.state.mean(0), "std": arrays.state.std(0)},
        ACTION_KEY: {"mean": arrays.action.mean(0), "std": arrays.action.std(0)},
    }
    meta = SimpleNamespace(stats=stats, fps=FPS)
    config = TrainConfig(window="chunk", epochs=15, out=str(tmp_path), device="cpu")
    checkpoint = train(config, arrays, meta, verbose=False)

    history = checkpoint["history"]["val_loss"]
    assert history[-1] < history[0]
    assert (tmp_path / "mlp_chunk.pt").exists()
    model, _ = load_policy(torch.load(tmp_path / "mlp_chunk.pt", weights_only=False))
    assert model.horizon == 4


@pytest.mark.dataset
@pytest.mark.parametrize("window", ["history", "chunk"])
def test_windows_match_lerobot_dataset(window: str) -> None:
    from lerobot.datasets import LeRobotDataset

    episodes = [3, 7]
    arrays, meta = load_episode_arrays(REPO_ID, episodes)
    delta_timestamps = make_delta_timestamps(window, meta.fps)
    ours = WindowDataset(arrays, delta_timestamps, meta.fps, identity_normalizer())
    reference = LeRobotDataset(REPO_ID, episodes=episodes, delta_timestamps=delta_timestamps)

    for row in [0, 1, 100, len(ours) - 1]:
        expected = reference[row]
        got = ours.window(row)
        np.testing.assert_allclose(got["state"], expected[STATE_KEY].numpy(), rtol=1e-6)
        np.testing.assert_allclose(got["action"], expected[ACTION_KEY].numpy(), rtol=1e-6)
        assert got["action_is_pad"].tolist() == expected["action_is_pad"].tolist()
        assert got["state_is_pad"].tolist() == expected["observation.state_is_pad"].tolist()
