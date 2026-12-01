"""Train a behavioral-cloning MLP on observation.state -> action.

Usage: python -m learned.train --window chunk --epochs 20 --max-episodes 10 --device auto
"""

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from learned.dataset import (
    REPO_ID,
    WINDOWS,
    EpisodeArrays,
    Normalizer,
    WindowDataset,
    load_episode_arrays,
    make_delta_timestamps,
    split_episodes,
)
from learned.model import MLPPolicy, masked_mse


@dataclass
class TrainConfig:
    window: str = "single"
    repo_id: str = REPO_ID
    epochs: int = 20
    max_episodes: int | None = None
    val_fraction: float = 0.2
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden_dim: int = 256
    num_layers: int = 3
    num_workers: int = 0
    device: str = "auto"
    seed: int = 0
    out: str = "checkpoints"


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate_loss(model: MLPPolicy, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            prediction = model(batch["obs"].to(device))
            loss = masked_mse(
                prediction, batch["action"].to(device), batch["action_is_pad"].to(device)
            )
            total += loss.item() * len(batch["obs"])
            count += len(batch["obs"])
    return total / max(count, 1)


def build_datasets(
    config: TrainConfig, arrays: EpisodeArrays, meta: Any
) -> tuple[WindowDataset, WindowDataset, list[int], list[int], Normalizer]:
    episodes = sorted(arrays.bounds)
    train_eps, val_eps = split_episodes(episodes, config.val_fraction, config.seed)
    normalizer = Normalizer.from_stats(meta.stats)
    delta_timestamps = make_delta_timestamps(config.window, meta.fps)
    train_set = WindowDataset(arrays.select(train_eps), delta_timestamps, meta.fps, normalizer)
    val_set = WindowDataset(arrays.select(val_eps), delta_timestamps, meta.fps, normalizer)
    return train_set, val_set, train_eps, val_eps, normalizer


def train(
    config: TrainConfig,
    arrays: EpisodeArrays | None = None,
    meta: Any = None,
    verbose: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    device = resolve_device(config.device)

    if arrays is None or meta is None:
        episodes = None if config.max_episodes is None else list(range(config.max_episodes))
        arrays, meta = load_episode_arrays(config.repo_id, episodes)

    train_set, val_set, train_eps, val_eps, normalizer = build_datasets(config, arrays, meta)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(val_set, batch_size=256, shuffle=False, num_workers=config.num_workers)

    model = MLPPolicy(
        train_set.obs_dim,
        train_set.action_dim,
        train_set.horizon,
        config.hidden_dim,
        config.num_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    if verbose:
        print(
            f"window={config.window} device={device} train episodes={len(train_eps)} "
            f"({len(train_set)} frames) val episodes={len(val_eps)} ({len(val_set)} frames) "
            f"obs_dim={train_set.obs_dim} horizon={train_set.horizon}"
        )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for batch in train_loader:
            prediction = model(batch["obs"].to(device))
            loss = masked_mse(
                prediction, batch["action"].to(device), batch["action_is_pad"].to(device)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * len(batch["obs"])
            seen += len(batch["obs"])
        scheduler.step()

        history["train_loss"].append(running / seen)
        history["val_loss"].append(evaluate_loss(model, val_loader, device))
        if verbose:
            print(
                f"  epoch {epoch:3d}  train {history['train_loss'][-1]:.4f}  "
                f"val {history['val_loss'][-1]:.4f}  ({time.perf_counter() - start:.1f} s)"
            )

    checkpoint = {
        "config": asdict(config),
        "fps": meta.fps,
        "obs_dim": train_set.obs_dim,
        "action_dim": train_set.action_dim,
        "horizon": train_set.horizon,
        "normalizer": normalizer.to_dict(),
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "history": history,
        "train_seconds": time.perf_counter() - start,
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    out = Path(config.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"mlp_{config.window}.pt"
    torch.save(checkpoint, path)
    if verbose:
        print(f"Saved {path} after {checkpoint['train_seconds']:.1f} s")
    return checkpoint


def load_policy(checkpoint: dict[str, Any]) -> tuple[MLPPolicy, Normalizer]:
    config = checkpoint["config"]
    model = MLPPolicy(
        checkpoint["obs_dim"],
        checkpoint["action_dim"],
        checkpoint["horizon"],
        config["hidden_dim"],
        config["num_layers"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, Normalizer.from_dict(checkpoint["normalizer"])


def parse_args(argv: list[str] | None = None) -> list[TrainConfig]:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=[*WINDOWS, "all"], default="single")
    parser.add_argument("--repo-id", default=defaults.repo_id)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=defaults.val_fraction)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument("--num-layers", type=int, default=defaults.num_layers)
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--out", default=defaults.out)
    args = vars(parser.parse_args(argv))
    windows = list(WINDOWS) if args["window"] == "all" else [args["window"]]
    return [TrainConfig(**{**args, "window": w}) for w in windows]


def main(argv: list[str] | None = None) -> None:
    configs = parse_args(argv)
    first = configs[0]
    episodes = None if first.max_episodes is None else list(range(first.max_episodes))
    arrays, meta = load_episode_arrays(first.repo_id, episodes)
    for config in configs:
        train(config, arrays, meta)


if __name__ == "__main__":
    main()
