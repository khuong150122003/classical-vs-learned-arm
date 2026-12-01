"""MLP policy mapping a flattened state window to one action or a chunk of future actions."""

import torch
from torch import nn


class MLPPolicy(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        horizon: int = 1,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.horizon = horizon
        layers: list[nn.Module] = []
        width = obs_dim
        for _ in range(num_layers):
            layers += [nn.Linear(width, hidden_dim), nn.ReLU()]
            width = hidden_dim
        layers.append(nn.Linear(width, horizon * action_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return actions of shape (batch, horizon, action_dim)."""
        return self.net(obs).view(-1, self.horizon, self.action_dim)


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, is_pad: torch.Tensor
) -> torch.Tensor:
    """MSE over real (non-padded) future steps only."""
    valid = (~is_pad).unsqueeze(-1).to(prediction.dtype)
    squared = (prediction - target) ** 2 * valid
    return squared.sum() / (valid.sum() * prediction.shape[-1]).clamp(min=1.0)
