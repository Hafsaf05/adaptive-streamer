from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import weight_norm


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int, padding: int) -> None:
        super().__init__()
        self.conv1 = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size=2, padding=padding, dilation=dilation))
        self.relu1 = nn.ReLU()
        self.conv2 = weight_norm(nn.Conv1d(out_channels, out_channels, kernel_size=2, padding=padding, dilation=dilation))
        self.relu2 = nn.ReLU()
        self.net = nn.Sequential(self.conv1, self.relu1, self.conv2, self.relu2)
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        out = self.net(x)
        if residual.size(-1) != out.size(-1):
            target_len = out.size(-1)
            residual = torch.nn.functional.pad(residual, (0, target_len - residual.size(-1)))
        return self.relu2(out + residual)


class TCNAnomalyModel(nn.Module):
    def __init__(self, input_channels: int = 1, hidden_dim: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            TemporalBlock(input_channels, hidden_dim, dilation=1, padding=1),
            TemporalBlock(hidden_dim, hidden_dim * 2, dilation=2, padding=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.network(x)
        x = self.pool(x)
        return self.head(x.flatten(1)).view(x.size(0), 1)
