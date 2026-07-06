from __future__ import annotations

import torch
import torch.nn as nn


class CNNAnomalyModel(nn.Module):
    def __init__(self, input_channels: int = 1, hidden_dim: int = 64) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(input_channels, hidden_dim, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            nn.Conv1d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(hidden_dim * 2 * 8, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )
        self.activation_cache: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(x)
        self.activation_cache = [features.detach().clone()]
        logits = self.classifier(features.view(features.size(0), -1))
        return logits.squeeze(-1), features

    def get_activation_map(self) -> torch.Tensor:
        return self.activation_cache[-1] if self.activation_cache else torch.empty(0)
