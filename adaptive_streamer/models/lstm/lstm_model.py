from __future__ import annotations

import torch
import torch.nn as nn


class Attention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.attn = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = torch.tanh(self.attn(x)).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = (x * weights.unsqueeze(-1)).sum(dim=1)
        return context, weights


class LSTMAnomalyModel(nn.Module):
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.attention = Attention(hidden_size * 2)
        self.dropout = nn.Dropout(0.2)
        self.head = nn.Sequential(nn.Linear(hidden_size * 2, 1), nn.Sigmoid())
        self.attn_weights: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs, _ = self.bilstm(x)
        context, weights = self.attention(outputs)
        self.attn_weights = weights.detach().clone()
        context = self.dropout(context)
        probs = self.head(context).squeeze(-1)
        return probs, weights
