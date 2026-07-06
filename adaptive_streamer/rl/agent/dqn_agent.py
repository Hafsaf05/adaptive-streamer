from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DQNNetwork(nn.Module):
    def __init__(self, input_dim: int = 5, hidden_dim: int = 64, action_dim: int = 5) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class DQNConfig:
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    learning_rate: float = 1e-3
    target_sync: int = 100


class DQNAgent:
    def __init__(self, input_dim: int = 5, action_dim: int = 5, config: DQNConfig | None = None) -> None:
        self.config = config or DQNConfig()
        self.policy_net = DQNNetwork(input_dim=input_dim, action_dim=action_dim)
        self.target_net = DQNNetwork(input_dim=input_dim, action_dim=action_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.config.learning_rate)
        self.epsilon = self.config.epsilon_start
        self.steps = 0

    def act(self, state: np.ndarray) -> int:
        if np.random.rand() < self.epsilon:
            return int(np.random.randint(0, 5))
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def update(self, transitions: List[object]) -> float:
        if not transitions:
            return 0.0
        self.steps += 1
        states = torch.stack([torch.tensor(t.state, dtype=torch.float32) for t in transitions])
        actions = torch.tensor([t.action for t in transitions], dtype=torch.int64)
        rewards = torch.tensor([t.reward for t in transitions], dtype=torch.float32)
        next_states = torch.stack([torch.tensor(t.next_state, dtype=torch.float32) for t in transitions])
        dones = torch.tensor([t.done for t in transitions], dtype=torch.float32)

        q_values = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1).values
            target_q = rewards + (1 - dones) * self.config.gamma * next_q
        loss = nn.functional.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        if self.steps % self.config.target_sync == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
        return float(loss.item())
