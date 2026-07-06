from __future__ import annotations

from adaptive_streamer.rl.agent.dqn_agent import DQNAgent
from adaptive_streamer.rl.environment.environment import AdaptiveStreamerEnv
from adaptive_streamer.rl.replay_buffer.buffer import ReplayBuffer, Transition


class RLTrainer:
    def __init__(self) -> None:
        self.env = AdaptiveStreamerEnv()
        self.agent = DQNAgent(input_dim=5, action_dim=5)
        self.buffer = ReplayBuffer(capacity=1000)

    def step(self, drift_magnitude: float, ensemble_f1: float, buffer_size: int, time_since_last_retrain: int, model_confidence: float) -> int:
        state = self.env.reset()
        action = self.agent.act(state)
        next_state, reward, done = self.env.step(action, drift_magnitude, ensemble_f1, buffer_size, time_since_last_retrain, model_confidence)
        self.buffer.push(Transition(state=state, action=action, reward=reward, next_state=next_state, done=done))
        if len(self.buffer) >= 4:
            self.agent.update(self.buffer.sample(4))
        return action
