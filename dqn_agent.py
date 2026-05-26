from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        hidden = max(64, state_dim)
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Transition:
    state: torch.Tensor
    action: int
    reward: float
    next_state: torch.Tensor
    done: bool
    mask: torch.Tensor
    next_mask: torch.Tensor


class DQNAgent:
    """Real DQN with replay buffer, target network, TD learning, and action masking."""

    def __init__(self, config: Dict, seed: int = 42):
        self.config = config
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        requested = config.get("runtime", {}).get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(requested if requested == "cpu" or torch.cuda.is_available() else "cpu")
        self.state_dim = config["gnn"]["embed_dim"]
        self.action_dim = config.get("runtime", {}).get("action_dim", 1)
        self.gamma = config["dqn"]["gamma"]
        self.batch_size = config["dqn"]["batch_size"]
        self.target_update_freq = config["dqn"]["target_update_freq"]
        self.epsilon = config["dqn"]["eps_start"]
        self.eps_start = config["dqn"]["eps_start"]
        self.eps_end = config["dqn"]["eps_end"]
        self.eps_decay_steps = config["dqn"]["eps_decay_steps"]
        self.reward_scale = float(config["dqn"].get("reward_scale", 1.0))
        self.reward_clip = float(config["dqn"].get("reward_clip", 0.0))
        self.grad_clip_norm = float(config["dqn"].get("grad_clip_norm", 5.0))
        self.target_tau = float(config["dqn"].get("target_tau", 1.0))
        self.learn_steps = 0
        self.policy_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=config["dqn"]["lr"])
        self.replay: Deque[Transition] = deque(maxlen=config["dqn"]["buffer_size"])

    def _normalize_reward(self, reward: float) -> float:
        value = reward / max(self.reward_scale, 1e-8)
        if self.reward_clip > 0:
            value = max(-self.reward_clip, min(self.reward_clip, value))
        return value

    def set_action_dim(self, action_dim: int) -> None:
        if action_dim == self.action_dim:
            return
        self.action_dim = action_dim
        self.policy_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.config["dqn"]["lr"])

    def update_epsilon(self, step: int) -> None:
        ratio = min(1.0, step / max(1, self.eps_decay_steps))
        self.epsilon = self.eps_start + ratio * (self.eps_end - self.eps_start)

    def q_values(self, state_vector: torch.Tensor) -> torch.Tensor:
        if state_vector.dim() == 1:
            state_vector = state_vector.unsqueeze(0)
        state_vector = state_vector.to(self.device)
        return self.policy_net(state_vector).squeeze(0)

    def act(self, state_vector: torch.Tensor, action_mask: List[bool], greedy: bool = False) -> int:
        legal = [idx for idx, ok in enumerate(action_mask) if ok]
        if not legal:
            raise ValueError("No legal action is available.")
        if (not greedy) and self.rng.random() < self.epsilon:
            return self.rng.choice(legal)
        with torch.no_grad():
            values = self.q_values(state_vector).clone()
            mask_tensor = torch.tensor(action_mask, dtype=torch.bool, device=self.device)
            values[~mask_tensor] = -1e9
            return int(torch.argmax(values).item())

    def push(self, transition: Transition) -> None:
        self.replay.append(transition)

    def learn(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None
        batch = self.rng.sample(list(self.replay), self.batch_size)
        states = torch.stack([x.state for x in batch]).to(self.device)
        actions = torch.tensor([x.action for x in batch], dtype=torch.long, device=self.device)
        rewards = torch.tensor([self._normalize_reward(x.reward) for x in batch], dtype=torch.float32, device=self.device)
        next_states = torch.stack([x.next_state for x in batch]).to(self.device)
        done = torch.tensor([x.done for x in batch], dtype=torch.float32, device=self.device)
        next_masks = torch.stack([x.next_mask for x in batch]).bool().to(self.device)
        q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_states)
            next_q[~next_masks] = -1e9
            target = rewards + self.gamma * (1.0 - done) * next_q.max(dim=1).values
        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.grad_clip_norm)
        self.optimizer.step()
        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            if self.target_tau >= 1.0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            else:
                with torch.no_grad():
                    for target_param, policy_param in zip(self.target_net.parameters(), self.policy_net.parameters()):
                        target_param.data.mul_(1.0 - self.target_tau).add_(policy_param.data, alpha=self.target_tau)
        return float(loss.item())
