from __future__ import annotations

from typing import Dict, List

import torch

from src.environment.entities import Group, ScheduledTask, Task
from src.graph.graph_builder import HeterogeneousGraphBuilder
from src.models.dqn_agent import DQNAgent
from src.models.gat_encoder import GATEncoder


class DGGDQNPolicy:
    """Runnable DGG-DQN policy shell combining DT/graph state, action mask, and DQN action choice."""

    def __init__(self, scenario, config: Dict, seed: int = 42):
        self.scenario = scenario
        self.graph_builder = HeterogeneousGraphBuilder(scenario)
        self.encoder = GATEncoder(config["gnn"]["n_layers"], config["gnn"]["embed_dim"], config["gnn"]["n_heads"])
        self.encoder.freeze_layers(config["gnn"]["n_freeze"])
        config = dict(config)
        config["runtime"] = dict(config.get("runtime", {}))
        config["runtime"]["action_dim"] = len(scenario.groups)
        config["runtime"].setdefault("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(config["runtime"]["device"] if config["runtime"]["device"] == "cpu" or torch.cuda.is_available() else "cpu")
        self.encoder.to(self.device)
        self.agent = DQNAgent(config, seed=seed)
        self.step_count = 0

    def set_scenario(self, scenario) -> None:
        self.scenario = scenario
        self.graph_builder = HeterogeneousGraphBuilder(scenario)
        self.agent.set_action_dim(len(scenario.groups))

    def encode(self, state: Dict, scheduled: List[ScheduledTask]) -> torch.Tensor:
        graph = self.graph_builder.build(state, scheduled, device=self.device)
        return self.encoder.forward(graph).detach().to(self.device)

    def select_action(self, state: Dict, task: Task, groups: List[Group], scheduled: List[ScheduledTask], mask: List[bool], env) -> int:
        self.agent.update_epsilon(self.step_count)
        self.step_count += 1
        z_global = self.encode(state, scheduled)
        return self.agent.act(z_global, mask)
