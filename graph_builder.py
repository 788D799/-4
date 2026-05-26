from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch_geometric.data import HeteroData

from src.environment.entities import Scenario, ScheduledTask, Task


class HeterogeneousGraphBuilder:
    """Lightweight heterogeneous graph feature builder for Section 4.1."""

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.task_map = {task.task_id: idx for idx, task in enumerate(scenario.tasks)}
        self.group_map = {group.group_id: idx for idx, group in enumerate(scenario.groups)}
        self.dep_edges = [(self.task_map[pred], self.task_map[task.task_id]) for task in scenario.tasks for pred in task.predecessors]
        self.match_edges = [
            (self.task_map[task.task_id], self.group_map[gid])
            for task in scenario.tasks
            for gid in (task.cached_feasible_groups or task.duration_by_group)
            if gid in self.group_map
        ]
        self.rev_match_edges = [(dst, src) for src, dst in self.match_edges]
        self.res_edges = [(self.group_map[group.group_id], group.server_id) for group in scenario.groups]
        self.rev_res_edges = [(dst, src) for src, dst in self.res_edges]
        self._edge_cache: Dict[str, torch.Tensor] = {}

    def _features_and_maps(self, env_state: Dict, scheduled: List[ScheduledTask]) -> Tuple[Dict, Dict]:
        task_features = []
        for task in self.scenario.tasks:
            task_features.append([
                task.base_compute,
                max(0.0, task.deadline - env_state["time"]),
                1.0 if task.is_emergency else 0.0,
                1.0 / max(task.deadline - env_state["time"], 0.01),
            ])
        group_features = []
        for group in self.scenario.groups:
            gid = group.group_id
            group_features.append([
                env_state["loads"].get(gid, 0.0),
                env_state["fluency"].get(gid, 0.5),
                env_state["trust"].get(gid, 0.5),
                env_state.get("fatigue", {}).get(gid, 0.0),
            ])
        server_features = [
            [env_state["available_compute"].get(sid, 0.0), env_state["available_compute"].get(sid, 0.0), 0.0]
            for sid in range(self.scenario.n_servers)
        ]
        features = {
            "task": task_features,
            "group": group_features,
            "server": server_features,
        }
        maps = {"task": self.task_map, "group": self.group_map}
        return features, maps

    @staticmethod
    def _edge_index(edges: List[Tuple[int, int]]) -> torch.Tensor:
        if not edges:
            return torch.empty((2, 0), dtype=torch.long)
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def build_dict(self, env_state: Dict, scheduled: List[ScheduledTask]) -> Dict:
        features, maps = self._features_and_maps(env_state, scheduled)
        return {
            "task_features": features["task"],
            "group_features": features["group"],
            "server_features": features["server"],
            "dep_edges": self.dep_edges,
            "match_edges": self.match_edges,
            "res_edges": self.res_edges,
            "scheduled_count": len(scheduled),
        }

    def build(self, env_state: Dict, scheduled: List[ScheduledTask], device: str | torch.device | None = None) -> HeteroData:
        device = torch.device(device) if device is not None else torch.device("cpu")
        features, maps = self._features_and_maps(env_state, scheduled)
        data = HeteroData()
        data["task"].x = torch.tensor(features["task"], dtype=torch.float32, device=device)
        data["group"].x = torch.tensor(features["group"], dtype=torch.float32, device=device)
        data["server"].x = torch.tensor(features["server"], dtype=torch.float32, device=device)

        cache_key = str(device)
        if cache_key not in self._edge_cache:
            self._edge_cache[cache_key] = {
                "dep": self._edge_index(self.dep_edges).to(device),
                "match": self._edge_index(self.match_edges).to(device),
                "rev_match": self._edge_index(self.rev_match_edges).to(device),
                "res": self._edge_index(self.res_edges).to(device),
                "rev_res": self._edge_index(self.rev_res_edges).to(device),
            }
        edges = self._edge_cache[cache_key]
        data["task", "depends", "task"].edge_index = edges["dep"]
        data["task", "match", "group"].edge_index = edges["match"]
        data["group", "rev_match", "task"].edge_index = edges["rev_match"]
        data["group", "served_by", "server"].edge_index = edges["res"]
        data["server", "rev_served_by", "group"].edge_index = edges["rev_res"]
        return data
