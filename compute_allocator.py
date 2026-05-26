from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

from .entities import Task
from .trust_model import TrustModel


class ComputeAllocator:
    """Risk-aware edge compute allocation, corresponding to Section 3.1, Eq. (2)-(5)."""

    def __init__(self, config: Dict[str, float], n_servers: int):
        self.r_base_min = config["r_base_min"]
        self.r_base_max = config["r_base_max"]
        self.R_v_max = config["R_v_max"]
        self.delta_t_min = config["delta_t_min"]
        self.k = config["k"]
        self.alpha_budget = config["alpha_budget"]
        self.epsilon = config["epsilon"]
        self.n_servers = n_servers

    def risk_index(self, group_id: int, trust_model: TrustModel) -> float:
        t_max = trust_model.get_trust_max()
        t_min = trust_model.get_trust_min()
        if abs(t_max - t_min) < 1e-12:
            return 0.0
        return (t_max - trust_model.get_trust(group_id)) / (t_max - t_min)

    def compute_demand(self, task: Task, group_id: int, trust_model: TrustModel) -> float:
        return task.base_compute * (1.0 + self.alpha_budget * self.risk_index(group_id, trust_model))

    def compute_time_window(self, trust_model: TrustModel) -> float:
        spread = trust_model.get_trust_max() - trust_model.get_trust_min()
        return max(self.delta_t_min, self.k / (1.0 + spread))

    def compute_priority(self, task: Task, group_id: int, t: float, duration: float, trust_model: TrustModel) -> float:
        remaining = max(task.deadline - t, self.epsilon)
        ratio = min(duration / remaining, 1.0 - self.epsilon)
        urgency = math.exp(1.0 / max(1.0 - ratio, self.epsilon)) if ratio >= 0.5 else 1.0 + ratio
        return urgency * (1.0 + self.risk_index(group_id, trust_model))

    def allocate(self, requests: Iterable[Tuple[Task, int, int, float, float]], trust_model: TrustModel) -> Dict[int, float]:
        """Allocate compute per task id.

        Request tuple: task, group_id, server_id, time, duration.
        """
        by_server: Dict[int, List[Tuple[Task, int, float, float, float]]] = {}
        for task, group_id, server_id, t, duration in requests:
            demand = self.compute_demand(task, group_id, trust_model)
            priority = self.compute_priority(task, group_id, t, duration, trust_model)
            by_server.setdefault(server_id, []).append((task, group_id, demand, priority, duration))

        allocated: Dict[int, float] = {}
        for _, items in by_server.items():
            total_demand = sum(x[2] for x in items)
            if total_demand <= self.R_v_max:
                for task, _, demand, _, _ in items:
                    allocated[task.task_id] = demand
            else:
                total_priority = sum(x[3] for x in items) or 1.0
                for task, _, demand, priority, _ in items:
                    allocated[task.task_id] = min(demand, self.R_v_max * priority / total_priority)
        return allocated
