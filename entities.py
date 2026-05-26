from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


CAPABILITY_KEYS = ("dexterity", "precision", "payload", "workspace")


@dataclass
class Group:
    group_id: int
    worker_capability: Dict[str, int]
    robot_capability: Dict[str, int]
    server_id: int

    @property
    def capability(self) -> Dict[str, int]:
        return {
            key: max(self.worker_capability[key], self.robot_capability[key])
            for key in CAPABILITY_KEYS
        }


@dataclass
class Task:
    task_id: int
    job_id: int
    op_id: int
    duration_by_group: Dict[int, float]
    requirements: Dict[str, int]
    deadline: float
    release_time: float = 0.0
    is_emergency: bool = False
    predecessors: List[int] = field(default_factory=list)
    base_compute: float = 20.0
    arrival_time: float = 0.0
    expected_robot_time: Optional[float] = None
    cached_feasible_groups: List[int] = field(default_factory=list)

    def feasible_groups(self, groups: List[Group]) -> List[int]:
        if self.cached_feasible_groups:
            return list(self.cached_feasible_groups)
        feasible = []
        for group in groups:
            caps = group.capability
            if all(caps[k] >= self.requirements[k] for k in CAPABILITY_KEYS):
                if group.group_id in self.duration_by_group:
                    feasible.append(group.group_id)
        return feasible


@dataclass
class ScheduledTask:
    task_id: int
    group_id: int
    server_id: int
    start: float
    finish: float
    duration: float
    deadline: float
    is_emergency: bool
    compute_demand: float
    compute_allocated: float
    fatigue_at_start: float = 0.0
    rest_remaining_at_start: float = 0.0
    preempted: bool = False


@dataclass
class Scenario:
    name: str
    groups: List[Group]
    tasks: List[Task]
    n_servers: int
    makespan_limit: float

    def build_feasibility_cache(self) -> None:
        for task in self.tasks:
            task.cached_feasible_groups = []
            for group in self.groups:
                caps = group.capability
                if all(caps[k] >= task.requirements[k] for k in CAPABILITY_KEYS):
                    if group.group_id in task.duration_by_group:
                        task.cached_feasible_groups.append(group.group_id)


def capability_overlap(a: Dict[str, int], b: Dict[str, int]) -> float:
    numerator = sum(min(a[k], b[k]) for k in CAPABILITY_KEYS)
    denominator = sum(max(a[k], b[k]) for k in CAPABILITY_KEYS)
    return numerator / denominator if denominator else 0.0
