from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .entities import Group, ScheduledTask, Task, capability_overlap


class EmergencyScheduler:
    """Emergency criticality and replaceability model, corresponding to Section 3.3, Eq. (19)-(26)."""

    def __init__(self, groups: List[Group], config: Dict[str, float]):
        self.groups = groups
        self.epsilon = config["time_risk_epsilon"]
        self.time_weight = config["replaceability_time_weight"]
        self.scarcity_weight = config["replaceability_scarcity_weight"]

    def compute_overlap(self, task_i: Task, task_j: Task) -> float:
        return capability_overlap(task_i.requirements, task_j.requirements)

    def compute_trf(self, task_i: Task, task_j: Task, t: float) -> float:
        return max(task_i.deadline - t, self.epsilon) / max(task_j.deadline - t, self.epsilon)

    def compute_influence(self, task_i: Task, task_j: Task, t: float) -> float:
        benefit = 1.0 if task_i.task_id in task_j.predecessors else 0.0
        loss = self.compute_overlap(task_i, task_j) * self.compute_trf(task_i, task_j, t)
        return benefit - loss

    def compute_criticality(self, task_i: Task, emergency_tasks: List[Task], t: float) -> float:
        influences = [self.compute_influence(task_i, other, t) for other in emergency_tasks if other.task_id != task_i.task_id]
        positive = [x for x in influences if x > 0]
        urgency = 1.0 / max(task_i.deadline - t, self.epsilon)
        return urgency + sum(positive)

    def feasible_idle_count(self, task: Task, t: float, scheduled: List[ScheduledTask]) -> int:
        busy = {item.group_id for item in scheduled if item.start <= t < item.finish}
        feasible = set(task.feasible_groups(self.groups))
        return len(feasible - busy)

    def compute_time_margin(self, emg_task: Task, group_id: int, t: float, scheduled: List[ScheduledTask]) -> float:
        running = next((x for x in scheduled if x.group_id == group_id and x.start <= t < x.finish), None)
        if running is None:
            return 1.0
        margins = []
        for gid in emg_task.feasible_groups(self.groups):
            current = next((x for x in scheduled if x.group_id == gid and x.start <= t < x.finish), None)
            if current is not None:
                margins.append(current.deadline - emg_task.deadline)
        if not margins:
            return 1.0
        m_min, m_max = min(margins), max(margins)
        if abs(m_max - m_min) < 1e-12:
            return 1.0
        return (running.deadline - emg_task.deadline - m_min) / (m_max - m_min)

    def compute_scarcity(self, emg_task: Task, interrupted_task: Task, t: float, scheduled: List[ScheduledTask]) -> float:
        emg_count = max(1, self.feasible_idle_count(emg_task, t, scheduled))
        regular_count = max(1, self.feasible_idle_count(interrupted_task, t, scheduled))
        return emg_count / regular_count

    def compute_replaceability(self, emg_task: Task, group_id: int, t: float, scheduled: List[ScheduledTask], task_lookup: Dict[int, Task]) -> float:
        running = next((x for x in scheduled if x.group_id == group_id and x.start <= t < x.finish), None)
        if running is None:
            return 1.0
        interrupted = task_lookup[running.task_id]
        scarcity = self.compute_scarcity(emg_task, interrupted, t, scheduled)
        scarcity_score = 1.0 / (1.0 + scarcity)
        return self.time_weight * self.compute_time_margin(emg_task, group_id, t, scheduled) + self.scarcity_weight * scarcity_score

    def select_emergency_task(self, emergency_queue: List[Task], t: float) -> Optional[Task]:
        if not emergency_queue:
            return None
        return max(emergency_queue, key=lambda task: self.compute_criticality(task, emergency_queue, t))

    def select_preemption_target(self, emg_task: Task, t: float, scheduled: List[ScheduledTask], task_lookup: Dict[int, Task]) -> Optional[int]:
        feasible = emg_task.feasible_groups(self.groups)
        if not feasible:
            return None
        idle = [gid for gid in feasible if not any(x.group_id == gid and x.start <= t < x.finish for x in scheduled)]
        if idle:
            return idle[0]
        return max(feasible, key=lambda gid: self.compute_replaceability(emg_task, gid, t, scheduled, task_lookup))
