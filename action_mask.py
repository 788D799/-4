from __future__ import annotations

from typing import Iterable, List, Optional

from src.environment.entities import Group, ScheduledTask, Task


def legal_group_mask(task: Task, groups: List[Group], t: float, scheduled: List[ScheduledTask], completed: set[int], load_fluency=None) -> List[bool]:
    if any(pred not in completed for pred in task.predecessors):
        return [False for _ in groups]
    feasible = set(task.cached_feasible_groups or task.feasible_groups(groups))
    base_mask = []
    rested_mask = []
    for group in groups:
        busy = any(item.group_id == group.group_id and item.start <= t < item.finish for item in scheduled)
        base_ok = group.group_id in feasible and not busy
        rested = True if load_fluency is None else load_fluency.can_accept_task(group.group_id, t)
        base_mask.append(base_ok)
        rested_mask.append(base_ok and rested)
    if any(rested_mask):
        return rested_mask
    return base_mask


def has_legal_action(mask: Iterable[bool]) -> bool:
    return any(mask)
