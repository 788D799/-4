from __future__ import annotations

from statistics import mean
from typing import Dict, List

from src.environment.entities import ScheduledTask, Task


def summarize_schedule(scheduled: List[ScheduledTask], all_tasks: List[Task]) -> Dict[str, float]:
    makespan = max((x.finish for x in scheduled), default=0.0)
    regular_ids = {t.task_id for t in all_tasks if not t.is_emergency}
    emergency_ids = {t.task_id for t in all_tasks if t.is_emergency}
    finish_by_task = {x.task_id: x.finish for x in scheduled}
    deadline_by_task = {t.task_id: t.deadline for t in all_tasks}
    regular_late = [tid for tid in regular_ids if finish_by_task.get(tid, float("inf")) > deadline_by_task[tid]]
    emergency_late = [tid for tid in emergency_ids if finish_by_task.get(tid, float("inf")) > deadline_by_task[tid]]
    compute_rates = [x.compute_allocated / x.compute_demand for x in scheduled if x.compute_demand > 0]
    emergency_response = [
        x.start - next(t.arrival_time for t in all_tasks if t.task_id == x.task_id)
        for x in scheduled
        if x.is_emergency
    ]
    fatigue_values = [x.fatigue_at_start for x in scheduled]
    rest_blocked = [x for x in scheduled if x.rest_remaining_at_start > 0]
    return {
        "scheduled_tasks": float(len(scheduled)),
        "total_tasks": float(len(all_tasks)),
        "makespan": makespan,
        "regular_deadline_violation_rate": len(regular_late) / max(1, len(regular_ids)),
        "emergency_deadline_violation_rate": len(emergency_late) / max(1, len(emergency_ids)),
        "average_compute_satisfaction": mean(compute_rates) if compute_rates else 1.0,
        "average_emergency_response_time": mean(emergency_response) if emergency_response else 0.0,
        "average_fatigue_at_start": mean(fatigue_values) if fatigue_values else 0.0,
        "rest_constraint_violations": float(len(rest_blocked)),
    }
