from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from src.environment.compute_allocator import ComputeAllocator
from src.environment.emergency_scheduler import EmergencyScheduler
from src.environment.entities import Scenario, ScheduledTask, Task
from src.environment.load_fluency_model import LoadFluencyModel
from src.environment.trust_model import TrustModel
from src.utils.action_mask import has_legal_action, legal_group_mask


class HRCEnv:
    """Event-driven human-robot collaborative scheduling environment."""

    def __init__(self, scenario: Scenario, config: Dict):
        self.scenario = scenario
        self.config = config
        self.group_ids = [g.group_id for g in scenario.groups]
        self.task_lookup = {t.task_id: t for t in scenario.tasks}
        self.trust = TrustModel(self.group_ids, **config["trust"])
        self.compute = ComputeAllocator(config["compute"], scenario.n_servers)
        self.load_fluency = LoadFluencyModel(self.group_ids, config["load_fluency"])
        self.emergency = EmergencyScheduler(scenario.groups, config["emergency"])
        self.reset()

    def reset(self) -> Dict:
        self.t = 0.0
        self.scheduled: List[ScheduledTask] = []
        self.completed: set[int] = set()
        self.available_regular = {task.task_id for task in self.scenario.tasks if not task.is_emergency and not task.predecessors}
        self.waiting_regular = {task.task_id for task in self.scenario.tasks if not task.is_emergency and task.predecessors}
        self.waiting_emergency = {task.task_id for task in self.scenario.tasks if task.is_emergency}
        self.ready_emergency: List[int] = []
        self.metrics_history: List[Dict[str, float]] = []
        return self.state()

    def state(self) -> Dict:
        loads = {gid: self.load_fluency.group_load(gid, self.t, self.scheduled) for gid in self.group_ids}
        fluency = {gid: self.load_fluency.fluency(gid) for gid in self.group_ids}
        available_compute = {sid: self.config["compute"]["R_v_max"] for sid in range(self.scenario.n_servers)}
        return {
            "time": self.t,
            "trust": self.trust.get_all(),
            "loads": loads,
            "fluency": fluency,
            "fatigue": dict(self.load_fluency.fatigue),
            "rest_remaining": {gid: self.load_fluency.rest_remaining(gid) for gid in self.group_ids},
            "available_compute": available_compute,
            "ready_emergency": list(self.ready_emergency),
            "completed": len(self.completed),
        }

    def _release_emergency(self) -> None:
        arriving = [tid for tid in self.waiting_emergency if self.task_lookup[tid].arrival_time <= self.t]
        for tid in sorted(arriving):
            self.waiting_emergency.remove(tid)
            self.ready_emergency.append(tid)

    def _finish_tasks_until(self, new_t: float) -> None:
        dt = max(0.0, new_t - self.t)
        busy_groups = {x.group_id for x in self.scheduled if x.start <= self.t < x.finish}
        for gid in self.group_ids:
            self.load_fluency.update_fatigue(gid, dt, gid in busy_groups)
            self.load_fluency.record_activity(gid, gid in busy_groups, gid in busy_groups)
        self.t = new_t
        just_finished = [x for x in self.scheduled if x.finish <= self.t and x.task_id not in self.completed]
        for item in just_finished:
            self.completed.add(item.task_id)
            task = self.task_lookup[item.task_id]
            expected = task.expected_robot_time or min(task.duration_by_group.values())
            self.trust.update_trust(item.group_id, self.trust.get_r_R(item.duration, expected))
        newly_available = [
            tid for tid in self.waiting_regular
            if all(pred in self.completed for pred in self.task_lookup[tid].predecessors)
        ]
        for tid in newly_available:
            self.waiting_regular.remove(tid)
            self.available_regular.add(tid)
        self._release_emergency()

    def _next_event_time(self) -> Optional[float]:
        eps = 1e-9
        candidates = [x.finish for x in self.scheduled if x.finish > self.t + eps and x.task_id not in self.completed]
        candidates.extend(self.task_lookup[tid].arrival_time for tid in self.waiting_emergency if self.task_lookup[tid].arrival_time > self.t + eps)
        candidates.extend(self.t + self.load_fluency.rest_remaining(gid) for gid in self.group_ids if self.load_fluency.rest_remaining(gid) > eps)
        candidates = [c for c in candidates if c > self.t + eps]
        return min(candidates) if candidates else None

    def next_task(self) -> Optional[Task]:
        self._release_emergency()
        if self.ready_emergency:
            selected = self.emergency.select_emergency_task([self.task_lookup[tid] for tid in self.ready_emergency], self.t)
            return selected
        ready = [self.task_lookup[tid] for tid in self.available_regular if self.task_lookup[tid].release_time <= self.t]
        if not ready:
            return None
        return min(ready, key=lambda task: (task.deadline, task.job_id, task.op_id))

    def legal_mask(self, task: Task) -> List[bool]:
        return legal_group_mask(task, self.scenario.groups, self.t, self.scheduled, self.completed, self.load_fluency)

    def dispatch(self, task: Task, group_id: int) -> ScheduledTask:
        group = self.scenario.groups[group_id]
        duration = task.duration_by_group[group_id]
        demand = self.compute.compute_demand(task, group_id, self.trust)
        allocation = self.compute.allocate([(task, group_id, group.server_id, self.t, duration)], self.trust)[task.task_id]
        item = ScheduledTask(
            task.task_id,
            group_id,
            group.server_id,
            self.t,
            self.t + duration,
            duration,
            task.deadline,
            task.is_emergency,
            demand,
            allocation,
            self.load_fluency.fatigue[group_id],
            self.load_fluency.rest_remaining(group_id),
        )
        self.scheduled.append(item)
        if task.is_emergency and task.task_id in self.ready_emergency:
            self.ready_emergency.remove(task.task_id)
        elif task.task_id in self.available_regular:
            self.available_regular.remove(task.task_id)
        return item

    def step(self, policy) -> Tuple[Dict, float, bool, Dict]:
        while True:
            task = self.next_task()
            if task is not None and has_legal_action(self.legal_mask(task)):
                break
            next_t = self._next_event_time()
            if next_t is None:
                done = len(self.completed) == len(self.scenario.tasks)
                return self.state(), 0.0, done, {"reason": "no_event"}
            self._finish_tasks_until(next_t)

        before_makespan = max((x.finish for x in self.scheduled), default=self.t)
        before_balance = self.load_fluency.system_balance(self.t, self.scheduled)
        before_fluency = sum(self.load_fluency.fluency(gid) for gid in self.group_ids) / len(self.group_ids)
        mask = self.legal_mask(task)
        group_id = policy.select_action(self.state(), task, self.scenario.groups, self.scheduled, mask, self)
        if not mask[group_id]:
            legal = [idx for idx, ok in enumerate(mask) if ok]
            group_id = legal[0]
        item = self.dispatch(task, group_id)
        after_makespan = max((x.finish for x in self.scheduled), default=self.t)
        after_balance = self.load_fluency.system_balance(self.t, self.scheduled)
        after_fluency = sum(self.load_fluency.fluency(gid) for gid in self.group_ids) / len(self.group_ids)
        reward = (
            -self.config["reward"]["omega_1"] * (after_makespan - before_makespan)
            + self.config["reward"]["omega_2"] * (after_balance - before_balance)
            + self.config["reward"]["omega_3"] * (after_fluency - before_fluency)
        )
        done = len(self.completed) == len(self.scenario.tasks)
        return self.state(), reward, done, {"scheduled": item}

    def run(self, policy, max_steps: int = 100000) -> List[ScheduledTask]:
        steps = 0
        while steps < max_steps:
            _, _, done, info = self.step(policy)
            steps += 1
            if done:
                break
            if info.get("reason") == "no_event" and self.next_task() is None:
                break
        # Advance to final completion so all scheduled tasks are marked completed.
        while True:
            next_t = self._next_event_time()
            if next_t is None:
                break
            self._finish_tasks_until(next_t)
        return self.scheduled
