from __future__ import annotations

import math
from collections import deque
from statistics import mean, pstdev
from typing import Dict, Iterable, List

from .entities import ScheduledTask


class LoadFluencyModel:
    """Load balance and human-robot fluency model, corresponding to Section 3.2, Eq. (6)-(18)."""

    def __init__(self, group_ids: Iterable[int], config: Dict[str, float]):
        self.group_ids = list(group_ids)
        self.lambda_efficiency = config["lambda_efficiency"]
        self.alpha_fatigue = config["alpha_fatigue"]
        self.beta_recovery = config["beta_recovery"]
        self.fatigue_block_threshold = config.get("fatigue_block_threshold", 0.85)
        self.fatigue_recover_threshold = config.get("fatigue_recover_threshold", 0.35)
        self.max_continuous_work = config.get("max_continuous_work", 120.0)
        self.min_rest_time = config.get("min_rest_time", 20.0)
        self.omega_c = config["omega_c"]
        self.omega_hf = config["omega_hf"]
        self.omega_rf = config["omega_rf"]
        self.window = int(config["W"])
        self.fatigue = {gid: 0.0 for gid in self.group_ids}
        self.continuous_work = {gid: 0.0 for gid in self.group_ids}
        self.rest_until = {gid: 0.0 for gid in self.group_ids}
        self.activity = {gid: deque(maxlen=max(1, self.window)) for gid in self.group_ids}

    def worker_efficiency(self, group_id: int) -> float:
        return math.exp(-self.lambda_efficiency * self.fatigue[group_id])

    def update_fatigue(self, group_id: int, dt: float, is_working: bool) -> None:
        delta = self.alpha_fatigue * dt if is_working else -self.beta_recovery * dt
        self.fatigue[group_id] = max(0.0, min(1.0, self.fatigue[group_id] + delta))
        if is_working:
            self.continuous_work[group_id] += dt
            if self.fatigue[group_id] >= self.fatigue_block_threshold or self.continuous_work[group_id] >= self.max_continuous_work:
                recovery_time = max(0.0, (self.fatigue[group_id] - self.fatigue_recover_threshold) / max(self.beta_recovery, 1e-9))
                self.rest_until[group_id] = max(self.rest_until[group_id], self.min_rest_time, recovery_time)
        else:
            self.continuous_work[group_id] = 0.0
            if self.fatigue[group_id] <= self.fatigue_recover_threshold:
                self.rest_until[group_id] = 0.0
            else:
                self.rest_until[group_id] = max(0.0, self.rest_until[group_id] - dt)

    def can_accept_task(self, group_id: int, t: float) -> bool:
        if self.rest_until[group_id] > 0.0:
            return False
        if self.fatigue[group_id] >= self.fatigue_block_threshold:
            recovery_time = max(0.0, (self.fatigue[group_id] - self.fatigue_recover_threshold) / max(self.beta_recovery, 1e-9))
            self.rest_until[group_id] = max(self.min_rest_time, recovery_time)
            return False
        return True

    def rest_remaining(self, group_id: int) -> float:
        return max(0.0, self.rest_until[group_id])

    def record_activity(self, group_id: int, human_working: bool, robot_working: bool) -> None:
        self.activity[group_id].append((1 if human_working else 0, 1 if robot_working else 0))

    def robot_load(self, group_id: int, t: float, scheduled: List[ScheduledTask]) -> float:
        return sum(max(0.0, item.finish - max(t, item.start)) for item in scheduled if item.group_id == group_id and item.finish > t)

    def worker_load(self, group_id: int, t: float, scheduled: List[ScheduledTask]) -> float:
        return self.robot_load(group_id, t, scheduled) / max(self.worker_efficiency(group_id), 1e-9)

    def group_load(self, group_id: int, t: float, scheduled: List[ScheduledTask]) -> float:
        return max(self.robot_load(group_id, t, scheduled), self.worker_load(group_id, t, scheduled))

    def fluency(self, group_id: int) -> float:
        hist = list(self.activity[group_id])
        if not hist:
            return 0.5
        human_idle = sum(1 for h, _ in hist if h == 0) / len(hist)
        robot_idle = sum(1 for _, r in hist if r == 0) / len(hist)
        concurrent = sum(1 for h, r in hist if h == 1 and r == 1) / len(hist)
        return max(0.0, min(1.0, self.omega_c * concurrent + self.omega_hf * (1.0 - human_idle) + self.omega_rf * (1.0 - robot_idle)))

    def system_balance(self, t: float, scheduled: List[ScheduledTask]) -> float:
        loads = [self.group_load(gid, t, scheduled) for gid in self.group_ids]
        avg = mean(loads) if loads else 0.0
        if avg <= 1e-9:
            return 1.0
        return max(0.0, 1.0 - pstdev(loads) / (avg + 1e-9))

    def assignment_priority(self, group_id: int, t: float, scheduled: List[ScheduledTask]) -> float:
        loads = {gid: self.group_load(gid, t, scheduled) for gid in self.group_ids}
        fluencies = {gid: self.fluency(gid) for gid in self.group_ids}
        load_values = list(loads.values())
        fluency_values = list(fluencies.values())
        l_min, l_max = min(load_values), max(load_values)
        f_min, f_max = min(fluency_values), max(fluency_values)
        load_priority = 1.0 if abs(l_max - l_min) < 1e-12 else (l_max - loads[group_id]) / (l_max - l_min)
        fluency_priority = 1.0 if abs(f_max - f_min) < 1e-12 else (fluencies[group_id] - f_min) / (f_max - f_min)
        balance = self.system_balance(t, scheduled)
        return balance * fluency_priority + (1.0 - balance) * load_priority
