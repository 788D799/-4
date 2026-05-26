from __future__ import annotations

from typing import Dict, Iterable


class TrustModel:
    """Beta-Bayesian trust update model, corresponding to Section 3.1, Eq. (1)."""

    def __init__(self, group_ids: Iterable[int], alpha_0: float, beta_0: float, w_s: float, w_f: float):
        self.alpha = {gid: float(alpha_0) for gid in group_ids}
        self.beta = {gid: float(beta_0) for gid in group_ids}
        self.w_s = float(w_s)
        self.w_f = float(w_f)

    def get_trust(self, group_id: int) -> float:
        a = self.alpha[group_id]
        b = self.beta[group_id]
        return a / (a + b)

    def get_all(self) -> Dict[int, float]:
        return {gid: self.get_trust(gid) for gid in self.alpha}

    def get_trust_max(self) -> float:
        return max(self.get_all().values())

    def get_trust_min(self) -> float:
        return min(self.get_all().values())

    def get_r_R(self, actual_time: float, expected_time: float) -> float:
        if expected_time <= 0:
            return 1.0
        if actual_time <= expected_time:
            return 1.0
        return max(0.0, min(1.0, expected_time / actual_time))

    def update_trust(self, group_id: int, r_R: float) -> None:
        r_R = max(0.0, min(1.0, r_R))
        self.alpha[group_id] += self.w_s * r_R
        self.beta[group_id] += self.w_f * (1.0 - r_R)
