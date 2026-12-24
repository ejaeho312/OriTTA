"""Collapse detector on the bank share (Section 3.4)."""
from __future__ import annotations

from typing import List, Optional


class CollapseDetector:
    def __init__(self, tau: float):
        self.tau = float(tau)
        self.n_resets = 0
        self._corr = ""
        self._corr_start = 0
        self._fires: List[int] = []

    def fires(self, share: Optional[float]) -> bool:
        return share is not None and share > self.tau

    def note_reset(self, step: int) -> None:
        self.n_resets += 1
        self._fires.append(step)

    def mark_corruption(self, name: str, step: int) -> None:
        self._corr, self._corr_start, self._fires = name, step, []

    def corruption_stats(self) -> dict:
        return dict(n_resets=len(self._fires),
                    offsets=[f - self._corr_start for f in self._fires])
