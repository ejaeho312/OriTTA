"""Memory bank with one input per class, and the round-robin cursor for L_align."""
from __future__ import annotations

from typing import List, Optional

import torch


class MemoryBank:
    def __init__(self, K: int, device):
        self.K = K
        self.device = device
        self.slots: List[Optional[torch.Tensor]] = [None] * K

    def insert(self, x: torch.Tensor, c: int) -> None:
        if x.dim() == 4:
            if x.shape[0] != 1:
                raise ValueError("insert expects a single input")
            x = x[0]
        self.slots[c] = x.detach()

    def get(self, c: int) -> Optional[torch.Tensor]:
        x = self.slots[c]
        return None if x is None else x.unsqueeze(0).to(self.device)

    def nonempty(self) -> List[int]:
        return [c for c in range(self.K) if self.slots[c] is not None]

    def clear(self) -> None:
        self.slots = [None] * self.K


class RoundRobin:
    def __init__(self, K: int):
        self.K = K
        self.ptr = 0

    def pick(self, bank: MemoryBank, n: int) -> List[int]:
        nonempty = set(bank.nonempty())
        if n <= 0 or not nonempty:
            return []
        picked, scanned, c = [], 0, self.ptr % self.K
        while len(picked) < n and scanned < self.K:
            if c in nonempty:
                picked.append(c)
            c = (c + 1) % self.K
            scanned += 1
        self.ptr = c
        return picked
