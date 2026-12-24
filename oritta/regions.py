"""Ideal cone and reliable region (Eqs. 9, 10) with per-class quantile tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from .geometry import Frame, project


@dataclass
class Region:
    mask: torch.Tensor   # (B,) reliable
    z: torch.Tensor      # (B, D) projected features
    d_mu: torch.Tensor   # (B,) distance to the predicted ideal point


class QuantileState:
    """Running trust_ratio-quantile of ||z_tilde - mu_c|| per class (Appendix A.5)."""

    def __init__(self, K: int, trust_ratio: float, warmup: int, lr: float):
        self.trust_ratio = trust_ratio
        self.warmup = warmup
        self.lr = lr
        self.count: List[int] = [0] * K
        self.cutoff: List[Optional[float]] = [None] * K
        self.warm: List[List[float]] = [[] for _ in range(K)]


def reliable_region(features, pred, frame: Frame, cone_slope: float, t_min: float,
                    state: QuantileState) -> Region:
    z = project(features, frame)
    U = z - frame.omega.unsqueeze(0)
    t_all = U @ frame.v.T
    d_perp_all = torch.sqrt(((U ** 2).sum(dim=1, keepdim=True) - t_all ** 2).clamp(min=0.0) + 1e-12)
    d_mu_all = torch.cdist(z, frame.mu)

    B = z.size(0)
    idx = torch.arange(B, device=z.device)
    t = t_all[idx, pred]
    d_perp = d_perp_all[idx, pred]
    d_mu = d_mu_all[idx, pred]
    cone = (t > t_min) & (d_perp < cone_slope * t)

    trusted = torch.zeros(B, dtype=torch.bool, device=z.device)
    tau = state.trust_ratio
    for i, (in_cone, k, dist) in enumerate(zip(cone.cpu().tolist(), pred.cpu().tolist(),
                                                d_mu.cpu().tolist())):
        if not in_cone:
            continue
        if state.count[k] < state.warmup:
            trusted[i] = True
            state.warm[k].append(dist)
            state.count[k] += 1
            if state.count[k] == state.warmup:
                ws = sorted(state.warm[k])
                state.cutoff[k] = ws[max(1, int(len(ws) * tau)) - 1]
                state.warm[k] = []
        else:
            c = state.cutoff[k]
            if dist <= c:
                trusted[i] = True
                state.cutoff[k] = c * (1.0 - state.lr * (1.0 - tau))
            else:
                state.cutoff[k] = c * (1.0 + state.lr * tau)
            state.count[k] += 1

    return Region(mask=cone & trusted, z=z, d_mu=d_mu)
