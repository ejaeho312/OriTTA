"""Angular, radial and alignment losses (Eqs. 11-13)."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .geometry import Frame


def angular_loss(z: torch.Tensor, target: torch.Tensor, frame: Frame, tau: float) -> torch.Tensor:
    """Cross-entropy toward the predicted class on logits -d_perp / tau."""
    U = z - frame.omega.unsqueeze(0)
    t = U @ frame.v.T
    d_perp = torch.sqrt(((U ** 2).sum(dim=1, keepdim=True) - t ** 2).clamp(min=0.0) + 1e-12)
    return F.cross_entropy(-d_perp / tau, target)


def radial_loss(z: torch.Tensor, omega: torch.Tensor, radius: float, r: int) -> torch.Tensor:
    """(1/r) max(0, ||u|| - (s + delta))^2."""
    u = (z - omega.unsqueeze(0)).norm(dim=1)
    return (torch.clamp(u - radius, min=0.0) ** 2).mean() / r


def align_loss(feats: Dict[int, torch.Tensor], mu: torch.Tensor, r: int) -> Optional[torch.Tensor]:
    """Mean over the selected classes of (1/r) ||proj(f(m_c)) - mu_c||^2."""
    total = sum(z.shape[0] for z in feats.values())
    if total == 0:
        return None
    terms = [(z.shape[0] / total) * ((z.mean(dim=0) - mu[c]) ** 2).sum() / r
             for c, z in feats.items() if z.shape[0] > 0]
    return torch.stack(terms).sum()
