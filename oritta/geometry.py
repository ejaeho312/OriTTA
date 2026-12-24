"""Class axes, recentered origin and projection onto the ideal subspace (Section 3.1)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class Frame:
    omega: torch.Tensor              # (D,)   recentered origin
    v: torch.Tensor                  # (K, D) unit class axes
    V_pinv: torch.Tensor             # (D, K)
    mu: Optional[torch.Tensor] = None  # (K, D) ideal points
    project: bool = True


def class_axes(classifier: nn.Linear) -> torch.Tensor:
    """v_c = (w_c - w_bar) / ||w_c - w_bar||  (Eq. 1)."""
    W = classifier.weight.detach()
    Wc = W - W.mean(dim=0).unsqueeze(0)
    return Wc / Wc.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)


def ridge_origin(classifier: nn.Linear, centroid: torch.Tensor, lam: float) -> torch.Tensor:
    """omega = argmin_z ||V z + beta||^2 + lam ||z - centroid||^2  (Eq. 5)."""
    W = classifier.weight.detach().double()
    b = (classifier.bias.detach().double() if classifier.bias is not None
         else torch.zeros(W.shape[0], dtype=torch.double, device=W.device))
    Wc = W - W.mean(dim=0, keepdim=True)
    wn = Wc.norm(dim=1, keepdim=True).clamp(min=1e-8)
    V = Wc / wn
    beta = (b - b.mean()) / wn.squeeze(1)
    D = V.shape[1]
    a = centroid.detach().double().to(W.device)
    A = V.t() @ V + lam * torch.eye(D, device=W.device, dtype=torch.double)
    return torch.linalg.solve(A, lam * a - V.t() @ beta).float()


def project(z: torch.Tensor, frame: Frame) -> torch.Tensor:
    """z_tilde = omega + P (z - omega)  (Eq. 6)."""
    if not frame.project:
        return z
    delta = z - frame.omega.unsqueeze(0)
    return frame.omega.unsqueeze(0) + (delta @ frame.V_pinv) @ frame.v
