"""Only the affine parameters of the normalization layers are adapted.

BatchNorm keeps its source running statistics (eval mode, momentum 0), since batch
statistics are degenerate at batch size 1.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch.nn as nn

_BN = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)


def is_norm_layer(m: nn.Module) -> bool:
    return isinstance(m, (nn.GroupNorm, nn.LayerNorm) + _BN)


def _excluded(name: str, patterns: Sequence[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in patterns)


def _enable_affine_grad(m: nn.Module) -> None:
    for p in (getattr(m, "weight", None), getattr(m, "bias", None)):
        if p is not None:
            p.requires_grad_(True)


def freeze_non_norm_params(model: nn.Module, exclude: Iterable[str] = ()) -> None:
    exclude = tuple(exclude)
    model.requires_grad_(False)
    for n, m in model.named_modules():
        if is_norm_layer(m) and not _excluded(n, exclude):
            _enable_affine_grad(m)


def configure_norm_layers(model: nn.Module, exclude: Iterable[str] = ()) -> None:
    exclude = tuple(exclude)
    for n, m in model.named_modules():
        if is_norm_layer(m) and not _excluded(n, exclude):
            _enable_affine_grad(m)
        if isinstance(m, _BN):
            m.eval()
            m.momentum = 0.0
            m.track_running_stats = True


def collect_norm_params(model: nn.Module, exclude: Iterable[str] = ()):
    exclude = tuple(exclude)
    params, names = [], []
    for n, m in model.named_modules():
        if not is_norm_layer(m) or _excluded(n, exclude):
            continue
        for pname in ("weight", "bias"):
            p = getattr(m, pname, None)
            if p is not None and p.requires_grad:
                params.append(p)
                names.append(f"{n}.{pname}")
    return params, names


def find_classifier(model: nn.Module):
    last = None
    for m in model.modules():
        if isinstance(m, nn.Linear):
            last = m
    return last


def freeze_classifier(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.Linear):
            m.weight.requires_grad_(False)
            if m.bias is not None:
                m.bias.requires_grad_(False)
