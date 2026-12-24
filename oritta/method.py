"""OriTTA: adaptation of the normalization affines inside the recentered frame."""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .config import OriTTAConfig
from .geometry import Frame, class_axes, project, ridge_origin
from .losses import align_loss, angular_loss, radial_loss
from .memory import MemoryBank, RoundRobin
from .norm import (collect_norm_params, configure_norm_layers, find_classifier,
                   freeze_classifier, freeze_non_norm_params)
from .regions import QuantileState, Region, reliable_region
from .reset import CollapseDetector


def load_anchors(path: str) -> torch.Tensor:
    blob = torch.load(path, map_location="cpu")
    x = blob["anchors"] if isinstance(blob, dict) else blob
    return x[:, 0] if x.dim() == 5 else x          # (K, C, H, W)


class OriTTA(nn.Module):
    def __init__(self, model: nn.Module, cfg: OriTTAConfig):
        super().__init__()
        self.cfg = cfg
        exclude = tuple(s.strip() for s in cfg.norm_exclude.split(",") if s.strip())
        freeze_non_norm_params(model, exclude=exclude)
        configure_norm_layers(model, exclude=exclude)
        freeze_classifier(model)
        self.model = model

        self.classifier = find_classifier(model)
        if self.classifier is None:
            raise RuntimeError("no linear classifier found")
        self._feat: Optional[torch.Tensor] = None
        self._hook = self.classifier.register_forward_hook(
            lambda _m, inp, _o: setattr(self, "_feat", inp[0]))

        self.params, _ = collect_norm_params(model, exclude=exclude)
        if not self.params:
            raise RuntimeError("no trainable normalization parameters")
        self.optimizer = self._make_optimizer()
        device = next(model.parameters()).device
        self.device = device

        # ---- frame: axes, origin, radius, ideal points ----
        v = class_axes(self.classifier)
        self.K, D = v.shape
        anchors = load_anchors(cfg.anchor_path)
        feats = []
        with torch.no_grad():
            for i in range(0, anchors.shape[0], 250):
                self.model(anchors[i:i + 250].to(device))
                feats.append(self._feat.detach())
        f_anchor = torch.cat(feats)
        centroid = f_anchor.mean(dim=0)
        lam = cfg.ridge_lambda if cfg.ridge_lambda > 0 else self.K / 100.0
        if cfg.origin == "zero":
            omega = torch.zeros_like(centroid).to(device).to(v.dtype)
        elif cfg.origin == "centroid":
            omega = centroid.to(device).to(v.dtype)
        else:
            omega = ridge_origin(self.classifier, centroid, lam).to(device).to(v.dtype)
        self.frame = Frame(omega=omega, v=v, V_pinv=torch.linalg.pinv(v), project=cfg.project)

        with torch.no_grad():
            za = project(f_anchor, self.frame)
            self.s = float((za - omega.unsqueeze(0)).norm(dim=1).median())
            self.frame.mu = omega.unsqueeze(0) + self.s * v
            dd = torch.cdist(self.frame.mu, self.frame.mu)
            dd.fill_diagonal_(float("inf"))
            self.delta = cfg.radial_slack * float(dd.min(dim=1).values.median())
        self.r = min(self.K - 1, D)
        self.cone_slope = cfg.cone_c * (self.r ** 0.5)
        print(f"[frame]  origin={cfg.origin}  lambda={lam:g}  |omega|={float(omega.norm()):.3f}  "
              f"s={self.s:.3f}  delta={self.delta:.3f}  r={self.r}  kappa={self.cone_slope:.3f}  "
              f"projection={'on' if cfg.project else 'off'}")

        # ---- state ----
        self.qstate = self._new_qstate()
        self._anchors = anchors.to(device)
        self.bank = MemoryBank(self.K, device)
        self._seed_bank()
        self.cursor = RoundRobin(self.K)

        bs = max(1, int(cfg.batch_size))
        per = lambda frames: max(1, -(-int(frames) // bs))       # frames -> steps
        self._align_every = per(cfg.align_period)
        self._probe_every = per(cfg.probe_period)
        self._grace = per(cfg.reset_grace)

        self.detector: Optional[CollapseDetector] = None
        self._source = [p.detach().clone() for p in self.params]
        if cfg.reset:
            self.detector = CollapseDetector(cfg.reset_tau)
        self._last_reset = 0
        self._bank_stats: Dict[str, float] = {}

        self.step = 0
        self.last_region: Optional[Region] = None
        self._run_correct = 0
        self._run_total = 0
        self._acc_window: deque = deque(maxlen=1000)
        self._rel_n = 0
        self._rel_tot = 0

    # ---------------------------------------------------------------------
    def _make_optimizer(self):
        cfg = self.cfg
        if cfg.optim == "sgd":
            return torch.optim.SGD(self.params, lr=cfg.lr, momentum=0.9,
                                   weight_decay=cfg.weight_decay)
        return torch.optim.Adam(self.params, lr=cfg.lr, betas=(cfg.beta1, 0.999),
                                weight_decay=cfg.weight_decay)

    def _new_qstate(self) -> QuantileState:
        c = self.cfg
        return QuantileState(self.K, c.trust_ratio, c.warmup, c.quantile_lr)

    def _seed_bank(self) -> None:
        for c in range(self.K):
            self.bank.insert(self._anchors[c], c)

    @torch.no_grad()
    def _reset(self) -> None:
        for p, s in zip(self.params, self._source):
            p.data.copy_(s)
        self.optimizer = self._make_optimizer()
        self.bank.clear()
        self._seed_bank()
        self.qstate = self._new_qstate()
        self.cursor.ptr = 0
        self._last_reset = self.step

    @torch.no_grad()
    def _probe(self) -> None:
        """Re-classify the bank and measure the bank share (Eq. 14)."""
        self._bank_stats = {}
        ids = self.bank.nonempty()
        if len(ids) < 2:
            return
        xb = torch.cat([self.bank.get(c) for c in ids], dim=0)
        lab = torch.tensor(ids, device=xb.device)
        pb = torch.cat([self.model(xb[i:i + 256]).argmax(dim=1)
                        for i in range(0, xb.shape[0], 256)])
        self._bank_stats = dict(
            n=len(ids),
            share=float(torch.bincount(pb, minlength=self.K).max().item() / pb.numel()),
            acc=float((pb == lab).float().mean().item()))

    def _check_reset(self) -> None:
        if self.detector is None or self.step % self._probe_every != 0:
            return
        if self.step - self._last_reset < self._grace:
            return
        b = self._bank_stats
        share = b.get("share") if (b and b.get("n", 0) >= 0.5 * self.K) else None
        if not self.detector.fires(share):
            return
        off = self.step - self.detector._corr_start
        print(f"  [RESET #{self.detector.n_resets + 1}] step {self.step}  "
              f"corruption={self.detector._corr} (+{off} into it)  share={share:.3f}", flush=True)
        self._reset()
        self.detector.note_reset(self.step)

    def _repass(self, x: torch.Tensor) -> torch.Tensor:
        self.model(x)
        return project(self._feat, self.frame)

    # ---------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_and_adapt(x)

    @torch.enable_grad()
    def forward_and_adapt(self, x: torch.Tensor) -> torch.Tensor:
        self.step += 1
        cfg = self.cfg

        logits = self.model(x)
        pred = logits.argmax(dim=1).detach()
        region = reliable_region(self._feat, pred, self.frame, self.cone_slope, cfg.t_min,
                                 self.qstate)
        self.last_region = region
        self._rel_n += int(region.mask.sum().item())
        self._rel_tot += int(region.mask.numel())

        loss = logits.new_zeros(())
        if cfg.w_ang > 0 and region.mask.sum() > 0:
            l_ang = angular_loss(region.z[region.mask], pred[region.mask], self.frame,
                                 cfg.tau0 * self.s ** 0.5)
            loss = loss + cfg.w_ang * l_ang

        if cfg.w_align > 0 and self.step % self._align_every == 0:
            feats = {}
            for c in self.cursor.pick(self.bank, cfg.align_classes):
                m = self.bank.get(c)
                if m is not None:
                    feats[c] = self._repass(m)
            l_align = align_loss(feats, self.frame.mu, self.r)
            if l_align is not None:
                loss = loss + cfg.w_align * l_align

        if cfg.w_rad > 0 and region.mask.any():
            l_rad = radial_loss(region.z[region.mask], self.frame.omega, self.s + self.delta, self.r)
            if float(l_rad.detach()) > 1e-9:        # skip an inert term
                loss = loss + cfg.w_rad * l_rad

        if loss.requires_grad and float(loss.item()) != 0.0:
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        if self.step % self._probe_every == 0:
            self._probe()
        self._check_reset()

        # bank admission, after the probe and the reset check
        with torch.no_grad():
            p = logits.softmax(dim=1)
            H = -(p * (p + 1e-12).log()).sum(dim=1)
            admit = H < cfg.entropy_margin * math.log(self.K)
        idx = torch.nonzero(admit).flatten()
        if idx.numel() > 1:                          # keep the sample closest to mu_c
            idx = idx[torch.argsort(region.d_mu[idx].detach(), descending=True)]
        for i in idx.tolist():
            self.bank.insert(x[i:i + 1], int(pred[i].item()))

        if self.step % self._probe_every == 0:
            self._log()
        return logits

    # ---------------------------------------------------------------------
    def _log(self) -> None:
        acc = self._run_correct / self._run_total if self._run_total else 0.0
        wacc = sum(self._acc_window) / len(self._acc_window) if self._acc_window else 0.0
        rel = self._rel_n / self._rel_tot if self._rel_tot else 0.0
        self._rel_n = self._rel_tot = 0
        b = self._bank_stats
        bank = (f"  bank[n={b['n']} share={b['share']:.3f} acc={b['acc']:.3f}]" if b else "")
        nres = self.detector.n_resets if self.detector is not None else 0
        print(f"  [oritta] step {self.step:>6d}  acc={acc:.4f}({self._run_total})  wacc={wacc:.3f}"
              f"  reliable={rel:.3f}{bank}  resets={nres}", flush=True)

    def note_correct(self, correct: bool) -> None:
        self._run_total += 1
        self._run_correct += int(correct)
        self._acc_window.append(int(correct))

    def reset_running_acc(self) -> None:
        self._run_correct = self._run_total = 0
        self._acc_window.clear()

    def close(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self._feat = None
        self.bank.clear()
