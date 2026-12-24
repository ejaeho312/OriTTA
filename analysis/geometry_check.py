#!/usr/bin/env python
"""Geometry of the source models: Table 7 and the figures quoted in Section 1.

The frame is built by OriTTA itself, so every quantity is the one the method uses.

    python analysis/geometry_check.py              # all four settings
    python analysis/geometry_check.py --only c100
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data import get_dataset_info  # noqa: E402
from models import build_model  # noqa: E402
from oritta import OriTTA, OriTTAConfig  # noqa: E402

SETTINGS = {
    "c10":  ("cifar10c", "wrn", "bn", "anchors/anchors_cifar10c_ceonly_pc1.pt", ""),
    "c100": ("cifar100c", "wrn", "bn", "anchors/anchors_cifar100c_ceonly_pc1.pt", ""),
    "rn50": ("imagenetc", "resnet50", "gn", "anchors/anchors_imagenetc_ceonly_pc1.pt", ""),
    "vit":  ("imagenetc", "vit_base_patch16_224", "ln", "anchors/anchors_imagenetc_vit_ceonly_pc1.pt", "norm"),
}


def pairwise(M: torch.Tensor):
    """RMS deviation of the pairwise cosines from -1/(K-1), and the mean pairwise angle."""
    K = M.shape[0]
    D = F.normalize(M.float(), dim=1)
    iu = torch.triu_indices(K, K, 1, device=D.device)
    cos = (D @ D.t())[iu[0], iu[1]].clamp(-1, 1)
    return ((cos + 1.0 / (K - 1)) ** 2).mean().sqrt().item(), torch.rad2deg(torch.arccos(cos)).mean().item()


def axis_and_cone(U: torch.Tensor, v: torch.Tensor, t_min: float, kappa: float):
    """Median cosine of u_c with its own axis v_c, and the fraction inside the ideal cone."""
    t = (U * v).sum(1)
    d_perp = (U.norm(dim=1) ** 2 - t ** 2).clamp(min=0).sqrt()
    inside = (t > t_min) & (d_perp < kappa * t)
    return F.cosine_similarity(U, v, dim=1).median().item(), inside.float().mean().item()


@torch.no_grad()
def anchor_features(m: OriTTA) -> torch.Tensor:
    out = []
    for i in range(0, m._anchors.shape[0], 250):
        m.model(m._anchors[i:i + 250])
        out.append(m._feat.detach().float())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", default=list(SETTINGS))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for key in args.only:
        dataset, arch, norm, anchor_path, excl = SETTINGS[key]
        K = get_dataset_info(dataset)["num_classes"]
        model = build_model(arch, K, dev, norm=norm)
        m = OriTTA(model, OriTTAConfig(num_classes=K, anchor_path=anchor_path,
                                       norm_exclude=excl, reset=False)).to(dev)
        fr, s, cfg = m.frame, m.s, m.cfg
        W = m.classifier.weight.detach().float()
        v, om = fr.v.float(), fr.omega.float()
        P = lambda Z: (Z @ fr.V_pinv) @ fr.v            # projection through the raw origin
        Za = anchor_features(m)                          # prototypes z_c^a
        PZa = P(Za)                                      # after projection, seen from P(0)
        Uom = P(Za - om)                                 # after projection, seen from omega
        D = W.shape[1]

        w_bar = W.mean(0)
        share = (w_bar.norm() / W.norm(dim=1)).median().item()
        dev_w, ang_w = pairwise(W)
        dev_v, _ = pairwise(v)
        dev_0, _ = pairwise(Za)
        dev_p, _ = pairwise(PZa)
        dev_om, _ = pairwise(Uom)
        ax_0, cone_0 = axis_and_cone(PZa, v, cfg.t_min, m.cone_slope)
        ax_om, cone_om = axis_and_cone(Uom, v, cfg.t_min, m.cone_slope)
        Pom = P(om[None])[0]

        print(f"\n== {key.upper()}  K={K}  D={D}  r={m.r}  invisible dims D-r={D - m.r}  s={s:.3f}")
        print(f"  shift        |omega|={om.norm():.2f}  |omega|/s={om.norm() / s:.2f}  "
              f"|P omega|/s={Pom.norm() / s:.2f}  |P omega|/|omega|={Pom.norm() / om.norm():.2f}  r/D={m.r / D:.2f}")
        print(f"  rows         dev(w_c)={dev_w:.2f}  dev(v_c)={dev_v:.2f}  "
              f"mean angle of raw rows={ang_w:.1f} deg  |w_bar|/|w_c| (median)={share:.2f}")
        print(f"  prototypes   pairwise dev: at 0 {dev_0:.2f}  proj. {dev_p:.2f}  at omega {dev_om:.2f}")
        print(f"               axis: at 0 {ax_0:.2f}  at omega {ax_om:.2f}")
        print(f"               in cone: at 0 {cone_0:.2f}  at omega {cone_om:.2f}")
        m.close()
        del m, model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
