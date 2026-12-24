#!/usr/bin/env python
"""Synthesize one anchor image per class from the source model (Appendix A.2).

Each anchor minimizes  CE(f(x), c) + lam_tv * TV(x)  over the pixels, starting from
Gaussian noise, with Adam and cosine decay. The image is clamped to the valid pixel
range after every step.

    python make_anchors.py --dataset imagenetc --arch resnet50 --norm gn \
        --out anchors/anchors_imagenetc_ceonly_pc1.pt
"""
from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from data import get_dataset_info
from models import build_model


def total_variation(x):
    dh = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs().mean()
    dw = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return dh + dw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="imagenetc")
    p.add_argument("--arch", default=None)
    p.add_argument("--norm", default="gn")
    p.add_argument("--device", default="cuda")
    p.add_argument("--iters", type=int, default=1000)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--lam_tv", type=float, default=1e-3)
    p.add_argument("--init_std", type=float, default=0.05)
    p.add_argument("--batch_classes", type=int, default=50)
    p.add_argument("--max_classes", type=int, default=0, help="0 = all classes")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    ds = get_dataset_info(args.dataset)
    K_all = ds["num_classes"]
    K = args.max_classes if args.max_classes > 0 else K_all
    H, W = ds["image_size"]
    C = 3
    arch = args.arch or ds["default_arch"]

    model = build_model(arch, K_all, device, norm=args.norm).eval()
    for q in model.parameters():
        q.requires_grad_(False)

    # Optimization runs in the model's input space; clamp keeps pixels in [0, 1].
    mean = torch.tensor(ds["mean"], device=device).view(1, C, 1, 1)
    std = torch.tensor(ds["std"], device=device).view(1, C, 1, 1)
    lo, hi = (0.0 - mean) / std, (1.0 - mean) / std

    def clamp_img(t):
        return torch.max(torch.min(t, hi), lo)

    out = torch.empty(K, 1, C, H, W)
    accs, confs = [], []
    t0 = time.time()

    for s in range(0, K, args.batch_classes):
        ids = list(range(s, min(s + args.batch_classes, K)))
        B = len(ids)
        target = torch.tensor(ids, device=device)

        x = clamp_img(torch.randn(B, C, H, W, device=device) * args.init_std)
        x = x.detach().requires_grad_(True)
        opt = torch.optim.Adam([x], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)

        for _ in range(args.iters):
            opt.zero_grad()
            loss = F.cross_entropy(model(x), target)
            if args.lam_tv > 0:
                loss = loss + args.lam_tv * total_variation(x)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                x.data = clamp_img(x.data)

        with torch.no_grad():
            prob = model(x).softmax(1)
            acc = (prob.argmax(1) == target).float().mean().item()
            conf = prob.gather(1, target.unsqueeze(1)).mean().item()
        accs.append(acc)
        confs.append(conf)
        out[s:s + B] = x.detach().unsqueeze(1).cpu()
        print(f"classes {ids[0]:4d}-{ids[-1]:4d}  acc={acc:.3f}  p(c)={conf:.3f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

    print(f"mean acc {sum(accs) / len(accs):.3f}   mean p(c) {sum(confs) / len(confs):.3f}")

    meta = dict(K=K, dataset=args.dataset, arch=arch, norm=args.norm, image_size=(H, W),
                objective="cross-entropy + total variation", lam_ce=1.0, lam_tv=args.lam_tv,
                lam_geo=0.0, iters=args.iters, lr=args.lr, schedule="cosine",
                init_std=args.init_std, batch_classes=args.batch_classes, seed=args.seed)
    path = args.out or f"anchors_{args.dataset}_ceonly_pc1.pt"
    torch.save({"anchors": out, "meta": meta}, path)
    print(f"saved {K} anchors -> {path}")


if __name__ == "__main__":
    main()
