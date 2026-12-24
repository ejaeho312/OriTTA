"""Run OriTTA on a corruption benchmark (episodic or continual)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch

from data import get_dataset_info
from models import build_model
from oritta import OriTTA, OriTTAConfig

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_ARCH_ALIAS = {"vit": "vit_base_patch16_224", "vit_b16": "vit_base_patch16_224"}


def build_config(args, num_classes: int) -> OriTTAConfig:
    bs = args.batch_size
    scale = {"sqrt": bs ** 0.5, "linear": bs, "none": 1}[args.lr_scale]
    return OriTTAConfig(
        num_classes=num_classes, lr=args.lr * scale, optim=args.optim, batch_size=bs,
        norm_exclude=args.norm_exclude, anchor_path=args.anchor_path,
        origin=args.origin, ridge_lambda=args.ridge_lambda, project=not args.no_proj,
        w_ang=args.w_ang, w_align=args.w_align, w_rad=args.w_rad,
        reset=args.reset, reset_tau=args.reset_tau)


def evaluate(method, loader, device):
    correct = total = n_rel = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        hit = method(x).argmax(1) == y
        correct += int(hit.sum().item())
        total += y.size(0)
        for h in hit.tolist():
            method.note_correct(bool(h))
        n_rel += int(method.last_region.mask.sum().item())
    return {"accuracy": correct / total if total else 0.0, "total": total, "n_reliable": n_rel}


def input_normalize(args) -> bool:
    """RobustBench CIFAR models normalize internally; timm ImageNet models do not."""
    if args.input_normalize is not None:
        return bool(args.input_normalize)
    if args.dataset.startswith("cifar"):
        return False
    return not (args.dataset == "imagenetc" and args.norm == "bn")


def main():
    p = argparse.ArgumentParser()
    # protocol
    p.add_argument("--data_dir", type=str, default=os.environ.get("DATA_DIR", "./data"))
    p.add_argument("--dataset", type=str, default="imagenetc")
    p.add_argument("--arch", type=str, default="resnet50")
    p.add_argument("--norm", type=str, default="gn")
    p.add_argument("--severity", type=int, default=5)
    p.add_argument("--n_examples", type=int, default=50000)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--corruptions", type=str, nargs="+", default=None)
    p.add_argument("--input_normalize", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--stream_order", type=str, default="shuffled",
                   choices=["natural", "shuffled", "class_blocked"])
    p.add_argument("--stream_seed", type=int, default=-1, help="-1: same as --seed")
    p.add_argument("--episodic", action="store_true")
    p.add_argument("--source", action="store_true", help="no adaptation")
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--output", type=str, default="./results/oritta.json")
    # backbone-specific
    p.add_argument("--anchor_path", type=str, default="")
    p.add_argument("--lr", type=float, default=3.125e-5, help="BN/GN 3.125e-5, LN 2.5e-4")
    p.add_argument("--lr_scale", type=str, default="sqrt", choices=["sqrt", "linear", "none"])
    p.add_argument("--norm_exclude", type=str, default="", help="ViT-B/16: norm")
    # ablations
    p.add_argument("--optim", type=str, default="adam", choices=["adam", "sgd"])
    p.add_argument("--origin", type=str, default="ridge", choices=["ridge", "zero", "centroid"])
    p.add_argument("--ridge_lambda", type=float, default=-1.0, help="<= 0: K/100")
    p.add_argument("--no_proj", action="store_true")
    p.add_argument("--w_ang", type=float, default=1.0)
    p.add_argument("--w_align", type=float, default=1.0)
    p.add_argument("--w_rad", type=float, default=2.0)
    p.add_argument("--reset", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reset_tau", type=float, default=0.25)
    args = p.parse_args()
    if not args.source and not args.anchor_path:
        p.error("--anchor_path is required")
    if args.anchor_path and not os.path.exists(args.anchor_path):
        p.error(f"{args.anchor_path} not found. For ImageNet, run: bash scripts/download_anchors.sh")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    stream_seed = args.seed if args.stream_seed == -1 else args.stream_seed

    info = get_dataset_info(args.dataset)
    num_classes = info["num_classes"]
    corruptions = (args.corruptions or info["available_corruptions"](args.data_dir)
                   or info["all_corruptions"])
    mean, std = info.get("mean", IMAGENET_MEAN), info.get("std", IMAGENET_STD)
    normalize = input_normalize(args)
    mode = "source" if args.source else ("episodic" if args.episodic else "continual")
    print(f"[run]  {args.dataset} {args.arch}-{args.norm}  {mode}  {args.stream_order}  "
          f"seed={args.seed}  bs={args.batch_size}")

    def build():
        model = build_model(_ARCH_ALIAS.get(args.arch, args.arch), num_classes, device,
                            norm=args.norm)
        if args.source:
            model.eval()
            for q in model.parameters():
                q.requires_grad_(False)
            return model, None
        return model, OriTTA(model, build_config(args, num_classes)).to(device)

    model = method = None
    if not args.episodic:
        model, method = build()

    results = {}
    for corruption in corruptions:
        if args.episodic:
            if method is not None:
                method.close()
            model = method = None
            gc.collect()
            torch.cuda.empty_cache()
            model, method = build()
        if method is not None:
            method.reset_running_acc()
            if method.detector is not None:
                method.detector.mark_corruption(corruption, method.step)

        loader = info["load_corruption"](
            corruption=corruption, severity=args.severity, n_examples=args.n_examples,
            data_dir=args.data_dir, batch_size=args.batch_size,
            stream_order=args.stream_order, stream_seed=stream_seed,
            normalize_input=normalize, mean=mean, std=std)

        t0 = time.time()
        if args.source:
            correct = total = 0
            with torch.no_grad():
                for x, y in loader:
                    x, y = x.to(device), y.to(device)
                    correct += (model(x).argmax(1) == y).sum().item()
                    total += y.size(0)
            out = {"accuracy": correct / total if total else 0.0, "total": total}
        else:
            out = evaluate(method, loader, device)
        out["time_sec"] = round(time.time() - t0, 1)
        if method is not None and method.detector is not None:
            out["resets"] = method.detector.corruption_stats()
        print(f"[{corruption:>18s}] acc={out['accuracy']:.4f}  ({out['time_sec']}s)")
        results[corruption] = out

    macc = sum(r["accuracy"] for r in results.values()) / len(results)
    print(f"\n=== mAcc over {len(results)} corruptions: {macc:.4f} ===")
    fired = {c: r["resets"]["n_resets"] for c, r in results.items() if "resets" in r}
    if fired:
        print(f"=== resets (bank share > {args.reset_tau}): {sum(fired.values())} total, "
              f"in {sum(1 for v in fired.values() if v)}/{len(fired)} corruptions ===")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"args": vars(args), "results": results, "mAcc": macc}, f, indent=2)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
