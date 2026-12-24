"""Pretrained backbones used in the paper.

    CIFAR-10-C   WideResNet-28-10, BatchNorm   RobustBench "Standard"
    CIFAR-100-C  WideResNet-40-2,  BatchNorm   RobustBench "Hendrycks2020AugMix_WRN"
    ImageNet-C   ResNet-50, GroupNorm          timm "resnet50_gn"
    ImageNet-C   ViT-B/16, LayerNorm           timm "vit_base_patch16_224.augreg_in21k_ft_in1k"
"""
from __future__ import annotations

import torch
import torch.nn as nn

VIT_VARIANT = "vit_base_patch16_224.augreg_in21k_ft_in1k"


def build_model(arch: str, num_classes: int, device: torch.device, norm: str = "bn") -> nn.Module:
    arch, norm = arch.lower(), norm.lower()

    if arch in ("wrn", "wrn28_10"):
        if norm != "bn":
            raise ValueError("the CIFAR backbones use BatchNorm (--norm bn)")
        from robustbench.utils import load_model
        name, ds = (("Standard", "cifar10") if num_classes == 10
                    else ("Hendrycks2020AugMix_WRN", "cifar100"))
        print(f"[model]  RobustBench {name} ({ds})")
        return load_model(model_name=name, dataset=ds, threat_model="corruptions", model_dir="checkpoints").to(device).eval()

    if arch == "resnet50" and num_classes == 1000 and norm == "gn":
        import timm
        print("[model]  timm resnet50_gn")
        return timm.create_model("resnet50_gn", pretrained=True).to(device).eval()

    if arch.startswith("vit_base_patch16_224") and norm == "ln":
        import timm
        print(f"[model]  timm {VIT_VARIANT}")
        return timm.create_model(VIT_VARIANT, pretrained=True).to(device).eval()

    raise ValueError(f"unsupported backbone: arch={arch}, num_classes={num_classes}, norm={norm}")
