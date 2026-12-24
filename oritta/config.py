"""OriTTA configuration. Defaults are the settings used in the paper."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class OriTTAConfig:
    num_classes: int = 1000
    lr: float = 3.125e-5            # BatchNorm / GroupNorm; LayerNorm uses 2.5e-4
    beta1: float = 0.9
    weight_decay: float = 0.0
    optim: str = "adam"             # "sgd": optimizer ablation (Appendix D.1)
    batch_size: int = 1
    norm_exclude: str = ""          # ViT-B/16: "norm" keeps the final LayerNorm frozen

    # frame (Section 3.1)
    anchor_path: str = ""
    origin: str = "ridge"           # "ridge" | "zero" | "centroid" (ablations)
    ridge_lambda: float = -1.0      # <= 0: K / 100
    project: bool = True            # False: losses in the full feature space (ablation)
    radial_slack: float = 0.333     # delta = radial_slack * d_nn

    # reliable region (Eqs. 9, 10)
    t_min: float = 0.5
    cone_c: float = 0.11            # kappa_0: kappa = cone_c * sqrt(r)
    trust_ratio: float = 0.2        # quantile that defines the reliable region
    warmup: int = 20
    quantile_lr: float = 0.02       # eta (Appendix A.5)

    # losses (Eq. 15)
    w_ang: float = 1.0
    w_align: float = 1.0
    w_rad: float = 2.0
    tau0: float = 1.0               # tau = tau0 * sqrt(s)

    # memory bank and alignment (Section 3.3)
    entropy_margin: float = 0.4     # admit if H(p) < entropy_margin * ln K
    align_period: int = 30          # frames
    align_classes: int = 20

    # collapse detection (Section 3.4)
    reset: bool = True
    probe_period: int = 200         # frames
    reset_tau: float = 0.25         # sigma_max
    reset_grace: int = 1000         # frames
