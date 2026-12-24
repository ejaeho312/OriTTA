# OriTTA: Origin-recentered Test-Time Adaptation

Official code for **"The Batch Size Can Be One: Test-Time Adaptation from Classifier Geometry"**,
ICLR 2027.

Jaeho Hwang, Yujin Oh, Juhyeon Shin, Juhye Lee, Sungroh Yoon\*, Uiwon Hwang\*
(\*corresponding authors)

<p align="center">
  <img src="assets/overview.png" alt="Overview of OriTTA: (a) construction, (b) adaptation, (c) stabilization" width="100%">
</p>

OriTTA adapts a pretrained classifier on an unlabeled test stream at batch size 1. It builds a
frame from the source classifier and one synthetic prototype (anchor) per class, adapts the
normalization affines with losses on a feature's angle, radius and class position in that frame,
and resets to the source weights when re-classifying a per-class memory reveals a collapse.

## Installation

    pip install -r requirements.txt

Tested with Python 3.9 and PyTorch 2.8 (CUDA 12.8). Install the `torch` / `torchvision` build
matching your CUDA version from https://pytorch.org first if needed. The CIFAR backbones are
downloaded by RobustBench into `checkpoints/`, and the ImageNet backbones by `timm`.

## Data

Pass the data root with `--data_dir` or set `DATA_DIR`. The expected layout is

    <data_dir>/CIFAR-10-C/{corruption}.npy, labels.npy
    <data_dir>/CIFAR-100-C/{corruption}.npy, labels.npy
    <data_dir>/ImageNet-C/{corruption}/{severity}/{class}/*.JPEG

as distributed by Hendrycks & Dietterich (2019). All experiments use severity 5.

## Anchors

The anchors used for all reported results are provided. The CIFAR anchors are in `anchors/`.
The ImageNet anchors (602 MB each) are hosted at
https://huggingface.co/datasets/hjaeho/oritta-anchors and are fetched with

    bash scripts/download_anchors.sh

which places them in `anchors/` and verifies all checksums against `anchors/SHA256SUMS`.

`make_anchors.py` synthesizes anchors with the procedure of Appendix A.2, for example

    python make_anchors.py --dataset imagenetc --arch resnet50 --norm gn \
        --out anchors/anchors_imagenetc_ceonly_pc1.pt

It draws a different initial noise than the run that produced the provided files, so
regenerated anchors, and the results obtained with them, differ slightly from the reported ones.

## Running OriTTA

Each run adapts through the fifteen corruptions and writes per-corruption accuracy and reset
counts to the JSON file given by `--output`. The four settings of the paper are selected by

| Setting | Arguments |
|---|---|
| C10 | `--dataset cifar10c --arch wrn --norm bn --anchor_path anchors/anchors_cifar10c_ceonly_pc1.pt` |
| C100 | `--dataset cifar100c --arch wrn --norm bn --anchor_path anchors/anchors_cifar100c_ceonly_pc1.pt` |
| IN-RN50 | `--dataset imagenetc --arch resnet50 --norm gn --anchor_path anchors/anchors_imagenetc_ceonly_pc1.pt` |
| IN-ViT | `--dataset imagenetc --arch vit_base_patch16_224 --norm ln --lr 2.5e-4 --norm_exclude norm --anchor_path anchors/anchors_imagenetc_vit_ceonly_pc1.pt` |

and the protocol by

| Flag | Meaning |
|---|---|
| `--episodic` | restore the source weights at every corruption (default: continual) |
| `--stream_order shuffled` / `class_blocked` | stream order (Appendix A.8) |
| `--seed 2021` ... `2030` | seed of both the stream and the method; the paper averages these ten |
| `--batch_size B` | batch size (default 1); the learning rate scales as sqrt(B) (Appendix A.7) |
| `--source` | evaluate the source model without adaptation (the Source rows) |

For example, C10 in the episodic protocol on the class-blocked stream:

    python main.py --dataset cifar10c --arch wrn --norm bn \
        --anchor_path anchors/anchors_cifar10c_ceonly_pc1.pt \
        --episodic --stream_order class_blocked --seed 2021 \
        --data_dir /path/to/data --output results/c10_ep_blk_2021.json

and IN-RN50 in the continual protocol over the ten seeds:

    for s in $(seq 2021 2030); do
      python main.py --dataset imagenetc --arch resnet50 --norm gn \
          --anchor_path anchors/anchors_imagenetc_ceonly_pc1.pt \
          --stream_order shuffled --seed $s --output results/rn50_ct_shuf_$s.json
    done

All other constants are the defaults in `oritta/config.py` and are shared by every setting.
A full ImageNet-C run at batch size 1 takes about five hours on one GPU, a CIFAR run about
fifteen minutes.

## Ablations

| Paper | Flags |
|---|---|
| Table 8, top (no projection) | `--no_proj` |
| Table 8, bottom (origin at 0) | `--origin zero` |
| Table 15 (constants) | `--w_rad`, `--lr`, or `cone_c` (κ0) and `trust_ratio` in `oritta/config.py` |
| Table 21 (optimizer) | `--optim sgd --lr 0.001` |
| Table 22 (one loss removed) | `--w_ang 0`, `--w_rad 0` or `--w_align 0` |
| Table 26 (ridge weight) | `--ridge_lambda 10` |
| Fig. 2, Table 33 (batch size) | `--batch_size 2` ... `64` |
| Table 28 (detector disabled) | `--no-reset` |

Tables 27 and 28 combine these flags in a single setting. The SGD rate of Table 21 was
selected on IN-RN50 at batch size 1. Under SGD the rate absorbs the scale of the objective, so
it has to be chosen again for every other setting (Appendix D.1).

### Not included in this release

The ImageNet-Sketch loader (Table 5), the mixed stream (Table 6) and the standard-frame rows of
Tables 27 and 28, which also use the uncentered classifier rows, are not part of this code.

## Geometry of the source models

    python analysis/geometry_check.py

prints, for each setting, the quantities of Table 7 and the figures quoted in Section 1. It needs
the backbones and the anchors but no test data.

## Code layout

    main.py                 runner: protocols, streams, evaluation
    make_anchors.py         anchor synthesis (Appendix A.2)
    oritta/geometry.py      class axes, recentered origin, projection (Section 3.1)
    oritta/regions.py       ideal cone and reliable region (Eqs. 9, 10, Appendix A.5)
    oritta/losses.py        angular, radial and alignment losses (Eqs. 11-13)
    oritta/memory.py        memory bank and round-robin schedule (Section 3.3)
    oritta/reset.py         collapse detector (Section 3.4)
    oritta/method.py        the adaptation step (Algorithm 2)
    data/datasets.py        loaders and seeded stream construction (Appendix A.8)
    models/builder.py       pretrained backbones

## Baselines

TENT, EATA, SAR, DeYO, ReCAP and SaTeen were run from the official implementations released
with SaTeen. CoMM, NCTTA and RoTTA were run from their official code. Appendix A.9 gives the
configuration of every baseline, including RDumb, CoTTA and SAR+RT. The baseline code is not
part of this repository. The streams the baselines see are produced by the same function as
ours, `data.datasets.stream_order_indices`, so that for a given seed every method sees the
same stream.

## Citation

```bibtex
@inproceedings{hwang2027oritta,
  title     = {The Batch Size Can Be One: Test-Time Adaptation from Classifier Geometry},
  author    = {Hwang, Jaeho and Oh, Yujin and Shin, Juhyeon and Lee, Juhye and Yoon, Sungroh and Hwang, Uiwon},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

The code and the anchors are released under the Creative Commons
Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0), see [LICENSE](LICENSE).
The method is patent pending. For commercial use, please contact ejaeho312@gmail.com.
