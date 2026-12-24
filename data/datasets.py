"""CIFAR-10-C, CIFAR-100-C and ImageNet-C loaders with seeded test streams (Appendix A.8)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
]
CIFAR10_MEAN, CIFAR10_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
CIFAR100_MEAN, CIFAR100_STD = (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def stream_order_indices(labels, stream_order: str, n_examples: int,
                         seed: int) -> Optional[np.ndarray]:
    """Permutation of the test set for one corruption, a function of the seed alone.

    shuffled       random permutation of all images
    class_blocked  each class as one contiguous block; the order of the classes and the
                   order of the images within each block are both drawn from the seed
    natural        stored order (returns None)
    """
    lab = np.asarray(labels)
    n = len(lab)
    g = torch.Generator().manual_seed(int(seed))
    if stream_order == "shuffled":
        idx = torch.randperm(n, generator=g).numpy()
    elif stream_order == "class_blocked":
        classes = np.unique(lab)
        order = classes[torch.randperm(len(classes), generator=g).numpy()]
        blocks = []
        for c in order:
            ids = np.nonzero(lab == c)[0]
            blocks.append(ids[torch.randperm(len(ids), generator=g).numpy()])
        idx = np.concatenate(blocks)
    else:
        return None
    return idx[:n_examples] if (n_examples and n_examples < n) else idx


class ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, normalize: bool,
                 mean: Tuple[float, ...], std: Tuple[float, ...]):
        if images.dtype == np.uint8:
            images = images.astype(np.float32) / 255.0
        self.images = images
        self.labels = labels.astype(np.int64)
        self.normalize = normalize
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, -1)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, -1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = self.images[i]
        if self.normalize:
            x = (x - self.mean) / self.std
        return torch.from_numpy(np.transpose(x, (2, 0, 1)).copy()), int(self.labels[i])


def _cifar_loader(subdir: str, corruption: str, severity: int, n_examples: int,
                  data_dir: str, batch_size: int, stream_order: str, stream_seed: int,
                  normalize_input: bool, mean, std) -> DataLoader:
    base = Path(data_dir) / subdir
    imgs, lbls = np.load(base / f"{corruption}.npy"), np.load(base / "labels.npy")
    n_per_sev = len(imgs) // 5
    start = (severity - 1) * n_per_sev
    imgs = imgs[start:start + min(n_examples, n_per_sev)]
    lbls = lbls[start:start + min(n_examples, n_per_sev)]
    idx = stream_order_indices(lbls, stream_order, n_examples, stream_seed)
    if idx is not None:
        imgs, lbls = imgs[idx], lbls[idx]
    ds = ArrayDataset(imgs, lbls, normalize_input, mean, std)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


def load_cifar10c(corruption, severity, n_examples, data_dir, batch_size,
                  stream_order="shuffled", stream_seed=2021, normalize_input=False,
                  mean=CIFAR10_MEAN, std=CIFAR10_STD) -> DataLoader:
    return _cifar_loader("CIFAR-10-C", corruption, severity, n_examples, data_dir, batch_size,
                         stream_order, stream_seed, normalize_input, mean, std)


def load_cifar100c(corruption, severity, n_examples, data_dir, batch_size,
                   stream_order="shuffled", stream_seed=2021, normalize_input=False,
                   mean=CIFAR100_MEAN, std=CIFAR100_STD) -> DataLoader:
    return _cifar_loader("CIFAR-100-C", corruption, severity, n_examples, data_dir, batch_size,
                         stream_order, stream_seed, normalize_input, mean, std)


def load_imagenetc(corruption, severity, n_examples, data_dir, batch_size,
                   stream_order="shuffled", stream_seed=2021, normalize_input=True,
                   mean=IMAGENET_MEAN, std=IMAGENET_STD) -> DataLoader:
    from torchvision import datasets, transforms
    base = Path(data_dir) / "ImageNet-C" / corruption / str(severity)
    tfm = [transforms.CenterCrop(224), transforms.ToTensor()]
    if normalize_input:
        tfm.append(transforms.Normalize(mean=mean, std=std))
    ds = datasets.ImageFolder(str(base), transform=transforms.Compose(tfm))
    targets = np.array([t for _, t in ds.samples])
    idx = stream_order_indices(targets, stream_order, n_examples, stream_seed)
    if idx is None:
        idx = np.arange(min(n_examples, len(ds)))
    return DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size, shuffle=False,
                      num_workers=4, pin_memory=True)


def _available(root: Path, as_dir: bool) -> List[str]:
    if not root.exists():
        return []
    return [c for c in CORRUPTIONS
            if ((root / c).is_dir() if as_dir else (root / f"{c}.npy").exists())]


DATASETS: Dict[str, Dict[str, Any]] = {
    "cifar10c": dict(num_classes=10, default_arch="wrn", image_size=(32, 32),
                     mean=CIFAR10_MEAN, std=CIFAR10_STD, load_corruption=load_cifar10c,
                     available_corruptions=lambda d: _available(Path(d) / "CIFAR-10-C", False),
                     all_corruptions=CORRUPTIONS),
    "cifar100c": dict(num_classes=100, default_arch="wrn", image_size=(32, 32),
                      mean=CIFAR100_MEAN, std=CIFAR100_STD, load_corruption=load_cifar100c,
                      available_corruptions=lambda d: _available(Path(d) / "CIFAR-100-C", False),
                      all_corruptions=CORRUPTIONS),
    "imagenetc": dict(num_classes=1000, default_arch="resnet50", image_size=(224, 224),
                      mean=IMAGENET_MEAN, std=IMAGENET_STD, load_corruption=load_imagenetc,
                      available_corruptions=lambda d: _available(Path(d) / "ImageNet-C", True),
                      all_corruptions=CORRUPTIONS),
}


def get_dataset_info(name: str) -> Dict[str, Any]:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name}, options: {list(DATASETS)}")
    return DATASETS[name]
