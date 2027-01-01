"""Fashion-MNIST loading, [0,1] scaling and the fixed 55,000 / 5,000 split."""
import hashlib

import torch
from torchvision import datasets

from src import config

SPLIT_SEED = 1628
VAL_SIZE = 5000


def split_indices(seed=SPLIT_SEED, n=60000, n_val=VAL_SIZE):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return perm[:-n_val], perm[-n_val:]


def split_checksum(train_idx, val_idx):
    digest = hashlib.sha256()
    for idx in (train_idx, val_idx):
        digest.update(idx.sort().values.numpy().astype("<i8").tobytes())
    return digest.hexdigest()


def to_float(images):
    """uint8 (N,H,W) in [0,255] to float32 (N,1,H,W) in [0,1]."""
    return images.unsqueeze(1).float() / 255.0


def _fashion(cfg, train):
    return datasets.FashionMNIST(config.resolve(cfg["data_root"]), train=train, download=True)


def _part(ds, idx, device):
    return {"x": to_float(ds.data[idx]).to(device), "y": ds.targets[idx].to(device), "ids": idx.to(device)}


def load_data(cfg, device=None):
    """Training and validation only. IDs are positions in the official training file."""
    device = device or config.get_device()
    ds = _fashion(cfg, train=True)
    train_idx, val_idx = split_indices(cfg["split_seed"])
    checksum = split_checksum(train_idx, val_idx)
    train_idx, val_idx = train_idx[: cfg.get("train_limit")], val_idx[: cfg.get("val_limit")]
    return {"train": _part(ds, train_idx, device), "val": _part(ds, val_idx, device), "checksum": checksum}


def load_test(cfg, final=False, device=None):
    """The test set is for final scoring only, so the caller has to say so."""
    if not final:
        raise PermissionError("test images are reserved for final scoring; pass final=True")
    ds = _fashion(cfg, train=False)
    return _part(ds, torch.arange(len(ds)), device or config.get_device())
