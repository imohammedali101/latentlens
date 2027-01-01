"""Settings, seeding and run identity shared by every entry point."""
import hashlib
import json
import os
import platform
import random
from pathlib import Path

# Must be set before CUDA starts for deterministic matrix multiplication.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
LOCKED = ("split_seed", "train_seeds", "latent_small", "latent_large", "sweep_betas", "quick")


def merge(base, override):
    """Apply an experiment's overrides, refusing to change the assigned settings."""
    bad = sorted(set(override) & set(LOCKED))
    if bad:
        raise ValueError(f"fixed settings cannot be overridden: {bad}")
    return {**base, **override}


def load_config(name, quick=False):
    base = json.loads((ROOT / "configs" / "base.json").read_text())
    override = {} if name == "base" else json.loads((ROOT / "configs" / f"{name}.json").read_text())
    cfg = merge(base, override)
    if quick:
        cfg.update(base["quick"])
    cfg["mode"] = "quick" if quick else "full"
    return cfg


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_id(latent, beta, seed):
    return f"z{latent}_b{beta:g}_s{seed}"


def source_hash(patterns=("src/*.py", "experiments/*.py", "run_all.py", "configs/*.json")):
    """Stands in for a commit hash: SHA-256 over the listed source files."""
    digest = hashlib.sha256()
    for path in sorted(p for pattern in patterns for p in ROOT.glob(pattern)):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment():
    device = get_device()
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "os": platform.platform(),
        "device": str(device),
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else platform.processor(),
    }
