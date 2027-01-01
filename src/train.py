"""Deterministic training with per-epoch logs and reusable run records."""
import hashlib
import json
import time
import traceback
from datetime import datetime

import torch

from src import config, loss
from src.model import VAE

TRAINING_SOURCES = ("src/config.py", "src/data.py", "src/model.py", "src/loss.py", "src/train.py")
TERMS = ("total", "recon", "kl", "kl_dim")


def _accumulate(sums, out, n):
    for key in TERMS:
        sums[key] = sums.get(key, 0) + out[key].detach().double() * n


def _finish(sums, n):
    return {k: (v / n).tolist() for k, v in sums.items()}


@torch.no_grad()
def epoch_eval(model, x, beta, batch_size, eval_seed):
    """Losses on a fixed set with fixed noise, weighted by image count."""
    model.eval()
    gen = torch.Generator(device=x.device).manual_seed(eval_seed)
    sums = {}
    for xb in x.split(batch_size):
        logits, mu, logvar = model(xb, gen)
        _accumulate(sums, loss.vae_loss(logits, xb, mu, logvar, beta), len(xb))
    return _finish(sums, len(x))


def train_model(cfg, data, latent, beta, seed, device):
    config.set_seed(seed)
    x_train, x_val = data["train"]["x"].to(device), data["val"]["x"].to(device)
    model = VAE(latent).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    shuffle = torch.Generator().manual_seed(seed)
    noise = torch.Generator(device=device).manual_seed(seed)
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        sums = {}
        for idx in torch.randperm(len(x_train), generator=shuffle).split(cfg["batch_size"]):
            xb = x_train[idx.to(device)]
            logits, mu, logvar = model(xb, noise)
            out = loss.vae_loss(logits, xb, mu, logvar, beta)
            optimizer.zero_grad()
            out["total"].backward()
            optimizer.step()
            _accumulate(sums, out, len(xb))
        history.append({
            "epoch": epoch,
            "train": _finish(sums, len(x_train)),
            "val": epoch_eval(model, x_val, beta, cfg["batch_size"], cfg["eval_seed"]),
        })
        if not torch.isfinite(torch.tensor(history[-1]["train"]["total"])):
            raise FloatingPointError(f"loss is not finite at epoch {epoch}")
    return model.eval(), history


def _paths(cfg, rid):
    return (config.resolve(cfg["results_root"]) / "runs" / f"{rid}.json",
            config.resolve(cfg["artifacts_root"]) / "checkpoints" / f"{rid}.pt")


def _run_key(cfg, data, latent, beta, seed):
    settings = [cfg["epochs"], cfg["lr"], cfg["batch_size"], cfg["eval_seed"], latent, beta, seed,
                data["checksum"], len(data["train"]["x"]), len(data["val"]["x"]),
                config.source_hash(TRAINING_SOURCES)]
    return hashlib.sha256(json.dumps(settings).encode()).hexdigest()


def load_model(checkpoint, latent, device):
    model = VAE(latent).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.eval()


def ensure_run(cfg, data, latent, beta, seed):
    """Return (model, record), training only if no matching checkpoint exists."""
    device = config.get_device()
    rid = config.run_id(latent, beta, seed)
    record_path, checkpoint = _paths(cfg, rid)
    key = _run_key(cfg, data, latent, beta, seed)
    if record_path.exists():
        old = json.loads(record_path.read_text())
        if old["status"] == "ok" and old["key"] == key and checkpoint.exists():
            return load_model(checkpoint, latent, device), old
    record_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "run_id": rid, "key": key, "latent": latent, "beta": beta, "seed": seed,
        "split_seed": cfg["split_seed"], "split_checksum": data["checksum"],
        "n_train": len(data["train"]["x"]), "n_val": len(data["val"]["x"]),
        "epochs": cfg["epochs"], "lr": cfg["lr"], "batch_size": cfg["batch_size"],
        "likelihood": cfg["likelihood"], "mode": cfg["mode"], "source_hash": config.source_hash(),
        "environment": config.environment(), "started": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(checkpoint.relative_to(config.ROOT)) if checkpoint.is_relative_to(config.ROOT)
        else str(checkpoint),
    }
    start = time.perf_counter()
    try:
        model, history = train_model(cfg, data, latent, beta, seed, device)
    except Exception:
        record.update(status="failed", error=traceback.format_exc())
        record_path.write_text(json.dumps(record, indent=1))
        with open(record_path.parent / "failures.jsonl", "a") as log:
            log.write(json.dumps(record) + "\n")
        raise
    record.update(status="ok", seconds=round(time.perf_counter() - start, 2), history=history)
    torch.save(model.state_dict(), checkpoint)
    record_path.write_text(json.dumps(record, indent=1))
    print(f"trained {rid}: {record['seconds']} s, val -ELBO "
          f"{history[-1]['val']['recon'] + history[-1]['val']['kl']:.2f}", flush=True)
    return model, record
