"""Validation metrics, retrieval scoring and the shared table and figure writers."""
import csv

import matplotlib

matplotlib.use("Agg")  # figures are only written to files or shown by the web app
import matplotlib.pyplot as plt
import torch

from src import config, masks, metrics, pixel_search, search, storage, train

CLASSES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CONDITIONS = ("clean", "masked")


def evaluate(model, x, eval_seed, batch_size=512):
    """Reconstruction, KL and negative ELBO (one sample per image), in nats per image."""
    out = train.epoch_eval(model, x, 1.0, batch_size, eval_seed)
    return {"recon": out["recon"], "kl": out["kl"], "neg_elbo": out["total"], "kl_dim": out["kl_dim"]}


def search_rows(feature_fn, catalog, queries, split, k=5):
    """One row per query condition for a method defined by its feature function."""
    spec = masks.load_mask_spec()
    index = feature_fn(catalog["x"])
    labels_by_id = torch.full((int(catalog["ids"].max()) + 1,), -1, device=catalog["ids"].device)
    labels_by_id[catalog["ids"]] = catalog["y"]
    rows = []
    for condition in CONDITIONS:
        images = masks.apply_mask(queries["x"], spec) if condition == "masked" else queries["x"]
        found = search.topk(feature_fn(images), index, catalog["ids"], k)
        precision = metrics.precision_at_k(labels_by_id[found], queries["y"])
        summary = metrics.summarize(precision, queries["y"])
        rows.append({"split": split, "condition": condition, "p_at_5": summary["overall"],
                     "per_class": summary["per_class"], "index_bytes": storage.index_bytes(index),
                     "query_ids": queries["ids"].tolist(), "top_ids": found.cpu()})
    return rows


def vae_search_rows(model, catalog, queries, split):
    return search_rows(lambda x: search.encode(model, x), catalog, queries, split)


def raw_search_rows(catalog, queries, split):
    return search_rows(pixel_search.features, catalog, queries, split)


def flatten_rows(rows, **labels):
    """Turn search rows into CSV-ready records, dropping the per-query lists."""
    out = []
    for r in rows:
        rec = {**labels, "split": r["split"], "condition": r["condition"],
               "p_at_5": r["p_at_5"], "index_bytes": r["index_bytes"]}
        rec.update({f"p5_{name}": r["per_class"][i] for i, name in enumerate(CLASSES)})
        out.append(rec)
    return out


def save_queries(cfg, name, rows):
    """Full top-five IDs per query, kept with the large artifacts outside Git."""
    path = config.resolve(cfg["artifacts_root"]) / "queries" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({r["condition"]: {"query_ids": torch.tensor(r["query_ids"]), "top_ids": r["top_ids"]}
                for r in rows}, path)


def area_path(cfg, kind, area, name):
    path = config.resolve(cfg["results_root"]) / kind / area / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_table(path, rows):
    """CSV at full precision; a Markdown copy rounded for reading."""
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, columns, restval="")
        writer.writeheader()
        writer.writerows({k: ("" if v is None else v) for k, v in row.items()} for row in rows)
    shown = [c for c in columns if not c.startswith("p5_")]
    fmt = lambda v: "" if v is None else f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    lines += ["| " + " | ".join(fmt(row.get(c)) for c in shown) + " |" for row in rows]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n")


def read_table(path):
    def parse(v):
        if v == "":
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v

    with open(path, newline="") as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


@torch.no_grad()
def reconstruct(model, x):
    """Decoder output for the posterior mean."""
    return torch.sigmoid(model.decode(model.encode(x)[0]))


@torch.no_grad()
def prior_samples(model, n, seed):
    """Same seed and latent size give the same prior draws for every model."""
    z = torch.randn(n, model.latent, generator=torch.Generator().manual_seed(seed))
    return torch.sigmoid(model.decode(z.to(next(model.parameters()).device)))


def save_grid(path, rows, title=None):
    """rows: list of (label, images[n,1,28,28]) drawn one per line."""
    n = len(rows[0][1])
    fig, axes = plt.subplots(len(rows), n, figsize=(0.8 * n + 1.4, 0.85 * len(rows) + 0.5), squeeze=False)
    for line, (label, images) in zip(axes, rows):
        for ax, image in zip(line, images):
            ax.imshow(image.squeeze().cpu(), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
        line[0].set_ylabel(label, rotation=0, ha="right", va="center", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
