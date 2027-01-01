"""Experiment B (2 vs 16 dimensions) and U3: storage, latency and the optional PCA baseline."""
import time

import matplotlib.pyplot as plt
import torch

from src import config, data as datamod, eval as ev, pixel_search, search, storage, timing, train

AREA = "06-size"


def fit_pca(x, k):
    """Mean and top-k principal directions (k, D), fitted on training features only."""
    mean = x.mean(0)
    centred = (x - mean).double()
    _, vectors = torch.linalg.eigh(centred.T @ centred / (len(x) - 1))
    comps = vectors[:, -k:].flip(1).T
    # fix each direction's sign so reruns give identical codes
    pivot = comps.gather(1, comps.abs().argmax(1, keepdim=True))
    return mean, (comps * pivot.sign()).to(x.dtype)


def project(x, mean, comps):
    return (x - mean) @ comps.T


def latency_row(cfg, method, seed, feature_fn, catalog, queries, model_bytes, extra=None):
    """Time one query from image tensor to top five; report catalog build time apart."""
    start = time.perf_counter()
    index = feature_fn(catalog["x"])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    build = time.perf_counter() - start
    singles = list(queries["x"][: cfg["timing_queries"]].split(1))
    ms = timing.median_ms(lambda q: search.topk(feature_fn(q), index, catalog["ids"], cfg["top_k"]),
                          singles, cfg["timing_warmup"])
    return {"method": method, "seed": seed, "code_size": index.shape[1], "dtype": str(index.dtype),
            "index_bytes": storage.index_bytes(index), "model_bytes": model_bytes,
            "build_seconds": build, "median_ms": ms, **(extra or {})}


def scatter(path, codes, labels, title):
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    colors = plt.get_cmap("tab10")
    for c, name in enumerate(ev.CLASSES):
        pts = codes[labels == c].cpu()
        ax.scatter(pts[:, 0], pts[:, 1], s=4, color=colors(c), label=name, alpha=0.6)
    ax.set_xlabel("posterior mean, dimension 0")
    ax.set_ylabel("posterior mean, dimension 1")
    ax.set_title(title, fontsize=10)
    ax.legend(markerscale=3, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(cfg, data):
    val, catalog = data["val"], data["train"]
    images = val["x"][: cfg["grid_images"]]
    small, large, beta = cfg["latent_small"], cfg["latent_large"], cfg["baseline_beta"]
    table, searches, costs = [], [], []
    raw = pixel_search.features
    costs.append(latency_row(cfg, "raw", "", raw, catalog, val, 0))
    display = len(catalog["x"]) * 784
    costs.append({"method": "raw uint8 (stored images)", "seed": "", "code_size": 784,
                  "dtype": "torch.uint8", "index_bytes": display, "model_bytes": 0})
    flat = raw(catalog["x"])
    for k in cfg["pca_sizes"]:
        mean, comps = fit_pca(flat, k)
        fn = lambda x, mean=mean, comps=comps: project(raw(x), mean, comps)
        rows = ev.search_rows(fn, catalog, val, "val")
        ev.save_queries(cfg, f"val_pca{k}", rows)
        searches += ev.flatten_rows(rows, method=f"pca{k}", seed="", beta="", latent=k)
        costs.append(latency_row(cfg, f"pca{k}", "", fn, catalog, val,
                                 storage.index_bytes(mean) + storage.index_bytes(comps)))
    for seed in cfg["train_seeds"]:
        grid = [("input", images)]
        priors = []
        for latent in (small, large):
            model, record = train.ensure_run(cfg, data, latent, beta, seed)
            m = ev.evaluate(model, val["x"], cfg["eval_seed"])
            table.append({"run_id": record["run_id"], "latent": latent, "seed": seed, "recon": m["recon"],
                          "kl": m["kl"], "neg_elbo": m["neg_elbo"], "epochs": record["epochs"]})
            rows = ev.vae_search_rows(model, catalog, val, "val")
            ev.save_queries(cfg, f"val_{record['run_id']}", rows)
            searches += ev.flatten_rows(rows, method=f"vae_z{latent}_b{beta:g}", seed=seed,
                                        beta=beta, latent=latent)
            costs.append(latency_row(cfg, f"vae_z{latent}", seed, lambda x, m=model: search.encode(m, x),
                                     catalog, val, storage.encoder_bytes(model)))
            grid.append((f"{latent}D", ev.reconstruct(model, images)))
            priors.append((f"{latent}D", ev.prior_samples(model, cfg["grid_images"], cfg["eval_seed"])))
            if latent == 2:
                scatter(ev.area_path(cfg, "figures", AREA, f"b_means_2d_s{seed}.png"),
                        search.encode(model, val["x"]), val["y"],
                        f"Validation posterior means, 2D model, seed {seed}")
        ev.save_grid(ev.area_path(cfg, "figures", AREA, f"b_reconstructions_s{seed}.png"), grid,
                     f"Validation reconstructions, seed {seed}")
        ev.save_grid(ev.area_path(cfg, "figures", AREA, f"b_prior_samples_s{seed}.png"), priors,
                     f"Prior samples, seed {seed}")
    ev.write_table(ev.area_path(cfg, "tables", AREA, "b_metrics.csv"), table)
    ev.write_table(ev.area_path(cfg, "tables", AREA, "b_search.csv"), searches)
    ev.write_table(ev.area_path(cfg, "tables", AREA, "b_costs.csv"), costs)


if __name__ == "__main__":
    cfg = config.load_config("b")
    run(cfg, datamod.load_data(cfg))
