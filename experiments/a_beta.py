"""Experiment A: beta sweep at 16 dimensions, with clean and masked search per beta."""
from src import config, data as datamod, eval as ev, train

AREA = "05-beta"


def runs(cfg):
    return [(cfg["latent_large"], b, s) for b in cfg["sweep_betas"] for s in cfg["train_seeds"]]


def run(cfg, data):
    val, catalog = data["val"], data["train"]
    images = val["x"][: cfg["grid_images"]]
    table, search, grids = [], [], {}
    for latent, beta, seed in runs(cfg):
        model, record = train.ensure_run(cfg, data, latent, beta, seed)
        m = ev.evaluate(model, val["x"], cfg["eval_seed"])
        table.append({"run_id": record["run_id"], "beta": beta, "seed": seed, "recon": m["recon"],
                      "kl": m["kl"], "neg_elbo": m["neg_elbo"], "epochs": record["epochs"]})
        rows = ev.vae_search_rows(model, catalog, val, "val")
        ev.save_queries(cfg, f"val_{record['run_id']}", rows)
        search += ev.flatten_rows(rows, method=f"vae_z{latent}_b{beta:g}", seed=seed, beta=beta, latent=latent)
        grids.setdefault(seed, []).append((beta, ev.reconstruct(model, images),
                                           ev.prior_samples(model, cfg["grid_images"], cfg["eval_seed"])))
    for beta in cfg["sweep_betas"]:
        same = [r for r in table if r["beta"] == beta]
        table.append({"run_id": "mean", "beta": beta, "seed": "mean", "epochs": cfg["epochs"],
                      **{k: sum(r[k] for r in same) / len(same) for k in ("recon", "kl", "neg_elbo")}})
    ev.write_table(ev.area_path(cfg, "tables", AREA, "a_metrics.csv"), table)
    ev.write_table(ev.area_path(cfg, "tables", AREA, "a_search.csv"), search)
    for seed, entries in grids.items():
        ev.save_grid(ev.area_path(cfg, "figures", AREA, f"a_reconstructions_s{seed}.png"),
                     [("input", images)] + [(f"β={b:g}", rec) for b, rec, _ in entries],
                     f"Validation reconstructions from the mean code, seed {seed}")
        ev.save_grid(ev.area_path(cfg, "figures", AREA, f"a_prior_samples_s{seed}.png"),
                     [(f"β={b:g}", prior) for b, _, prior in entries], f"Prior samples, seed {seed}")


if __name__ == "__main__":
    cfg = config.load_config("a")
    run(cfg, datamod.load_data(cfg))
