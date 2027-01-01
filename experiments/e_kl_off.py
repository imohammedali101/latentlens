"""Experiment E (beta = 0) and the raw-pixel search baseline."""
from src import config, data as datamod, eval as ev, train

AREA = "09-baseline"


def run(cfg, data):
    val, catalog = data["val"], data["train"]
    images = val["x"][: cfg["grid_images"]]
    large, off, normal = cfg["latent_large"], cfg["kl_off_beta"], cfg["baseline_beta"]
    table = []
    for seed in cfg["train_seeds"]:
        recon, priors = [("input", images)], []
        for beta in (normal, off):
            model, record = train.ensure_run(cfg, data, large, beta, seed)
            m = ev.evaluate(model, val["x"], cfg["eval_seed"])
            table.append({"run_id": record["run_id"], "beta": beta, "seed": seed, "recon": m["recon"],
                          "kl": m["kl"], "neg_elbo": m["neg_elbo"]})
            recon.append((f"β={beta:g}", ev.reconstruct(model, images)))
            priors.append((f"β={beta:g}", ev.prior_samples(model, cfg["grid_images"], cfg["eval_seed"])))
        ev.save_grid(ev.area_path(cfg, "figures", AREA, f"e_reconstructions_s{seed}.png"), recon,
                     f"Validation reconstructions, seed {seed}")
        ev.save_grid(ev.area_path(cfg, "figures", AREA, f"e_prior_samples_s{seed}.png"), priors,
                     f"Prior samples with and without the KL term, seed {seed}")
    ev.write_table(ev.area_path(cfg, "tables", AREA, "e_metrics.csv"), table)
    rows = ev.raw_search_rows(catalog, val, "val")
    ev.save_queries(cfg, "val_raw", rows)
    ev.write_table(ev.area_path(cfg, "tables", AREA, "raw_search.csv"),
                   ev.flatten_rows(rows, method="raw", seed="", beta="", latent=784))


if __name__ == "__main__":
    cfg = config.load_config("e")
    run(cfg, datamod.load_data(cfg))
