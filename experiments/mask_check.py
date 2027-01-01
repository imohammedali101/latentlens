"""U2: do queries whose mask hides mostly background behave differently? (area 02)

Reads the saved validation top fives, so nothing is trained or searched again. "Low coverage" is the quarter
of validation queries in which the mask hides the smallest share of the image's non-zero pixels.
"""
import torch

from src import config, eval as ev, masks, metrics

AREA = "02-data"
FRACTION = 0.25


def low_group(covered, fraction=FRACTION):
    """True for the given fraction of queries with the least covered; ties keep their order."""
    low = torch.zeros(len(covered), dtype=torch.bool, device=covered.device)
    low[covered.argsort(stable=True)[: int(len(covered) * fraction)]] = True
    return low


def saved_precision(cfg, name, data, condition):
    """Precision@5 per validation query, in validation order, from a saved top-five file."""
    saved = torch.load(config.resolve(cfg["artifacts_root"]) / "queries" / f"{name}.pt",
                       weights_only=True)[condition]
    val, catalog = data["val"], data["train"]
    if not torch.equal(saved["query_ids"], val["ids"].cpu()):
        raise ValueError(f"{name}: saved queries do not match the validation split")
    labels = torch.full((int(catalog["ids"].max()) + 1,), -1, dtype=catalog["y"].dtype)
    labels[catalog["ids"].cpu()] = catalog["y"].cpu()
    return metrics.precision_at_k(labels[saved["top_ids"]], val["y"].cpu())


def run(cfg, data, decision):
    val = data["val"]
    spec = masks.load_mask_spec()
    covered = masks.covered_fraction(val["x"], spec).cpu()
    low = low_group(covered)
    selected = decision["best_retrieval"].removeprefix("vae_")
    methods = {"raw": ["val_raw"], "pca16": ["val_pca16"],
               decision["best_retrieval"]: [f"val_{selected}_s{seed}" for seed in cfg["train_seeds"]]}
    rows = []
    for method, names in methods.items():
        p = {c: torch.stack([saved_precision(cfg, n, data, c) for n in names]).mean(0)
             for c in ("clean", "masked")}
        for group, chosen in (("low coverage", low), ("other", ~low)):
            clean, masked = p["clean"][chosen].mean().item(), p["masked"][chosen].mean().item()
            rows.append({"method": method, "group": group, "queries": int(chosen.sum()),
                         "mean_hidden_share": covered[chosen].mean().item(), "clean_p5": clean,
                         "masked_p5": masked, "drop_points": 100 * (clean - masked)})
    ev.write_table(ev.area_path(cfg, "tables", AREA, "mask_coverage.csv"), rows)
    y = val["y"].cpu()
    ev.write_table(ev.area_path(cfg, "tables", AREA, "mask_coverage_classes.csv"), [
        {"class": name, "low_coverage": int((low & (y == c)).sum()), "all": int((y == c).sum())}
        for c, name in enumerate(ev.CLASSES)])
    least = covered.argsort(stable=True)[:8].to(val["x"].device)
    examples = val["x"][least]
    ev.save_grid(ev.area_path(cfg, "figures", AREA, "mask_low_coverage.png"),
                 [("query", examples), ("masked", masks.apply_mask(examples, spec))],
                 "Validation queries where the mask hides the least of the item")
