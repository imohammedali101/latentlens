"""The project in everyday words. Every number comes from the saved results."""
import common


def out_of_five(p):
    return f"{5 * p:.1f} of 5"


def facts(test_rows, cost_rows, selected):
    """Headline numbers from the test summary and the cost table."""
    by = {r["method"]: {"clean": r["clean_p5"], "masked": r["masked_p5"]} for r in test_rows}
    cost = {}
    for r in cost_rows:
        cost.setdefault(r["method"], []).append(r)
    mean = lambda m, k: sum(r[k] for r in cost[m]) / len(cost[m])
    vae_cost = selected.rsplit("_", 1)[0]  # vae_z16_b4 is stored and timed as vae_z16
    return {
        "raw": by["raw"], "pca": by["pca16"], "vae": by[selected],
        "index_times_smaller": round(mean("raw", "index_bytes") / mean(vae_cost, "index_bytes")),
        "times_faster": round(mean("raw", "median_ms") / mean(vae_cost, "median_ms"), 1),
        "vae_model_bytes": mean(vae_cost, "model_bytes"), "pca_model_bytes": mean("pca16", "model_bytes"),
        "vae_index_bytes": mean(vae_cost, "index_bytes"), "raw_index_bytes": mean("raw", "index_bytes"),
        "most_accurate_when_hidden": max(("raw", "pca16", selected), key=lambda m: by[m]["masked"]),
    }


def current():
    """The facts of this run, or None when the final results have not been made (quick mode)."""
    test = common.table("10-release", "test_summary.csv") or common.table("10-release", "val_summary.csv")
    costs = common.table("06-size", "b_costs.csv")
    decision = common.decision()
    return facts(test, costs, decision) if test and costs and decision else None


# (key, question, what we did, what we saw, so what)
EXPERIMENTS = {
    "A": ("Should the code be kept tidy or detailed?",
          "Trained three models that differ only in β, the weight on tidiness.",
          "A small β gives sharper copies. A large β gives blurrier copies and a tidier code.",
          "There is a trade: detail against tidiness. Neither is free."),
    "B": ("How many numbers does a picture need?",
          "Trained one model with 2 numbers and one with 16.",
          "16 numbers rebuild clearly better. With 2, several kinds of clothing run together.",
          "2 numbers make a nice map, but 16 are needed to tell similar clothes apart."),
    "C": ("What does each number control?",
          "Changed one number at a time and watched the picture.",
          "One number can change the shape and even the kind of item, and may act differently in a second run.",
          "The numbers have no fixed, nameable meaning."),
    "D": ("Can a model ignore its own code?",
          "Made tidiness 100 times more important, then gave each picture another picture's code.",
          "Every rebuild became the same blur, and swapping codes changed nothing.",
          "Too much tidiness makes the code useless."),
    "E": ("What if tidiness is not asked for at all?",
          "Trained with β = 0.",
          "Copies got slightly better, but random codes produced smears.",
          "The tidiness term is what lets the model invent new pictures."),
    "F": ("Is the result luck?",
          "Trained the same model twice with a different random seed.",
          "Rebuild quality hardly moved. Search on half-hidden pictures moved more.",
          "Small differences in hidden search should not be trusted."),
}
