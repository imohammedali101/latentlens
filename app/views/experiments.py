"""Every experiment and upgrade in one place, with numbers read from results/."""
import streamlit as st

import common
import story

st.title("Experiments")
st.markdown("Six required experiments (**A to F**), five upgrades (**U1 to U5**) and the final test scores. "
            "Numbers are read from the saved results.")


def cell(key, value):
    """One table entry as shown: names in words, a dash where there is nothing to report."""
    if value is None or value == "" or value != value:  # the last test catches NaN
        return "—"
    if key == "method":
        return common.method_name(value)
    if key == "seed":
        return str(int(value)) if isinstance(value, (int, float)) else value
    return round(value, 3) if isinstance(value, float) else value


def rows(area, name, columns):
    data = common.table(area, name)
    if not data:
        st.info(f"`{name}` is missing. Run `python run_all.py`.")
        return []
    shown = {label: [cell(key, r[key]) for r in data] for label, key in columns.items()}
    for label, values in shown.items():
        if "—" in values:  # a column holds one type, so the numbers become text too
            shown[label] = [str(v) for v in values]
    if common.maths():
        st.dataframe(shown, width="stretch", hide_index=True)
    else:
        with st.expander("The numbers"):
            st.dataframe(shown, width="stretch", hide_index=True)
    return data


def figures(area, *names, caption=None):
    for name in names:
        path = common.figure_path(area, name)
        if path.exists():
            st.image(str(path), width="stretch")
    if caption:
        st.caption(caption)


def average(data, key, **where):
    chosen = [r[key] for r in data if all(r[k] == v for k, v in where.items())]
    return sum(chosen) / len(chosen) if chosen else float("nan")


METRICS = {"seed": "seed", "R (nats)": "recon", "K (nats)": "kl", "−ELBO": "neg_elbo"}


def exp_a():
    data = rows("05-beta", "a_metrics.csv", {"β": "beta", **METRICS})
    figures("05-beta", "a_reconstructions_s1628.png", "a_prior_samples_s1628.png")
    if data:
        return (f"Raising β from 0.5 to 4 lowers K from {average(data, 'kl', beta=0.5, seed='mean'):.1f} to "
                f"{average(data, 'kl', beta=4, seed='mean'):.1f} nats and raises R from "
                f"{average(data, 'recon', beta=0.5, seed='mean'):.1f} to "
                f"{average(data, 'recon', beta=4, seed='mean'):.1f}: a smaller code gives a blurrier copy.")


def exp_b():
    data = rows("06-size", "b_metrics.csv", {"code size": "latent", **METRICS})
    figures("06-size", "b_means_2d_s1628.png", "b_reconstructions_s1628.png", "b_prior_samples_s1628.png")
    if data:
        return (f"16 numbers rebuild better than 2: R {average(data, 'recon', latent=16):.1f} against "
                f"{average(data, 'recon', latent=2):.1f} nats. In 2D, some clothing classes overlap.")


def exp_c():
    rows("07-demo", "c_dimensions.csv", {"seed": "seed", "dimension": "dimension", "KL (nats)": "kl_nats"})
    figures("07-demo", "c_traversal_s1628.png", "c_traversal_s1629.png", "c_interpolation_s1628.png",
            "c_interpolation_s1629.png")
    return ("Single dimensions change shape and class gradually, but the same index does different things in "
            "the two seeds. The blend passes through faint shapes that are neither class.")


def exp_d():
    data = rows("08-collapse", "d_swap.csv", {"run": "run_id", "K": "kl", "largest K_j": "max_dim_kl",
                                              "R own code": "recon_own_code", "R swapped": "recon_swapped",
                                              "increase": "increase"})
    figures("08-collapse", "d_kl_per_dim_s1628.png", "d_kl_by_epoch_s1628.png", "d_swap_b1_s1628.png",
            "d_swap_b100_s1628.png")
    if data:
        return (f"At β = 100 the KL is {average(data, 'kl', beta=100):.4f} nats and swapping codes changes R by "
                f"{average(data, 'increase', beta=100):.3f}. At β = 1 it changes R by "
                f"{average(data, 'increase', beta=1, latent=16):.0f} nats. The decoder has stopped listening.")


def exp_e():
    data = rows("09-baseline", "e_metrics.csv", {"β": "beta", **METRICS})
    figures("09-baseline", "e_reconstructions_s1628.png", "e_prior_samples_s1628.png")
    if data:
        return (f"Without the KL term, R improves to {average(data, 'recon', beta=0):.1f} but K grows to "
                f"{average(data, 'kl', beta=0):.0f} nats and random codes decode to noise.")


def exp_f():
    rows("10-release", "f_seeds.csv", {"seed": "seed", **{k: v for k, v in METRICS.items() if k != "seed"},
                                       "clean P@5": "clean_p5", "masked P@5": "masked_p5"})
    return "The losses barely change with the seed; masked search changes more than clean search."


SEARCH = {"method": "method", "clean P@5": "clean_p5", "masked P@5": "masked_p5", "drop (points)": "drop_points"}


def exp_u1():
    data = rows("10-release", "val_summary.csv", {k: v for k, v in SEARCH.items() if k != "drop (points)"})
    if data:
        best = max(data, key=lambda r: r["clean_p5"])
        return f"On clean queries the best method is {common.method_name(best['method'])} ({best['clean_p5']:.3f})."


def exp_u2():
    data = rows("10-release", "val_summary.csv", SEARCH)
    figures("10-release", "val_per_category.png")
    if data:
        best = max(data, key=lambda r: r["masked_p5"])
        return (f"Hiding the centre hurts every method. The best on masked queries is {common.method_name(best['method'])} "
                f"({best['masked_p5']:.3f}), not the model with the lowest rebuild error.")


def exp_u3():
    rows("06-size", "b_costs.csv", {"method": "method", "seed": "seed", "numbers": "code_size", "catalogue bytes": "index_bytes",
                                    "model bytes": "model_bytes", "median ms": "median_ms"})
    return ("Short codes make a much smaller catalogue and faster search. The complete system is not smaller if "
            "the display images are kept. Differences of a fraction of a millisecond are noise.")


def exp_u4():
    rows("08-collapse", "d_swap.csv", {"run": "run_id", "R own code": "recon_own_code",
                                       "R swapped": "recon_swapped", "increase": "increase"})
    return ("Swapping codes is a direct test of whether the decoder uses them. A near-zero increase together "
            "with near-zero KL supports a collapse diagnosis.")


def exp_u5():
    st.markdown("This app is the upgrade: open **Find similar items** in the sidebar to compare methods on any "
                "image, with or without the mask.")
    st.page_link("views/search.py", label="Open Find similar items", icon=":material/image_search:")
    return "It reads saved models only; nothing is trained while you use it."


def exp_test():
    rows("10-release", "test_summary.csv", {**SEARCH, "seeds": "seeds"})
    rows("10-release", "test_metrics.csv", {"run": "run_id", **{k: v for k, v in METRICS.items() if k != "seed"}})
    return "Settings were frozen before the test images were read. Nothing was selected from these numbers."


# name: (question, setup, command, not shown, render)
ALL = {
    "A · β sweep": ("How does β trade rebuild quality against code information?",
                    "16 numbers, β = 0.5, 1, 4, seeds 1628 and 1629; everything else fixed.",
                    "python run_all.py --exp a", "Which β is best for every purpose.", exp_a),
    "B · Code size": ("What is lost with 2 numbers instead of 16?", "β = 1, code size 2 and 16, both seeds.",
                      "python run_all.py --exp b", "Whether sizes between 2 and 16 would do as well.", exp_b),
    "C · Traversal": ("What does each code number control?",
                      "16D baseline; three most informative dimensions varied from −3 to 3.",
                      "python run_all.py --exp c", "A fixed meaning for any dimension.", exp_c),
    "D · Collapse": ("What happens when the KL penalty is very large?", "16 numbers, β = 100, both seeds.",
                     "python run_all.py --exp d", "The smallest β at which collapse starts.", exp_d),
    "E · KL off": ("What if there is no KL term?", "16 numbers, β = 0, compared with β = 1.",
                   "python run_all.py --exp e", "That such a model can generate images.", exp_e),
    "F · Seeds": ("How much does luck matter?", "16D, β = 1, seeds 1628 and 1629; the same data split.",
                  "python run_all.py --exp f", "A reliable spread: two seeds are few.", exp_f),
    "U1 · Image search": ("Can the code find items of the same category?",
                          "Top 5 by Euclidean distance over 55,000 training images; 5,000 validation queries.",
                          "python run_all.py", "Matching of the same product.", exp_u1),
    "U2 · Hidden centre": ("Does it still work with a quarter hidden?",
                           "Central 14×14 square set to zero in the query only.",
                           "python run_all.py", "Other mask positions.", exp_u2),
    "U3 · Storage and speed": ("What do short codes save?", "Bytes by data type; median time per query.",
                               "python run_all.py --exp b", "Speed on other hardware.", exp_u3),
    "U4 · Code swap": ("Is the decoder using its code?", "Each image reconstructed from another image's code.",
                       "python run_all.py --exp d", "Anything about search quality.", exp_u4),
    "U5 · This app": ("Can the models be compared by hand?", "Saved models, any validation image.",
                      "streamlit run app/main.py", "Averages: use the tables for those.", exp_u5),
    "Test scores": ("How do the frozen models do on new images?", "10,000 test images, scored after freezing.",
                    "python run_all.py", "Anything used to choose settings.", exp_test),
}

def open_card(name):
    st.session_state["experiment"] = name


def cards():
    """The six required experiments in plain words, two per row."""
    names = {name[0]: name for name in ALL if name[1] == " "}
    keys = list(story.EXPERIMENTS)
    for pair in zip(keys[::2], keys[1::2]):
        for column, key in zip(st.columns(2), pair):
            question, did, saw, so = story.EXPERIMENTS[key]
            with column, st.container(border=True, height="stretch"):
                st.subheader(f"{key} · {question}")
                st.markdown(f"**What we did.** {did}\n\n**What we saw.** {saw}\n\n**So what.** {so}")
                st.button(f"Open experiment {key}", on_click=open_card, args=(names[key],))


picked = st.pills("Choose an experiment", list(ALL), key="experiment", default=None)
if picked is None:
    cards()
    st.caption("The five upgrades (U1 to U5) and the test scores are in the buttons above.")
else:
    question, setup, command, missing, render = ALL[picked]
    st.header(picked)
    st.markdown(f"**Question.** {question}")
    st.markdown(f"**Setup.** {setup}")
    st.subheader("Results")
    finding = render()
    st.subheader("What it shows")
    st.success(finding or "Run the experiments to see the finding.")
    st.markdown(f"**What it does not show.** {missing}")
    st.markdown("**Reproduce it**")
    st.code(command, language="bash")
