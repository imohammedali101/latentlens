"""The five upgrades, each something anyone can try with one click."""
import numpy as np
import streamlit as st

import common
import retrieval
import story
from src import explain, masks, storage, swap, timing

st.title("Try the upgrades")
st.markdown("Beyond training the VAE, we built five things on top of it. Pick one and try it.")

state = st.session_state
val, catalog = common.data_now()["val"], common.data_now()["train"]
chosen = common.decision() or "vae_z16_b1"
BEST = (int(chosen.split("_")[1][1:]), float(chosen.split("_")[2][1:]), state["seed"])
NAMES = {"U1": "Image search", "U2": "Hidden middle", "U3": "Storage and speed", "U4": "Code swap",
         "U5": "Compare models"}


def results(query, i, kind="vae", spec=BEST):
    """The five closest pictures, each marked right or wrong."""
    rows, _ = retrieval.five_closest(kind, spec, query)
    truth = int(val["y"][i])
    right = int((catalog["y"][rows] == truth).sum())
    st.markdown(f"**{right} of 5 are {common.CLASSES[truth]}**")
    cells = common.row()
    for row in rows.tolist():
        with cells.container(width=96):
            category = int(catalog["y"][row])
            colour, mark = ("green", "✓") if category == truth else ("red", "✗")
            common.picture(catalog["x"][row], size=84)
            st.markdown(f":{colour}[{mark} {common.CLASSES[category]}]")


def pick(i):
    state.update(image=i, category="Any")


def saved_scores():
    rows = common.table("10-release", "val_summary.csv") or []
    return {r["method"]: r for r in rows}


def u1_try():
    st.markdown("Click a picture. The model looks through "
                f"{len(catalog['x']):,} others and shows the five closest.")
    for start_at in (0, 5):
        cells = common.row()
        for k in range(start_at, start_at + 5):
            i = int((val["y"] == k).nonzero()[1])
            with cells.container(width=112):
                common.picture(val["x"][i], size=84)
                st.button(common.CLASSES[k], on_click=pick, args=(i,), key=f"u1_{k}", width="stretch",
                          help="Search for this picture")
    i = state["image"]
    cells = common.row()
    with cells.container(width=112):
        common.picture(val["x"][i], "You asked for", size=112)
    with cells.container(width=560):
        results(common.image_tensor(i), i)


def u1_expect():
    scores = saved_scores()
    if chosen in scores:
        st.markdown(f"Over all {len(val['x']):,} comparison pictures, on average "
                    f"**{story.out_of_five(scores[chosen]['clean_p5'])}** items are the right kind. Trousers, bags and "
                    "ankle boots do best. Shirts, coats and pullovers are often mixed up.")


def u2_try():
    st.toggle("Hide the middle of the picture", key="u2_hide")
    i = state["image"]
    query = common.image_tensor(i)
    sides = [("Before: whole picture", query)]
    if state["u2_hide"]:
        sides.append(("After: middle hidden", masks.apply_mask(query, masks.load_mask_spec())))
    for column, (title, q) in zip(st.columns(2, gap="large"), sides):
        with column:
            st.markdown(f"##### {title}")
            common.picture(q, size=140)
            results(q, i)
    st.caption("Change the picture in the sidebar. The hidden part is never filled in.")


def u2_expect():
    scores = saved_scores()
    if chosen in scores:
        r = scores[chosen]
        st.markdown(f"On average the score falls from **{story.out_of_five(r['clean_p5'])}** to "
                    f"**{story.out_of_five(r['masked_p5'])}**. One picture can fall more, less or not at all.")


TIMED = (("Raw pixels", "raw", None, "raw"), ("PCA, 16 numbers", "pca", None, "pca16"),
         ("VAE, 16 numbers", "vae", BEST, "vae_z16"))


def measure():
    """Time one search per method on this computer."""
    out = []
    for name, kind, spec, _ in TIMED:
        # Prepared first, so that only encoding and comparing are timed, not the app around them.
        encode, index = retrieval.feature_fn(kind, spec), retrieval.index(kind, spec, common.mode())
        find = lambda q: explain.nearest(encode(q), index, catalog["ids"])
        queries = [val["x"][k : k + 1] for k in range(40)]
        out.append({"Method": name, "Time for one search (ms)": timing.median_ms(find, queries, warmup=5),
                    "Catalogue size (MB)": storage.index_bytes(index) / 1e6})
    state["u3_measured"] = out


def u3_try():
    st.markdown("Press the button. Your computer runs 40 searches with each method, right now.")
    st.button("Time it", type="primary", icon=":material/timer:", on_click=measure)
    if "u3_measured" in state:
        longest = lambda key: max(r[key] for r in state["u3_measured"])
        st.dataframe(state["u3_measured"], hide_index=True, width="stretch", column_config={
            key: st.column_config.ProgressColumn(key, min_value=0, max_value=longest(key), format="%.2f")
            for key in ("Time for one search (ms)", "Catalogue size (MB)")})
        st.caption("Shorter bars are better. Times change a little from run to run.")


def u3_expect():
    costs = common.table("06-size", "b_costs.csv")
    if costs:
        facts = {r["method"]: r for r in reversed(costs)}
        st.markdown("On the computer we used: " + ", ".join(
            f"**{name}** {facts[code]['median_ms']:.2f} ms and {facts[code]['index_bytes'] / 1e6:.1f} MB"
            for name, _, _, code in TIMED) + ". Your times will differ, the order of sizes will not.")


def shuffle():
    state["u4_round"] = state.get("u4_round", 0) + 1


def u4_try():
    st.markdown("Give every picture **another picture's code** and draw it again. If the drawing gets much "
                "worse, the model was really using the code.")
    st.button("Shuffle codes", type="primary", icon=":material/shuffle:", on_click=shuffle)
    if "u4_round" not in state:
        return
    x = val["x"][:512]
    for beta, title in ((1.0, "Normal model (β = 1)"), (100.0, "Far too tidy model (β = 100)")):
        model = common.model(16, beta, state["seed"])
        out = swap.swap_losses(model, x.to(next(model.parameters()).device), state["u4_round"])
        st.markdown(f"##### {title}")
        rows = (("Original", x[:6]), ("Own code", explain.decode_images(model, out["codes"][:6])),
                ("Another's code", explain.decode_images(model, out["swapped_codes"][:6])))
        for name, images in rows:
            st.caption(name)
            cells = common.row()
            for image in images:
                with cells.container(width=84):
                    common.picture(image, size=84)
        change = out["increase"]
        verdict = (f"got worse by **{change:.0f}**" if change >= 1 else
                   f"**hardly changed** ({abs(change):.1f} on a scale of hundreds)")
        st.markdown(f"Over {len(x)} pictures the drawing error {verdict}.")


def u4_expect():
    rows = common.table("08-collapse", "d_swap.csv")
    if rows:
        mean = lambda beta: np.mean([r["increase"] for r in rows if r["beta"] == beta and r["latent"] == 16])
        st.markdown(f"Saved results: the error rises by about **{mean(1):.0f}** for the normal model and by "
                    f"**{mean(100):.3f}** for the far too tidy one. The second ignores its code.")


def u5_try():
    keys = sorted(k for k in common.available() if k[2] == state["seed"])
    name = lambda k: f"{k[0]} numbers, β = {k[1]:g}"
    a, b = st.columns(2)
    first = a.selectbox("Model A", keys, index=keys.index(BEST) if BEST in keys else 0, format_func=name)
    normal = next((k for k in keys if k[:2] == (16, 1.0) and k != BEST), keys[-1])
    second = b.selectbox("Model B", keys, index=keys.index(normal), format_func=name)
    i = state["image"]
    x = common.image_tensor(i)
    drawn = [explain.decode_images(m, explain.features(m, x))[0].cpu().numpy().reshape(28, 28)
             for m in (common.model(*first), common.model(*second))]
    gap = np.abs(drawn[0] - drawn[1])
    marked = np.repeat(drawn[0][..., None], 3, axis=2)
    weight = np.clip(gap / 0.5, 0, 1)[..., None]
    marked = marked * (1 - weight) + weight * np.array([1.0, 0.25, 0.1])
    cells = common.row()
    for image, caption in zip((x[0], *drawn), ("Original", "Model A draws", "Model B draws")):
        with cells.container(width=140):
            common.picture(image, caption, size=140)
    with cells.container(width=140):
        st.image(np.kron(marked, np.ones((5, 5, 1))).clip(0, 1), caption="Red: where they differ", width=140)
    for column, key, label in zip(st.columns(2, gap="large"), (first, second), "AB"):
        with column:
            st.markdown(f"##### Search with model {label}")
            results(x, i, "vae", key)


def u5_expect():
    rows = common.table("08-collapse", "d_swap.csv")
    if rows:
        error = {(r["latent"], r["beta"]): r["recon_own_code"] for r in rows if r["seed"] == state["seed"]}
        st.markdown("Saved drawing errors, lower is sharper:\n\n" + "\n".join(
            f"- {latent} numbers, β = {beta:g}: **{value:.0f}**" for (latent, beta), value in sorted(error.items())))


# key: (what it is, try it, what to expect, steps, code, how the VAE helps)
UPGRADES = {
    "U1": ("A search by picture: give it one item and it returns the five that look most alike.",
           u1_try, u1_expect,
           ["Turn every catalogue picture into its 16-number code, once.",
            "Turn your picture into a code the same way.",
            "Measure how far apart the codes are and keep the five closest."],
           [explain.features, explain.nearest],
           "The VAE supplies the codes. Comparing 16 numbers is far less work than comparing 784 pixels."),
    "U2": ("A stress test: a black square covers the middle of the picture you search with.",
           u2_try, u2_expect,
           ["Set a central 14 × 14 square to black, in the query only.",
            "Search as before, with the same catalogue.", "Count how many results are still the right kind."],
           [masks.apply_mask],
           "It does not help here: the VAE cannot see what is hidden, and raw pixels keep more of their score."),
    "U3": ("A measurement of what short codes save: disk space and time.", u3_try, u3_expect,
           ["Count the bytes of each catalogue.", "Warm up, then time single searches.",
            "Report the middle time, so one slow run does not mislead."],
           [storage.index_bytes, timing.median_ms],
           "Codes make a much smaller catalogue. PCA does the same with a far smaller model."),
    "U4": ("A check that the decoder listens to its code.", u4_try, u4_expect,
           ["Make a code for each picture.", "Shuffle so that no picture keeps its own.",
            "Draw again and measure how much worse the drawings are."],
           [swap.swap_losses],
           "It shows the VAE's codes carry real information, and it catches a model whose codes do not."),
    "U5": ("The same picture through two trained models, side by side.", u5_try, u5_expect,
           ["Load two saved models; nothing is trained.", "Draw the picture with each.",
            "Colour the pixels where the two drawings disagree, and search with both."],
           [explain.decode_images],
           "Every setting is a different trade between sharp drawings and tidy codes. Here you can see it."),
}

key = st.segmented_control("Upgrade", list(UPGRADES), key="upgrade", default="U1",
                           format_func=lambda k: f"{k} · {NAMES[k]}") or "U1"
what, try_it, expect, steps, code, helps = UPGRADES[key]
st.subheader("What it is")
st.markdown(what)
st.subheader("Try it")
with st.container(border=True):
    try_it()
st.subheader("What you should see")
expect()
st.subheader("How we built it")
st.markdown("\n".join(f"{n}. {step}" for n, step in enumerate(steps, 1)))
with st.expander("The real code"):
    for target in code:
        common.source(target)
st.subheader("How the VAE helps")
st.markdown(helps)
