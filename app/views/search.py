"""Find catalogue items similar to an image, with or without the centre hidden."""
import streamlit as st

import common
import retrieval
from src import explain, masks, storage, timing

st.title("Find similar items")
st.markdown("The catalogue is the 55,000 training images. Every image becomes a short list of numbers; the "
            "**five closest** lists win.")
common.formula(r"d(a,b)=\sqrt{\textstyle\sum_j (a_j-b_j)^2}, \qquad "
         r"\text{Precision@5}=\frac{\text{results in the same category}}{5}")

common.words("code", "β", "PCA", "Precision@5")


def show_case(row):
    st.session_state.update(image=row["image_number"], category="Any", seed=row["seed"], latent=16, hide=True)


cases = {r["case"]: r for r in common.table("07-demo", "demo_cases.csv")}
if cases:
    st.markdown("**Demo cases**, chosen by a fixed rule with the selected model (masked query):")
    for column, (case, label) in zip(st.columns(2), (("ordinary", "Ordinary case"), ("failure", "Failure case"))):
        if case in cases:
            row = cases[case]
            column.button(label, on_click=show_case, args=(row,), width="stretch",
                          help=f"{row['category']}: {row['clean_matches']} of 5 clean, "
                               f"{row['masked_matches']} of 5 masked")

i, _, _, seed = common.choice()
val, catalog = common.data_now()["val"], common.data_now()["train"]
methods = retrieval.methods(seed)


defaults = [n for n in ("Raw pixels (784 numbers)", "VAE, 16 numbers, β = 4", "VAE, 16 numbers, β = 1")
            if n in methods]
chosen = st.multiselect("Methods to compare", list(methods), default=defaults)
hide = st.toggle("Hide the centre of the image", key="hide", help="A 14×14 black square, a quarter of the area")

query = val["x"][i : i + 1]
if hide:
    query = masks.apply_mask(query, masks.load_mask_spec())
a, b = st.columns([1, 3])
with a:
    common.picture(query, f"Query: {common.CLASSES[common.label(i)]}", size=196)
with b:
    if hide:
        st.warning("Only the query is masked. The catalogue stays clean, and nothing repairs the hidden part.")
    st.markdown("A **match** means the same category. It does not mean the same product.")

for name in chosen:
    st.divider()
    features = retrieval.feature_fn(*methods[name])
    index = retrieval.index(*methods[name], common.mode())
    find = lambda q: retrieval.five_closest(*methods[name], q)
    rows, distances = find(query)
    matches = int((catalog["y"][rows] == val["y"][i]).sum())
    st.markdown(f"#### {name}: {matches} of 5 match")
    st.progress(matches / 5)
    st.caption(f"{index.shape[1]} numbers per image · catalogue {storage.index_bytes(index):,} bytes · "
               f"{timing.median_ms(find, [query] * 5, warmup=1):.2f} ms for this query")
    cells = common.row()
    with cells.container(width=112):
        if methods[name][0] == "vae":
            common.picture(explain.decode_images(common.model(*methods[name][1]),
                                                 features(query))[0], "what it rebuilds", size=112)
        else:
            st.caption("no decoder")
    for row, distance in zip(rows.tolist(), distances.tolist()):
        with cells.container(width=112):
            category = int(catalog["y"][row])
            colour, mark = ("green", "✓") if category == common.label(i) else ("red", "✗")
            common.picture(catalog["x"][row], size=112)
            st.markdown(f":{colour}[**{mark} {common.CLASSES[category]}**]")
            st.caption(f"distance {distance:.2f}")

summary = common.table("10-release", "val_summary.csv")
if summary:
    st.divider()
    st.subheader("Over all 5,000 validation images")
    st.markdown("One image can mislead. These are the averages:")
    st.dataframe([{"method": common.method_name(r["method"]), "clean P@5": round(r["clean_p5"], 3),
                   "masked P@5": round(r["masked_p5"], 3), "catalogue bytes": r["index_bytes"]}
                  for r in summary], width="stretch", hide_index=True)
