"""The whole project in everyday words, read from top to bottom."""
import streamlit as st

import common
import scene3d
import story
from src import explain, masks

state = st.session_state
data = common.data_now()
val, train = data["val"], data["train"]
facts = story.current()
chosen = common.decision() or "vae_z16_b1"
latent, beta = int(chosen.split("_")[1][1:]), float(chosen.split("_")[2][1:])
model = common.model(latent, beta, state["seed"])

st.title("Can a computer find clothes that look alike?")
st.markdown("We taught a small neural network, a **variational autoencoder (VAE)**, to describe a picture of "
            f"clothing with just **{latent} numbers**. Then we tested how useful those numbers are.")
with st.container(border=True):
    st.markdown("**New here?**\n\n1. Read down this page.\n2. Open **Try the upgrades** and click a picture.\n"
                "3. Want the equations? Choose **With maths** in the sidebar.")

st.header("1 · The problem")
shoe = val["x"][int((val["y"] == common.CLASSES.index("Sneaker")).nonzero()[0])]
hidden = masks.apply_mask(shoe[None], masks.load_mask_spec())[0]
with common.row(vertical_alignment="center"):
    with st.container(width=168):
        common.picture(shoe, "A shoe", size=168)
    with st.container(width=168):
        common.picture(hidden, "Its middle hidden", size=168)
    with st.container(width=340):
        st.markdown("A shop has thousands of pictures. Given one, we want the five that look most like it, "
                    "**even when part of the picture is covered**.")
        st.caption("The pictures are Fashion-MNIST: tiny grey images, 28 × 28 pixels, in ten kinds of clothing.")

st.header("2 · The idea")
st.markdown(f"Squeeze each picture into {latent} numbers, its **code**, then ask the network to draw the "
            "picture again from the code alone. If the drawing is close, the code kept what matters.")
i = state["image"]
x = common.image_tensor(i)
code = explain.features(model, x)
with common.row(vertical_alignment="center"):
    with st.container(width=168):
        common.picture(x, f"{x[0].numel()} pixel values", size=168)
    with st.container(width=380):
        st.caption(f"The {latent} numbers for this picture")
        st.bar_chart({"value": code[0].tolist()}, height=190, color="#1b64be")
    with st.container(width=168):
        common.picture(explain.decode_images(model, code)[0], "drawn from the code", size=168)
st.caption("Drawn by our chosen model. Pick another picture in the sidebar. The drawing is blurry: fine detail does not survive.")
st.page_link("views/how.py", label="Watch each step of the network", icon=":material/account_tree:")

st.header("3 · Watch it work")
st.markdown("This is your picture going through the trained network, layer by layer. Every small square is a "
            "real value the model computed. Press **Play**, or step through at your own pace.")
scene3d.journey(model, x)

st.header("4 · How we did it")
STEPS = {
    "Data": f"{len(train['x']):,} pictures to learn from, {len(val['x']):,} to compare choices with, and a "
            "separate test set that stayed closed until the end.",
    "Train": "The network saw only pictures, never their names. It was rewarded for drawing each one well and "
             "for keeping its codes tidy.",
    "Experiment": "Six experiments changed one thing at a time: how tidy the code must be, its size, and the "
                  "random seed.",
    "Choose": "On the comparison pictures only, we picked the model that found the most correct items with "
              "the middle hidden.",
    "Freeze": "Every setting was written down and locked before the test pictures were read.",
    "Test": "The locked models were scored on new pictures. Nothing was changed afterwards.",
}
step = st.segmented_control("Pick a step", list(STEPS), default="Data", key="story_step")
st.markdown(f"**{step or 'Data'}.** {STEPS[step or 'Data']}")
st.page_link("views/experiments.py", label="See the six experiments", icon=":material/science:")

st.page_link("views/upgrades.py", label="Try the upgrades yourself", icon=":material/rocket_launch:")

st.header("5 · How the VAE helps, and where it does not")
if not facts:
    st.info("Run `python run_all.py` to measure these.")
    st.stop()
helps, not_helps = st.columns(2)
with helps, st.container(border=True):
    st.subheader(":material/check_circle: It helps")
    st.markdown(f"- The catalogue of codes is **{facts['index_times_smaller']} times smaller** than the pixels.\n"
                f"- One search is about **{facts['times_faster']} times faster**.\n"
                "- It can draw, blend and invent pictures. Comparing pixels cannot.\n"
                "- Similar items end up close together, although it was never told their names.")
with not_helps, st.container(border=True):
    st.subheader(":material/cancel: It does not")
    better = [words for key, words in (("raw", "comparing raw pixels"), ("pca", "PCA"))
              if facts[key]["masked"] > facts["vae"]["masked"]]
    hidden_line = (f"With the middle hidden, **{' and '.join(better)}** find{'s' if len(better) == 1 else ''} "
                   "more correct items than the VAE." if better else
                   "With the middle hidden, every method does much worse.")
    st.markdown(f"- {hidden_line}\n"
                f"- PCA, a classic method, gives an equally small catalogue with a model "
                f"**{facts['vae_model_bytes'] / facts['pca_model_bytes']:.0f} times smaller**.\n"
                "- It does not fill in the hidden part of the picture.\n"
                "- The pictures it draws are blurry.")

st.header("6 · Did it work?")
st.markdown("Of the five items found, how many are the same kind of clothing? Scored on the test pictures.")
score = lambda title: st.column_config.ProgressColumn(title, min_value=0, max_value=5, format="%.1f of 5")
st.dataframe([{"Method": name, "Whole picture": 5 * facts[key]["clean"], "Middle hidden": 5 * facts[key]["masked"]}
              for key, name in (("raw", "Compare raw pixels"), ("pca", "PCA, 16 numbers"),
                                ("vae", "Our VAE, 16 numbers"))],
             column_config={"Whole picture": score("Whole picture"), "Middle hidden": score("Middle hidden")},
             hide_index=True, width="stretch")
st.success(f"**In short:** the VAE's codes work, finding {story.out_of_five(facts['vae']['clean'])} on whole "
           "pictures and saving space and time, but it is not the most accurate method, above all when the "
           "middle is hidden.")
