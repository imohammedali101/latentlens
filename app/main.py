"""Start with:  streamlit run app/main.py"""
import random

import streamlit as st

import common

st.set_page_config(page_title="VAE explorer", page_icon=":material/search:", layout="wide")

if common.mode() is None:
    st.title("No trained models yet")
    st.markdown("Create them first, then reload this page:")
    st.code("python run_all.py --quick   # about 20 seconds\npython run_all.py           # full, about 7 minutes")
    st.stop()

# Narrow windows: put the explanation above its picture, so that neither column gets too thin to read.
st.html("""<style>
.katex-display { font-size: 0.92em; }
@media (max-width: 1200px) {
  .st-key-explain > [data-testid="stHorizontalBlock"],
  .st-key-explain [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] h2) { flex-direction: column; }
  .st-key-explain [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] h2) > [data-testid="stColumn"] { width: 100%; }
}
</style>""")

page = st.navigation({
    "": [st.Page("views/start.py", title="Start here", icon=":material/flag:", default=True),
         st.Page("views/upgrades.py", title="Try the upgrades", icon=":material/rocket_launch:"),
         st.Page("views/experiments.py", title="Experiments", icon=":material/science:")],
    "Explore": [
        st.Page("views/map.py", title="3D code map", icon=":material/scatter_plot:"),
        st.Page("views/how.py", title="How the VAE works", icon=":material/account_tree:"),
        st.Page("views/play.py", title="Play with the code", icon=":material/tune:"),
        st.Page("views/beta.py", title="What β changes", icon=":material/balance:"),
        st.Page("views/search.py", title="Find similar items", icon=":material/image_search:"),
    ],
})

# Sidebar choices live here so that they stay the same across pages.
state = st.session_state
labels = common.data_now()["val"]["y"].tolist()
state.setdefault("image", 3)


def surprise():
    state["image"] = random.randrange(len(labels))
    state["category"] = "Any"


def first_of_category():
    if state["category"] != "Any":
        state["image"] = labels.index(common.CLASSES.index(state["category"]))


with st.sidebar:
    st.radio("Explanations", ["Simple", "With maths"], key="level", horizontal=True,
             help="With maths adds the equations, symbols and code.")
    st.header("Your image")
    st.selectbox("Jump to a category", ["Any", *common.CLASSES], key="category", on_change=first_of_category)
    st.number_input("Validation image number", 0, len(labels) - 1, key="image", step=1)
    st.button("Surprise me", icon=":material/casino:", on_click=surprise, width="stretch")
    common.picture(common.image_tensor(state["image"]), common.CLASSES[labels[state["image"]]], size=140)

    # Kept in an expander, not hidden per page, so the choice survives moving between pages.
    with st.expander("Model settings (advanced)", icon=":material/settings:"):
        saved = common.available()
        sizes = sorted({k[0] for k in saved}, reverse=True)
        st.radio("Code size (numbers per image)", sizes, key="latent", horizontal=True)
        betas = sorted({k[1] for k in saved if k[0] == state["latent"]})
        if state.get("beta") not in betas:
            state["beta"] = 1.0 if 1.0 in betas else betas[0]
        st.selectbox("β · how tidy the code must be", betas, key="beta", format_func=lambda b: f"{b:g}",
                     help="Higher β asks for tidier codes and gives blurrier drawings.")
        seeds = sorted({k[2] for k in saved})
        st.radio("Training seed", seeds, key="seed", horizontal=True,
                 help="The same training run again with different random numbers, to check for luck.")
        if common.mode() == "quick":
            st.warning("Showing quick-mode models (2 epochs). Run `python run_all.py` for the real ones.")

page.run()
