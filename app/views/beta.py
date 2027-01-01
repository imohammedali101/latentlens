"""The same image through models trained with different beta."""
import streamlit as st
import torch

import charts
import common
from src import explain, swap

st.title("What β changes")
common.formula(r"\mathcal L = R + \beta K")
st.markdown("**β is the price of information in the code.** Small β: the model may use a detailed code. "
            "Large β: detail costs too much, and in the extreme the code is ignored.")

i, _, _, seed = common.choice()
x = common.image_tensor(i)
betas = sorted(b for latent, b, s in common.available() if latent == 16 and s == seed)
if not betas:
    st.info("This page needs the 16-dimensional models. Run `python run_all.py`.")
    st.stop()
models = {b: common.model(16, b, seed) for b in betas}
eps = common.noise(16)
traces = {b: explain.trace(m, x, eps) for b, m in models.items()}
prior = torch.randn(16, generator=torch.Generator().manual_seed(1628))
MEANING = {0.0: "no KL term", 0.5: "weak pull", 1.0: "true ELBO", 4.0: "strong pull", 100.0: "collapse"}

st.subheader("1 · Rebuild your image")
cells = common.row()
for b in betas:
    with cells.container(width=170):
        st.markdown(f"**β = {b:g}**  \n{MEANING.get(b, '')}")
        common.picture(traces[b]["recon"], size=168)
        st.markdown(f"R **{traces[b]['R']:.0f}**  \nK **{traces[b]['K']:.1f}**")
st.caption("Lower R means a closer copy. Higher K means more information in the code.")

st.subheader("2 · Decode the same random code")
cells = common.row()
for b in betas:
    with cells.container(width=170):
        z = prior.to(x.device)[None]
        common.picture(explain.decode_images(models[b], z)[0], f"β = {b:g}", size=168)
st.caption("Without the KL term (β = 0) random codes land where the decoder has never been.")

st.subheader("3 · Which dimensions are used?")
for row in [betas[k : k + 2] for k in range(0, len(betas), 2)]:
    for column, b in zip(st.columns(2), row):
        with column:
            charts.bars([("KL", traces[b]["kl_dim"].tolist(), common.BETA_COLORS.get(b, "#257de0"))],
                        "nats", f"β = {b:g}", height=2.6, floor=1.0)
st.caption("Scales differ between charts, so read the numbers on the left. Flat at zero means collapsed.")

st.subheader("4 · Does the decoder listen to the code?")
st.markdown("Give every image **another image's code**. If the result gets much worse, the decoder relies on "
            "the code.")
picked = st.selectbox("Model", betas, index=betas.index(1.0) if 1.0 in betas else 0,
                      format_func=lambda b: f"β = {b:g}")


@st.cache_data(show_spinner="Swapping codes over 5,000 images…")
def swapped(run, _model):
    images = common.data_now()["val"]["x"]
    out = swap.swap_losses(_model, images, 1628)
    own = explain.decode_images(_model, out["codes"][:6]).cpu()
    other = explain.decode_images(_model, out["swapped_codes"][:6]).cpu()
    return out["original"], out["swapped"], images[:6, 0].cpu(), own, other


own_loss, other_loss, originals, own, other = swapped((picked, seed, common.mode()), models[picked])
a, b, c = st.columns(3)
a.metric("R with own code", f"{own_loss:.1f}")
b.metric("R with swapped code", f"{other_loss:.1f}")
c.metric("Increase", f"{other_loss - own_loss:.0f} nats")
for name, images in (("original", originals), ("own code", own), ("swapped", other)):
    cells = common.row()
    for image in images:
        with cells.container(width=112):
            common.picture(image, name, size=112)

st.subheader("5 · How training went")
histories = {b: common.run_record(16, b, seed) for b in betas if b in (0.5, 1.0, 4.0, 100.0)}
left, right = st.columns(2)
for column, term, title in ((left, "recon", "Rebuild error R"), (right, "kl", "KL term K")):
    with column:
        charts.lines([(f"β={b:g}", [h["val"][term] for h in r["history"]], common.BETA_COLORS[b])
                      for b, r in histories.items() if r], "nats (validation)", title)
st.caption("Darker lines mean larger β. β = 0 is left out because its KL is about twenty times larger.")
