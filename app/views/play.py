"""Move the code and watch the picture change."""
import matplotlib.pyplot as plt
import streamlit as st
import torch

import charts
import common
from experiments.c_traversal import interpolate
from src import explain

st.title("Play with the code")
st.markdown("The **code** z is all the decoder gets. Change it and see what the picture becomes.")

i, latent, beta, seed = common.choice()
m = common.model(latent, beta, seed)
x = common.image_tensor(i)
with torch.no_grad():
    mu, logvar = m.encode(x)
kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)[0]

sliders, samples, blend, plane = st.tabs([":material/tune: Sliders", ":material/casino: New pictures", ":material/swap_horiz: Blend two", ":material/map: 2D map"])

with sliders:
    st.markdown("Each slider is one number of the code. They start at this image's mean μ and are sorted by "
                "how much information they carry (KL).")
    order = kl.argsort(descending=True).tolist()
    keys = {d: f"code_{latent}_{beta}_{seed}_{i}_{d}" for d in order}
    start = {d: float(round(min(max(mu[0, d].item(), -4), 4), 2)) for d in order}
    cells = common.row()
    left, right = cells.container(width=400), cells.container(width=280)
    with right:
        def reset():
            for d, key in keys.items():
                st.session_state[key] = start[d]

        st.button("↺ Back to this image's code", on_click=reset, width="stretch")
        picture_slot = st.empty()
    values = dict(start)
    with left:
        def slider(column, d):
            with column:
                st.session_state.setdefault(keys[d], start[d])
                values[d] = st.slider(f"z[{d}] · KL {kl[d].item():.2f}", -4.0, 4.0, step=0.05, key=keys[d])

        for row in range(0, min(6, latent), 2):
            for column, d in zip(st.columns(2), order[row : row + 2]):
                slider(column, d)
        if latent > 6:
            with st.expander(f"The other {latent - 6} dimensions (they carry little or nothing)"):
                for row in range(6, latent, 2):
                    for column, d in zip(st.columns(2), order[row : row + 2]):
                        slider(column, d)
    code = torch.tensor([[values[d] for d in range(latent)]], device=mu.device, dtype=mu.dtype)
    with picture_slot.container():
        common.picture(explain.decode_images(m, code)[0], "decoded from the sliders", size=280)
        common.picture(x, "your image", size=140)
    st.info("Try the first slider from −3 to 3. Notice that one number often changes several things at once, "
            "so a dimension has no fixed meaning.")

with samples:
    st.markdown("Draw codes from the **prior** N(0, I), with no input image, and decode them. This is how a "
                "VAE generates new pictures.")
    common.formula(r"z \sim \mathcal N(0, I), \qquad \hat x = \mathrm{sigmoid}(\mathrm{Decoder}(z))")
    state = st.session_state
    state.setdefault("prior_seed", 1628)
    st.button("Draw eight new ones", icon=":material/casino:", on_click=lambda: state.update(prior_seed=state["prior_seed"] + 1),
              type="primary")
    z = torch.randn(8, latent, generator=torch.Generator().manual_seed(state["prior_seed"])).to(mu.device)
    images = explain.decode_images(m, z)
    cells = common.row()
    for k in range(8):
        with cells.container(width=168):
            common.picture(images[k], size=168)
    st.info("Pick β = 0 in the sidebar and look again: without the KL term these turn into noise.")

with blend:
    st.markdown("Walk in a straight line from one code to another and decode along the way.")
    common.formula(r"z(t) = (1-t)\,\mu_A + t\,\mu_B")
    last = len(common.data_now()["val"]["x"]) - 1
    other = st.number_input("Second image (B). The sidebar image is A.", 0, last, 0, step=1)
    with torch.no_grad():
        ends = torch.cat([mu, m.encode(common.image_tensor(int(other)))[0]])
    path = explain.decode_images(m, interpolate(ends[0], ends[1], 9))
    cells = common.row()
    for k in range(9):
        with cells.container(width=90):
            common.picture(path[k], f"t={k / 8:.2f}", size=90)
    t = st.slider("Position t between A and B", 0.0, 1.0, 0.5, 0.05)
    cells = common.row(vertical_alignment="center")
    with cells.container(width=168):
        common.picture(x, "A", size=168)
    with cells.container(width=224):
        common.picture(explain.decode_images(m, ((1 - t) * ends[0] + t * ends[1])[None])[0], f"t = {t:.2f}",
                       size=224)
    with cells.container(width=168):
        common.picture(common.image_tensor(int(other)), "B", size=168)


@st.cache_data(show_spinner="Encoding the validation images…")
def codes_2d(run, _model):
    val = common.data_now()["val"]
    return explain.features(_model, val["x"]).cpu().numpy(), val["y"].cpu().numpy()


with plane:
    if (2, 1.0, seed) not in common.available():
        st.info("This needs the 2-dimensional model. Run `python run_all.py`.")
    else:
        flat = common.model(2, 1.0, seed)
        st.markdown("With only **2** numbers per image the whole code space can be drawn. Each dot is a "
                    "validation image. Move the ✚ and see what the decoder draws there.")
        cells = common.row()
        left, right = cells.container(width=400), cells.container(width=280)
        with right:
            px = st.slider("first number", -3.5, 3.5, 0.0, 0.1)
            py = st.slider("second number", -3.5, 3.5, 0.0, 0.1)
            point = torch.tensor([[px, py]], device=mu.device)
            common.picture(explain.decode_images(flat, point)[0], f"decoded at ({px:.1f}, {py:.1f})", size=252)
        with left:
            points, classes = codes_2d((seed, common.mode()), flat)
            fig, ax = plt.subplots(figsize=(7, 5.4))
            markers = "osD^v<>PXh"
            for c, name in enumerate(common.CLASSES):
                chosen = points[classes == c]
                ax.scatter(chosen[:, 0], chosen[:, 1], s=6, marker=markers[c], color=plt.get_cmap("tab10")(c),
                           label=name, alpha=0.55, linewidths=0)
            ax.plot(px, py, marker="P", markersize=17, color="black", markeredgecolor="white")
            ax.set_xlim(-3.6, 3.6)
            ax.set_ylim(-3.6, 3.6)
            ax.set_xlabel("first code number")
            ax.set_ylabel("second code number")
            ax.legend(frameon=False, markerscale=2.5, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
            fig.tight_layout()
            charts.show(fig)
