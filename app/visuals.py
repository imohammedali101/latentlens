"""One picture with real numbers for each part of the map."""
import numpy as np
import streamlit as st
import torch

import charts
import common
import parts
from src import explain


def two_images(a, b, first, second):
    left, right = st.columns(2)
    with left:
        common.picture(a, first)
    with right:
        common.picture(b, second)


def show_input(m, x, t):
    common.picture(x, f"validation image {common.choice()[0]}: {common.CLASSES[common.label(common.choice()[0])]}",
                   size=280)
    st.markdown(f"784 numbers, smallest **{x.min().item():.2f}**, largest **{x.max().item():.2f}**, "
                f"average **{x.mean().item():.3f}**.")


def show_encoder(m, x, t):
    with torch.no_grad():
        first = torch.relu(m.enc_conv1(x))[0]
    st.markdown("Shapes on the way through:")
    st.markdown(f"`1×28×28` → conv → `32×14×14` → conv → `64×7×7` → flatten `3136` → `256` → "
                f"μ `{m.latent}` and log σ² `{m.latent}`")
    st.markdown("What the first layer responds to (8 of its 32 filters; bright means a strong response):")
    strongest = first.flatten(1).amax(1).argsort(descending=True)[:8].tolist()
    for row in (strongest[:4], strongest[4:]):
        for column, k in zip(st.columns(4), row):
            with column:
                common.picture(first[k] / first[k].max().clamp_min(1e-6), f"filter {k}", size=112)


def show_latent(m, x, t):
    charts.bars([("centre μ", t["mu"].tolist(), "#257de0")], "μ", "Where each dimension is centred", 2.4)
    charts.bars([("width σ", t["sigma"].tolist(), "#00715c")], "σ", "How uncertain each dimension is", 2.4)
    st.caption("Notice: dimensions with σ near 1 and μ near 0 say nothing about this image.")


def show_noise(m, x, t):
    charts.bars([("noise ε", t["eps"].tolist(), "#00715c")], "ε", "Today's random draw")
    st.button("Draw new noise", icon=":material/casino:", on_click=common.redraw_noise, width="stretch")


def show_sample(m, x, t):
    d = st.selectbox("Follow one dimension", range(m.latent),
                     index=int(t["kl_dim"].argmax()), format_func=lambda j: f"dimension {j}")
    mu, sigma, eps, z = (t[k][d].item() for k in ("mu", "sigma", "eps", "z"))
    common.formula(rf"\begin{{aligned}} z_{{{d}}} &= \mu + \sigma\cdot\epsilon \\ &= {mu:.3f} + {sigma:.3f}\times({eps:.3f}) "
             rf"\\ &= {z:.3f} \end{{aligned}}")
    charts.bars([("μ", t["mu"].tolist(), "#257de0"), ("sampled z", t["z"].tolist(), "#00715c")], "value")
    st.button("Draw new noise", icon=":material/casino:", on_click=common.redraw_noise, width="stretch")


def show_decoder(m, x, t):
    codes = torch.stack([t["mu"] + t["sigma"] * torch.randn_like(t["mu"].cpu()).to(t["mu"].device)
                         for _ in range(3)])
    st.markdown("The code from the mean, then three other samples of the **same** image:")
    images = explain.decode_images(m, torch.cat([t["mu"][None], codes]))
    for column, image, name in zip(st.columns(4), images, ["from μ", "sample 1", "sample 2", "sample 3"]):
        with column:
            common.picture(image, name, size=140)
    st.caption("Notice how little the samples differ: the encoder is fairly sure about this image.")


def show_output(m, x, t):
    a, b, c = st.columns(3)
    with a:
        common.picture(x, "input x", size=168)
    with b:
        common.picture(t["recon"], "output x̂", size=168)
    with c:
        common.picture((x[0, 0] - t["recon"]).abs(), "difference", size=168)
    st.caption("Bright pixels in the difference are what the 16 numbers could not keep.")


def show_recon(m, x, t):
    left, right = st.columns([1, 1.3])
    with left:
        common.picture(t["recon"], "output", size=196)
    with right:
        charts.heat(t["pixel_loss"].cpu().numpy(), "penalty per pixel (nats)")
    row = st.slider("Pixel row", 0, 27, 14)
    col = st.slider("Pixel column", 0, 27, 14)
    xi, pi = x[0, 0, row, col].item(), float(np.clip(t["recon"][row, col].item(), 1e-6, 1 - 1e-6))
    value = t["pixel_loss"][row, col].item()
    common.formula(rf"\begin{{aligned}} -[&{xi:.2f}\log {pi:.3f} \\ &+ {1 - xi:.2f}\log {1 - pi:.3f}] = {value:.3f} \end{{aligned}}")
    st.metric("R, all 784 pixels added", f"{t['R']:.1f} nats")


def show_kl(m, x, t):
    charts.bars([("KL", t["kl_dim"].tolist(), "#5538c4")], "nats", "KL per dimension for this image")
    d = int(t["kl_dim"].argmax())
    mu, s2, lv = t["mu"][d].item(), t["sigma"][d].item() ** 2, t["logvar"][d].item()
    st.markdown(f"The largest one, dimension {d}:")
    common.formula(rf"\begin{{aligned}} \tfrac12\big(&{mu:.2f}^2 + {s2:.3f} - 1 \\ &- ({lv:.2f})\big) = {t['kl_dim'][d].item():.3f} \end{{aligned}}")
    st.metric("K, all dimensions added", f"{t['K']:.2f} nats")


def show_loss(m, x, t):
    beta = common.choice()[2]
    a, b, c = st.columns(3)
    a.metric("R (rebuild)", f"{t['R']:.1f}")
    b.metric("K (KL)", f"{t['K']:.2f}")
    c.metric(f"R + {beta:g}·K", f"{t['R'] + beta * t['K']:.1f}")
    common.formula(rf"\mathcal L = {t['R']:.1f} + {beta:g}\times{t['K']:.2f} = {t['R'] + beta * t['K']:.1f}")
    st.markdown(f"Negative ELBO (no β): **{t['R'] + t['K']:.1f} nats**, so this image's "
                f"log p(x) is estimated to be at least **{-(t['R'] + t['K']):.1f}**.")
    st.caption("This is one image with one noise draw. The result tables average 5,000 images.")


def show_training(m, x, t):
    _, latent, beta, seed = common.choice()
    record = common.run_record(latent, beta, seed)
    if not record:
        st.info("No training log for this model.")
        return
    history = record["history"]
    charts.lines([("training", [h["train"]["recon"] for h in history], "#b4500f"),
                  ("validation", [h["val"]["recon"] for h in history], "#257de0")],
                 "nats", "Rebuild error R falls as training goes on")
    charts.lines([("training", [h["train"]["kl"] for h in history], "#b4500f"),
                  ("validation", [h["val"]["kl"] for h in history], "#257de0")],
                 "nats", "KL term K")
    st.caption(f"Run {record['run_id']}: {record['epochs']} epochs in {record['seconds']:.0f} s.")


SHOW = {p["key"]: globals()[f"show_{p['key']}"] for p in parts.PARTS}
