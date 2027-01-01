"""Search methods shared by the search and upgrade pages."""
import streamlit as st

import common
from experiments import b_size
from src import explain


def methods(seed):
    """{name shown: (kind, model key)} for this training seed."""
    found = {"Raw pixels (784 numbers)": ("raw", None), "PCA (16 numbers)": ("pca", None)}
    for latent, beta, s in sorted(common.available()):
        if s == seed:
            found[f"VAE, {latent} numbers, β = {beta:g}"] = ("vae", (latent, beta, s))
    return found


@st.cache_resource(show_spinner="Preparing PCA…")
def _pca(mode):
    return b_size.fit_pca(common.data_now()["train"]["x"].flatten(1), 16)


def feature_fn(kind, spec):
    if kind == "pca":
        mean, comps = _pca(common.mode())
        return lambda images: b_size.project(images.flatten(1), mean, comps)
    model = None if kind == "raw" else common.model(*spec)
    return lambda images: explain.features(model, images)


@st.cache_resource(show_spinner="Encoding the catalogue…")
def index(kind, spec, mode):
    return feature_fn(kind, spec)(common.data_now()["train"]["x"])


def five_closest(kind, spec, query):
    """Rows of the five closest catalogue pictures and their distances."""
    catalog = common.data_now()["train"]
    return explain.nearest(feature_fn(kind, spec)(query), index(kind, spec, common.mode()), catalog["ids"])
