"""Cached loading, sidebar choices and small display helpers shared by the pages."""
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import streamlit as st
import torch

from src import config, data, eval as ev, explain, train

CLASSES = ev.CLASSES
BETA_COLORS = {0.0: "#b6d5f8", 0.5: "#6aabf1", 1.0: "#257de0", 4.0: "#1b64be", 100.0: "#0e3d7e"}


def mode():
    """'full' when the full models exist, otherwise 'quick', otherwise None."""
    for quick in (False, True):
        folder = config.resolve(config.load_config("base", quick)["artifacts_root"]) / "checkpoints"
        if any(folder.glob("*.pt")):
            return "quick" if quick else "full"
    return None


def cfg():
    return config.load_config("base", quick=mode() == "quick")


@st.cache_resource(show_spinner="Loading Fashion-MNIST…")
def dataset(kind):
    return data.load_data(config.load_config("base", quick=kind == "quick"))


def data_now():
    return dataset(mode())


def available():
    """{(latent, beta, seed): checkpoint path} for every saved model."""
    folder = config.resolve(cfg()["artifacts_root"]) / "checkpoints"
    found = {}
    for path in folder.glob("z*.pt"):
        latent, beta, seed = path.stem.split("_")
        found[(int(latent[1:]), float(beta[1:]), int(seed[1:]))] = path
    return found


@st.cache_resource(show_spinner="Loading model…")
def _load(path, latent, stamp):
    return train.load_model(path, latent, config.get_device())


def model(latent, beta, seed):
    path = available().get((latent, beta, seed))
    if path is None:
        st.info(f"There is no saved model for {latent} dimensions, β={beta:g}, seed {seed}. "
                "Create all models with `python run_all.py`.")
        st.stop()
    return _load(str(path), latent, path.stat().st_mtime)


def run_record(latent, beta, seed):
    path = config.resolve(cfg()["results_root"]) / "runs" / f"{config.run_id(latent, beta, seed)}.json"
    return json.loads(path.read_text()) if path.exists() else None


def choice():
    """The image and model picked in the sidebar: (index, latent, beta, seed)."""
    s = st.session_state
    return s["image"], s["latent"], s["beta"], s["seed"]


def image_tensor(i):
    return data_now()["val"]["x"][i : i + 1]


def label(i):
    return int(data_now()["val"]["y"][i])


def picture(image, caption=None, size=196):
    """Show a small grey image enlarged without smoothing."""
    array = np.asarray(image.detach().cpu() if torch.is_tensor(image) else image, dtype=np.float32)
    array = array.reshape(array.shape[-2], array.shape[-1]).clip(0, 1)
    k = max(1, round(size / array.shape[0]))
    st.image(np.kron(array, np.ones((k, k), dtype=np.float32)), caption=caption, width=size)


def table(area, name):
    path = config.resolve(cfg()["results_root"]) / "tables" / area / name
    return ev.read_table(path) if path.exists() else None


def method_name(code):
    """'vae_z16_b4' as people would say it."""
    if code == "raw":
        return "Raw pixels"
    if code.startswith("pca"):
        return f"PCA, {code[3:]} numbers"
    if code == "raw uint8 (stored images)":
        return "Raw pixels, stored as bytes"
    if not code.startswith("vae"):
        return code  # already in words
    _, latent, *beta = code.split("_")
    return f"VAE, {latent[1:]} numbers" + (f", β = {beta[0][1:]}" if beta else "")


def decision():
    """The model chosen on validation data, for example 'vae_z16_b4', or None."""
    path = config.resolve(cfg()["results_root"]) / "tables" / "10-release" / "decision.json"
    return json.loads(path.read_text())["best_retrieval"] if path.exists() else None


def maths():
    """True when the sidebar switch asks for equations."""
    return st.session_state.get("level") == "With maths"


def formula(tex):
    """An equation, shown only in 'With maths' mode."""
    if maths():
        st.latex(tex)


WORDS = {
    "code": "The short list of numbers that stands for one picture.",
    "encoder": "The half of the network that turns a picture into a code.",
    "decoder": "The half that draws a picture from a code.",
    "β": "How strongly the codes must stay tidy.",
    "KL": "A score of how far a code strays from tidy. 0 means it says nothing about the picture.",
    "PCA": "A classic, much simpler way to shorten a list of numbers.",
    "Precision@5": "Of the five items found, the share that are the same kind of clothing.",
}


def words(*names):
    """Hover over a word for one line on what it means."""
    with st.container(horizontal=True, gap="medium"):
        st.caption("Hover for meaning:", width="content")
        for name in names:
            st.caption(name, help=WORDS[name], width="content")


def row(**kwargs):
    """A row whose items wrap onto the next line in a narrow window instead of overlapping."""
    return st.container(horizontal=True, gap="medium", **kwargs)


def figure_path(area, name):
    return config.resolve(cfg()["results_root"]) / "figures" / area / name


def location(fn):
    """(file, first line) of the function's own code, looking through decorators such as torch.no_grad."""
    own = inspect.unwrap(fn)
    return Path(inspect.getsourcefile(own)).relative_to(ROOT).as_posix(), inspect.getsourcelines(own)[1]


def source(fn):
    """The real code, read from the file, with its location."""
    lines, _ = inspect.getsourcelines(fn)
    path, first = location(fn)
    st.caption(f"`{path}`, line {first}")
    st.code(inspect.cleandoc("if 1:\n" + "".join(lines)).split("\n", 1)[1] if lines[0].startswith(" ")
            else "".join(lines), language="python")


def noise(latent):
    seed = st.session_state.setdefault("noise_seed", 0)
    return torch.randn(latent, generator=torch.Generator().manual_seed(seed))


def redraw_noise():
    st.session_state["noise_seed"] = st.session_state.get("noise_seed", 0) + 1


def trace_now():
    i, latent, beta, seed = choice()
    m = model(latent, beta, seed)
    return m, image_tensor(i), explain.trace(m, image_tensor(i), noise(latent))
