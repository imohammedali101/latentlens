"""Small Matplotlib charts with one consistent look."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": "#444444", "xtick.color": "#444444", "ytick.color": "#444444",
                     "font.size": 11, "axes.titlesize": 12, "axes.grid": True, "grid.color": "#e7e7e7",
                     "axes.axisbelow": True})


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def bars(series, ylabel, title=None, height=2.8, width_in=6.4, floor=None):
    """series: list of (name, values, colour) drawn side by side over code dimensions."""
    fig, ax = plt.subplots(figsize=(width_in, height))
    n = len(series[0][1])
    width = 0.8 / len(series)
    for i, (name, values, color) in enumerate(series):
        ax.bar(np.arange(n) - 0.4 + width * (i + 0.5), values, width * 0.92, color=color, label=name)
    ax.set_xticks(range(n))
    if floor:  # keeps near-zero values looking near zero
        ax.set_ylim(0, max(floor, 1.1 * max(max(v) for _, v, _ in series)))
    ax.set_xlabel("code dimension")
    ax.set_ylabel(ylabel)
    ax.axhline(0, color="#888888", linewidth=0.8)
    ax.grid(axis="x", visible=False)
    if len(series) > 1:
        ax.legend(frameon=False, ncol=len(series), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    if title:
        ax.set_title(title)
    fig.tight_layout()
    show(fig)


def heat(values, label, cmap="Blues", height=3.4):
    fig, ax = plt.subplots(figsize=(4.0, height))
    im = ax.imshow(values, cmap=cmap)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=label, shrink=0.85)
    fig.tight_layout()
    show(fig)


def lines(series, ylabel, title, height=2.8):
    """series: list of (name, values by epoch, colour)."""
    fig, ax = plt.subplots(figsize=(5.2, height))
    for name, values, color in series:
        ax.plot(range(1, len(values) + 1), values, color=color, linewidth=2, label=name)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if len(series) > 1:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    show(fig)
