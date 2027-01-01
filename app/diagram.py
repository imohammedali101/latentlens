"""Clickable map of the VAE, drawn as SVG in a small built-in Streamlit component."""
import streamlit as st

import common
import parts

PLAIN = {"input": "a picture", "encoder": "reads it", "latent": "where, how sure", "noise": "a dice roll",
         "sample": "one code", "decoder": "draws it", "output": "the drawing", "recon": "how wrong",
         "kl": "how untidy", "loss": "what to lower", "training": "adjust a little"}

LABELS = {"input": ("Image", "x"), "encoder": ("Encoder", "q(z|x)"), "latent": ("Mean, spread", "μ, σ"),
          "noise": ("Noise", "ε ~ N(0, 1)"), "sample": ("Sample", "z = μ + σ·ε"),
          "decoder": ("Decoder", "p(x|z)"), "output": ("Output", "x̂"), "recon": ("Rebuild error", "R"),
          "kl": ("KL to prior", "K"), "loss": ("Total loss", "R + βK"), "training": ("Training", "Adam step")}

# Arrows that cannot be straight without crossing a box.
ROUTES = {"input>recon": "M70,68 V24 H985 V250 H965",
          "loss>training": "M647,417 V448 H235 V417"}

CSS = """
svg { width: 100%; height: auto; font-family: system-ui, sans-serif; }
.node { cursor: pointer; }
.node rect { fill: #ffffff; stroke-width: 2; transition: fill .12s; }
.node:hover rect, .node:focus-visible rect { fill: #eef4fc; }
.node:focus { outline: none; }
.node:focus-visible rect { stroke-width: 4; }
.node text { text-anchor: middle; pointer-events: none; }
.name { font-size: 15px; font-weight: 600; fill: #191919; }
.math { font-size: 14px; fill: #444444; }
.edge { fill: none; stroke: #b4b9c0; stroke-width: 2; }
.edge.on { stroke: #191919; stroke-width: 3.5; }
.back { stroke-dasharray: 7 5; }
.note { font-size: 13px; fill: #666666; }
"""

JS = """
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const NS = "http://www.w3.org/2000/svg", W = 140, H = 64;
  const make = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    parent.appendChild(e);
    return e;
  };
  const root = parentElement.querySelector("#map");
  root.replaceChildren();
  const svg = make("svg", { viewBox: "-6 0 1012 460", role: "group", "aria-label": "Map of the VAE" }, root);
  const defs = make("defs", {}, svg);
  for (const [id, color] of [["a", "#b4b9c0"], ["b", "#191919"]]) {
    const m = make("marker", { id, viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 9, markerHeight: 9,
      markerUnits: "userSpaceOnUse", orient: "auto" }, defs);
    make("path", { d: "M0,0 L10,5 L0,10 z", fill: color }, m);
  }
  const at = Object.fromEntries(data.nodes.map(n => [n.key, n]));
  const clip = (a, b) => {                       // where the line a->b leaves box a
    const dx = b.x - a.x, dy = b.y - a.y;
    const t = Math.min(dx ? (W / 2) / Math.abs(dx) : 9e9, dy ? (H / 2) / Math.abs(dy) : 9e9);
    return [a.x + dx * t, a.y + dy * t];
  };
  for (const [s, t] of data.edges) {
    const on = s === data.selected || t === data.selected;
    let d = data.routes[s + ">" + t];
    if (!d) { const p = clip(at[s], at[t]), q = clip(at[t], at[s]); d = `M${p} L${q}`; }
    make("path", { d, class: "edge" + (on ? " on" : "") + (s === "training" || s === "loss" && t === "training"
      ? " back" : ""), "marker-end": on ? "url(#b)" : "url(#a)" }, svg);
  }
  make("text", { x: 245, y: 250, class: "note" }, svg).textContent = "gradients update the weights";
  for (const n of data.nodes) {
    const chosen = n.key === data.selected;
    const g = make("g", { class: "node", tabindex: 0, role: "button", "data-key": n.key,
      "aria-pressed": chosen, "aria-label": n.name + ": " + n.title }, svg);
    const box = make("rect", { x: n.x - W / 2, y: n.y - H / 2, width: W, height: H, rx: 10, stroke: n.color }, g);
    if (chosen) box.style.fill = n.color;
    for (const [cls, text, dy] of [["name", n.name, -5], ["math", n.math, 18]]) {
      const label = make("text", { x: n.x, y: n.y + dy, class: cls }, g);
      label.textContent = text;
      if (chosen) label.style.fill = "#ffffff";
    }
    g.onclick = () => setTriggerValue("picked", n.key);
    g.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); g.onclick(); } };
  }
}
"""

_MAP = st.components.v2.component("vae_map", html='<div id="map"></div>', css=CSS, js=JS)


def _picked():
    value = st.session_state["vae_map"].picked
    if value in parts.BY_KEY:
        st.session_state["part"] = value


def vae_map(selected):
    nodes = [{"key": p["key"], "x": p["pos"][0], "y": p["pos"][1], "color": p["color"], "title": p["title"],
              "name": LABELS[p["key"]][0], "math": LABELS[p["key"]][1] if common.maths() else PLAIN[p["key"]]} for p in parts.PARTS]
    _MAP(key="vae_map", on_picked_change=_picked,
         data={"nodes": nodes, "edges": parts.EDGES, "selected": selected, "routes": ROUTES})
