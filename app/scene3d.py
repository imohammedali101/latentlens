"""3D views drawn with three.js (served from app/static), from the real model's numbers."""
import base64

import streamlit as st

from src import explain

SHOWN = 8  # convolution layers have 32 or 64 maps; the most active ones are drawn

# key: (title, plain caption)
STAGES = {
    "input": ("The picture", "784 pixel values, from black to white. This is all the network is given."),
    "conv1": ("First look", "32 small filtered copies, 14 × 14 each. Bright spots are where a filter found "
                            "its pattern. The 8 most active are shown."),
    "conv2": ("Second look", "64 copies, 7 × 7 each, combining the first patterns into larger ones. "
                             "The 8 most active are shown."),
    "summary": ("Summary", "256 numbers that sum up the whole picture."),
    "code": ("The code", "The squeeze point: this is all that is kept. Blue is above zero, orange below."),
    "expand": ("Unfold", "The second half starts: the code is spread out to 256 numbers."),
    "unpack": ("Sketch", "64 rough 7 × 7 sketches made from those numbers. The 8 most active are shown."),
    "deconv": ("Refine", "32 sketches at 14 × 14, each adding detail. The 8 most active are shown."),
    "output": ("The drawing", "The network's copy of your picture, drawn from the code alone."),
}


def journey_data(model, x):
    """One dict per layer: its planes as flat lists, ready to send to the browser."""
    stages = []
    for key, maps in explain.activations(model, x).items():
        signed = key == "code"
        if len(maps) > SHOWN:
            maps = maps[maps.flatten(1).mean(1).argsort(descending=True)[:SHOWN]]
        if signed:
            values = maps / maps.abs().max().clamp(min=1e-6) * 255
        else:
            top = 1.0 if key in ("input", "output") else maps.max().clamp(min=1e-6)
            values = maps / top * 255
        title, caption = STAGES[key]
        stages.append({"key": key, "title": title, "caption": caption, "signed": signed,
                       "h": maps.shape[1], "w": maps.shape[2],
                       "planes": values.round().int().flatten(1).tolist()})
    return stages


COLOURS = ["#4e9be6", "#f28e2b", "#59c36a", "#e8575c", "#b07ae0", "#c99a7a", "#f28cc0", "#b8c0cc", "#d9d54a",
           "#46c7d6"]


def map_data(codes, query, ids, images, labels, names):
    """Dots, their pictures and the query for the 3D code map."""
    m = explain.code_map(codes, query, ids)
    spread = float(m["points"].abs().quantile(0.99)) or 1.0
    scale = 8.0 / spread
    pictures = (images[m["rows"]] * 255).round().byte().cpu().numpy().tobytes()
    return {"points": (m["points"] * scale).cpu().numpy().round(3).tolist(),
            "query": (m["query"] * scale).cpu().numpy().round(3).tolist(),
            "labels": labels[m["rows"]].tolist(), "neighbours": m["neighbours"], "kept": m["kept"],
            "pictures": base64.b64encode(pictures).decode(), "names": list(names), "colours": COLOURS}


CSS = """
.wrap { font-family: system-ui, sans-serif; color: #191919; }
.stage { position: relative; background: #0f141b; border-radius: 10px; overflow: hidden; }
canvas { display: block; width: 100%; height: 440px; touch-action: pan-y; cursor: grab; }
canvas:active { cursor: grabbing; }
.hint { position: absolute; left: 14px; top: 10px; color: #aab4c2; font-size: 13px; pointer-events: none; }
.bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 6px; align-items: center; }
button { font: inherit; font-size: 15px; padding: 6px 14px; border-radius: 8px; border: 1px solid #c9ced6;
         background: #ffffff; color: #191919; cursor: pointer; }
button.main { background: #1b64be; border-color: #1b64be; color: #ffffff; min-width: 90px; }
button:hover { filter: brightness(0.95); }
button:focus-visible, canvas:focus-visible { outline: 3px solid #1b64be; outline-offset: 2px; }
.dots { display: flex; gap: 6px; margin-left: auto; }
.dots button { width: 38px; height: 38px; padding: 0; }
.dots button[aria-current="step"] { background: #191919; color: #ffffff; border-color: #191919; }
.say { font-size: 16px; line-height: 1.5; min-height: 3em; }
.tip { position: absolute; display: none; pointer-events: none; background: #ffffff; border-radius: 8px;
       padding: 6px; text-align: center; font-size: 13px; }
.tip canvas { width: 84px; height: 84px; image-rendering: pixelated; cursor: default; }
.legend button { display: flex; align-items: center; gap: 6px; }
.legend i { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
.legend button[aria-pressed="true"] { background: #191919; color: #ffffff; border-color: #191919; }
.flat { display: flex; gap: 10px; flex-wrap: wrap; padding: 40px 14px 14px; min-height: 200px; }
.flat canvas { width: 120px; height: 120px; image-rendering: pixelated; cursor: default; }
"""

JOURNEY_JS = """
export default async function(component) {
  const { data, parentElement } = component;
  const host = parentElement.querySelector(".wrap");
  if (host.stop) host.stop();
  let alive = true, raf = 0, timer = 0;
  const keep = host.keep || (host.keep = { step: 0, whole: false, yaw: -0.65, pitch: 0.22 });
  const stages = data.stages, last = stages.length - 1;
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  host.innerHTML = `<div class="stage"><div class="hint">Drag to turn. Arrow keys work too.</div></div>
    <div class="bar"><button class="main" data-a="play">Play</button><button data-a="back">Back</button>
    <button data-a="next">Next step</button><button data-a="whole"></button><div class="dots"></div></div>
    <div class="say" aria-live="polite"></div>`;
  const stage = host.querySelector(".stage"), say = host.querySelector(".say");
  const btn = (a) => host.querySelector(`[data-a="${a}"]`);
  const dots = stages.map((s, i) => {
    const d = document.createElement("button");
    d.textContent = i + 1; d.title = s.title;
    d.setAttribute("aria-label", `Step ${i + 1}: ${s.title}`);
    d.onclick = () => { halt(); go(i); };
    host.querySelector(".dots").appendChild(d);
    return d;
  });

  const rgba = (s, plane) => {
    const out = new Uint8Array(s.w * s.h * 4);
    plane.forEach((v, i) => {
      const m = Math.abs(v) / 255;
      let c = [v, v, v];
      if (s.signed) c = v >= 0 ? [60 + 40 * m, 90 + 80 * m, 120 + 135 * m] : [120 + 135 * m, 90 + 60 * m, 60];
      out.set([...c, 255], i * 4);
    });
    return out;
  };

  let paint = () => {};
  function go(i) {
    keep.step = Math.max(0, Math.min(last, i));
    const s = stages[keep.step];
    say.innerHTML = "";
    const b = document.createElement("strong");
    b.textContent = `${keep.step + 1}. ${s.title}. `;
    say.append(b, document.createTextNode(s.caption));
    dots.forEach((d, j) => d.setAttribute("aria-current", j === keep.step ? "step" : "false"));
    btn("back").disabled = keep.step === 0;
    btn("next").disabled = keep.step === last;
    paint();
  }
  function halt() { clearInterval(timer); timer = 0; btn("play").textContent = "Play"; }
  btn("play").onclick = () => {
    if (timer) return halt();
    if (keep.step === last) go(0);
    btn("play").textContent = "Pause";
    timer = setInterval(() => keep.step === last ? halt() : go(keep.step + 1), 2200);
  };
  btn("back").onclick = () => { halt(); go(keep.step - 1); };
  btn("next").onclick = () => { halt(); go(keep.step + 1); };
  const wholeLabel = () => btn("whole").textContent = keep.whole ? "Follow the step" : "See whole network";
  btn("whole").onclick = () => { keep.whole = !keep.whole; wholeLabel(); paint(); };
  wholeLabel();

  host.stop = () => { alive = false; clearInterval(timer); cancelAnimationFrame(raf); host.drop && host.drop(); };

  try {
    const THREE = await import(new URL("/app/static/three.module.js", window.location.origin).href);
    if (!alive) return;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    const canvas = renderer.domElement;
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "The network drawn as nine stacks of small pictures, left to right");
    stage.appendChild(canvas);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f141b);
    const camera = new THREE.PerspectiveCamera(32, 2, 0.1, 500);
    const GAP = 4.6, size = (s) => ({ 28: 3.0, 16: 2.4, 14: 2.4, 7: 1.8 }[s.w] || 1.6);

    const groups = stages.map((s, i) => {
      const group = new THREE.Group(), side = size(s), n = s.planes.length;
      s.planes.forEach((plane, k) => {
        const tex = new THREE.DataTexture(rgba(s, plane), s.w, s.h);
        tex.flipY = false; tex.magFilter = THREE.NearestFilter; tex.colorSpace = THREE.SRGBColorSpace;
        tex.needsUpdate = true;
        const mesh = new THREE.Mesh(new THREE.PlaneGeometry(side, side * s.h / s.w),
          new THREE.MeshBasicMaterial({ map: tex, side: THREE.DoubleSide, transparent: true }));
        mesh.scale.y = -1;
        mesh.position.z = ((n - 1) / 2 - k) * 0.42;
        const edge = new THREE.LineSegments(new THREE.EdgesGeometry(mesh.geometry),
          new THREE.LineBasicMaterial({ color: 0x5b6b80, transparent: true }));
        mesh.add(edge);
        group.add(mesh);
      });
      group.position.x = i * GAP;
      scene.add(group);

      const c = document.createElement("canvas"); c.width = 512; c.height = 96;
      const g = c.getContext("2d");
      g.font = "600 46px system-ui, sans-serif"; g.textAlign = "center"; g.fillStyle = "#e8edf4";
      g.fillText(`${i + 1}  ${s.title}`, 256, 62);
      const label = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c) }));
      label.scale.set(3.9, 0.73, 1);
      label.position.set(i * GAP, -2.45, 0);
      scene.add(label);
      return { group, label };
    });

    const pulse = new THREE.Group();
    for (let k = 0; k < 14; k++)
      pulse.add(new THREE.Mesh(new THREE.SphereGeometry(0.06, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0x6aabf1, transparent: true })));
    scene.add(pulse);

    let look = keep.step * GAP, distance = 17, t = 0;
    const frame = () => {
      if (!alive) return;
      const w = stage.clientWidth, h = canvas.clientHeight || 440;
      if (canvas.width !== Math.floor(w * renderer.getPixelRatio())) {
        renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
      }
      const half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
      const wantX = keep.whole ? last * GAP / 2 : keep.step * GAP;
      const wantD = (keep.whole ? last * GAP + 6 : (camera.aspect < 1.4 ? 1.4 : 3) * GAP) / (2 * half);
      const ease = calm ? 1 : 0.09;
      look += (wantX - look) * ease; distance += (wantD - distance) * ease;
      camera.position.set(look, 0.6, distance); camera.lookAt(look, -0.3, 0);
      groups.forEach(({ group, label }, i) => {
        const on = i === keep.step, seen = i <= keep.step;
        group.rotation.set(keep.pitch, keep.yaw, 0);
        const grow = on ? 1.12 : 1;
        group.scale.setScalar(group.scale.x + (grow - group.scale.x) * ease);
        const alpha = on ? 1 : seen ? 0.6 : 0.16;
        group.children.forEach((m) => { m.material.opacity = alpha; m.children[0].material.opacity = alpha; });
        label.material.opacity = on ? 1 : 0.45;
        label.visible = !keep.whole || on;  // nine titles would be too small to read side by side
        label.scale.set(keep.whole ? 9 : 3.9, keep.whole ? 1.7 : 0.73, 1);
      });
      t = (t + 0.006) % 1;
      pulse.visible = keep.step > 0 && !calm;
      pulse.children.forEach((dot, k) => {
        const u = (t + k / 14) % 1;
        dot.position.set((keep.step - 1 + 0.3 + 0.4 * u) * GAP,
          Math.sin(k * 2.4) * 0.9 * (1 - u * 0.6), Math.cos(k * 2.4) * 0.9 * (1 - u * 0.6));
        dot.material.opacity = Math.sin(Math.PI * u);
      });
      renderer.render(scene, camera);
      raf = requestAnimationFrame(frame);
    };

    let from = null;
    canvas.onpointerdown = (e) => { from = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
    canvas.onpointerup = () => { from = null; };
    canvas.onpointermove = (e) => {
      if (!from) return;
      keep.yaw = Math.max(-1.4, Math.min(1.4, keep.yaw + (e.clientX - from[0]) * 0.008));
      keep.pitch = Math.max(-0.7, Math.min(0.7, keep.pitch + (e.clientY - from[1]) * 0.006));
      from = [e.clientX, e.clientY];
    };
    canvas.onkeydown = (e) => {
      const d = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
      if (d) { keep.yaw += d[0]; keep.pitch += d[1]; e.preventDefault(); }
    };
    host.drop = () => { renderer.dispose(); renderer.forceContextLoss(); };
    frame();
  } catch (error) {
    console.warn("3D view unavailable:", error);
    const flat = document.createElement("div");
    flat.className = "flat";
    stage.querySelector(".hint").textContent = "3D is not available in this browser, so the layers are flat.";
    stage.appendChild(flat);
    btn("whole").hidden = true;
    paint = () => {
      flat.innerHTML = "";
      const s = stages[keep.step];
      for (const plane of s.planes) {
        const c = document.createElement("canvas"); c.width = s.w; c.height = s.h;
        c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba(s, plane)), s.w, s.h), 0, 0);
        flat.appendChild(c);
      }
    };
  }
  go(keep.step);
}
"""

MAP_JS = """
export default async function(component) {
  const { data, parentElement } = component;
  const host = parentElement.querySelector(".wrap");
  if (host.stop) host.stop();
  let alive = true, raf = 0;
  const keep = host.keep || (host.keep = { only: null, yaw: 0.5, pitch: 0.3, distance: 34, spin: false });
  host.innerHTML = `<div class="stage"><div class="hint">Drag to turn. Hover a dot to see its picture.</div>
    <div class="tip"><canvas width="28" height="28"></canvas><div></div></div></div>
    <div class="bar"><button data-a="in">Zoom in</button><button data-a="out">Zoom out</button>
    <button data-a="spin">Turn slowly</button></div><div class="bar legend"></div>`;
  const stage = host.querySelector(".stage"), tip = host.querySelector(".tip");
  const btn = (a) => host.querySelector(`[data-a="${a}"]`);
  const bytes = Uint8Array.from(atob(data.pictures), (c) => c.charCodeAt(0));
  let repaint = () => {};
  const chips = data.names.map((name, k) => {
    const b = document.createElement("button");
    const dot = document.createElement("i");
    dot.style.background = data.colours[k];
    b.append(dot, document.createTextNode(name));
    b.onclick = () => { keep.only = keep.only === k ? null : k; press(); repaint(); };
    host.querySelector(".legend").appendChild(b);
    return b;
  });
  const press = () => chips.forEach((b, k) => b.setAttribute("aria-pressed", keep.only === k));
  press();
  btn("in").onclick = () => keep.distance = Math.max(10, keep.distance - 4);
  btn("out").onclick = () => keep.distance = Math.min(60, keep.distance + 4);
  btn("spin").setAttribute("aria-pressed", keep.spin);
  btn("spin").onclick = () => { keep.spin = !keep.spin; btn("spin").setAttribute("aria-pressed", keep.spin); };
  host.stop = () => { alive = false; cancelAnimationFrame(raf); host.drop && host.drop(); };

  try {
    const THREE = await import(new URL("/app/static/three.module.js", window.location.origin).href);
    if (!alive) return;
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    const canvas = renderer.domElement;
    canvas.tabIndex = 0;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "Catalogue pictures as dots in 3D, coloured by kind of clothing");
    stage.appendChild(canvas);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0f141b);
    const camera = new THREE.PerspectiveCamera(36, 2, 0.1, 500);
    const world = new THREE.Group();
    scene.add(world);

    const disc = document.createElement("canvas"); disc.width = disc.height = 64;
    const g = disc.getContext("2d");
    g.fillStyle = "#ffffff"; g.beginPath(); g.arc(32, 32, 30, 0, 7); g.fill();
    const round = new THREE.CanvasTexture(disc);
    const geometry = new THREE.BufferGeometry();
    const flat = data.points.flat();
    geometry.setAttribute("position", new THREE.Float32BufferAttribute(flat, 3));
    geometry.setAttribute("color", new THREE.Float32BufferAttribute(new Float32Array(flat.length), 3));
    const dots = new THREE.Points(geometry, new THREE.PointsMaterial({
      size: 0.44, map: round, vertexColors: true, transparent: true, alphaTest: 0.5 }));
    world.add(dots);
    repaint = () => {
      const colour = geometry.getAttribute("color"), c = new THREE.Color();
      data.labels.forEach((k, i) => {
        c.set(data.colours[k]);
        if (keep.only !== null && k !== keep.only) c.multiplyScalar(0.14);
        colour.setXYZ(i, c.r, c.g, c.b);
      });
      colour.needsUpdate = true;
    };
    repaint();

    const q = new THREE.Vector3(...data.query);
    const me = new THREE.Mesh(new THREE.SphereGeometry(0.32, 20, 20), new THREE.MeshBasicMaterial({ color: 0xffffff }));
    me.position.copy(q);
    world.add(me);
    for (const i of data.neighbours) {
      const p = new THREE.Vector3(...data.points[i]);
      world.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([q, p]),
        new THREE.LineBasicMaterial({ color: 0xffffff })));
      const ring = new THREE.Mesh(new THREE.SphereGeometry(0.2, 12, 12),
        new THREE.MeshBasicMaterial({ color: data.colours[data.labels[i]] }));
      ring.position.copy(p);
      world.add(ring);
    }

    const ray = new THREE.Raycaster();
    ray.params.Points.threshold = 0.22;
    const show = (e) => {
      const r = canvas.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2((e.clientX - r.left) / r.width * 2 - 1,
                                          1 - (e.clientY - r.top) / r.height * 2), camera);
      const hit = ray.intersectObject(dots)
        .find((h) => keep.only === null || data.labels[h.index] === keep.only);
      tip.style.display = hit ? "block" : "none";
      if (!hit) return;
      const i = hit.index, ctx = tip.querySelector("canvas").getContext("2d");
      const rgba = new Uint8ClampedArray(784 * 4);
      for (let p = 0; p < 784; p++) rgba.set([...Array(3).fill(bytes[i * 784 + p]), 255], p * 4);
      ctx.putImageData(new ImageData(rgba, 28, 28), 0, 0);
      tip.lastElementChild.textContent = data.names[data.labels[i]];
      tip.style.left = Math.min(e.clientX - r.left + 14, r.width - 110) + "px";
      tip.style.top = Math.min(e.clientY - r.top + 14, r.height - 130) + "px";
    };
    let from = null;
    canvas.onpointerdown = (e) => { from = [e.clientX, e.clientY]; canvas.setPointerCapture(e.pointerId); };
    canvas.onpointerup = () => { from = null; };
    canvas.onpointerleave = () => { tip.style.display = "none"; };
    canvas.onpointermove = (e) => {
      if (!from) return show(e);
      tip.style.display = "none";
      keep.yaw += (e.clientX - from[0]) * 0.008;
      keep.pitch = Math.max(-1.4, Math.min(1.4, keep.pitch + (e.clientY - from[1]) * 0.006));
      from = [e.clientX, e.clientY];
    };
    canvas.onkeydown = (e) => {
      const d = { ArrowLeft: [-0.15, 0], ArrowRight: [0.15, 0], ArrowUp: [0, -0.1], ArrowDown: [0, 0.1] }[e.key];
      if (d) { keep.yaw += d[0]; keep.pitch += d[1]; e.preventDefault(); }
    };

    const frame = () => {
      if (!alive) return;
      const w = stage.clientWidth, h = canvas.clientHeight || 440;
      if (canvas.width !== Math.floor(w * renderer.getPixelRatio())) {
        renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
      }
      if (keep.spin && !from) keep.yaw += 0.003;
      world.rotation.set(keep.pitch, keep.yaw, 0);
      camera.position.set(0, 0, keep.distance / Math.min(1, camera.aspect));
      renderer.render(scene, camera);
      raf = requestAnimationFrame(frame);
    };
    host.drop = () => { renderer.dispose(); renderer.forceContextLoss(); };
    frame();
  } catch (error) {
    console.warn("3D view unavailable:", error);
    stage.innerHTML = '<div class="hint">3D is not available in this browser. ' +
      'The five closest items are listed below.</div><div style="height:60px"></div>';
  }
}
"""

_MAP = st.components.v2.component("vae_code_map", html='<div class="wrap"></div>', css=CSS, js=MAP_JS)


def code_map(data):
    _MAP(key="vae_code_map", data=data)


_JOURNEY = st.components.v2.component("vae_journey", html='<div class="wrap"></div>', css=CSS, js=JOURNEY_JS)


def journey(model, x):
    _JOURNEY(key="vae_journey", data={"stages": journey_data(model, x)})
