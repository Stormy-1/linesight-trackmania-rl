// "Inside the networks": tabs for the residual TD3 policy (B07 hero run) and the speed model (A05 line).
// Data and weights load when the section nears the screen; every frame is the real network on logged inputs.
import { drawIqn, drawNet, layout, precompute, topInputs, unpack } from "./netdraw.js";

const KMH = 3.6;
const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
const NETS = {
  td3: { json: "data/nets/td3.json", rate: 20 },      // 50 ms steps, real time
  speed: { json: "data/nets/speed.json", rate: 40 },  // 40 line points (80 m of track) per second
  iqn: { json: "data/nets/iqn.json", rate: 10 },      // captured every 2nd 50 ms step: real time
};

const ok = (r, what) => { if (!r.ok) throw new Error(`${what}: HTTP ${r.status}`); return r; };

async function loadIqn() {   // activations precomputed offline (scripts/build_site_networks.py): nothing to self-check here
  const d = await fetch(NETS.iqn.json).then((r) => ok(r, NETS.iqn.json).json());
  const bin = new Uint8Array(await fetch("data/nets/iqn.bin").then((r) => ok(r, "iqn.bin").arrayBuffer()));
  const sprite = new Image();
  sprite.src = "data/nets/iqn_frames.jpg";
  await sprite.decode();
  if (bin.length !== d.steps * d.sizes.reduce((a, b) => a + b)) throw new Error("iqn.bin: wrong size");
  return { key: "iqn", d, bin, sprite, steps: Array.from({ length: d.steps }) };
}

async function load(key) {
  if (key === "iqn") return loadIqn();
  const d = await fetch(NETS[key].json).then((r) => { if (!r.ok) throw new Error(`${NETS[key].json}: HTTP ${r.status}`); return r.json(); });
  const buf = await fetch(`data/nets/${d.weights}`).then((r) => { if (!r.ok) throw new Error(`${d.weights}: HTTP ${r.status}`); return r.arrayBuffer(); });
  const params = unpack(buf, d.layers);
  const inputs = key === "td3" ? d.obs : d.feats.map((f) => f.map((v, i) => (v - d.mean[i]) / d.std[i]));
  const { steps, scale } = precompute(params, d.layers, inputs, d.out);
  // The browser's own forward pass must reproduce what was logged (TD3) or exported (speed) before we show it.
  let err = 0;
  steps.forEach((s, i) => {
    if (key === "td3") { if (d.active[i]) err = Math.max(err, Math.abs(s.y[0] - d.action[i][0]), Math.abs(s.y[1] - d.action[i][1])); }
    else err = Math.max(err, Math.abs(d.target_mean + d.target_std * s.y[0] - d.pred[i]));
  });
  if (err > (key === "td3" ? 1e-3 : 0.05)) throw new Error(`${key}: browser forward pass differs from the log by ${err}`);
  return { key, d, params, steps, scale, layers: d.layers, names: d.names, outputs: d.outputs, inputs, err };
}

function views(net, i) {
  const { d, steps } = net, s = steps[i];
  if (net.key === "iqn") {
    const top = d.q[i].indexOf(Math.max(...d.q[i])), pressed = d.action[i];
    return {
      time: `${(i * d.dt).toFixed(1)} s`, note: "",
      rows: [["Key pressed in the run", d.actions[pressed]], ["Network's top pick", d.actions[top]],
        ["Agrees", top === pressed ? "yes" : `no, ${d.q[i][top] - d.q[i][pressed] < 0.01 ? "a near tie (under 0.01 apart)" : `${(d.q[i][top] - d.q[i][pressed]).toFixed(2)} below its pick`}`]],
    };
  }
  if (net.key === "td3") {
    const steer = s.y[0] * d.out_scale[0], dv = s.y[1] * d.out_scale[1] * KMH, on = d.active[i] === 1;
    return {
      x: s.x, bars: s.x, outColor: on ? "#ffb000" : "#3a3e45",
      outText: [`${steer >= 0 ? "+" : "−"}${Math.abs(steer).toFixed(3)} ${steer > 0.005 ? "right" : steer < -0.005 ? "left" : ""}`,
        `${dv >= 0 ? "+" : "−"}${Math.abs(dv).toFixed(1)} km/h`],
      time: `${d.t[i].toFixed(1)} s`,
      rows: [["Speed", `${Math.round(d.v[i] * KMH)} km/h`], ["Correction", on ? "applied" : "shield on, not applied"]],
      note: on ? "" : "A safety layer owns the car at this moment, so the policy's output is ignored.",
    };
  }
  const kmh = (d.target_mean + d.target_std * s.y[0]) * KMH;
  return {
    x: s.x, bars: s.x.map((v) => v / 2), outColor: "#7fb3cf", outText: [`${Math.round(kmh)} km/h`],
    time: `${Math.round(d.s[i])} m`, rows: [["Point on the line", `${Math.round(d.s[i])} m from start`], ["Predicted pro speed", `${Math.round(kmh)} km/h`]],
    note: "",
  };
}

const NOTES = {
  td3: (n) => `Held-out map B07, noisy run 1 of 10 (σ 0.05 steering noise): the run where RL fixes B07, finished in ${n.d.time.toFixed(2)} s. In your browser this network reproduces the correction logged in the run at all ${n.d.active.filter(Boolean).length} steps where it was active.`,
  iqn: (n) => `Era 1, pure deep RL: the ${(n.d.time_ms / 1000).toFixed(2)} s Hockolicious run, replayed key for key in the game while the network watched. Its top pick matched the key pressed on ${(n.d.agreement * 100).toFixed(1)}% of the 1080 steps. This network has 6.58M weights, too many to run here, so the activations shown were computed from the captured frames ahead of time.`,
  speed: () => "Dev map A05, every 2 m of the racing line. The network predicts how fast a pro drives each point from the track's shape alone. The stack then caps that with the grip model and plans the braking (see How it drives).",
};

function drawMap(ctx, [w, h], net, i) {
  const { d } = net, line = net.key === "td3" ? d.cl : d.x.map((x, k) => [x, d.z[k]]);
  const xs = line.map((p) => p[0]), zs = line.map((p) => p[1]);
  const minX = Math.min(...xs), minZ = Math.min(...zs), span = Math.max(Math.max(...xs) - minX, Math.max(...zs) - minZ, 1);
  const s = (Math.min(w, h) - 24) / span, ox = (w - s * (Math.max(...xs) - minX)) / 2, oz = (h - s * (Math.max(...zs) - minZ)) / 2;
  const P = (x, z) => [ox + (x - minX) * s, oz + (z - minZ) * s];
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#2a2e35"; ctx.lineWidth = 3; ctx.beginPath();
  line.forEach(([x, z], k) => ctx[k ? "lineTo" : "moveTo"](...P(x, z))); ctx.stroke();
  const [cx, cz] = [d.x[i], d.z[i]];
  ctx.fillStyle = "rgba(255,176,0,.25)"; ctx.beginPath(); ctx.arc(...P(cx, cz), 9, 0, 7); ctx.fill();
  ctx.fillStyle = "#ffb000"; ctx.beginPath(); ctx.arc(...P(cx, cz), 4, 0, 7); ctx.fill();
}

function fit(canvas) {
  const dpr = Math.min(devicePixelRatio || 1, 2), r = canvas.getBoundingClientRect(), ctx = canvas.getContext("2d");
  canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return [r.width, r.height];
}

export function mountNets() {
  const el = (id) => document.getElementById(id);
  const canvas = el("nets-canvas"), map = el("nets-map"), scrub = el("nets-scrub"), playBtn = el("nets-play");
  const ctx = canvas.getContext("2d"), mctx = map.getContext("2d");
  const tabs = [...document.querySelectorAll("[data-net]")];
  const cache = {};
  const state = { net: null, i: 0, f: 0, playing: !reduced, visible: false, last: 0, size: [0, 0], msize: [0, 0], request: 0 };

  function draw() {
    const net = state.net;
    if (!net) return;
    const i = state.i, v = views(net, i), iqn = net.key === "iqn";
    if ((map.style.display === "none") !== iqn) { map.style.display = iqn ? "none" : ""; if (!iqn) state.msize = fit(map); }
    if (iqn) drawIqn(ctx, state.size, net, i);
    else { drawNet(ctx, state.size, net, net.steps[i], v); drawMap(mctx, state.msize, net, i); }
    el("nets-time").textContent = v.time;
    const rows = iqn ? v.rows : [...v.rows, ["Pushing hardest", topInputs(net, net.steps[i], v.x).join(", ")]];
    el("nets-out").innerHTML = rows
      .map(([k, val], n) => `<div${n === 2 ? ' class="wide"' : ""}><dt>${k}</dt><dd>${val}</dd></div>`).join("");
    el("nets-note").textContent = v.note || NOTES[net.key](net);
    scrub.value = Math.round((i / (net.steps.length - 1)) * 1000);
    if (!iqn) document.dispatchEvent(new CustomEvent("nets:step", { detail: { key: net.key, layers: net.layers, x: v.bars, h1: net.steps[i].h1, h2: net.steps[i].h2, y: Array.from(net.steps[i].y), scale: net.scale } }));
  }

  function resize() {
    state.size = fit(canvas); state.msize = fit(map);
    if (state.net?.layers) state.net.layout = layout(state.size[0], state.size[1], state.net.layers);
    draw();
  }

  async function select(key) {
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t.dataset.net === key)));
    const request = ++state.request;
    state.net = null;                              // stop the old net's playback from overwriting the note below
    el("nets-note").textContent = "Loading the network…";
    try {
      cache[key] ||= load(key);
      const net = await cache[key];
      if (request !== state.request) return;      // a newer tab won
      if (net.layers) net.layout = layout(state.size[0], state.size[1], net.layers);
      Object.assign(state, { net, i: 0, f: 0 });
      el("nets-src").textContent = `Source: ${net.d.source}.`;
      draw();
    } catch (err) {
      delete cache[key];
      if (request !== state.request) return;      // a newer tab is showing; don't overwrite its note
      console.error("[nets]", err);
      el("nets-note").textContent = `This network could not be loaded (${err.message}). Reload the page to try again.`;
    }
  }

  function tick(now) {
    const dt = state.last ? Math.min((now - state.last) / 1000, 0.1) : 0;
    state.last = now;
    if (state.playing && state.visible && state.net) {
      state.f = (state.f + dt * NETS[state.net.key].rate) % state.net.steps.length;
      if (Math.floor(state.f) !== state.i) { state.i = Math.floor(state.f); draw(); }
    }
    requestAnimationFrame(tick);
  }

  function setPlaying(on) {
    state.playing = on;
    playBtn.textContent = on ? "❚❚" : "▶";
    playBtn.setAttribute("aria-label", on ? "Pause" : "Play");
  }

  tabs.forEach((t) => t.addEventListener("click", () => select(t.dataset.net)));
  playBtn.addEventListener("click", () => setPlaying(!state.playing));
  scrub.addEventListener("input", () => {
    if (!state.net) return;
    state.i = Math.round((scrub.value / 1000) * (state.net.steps.length - 1)); state.f = state.i; draw();
  });
  new ResizeObserver(resize).observe(canvas);
  const io = new IntersectionObserver(([e]) => {
    state.visible = e.isIntersecting;
    if (e.isIntersecting && !state.request) select("td3");
  }, { rootMargin: "400px" });
  io.observe(canvas);
  setPlaying(state.playing);
  requestAnimationFrame(tick);
}
