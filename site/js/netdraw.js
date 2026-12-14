// The network visualizer's maths and drawing. The forward pass runs the exported float32 weights exactly as
// PyTorch stores them (Linear-ReLU-Linear-ReLU-Linear); scripts/build_site_networks.py checks the same maths.
const AMBER = [255, 176, 0], STEEL = [127, 179, 207];
const TOP_LINES = [70, 110, 40];   // strongest connections drawn per gap: inputs→h1, h1→h2, h2→outputs

export function unpack(buf, layers) {   // -> [W0, b0, W1, b1, W2, b2] as Float32Array views
  const f = new Float32Array(buf), out = [];
  let o = 0;
  for (let l = 0; l < 3; l++) {
    const n = layers[l], m = layers[l + 1];
    out.push(f.subarray(o, o + m * n)); o += m * n;
    out.push(f.subarray(o, o + m)); o += m;
  }
  if (o !== f.length) throw new Error(`weights: expected ${o} floats, got ${f.length}`);
  return out;
}

function dense(W, b, x, n, m, relu) {
  const y = new Float32Array(m);
  for (let j = 0; j < m; j++) {
    let s = b[j];
    for (let i = 0; i < n; i++) s += W[j * n + i] * x[i];
    y[j] = relu && s < 0 ? 0 : s;
  }
  return y;
}

export function forward(P, layers, x, out) {
  const [n0, n1, n2, n3] = layers;
  const h1 = dense(P[0], P[1], x, n0, n1, true), h2 = dense(P[2], P[3], h1, n1, n2, true);
  const y = dense(P[4], P[5], h2, n2, n3, false);
  if (out === "tanh") for (let k = 0; k < n3; k++) y[k] = Math.tanh(y[k]);
  return { x, h1, h2, y };
}

function pct99(arrays) {   // a robust "full brightness" level for one layer over the whole run
  const all = Float32Array.from(arrays.flatMap((a) => Array.from(a))).sort();
  return all[Math.floor(all.length * 0.99)] || 1;
}

export function precompute(P, layers, inputs, out) {
  const steps = inputs.map((x) => forward(P, layers, Float32Array.from(x), out));
  return { steps, scale: [pct99(steps.map((s) => s.h1)), pct99(steps.map((s) => s.h2))] };
}

// The connections that move the answer most at this step: weight × the activation flowing through it.
function strongest(W, src, dst, n, m, k) {
  const c = [];
  for (let j = 0; j < m; j++) {
    if (dst && dst[j] <= 0) continue;            // a switched-off ReLU unit passes nothing on
    for (let i = 0; i < n; i++) if (src[i]) c.push([i, j, W[j * n + i] * src[i]]);
  }
  c.sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]));
  return c.slice(0, k);
}

// A layer as a tall block of units (8 × 32 for 256, 4 × 16 for 64), so it uses the height like a classic diagram.
function gridSpots(n, cx, cy, bw, bh) {
  const cols = Math.max(1, Math.round(Math.sqrt((n * bw) / bh))), rows = Math.ceil(n / cols);
  const g = Math.min(bw / cols, bh / rows), w = g * cols, h = g * rows;
  return Array.from({ length: n }, (_, i) => [cx - w / 2 + g * (i % cols + 0.5), cy - h / 2 + g * (Math.floor(i / cols) + 0.5)]);
}

export function layout(w, h, layers) {
  const top = 52, rows = layers[0], rowH = (h - top - 12) / rows;
  const left = 250, outX = w - 150;                   // input bars end at 232; output labels need ~140 px
  const bh = h - top - 24, bw = Math.min(bh * 0.28, (outX - left) * 0.24);
  const c1 = left + (outX - left) * 0.34, c2 = left + (outX - left) * 0.72, cy = top + (h - top) / 2 - 6;
  return {
    rowH, labelX: 168, barX: 176, barW: 56,
    inputs: Array.from({ length: rows }, (_, i) => [left - 10, top + rowH * (i + 0.5)]),
    h1: gridSpots(layers[1], c1, cy, bw, bh),
    h2: gridSpots(layers[2], c2, cy, bw, bh),
    outs: Array.from({ length: layers[3] }, (_, k) => [outX, cy + (k - (layers[3] - 1) / 2) * 96]),
    heads: [[c1, 20, "Hidden layer 1", `${layers[1]} units`], [c2, 20, "Hidden layer 2", `${layers[2]} units`],
      [176, 20, "Inputs", `${layers[0]} numbers`], [outX + 50, 20, "Outputs", ""]],
  };
}

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

function lines(ctx, list, from, to) {
  const max = Math.abs(list[0]?.[2] || 1);
  for (const [i, j, v] of list) {
    const u = Math.abs(v) / max;
    ctx.strokeStyle = rgba(v > 0 ? AMBER : STEEL, 0.06 + 0.55 * u);
    ctx.lineWidth = 0.6 + 1.6 * u;
    ctx.beginPath(); ctx.moveTo(...from[i]); ctx.lineTo(...to[j]); ctx.stroke();
  }
}

function dots(ctx, spots, act, scale) {
  for (let i = 0; i < spots.length; i++) {
    const u = Math.min(act[i] / scale, 1);
    const [x, y] = spots[i];
    if (u > 0.05) { ctx.fillStyle = rgba(AMBER, 0.16 * u); ctx.beginPath(); ctx.arc(x, y, 3 + 6 * u, 0, 7); ctx.fill(); }
    ctx.fillStyle = u > 0 ? rgba([236, 234, 228], 0.18 + 0.82 * u) : "#262a30";
    ctx.beginPath(); ctx.arc(x, y, 2.4, 0, 7); ctx.fill();
  }
}

// One frame: inputs as signed bars, the strongest connections, hidden units glowing by activation, outputs.
export function drawNet(ctx, [w, h], net, step, view) {
  const L = net.layout, P = net.params, [n0, n1, n2, n3] = net.layers;
  ctx.clearRect(0, 0, w, h);
  ctx.textAlign = "center";
  for (const [x, y, t, sub] of L.heads) {
    ctx.font = "600 13px 'IBM Plex Sans', sans-serif"; ctx.fillStyle = "#b9b7af"; ctx.fillText(t, x, y);
    ctx.font = "400 11px 'IBM Plex Mono', monospace"; ctx.fillStyle = "#8a8a84"; ctx.fillText(sub, x, y + 15);
  }

  ctx.globalCompositeOperation = "lighter";
  lines(ctx, strongest(P[0], view.x, step.h1, n0, n1, TOP_LINES[0]), L.inputs, L.h1);
  lines(ctx, strongest(P[2], step.h1, step.h2, n1, n2, TOP_LINES[1]), L.h1, L.h2);
  lines(ctx, strongest(P[4], step.h2, null, n2, n3, TOP_LINES[2]), L.h2, L.outs);
  dots(ctx, L.h1, step.h1, net.scale[0]);
  dots(ctx, L.h2, step.h2, net.scale[1]);
  ctx.globalCompositeOperation = "source-over";

  ctx.textAlign = "right"; ctx.textBaseline = "middle";
  ctx.font = `400 ${Math.min(11, L.rowH * 0.8)}px 'IBM Plex Sans', sans-serif`;
  const mid = L.barX + L.barW / 2;
  for (let i = 0; i < n0; i++) {
    const [, y] = L.inputs[i], v = Math.max(-1, Math.min(1, view.bars[i]));
    ctx.fillStyle = "#b9b7af"; ctx.fillText(net.names[i], L.labelX, y);
    ctx.fillStyle = "#1d2025"; ctx.fillRect(L.barX, y - L.rowH * 0.3, L.barW, L.rowH * 0.6);
    ctx.fillStyle = v >= 0 ? rgba(AMBER, 0.85) : rgba(STEEL, 0.85);
    ctx.fillRect(Math.min(mid, mid + v * L.barW / 2), y - L.rowH * 0.3, Math.abs(v) * L.barW / 2, L.rowH * 0.6);
  }
  ctx.textAlign = "left"; ctx.font = "600 15px 'Archivo', sans-serif";
  for (let k = 0; k < n3; k++) {
    const [x, y] = L.outs[k];
    ctx.fillStyle = view.outColor; ctx.beginPath(); ctx.arc(x, y, 7, 0, 7); ctx.fill();
    ctx.fillStyle = "#eceae4"; ctx.fillText(view.outText[k], x + 16, y - 9);
    ctx.fillStyle = "#8a8a84"; ctx.font = "400 12px 'IBM Plex Sans', sans-serif";
    ctx.fillText(net.outputs[k], x + 16, y + 10);
    ctx.font = "600 15px 'Archivo', sans-serif";
  }
  ctx.textBaseline = "alphabetic";
}

// The era-1 IQN (6.58M weights, too big to ship): its activations were recomputed offline from the captured frames.
// Left: the 160×120 camera frame with the last conv layer's response on top; middle: two hidden layers; right: Q-values.
export function drawIqn(ctx, [w, h], net, i) {
  const d = net.d, [fw, fh] = d.frame, x0 = 8, y0 = 52;
  const s = Math.min((w * 0.52) / fw, (h * 0.58) / fh), FW = fw * s, FH = fh * s;
  const per = d.sizes.reduce((a, b) => a + b), row = net.bin.subarray(i * per, (i + 1) * per);
  const label = (x, y, t, sub, align = "center") => {
    ctx.textAlign = align;
    ctx.font = "600 13px 'IBM Plex Sans', sans-serif"; ctx.fillStyle = "#b9b7af"; ctx.fillText(t, x, y);
    ctx.font = "400 11px 'IBM Plex Mono', monospace"; ctx.fillStyle = "#8a8a84"; ctx.fillText(sub, x, y + 15);
  };
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(net.sprite, (i % d.cols) * fw, Math.floor(i / d.cols) * fh, fw, fh, x0, y0, FW, FH);
  const [hw, hh] = d.heat, cw = FW / hw, ch = FH / hh;
  ctx.globalCompositeOperation = "lighter";
  for (let k = 0; k < hw * hh; k++) {
    const u = row[k] / 255;
    if (u < 0.15) continue;
    ctx.fillStyle = rgba(AMBER, 0.42 * u);
    ctx.fillRect(x0 + (k % hw) * cw, y0 + Math.floor(k / hw) * ch, cw, ch);
  }
  ctx.globalCompositeOperation = "source-over";
  label(x0, 20, "What the camera sees", "160 × 120 grey · amber: where the conv layers fire", "left");

  // Two hidden layers as wide bands under the frame, sized by unit count.
  const by = y0 + FH + 52, bh = h - by - 10, gap = 32, total = d.sizes[1] + d.sizes[2];
  let bx = x0;
  ctx.globalCompositeOperation = "lighter";
  const bands = [["Speed and track features", "256 units", d.sizes[0], d.sizes[1]], ["Action head", "512 units", d.sizes[0] + d.sizes[1], d.sizes[2]]];
  for (const [, , off, n] of bands) {
    const bw = ((w - x0 - 10 - gap) * n) / total, spots = gridSpots(n, bx + bw / 2, by + bh / 2, bw, bh);
    for (let k = 0; k < n; k++) {
      const u = row[off + k] / 255, [x, y] = spots[k];
      ctx.fillStyle = u > 0 ? rgba([236, 234, 228], 0.15 + 0.85 * u) : "#262a30";
      ctx.beginPath(); ctx.arc(x, y, u > 0.6 ? 2.4 : 1.7, 0, 7); ctx.fill();
    }
    bx += bw + gap;
  }
  ctx.globalCompositeOperation = "source-over";
  bx = x0;
  for (const [t, sub, , n] of bands) { label(bx, by - 30, t, sub, "left"); bx += ((w - x0 - 10 - gap) * n) / total + gap; }

  // Q-values beside the frame: amber = the key pressed in the run, bold = the network's top pick.
  const q = d.q[i], lo = Math.min(...q), hi = Math.max(...q), qx = x0 + FW + 36, barX = qx + 150, barW = w - barX - 12;
  const rowH = FH / q.length, top = q.indexOf(hi), pressed = d.action[i];
  label(qx, 20, "Value of each action", "scaled per frame · amber: key pressed", "left");
  ctx.textAlign = "left"; ctx.textBaseline = "middle";
  q.forEach((v, k) => {
    const y = y0 + rowH * (k + 0.5), u = hi > lo ? (v - lo) / (hi - lo) : 1;
    ctx.fillStyle = "#1d2025"; ctx.fillRect(barX, y - rowH * 0.3, barW, rowH * 0.6);
    ctx.fillStyle = k === pressed ? rgba(AMBER, 0.9) : rgba(STEEL, 0.5);
    ctx.fillRect(barX, y - rowH * 0.3, barW * u, rowH * 0.6);
    ctx.font = `${k === top ? 600 : 400} 12px 'IBM Plex Sans', sans-serif`;
    ctx.fillStyle = k === top ? "#eceae4" : "#8a8a84"; ctx.fillText(d.actions[k], qx, y);
  });
  ctx.textBaseline = "alphabetic";
}

// Which inputs push hardest right now (summed |weight × input| into the active first-layer units).
export function topInputs(net, step, x, k = 3) {
  const [n0, n1] = net.layers, W = net.params[0], push = new Float32Array(n0);
  for (let j = 0; j < n1; j++) if (step.h1[j] > 0) for (let i = 0; i < n0; i++) push[i] += Math.abs(W[j * n0 + i] * x[i]);
  return [...push.keys()].sort((a, b) => push[b] - push[a]).slice(0, k).map((i) => net.names[i]);
}
