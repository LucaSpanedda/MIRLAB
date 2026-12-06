#!/usr/bin/env python3
"""Phase portrait of the signal itself, in 2D or 3D.

Two ways to build the axes, switchable live in the viewer:

- Takens (delay embedding): one channel against its own delayed copies,
  x(t), x(t + tau), x(t + 2 tau). By Takens' theorem the reconstructed
  trajectory has the same topology as the hidden state space of the system
  that produced the sound, if tau and the dimension are reasonable.
- Channels as axes: channel 1, 2, (3) at the same instant. For a Faust
  system writing its state variables x, y, z on three outputs this is its
  true phase space; with two channels it is a Lissajous / goniometer view
  (90 degrees between the channels = a circle).

Reading the figure: a closed loop = periodic (limit cycle); a band or a
torus = quasi-periodic; a folded structure that never closes = possibly
chaotic; a diffuse cloud = noise, or more dimensions than shown. The figure
alone does not prove chaos.

Automatic choices (Python, once), all overridable in the viewer:
- tau: first minimum of the average mutual information between x(t) and
  x(t + tau) (Fraser & Swinney 1986); if there is none, the first zero of
  the autocorrelation.
- embedding dimension: false nearest neighbours (Kennel, Brown & Abarbanel
  1992): the smallest m at which almost no neighbour is "false". If m > 3
  the 3D view has self-crossings that are not in the system.
"""
import base64
import json

import numpy as np

NAME = "Phase Portrait (Takens / channels)"
CATEGORY = "Dynamical Systems"
# tau: delay in samples for the Takens view (0 = automatic)
PARAMS = [("tau", 0)]

# samples sent to the viewer (float32); longer selections are truncated
MAX_SAMPLES = 1_000_000
AMI_SAMPLES = 60_000      # samples used to choose tau
AMI_BINS = 32
FNN_POINTS = 3000         # points used for the false nearest neighbours
FNN_MAX_DIM = 6


# ==============================================================================
# delay and dimension
# ==============================================================================

def ami_at(q, lag, bins):
    a, b = q[:-lag], q[lag:]
    joint = np.bincount(a * bins + b, minlength=bins * bins).reshape(bins, bins) / len(a)
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    nz = joint > 0
    return float(np.sum(joint[nz] * np.log(joint[nz] / (pa @ pb)[nz])))


def ami_curve(x, max_lag, bins=AMI_BINS, smooth=5, drop=0.8):
    """Average mutual information I(x(t); x(t+lag)) for lag = 1..max_lag, and
    its first minimum. The estimate has small ripples (on a pure sine the
    curve is almost flat), so a lag L counts as the minimum only if the
    curve, smoothed over `smooth` lags, is lowest at L over the whole range
    [L/2, 2L] and has dropped below `drop` x its value at lag 1.
    Returns (lags, ami, first_min or None)."""
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-12:
        return np.array([]), np.array([]), None
    q = np.clip(((x - lo) / (hi - lo) * bins).astype(np.int64), 0, bins - 1)
    vals, checked, h = [], 1, smooth // 2
    upto = min(max_lag, 32)
    while True:
        # extend the curve (doubling), then test the new candidate lags at once
        while len(vals) < upto:
            vals.append(ami_at(q, len(vals) + 1, bins))
        v = np.asarray(vals)
        n = len(v)
        c = np.concatenate([[0.0], np.cumsum(v)])
        i = np.arange(n)
        lo_i, hi_i = np.maximum(0, i - h), np.minimum(n, i + h + 1)
        sm = (c[hi_i] - c[lo_i]) / (hi_i - lo_i)      # centered moving average
        while 2 * (checked + 1) <= n - h:
            L = checked + 1                            # lag L is sm[L - 1]
            checked = L
            window = sm[max(0, L // 2 - 1):2 * L]
            if sm[L - 1] <= window.min() and sm[L - 1] < drop * v[0]:
                a, b = max(1, L - h), min(n, L + h)   # exact raw minimum around L
                return np.arange(1, n + 1), v, a + int(np.argmin(v[a - 1:b]))
        if upto >= max_lag:
            return np.arange(1, n + 1), v, None
        upto = min(max_lag, upto * 2)


def acf_first_zero(x, max_lag):
    n = len(x)
    f = np.fft.rfft(x - np.mean(x), 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:max_lag + 1]
    if acf[0] <= 0:
        return None
    acf = acf / acf[0]
    idx = np.where(acf[1:] <= 0)[0]
    return int(idx[0] + 1) if len(idx) else None


def choose_tau(x, sr):
    """Return (tau, method). x: one channel, normalised."""
    seg = x[:AMI_SAMPLES]
    max_lag = int(max(8, min(len(seg) // 4, sr // 20)))   # up to 50 ms
    _, _, tau = ami_curve(seg, max_lag)
    if tau is not None:
        return tau, "first minimum of the mutual information"
    tau = acf_first_zero(seg, max_lag)
    if tau is not None:
        return tau, "first zero of the autocorrelation (the mutual information has no minimum)"
    return max(1, max_lag // 4), "fallback (no minimum, no zero crossing found)"


def embed(x, tau, m):
    n = len(x) - (m - 1) * tau
    if n <= 0:
        return None
    return np.stack([x[i * tau:i * tau + n] for i in range(m)], axis=1)


def false_neighbours(x, tau, max_dim=FNN_MAX_DIM, points=FNN_POINTS, rtol=15.0, atol=2.0):
    """Fraction of false nearest neighbours for m = 1..max_dim (Kennel et al.).
    Neighbours closer in time than a Theiler window are ignored."""
    from scipy.spatial import cKDTree
    sd = float(np.std(x)) or 1.0
    theiler = max(1, 2 * tau)
    out = []
    for m in range(1, max_dim + 1):
        emb = embed(x, tau, m + 1)          # one extra coordinate, for the test
        if emb is None or len(emb) < 50:
            break
        stride = max(1, len(emb) // points)
        idx = np.arange(0, len(emb), stride)
        pts = emb[idx, :m]
        tree = cKDTree(pts)
        k = min(len(pts), 12)
        dist, nn = tree.query(pts, k=k)
        false = total = 0
        for i in range(len(pts)):
            for d, j in zip(dist[i][1:], nn[i][1:]):
                if abs(int(idx[i]) - int(idx[j])) > theiler:
                    break
            else:
                continue
            if d <= 0:
                continue
            extra = abs(emb[idx[i], m] - emb[idx[j], m])
            total += 1
            if extra / d > rtol or np.sqrt(d * d + extra * extra) / sd > atol:
                false += 1
        out.append(false / total if total else float("nan"))
    return out


def suggest_dim(fnn, threshold=0.02):
    for m, f in enumerate(fnn, start=1):
        if f == f and f < threshold:   # f == f: not NaN
            return m
    return None


# ==============================================================================
# main computation
# ==============================================================================

def compute(filename, tau=0):
    import librosa
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]
    total = y.shape[1]
    y = y[:, :MAX_SAMPLES].astype(np.float64)
    y = y - y.mean(axis=1, keepdims=True)                 # no DC
    peak = float(np.max(np.abs(y))) or 1.0

    # the automatic choices are made on channel 1, normalised
    x = y[0] / (np.max(np.abs(y[0])) or 1.0)
    auto_tau, method = choose_tau(x, sr)
    use_tau = int(tau) if tau and tau > 0 else auto_tau
    fnn = false_neighbours(x, use_tau)
    return {
        "sr": int(sr),
        "total": int(total),
        "used": int(y.shape[1]),
        "channels": [base64.b64encode((c / peak).astype(np.float32).tobytes()).decode() for c in y],
        "tau": int(use_tau),
        "autoTau": int(auto_tau),
        "tauMethod": method,
        "fnn": [round(f, 4) if f == f else None for f in fnn],
        "dim": suggest_dim(fnn),
    }


# ==============================================================================
# viewer
# ==============================================================================

PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #fff; color: #000; }
  body { display: flex; flex-direction: column; font: 12px/1.45 Menlo, Consolas, 'DejaVu Sans Mono', monospace; }
  header { padding: 14px 22px 4px; font-size: 13px; }
  .bar { padding: 4px 22px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }
  .dim { color: #777; }
  select, input[type=number] { font: inherit; border: 1px solid #000; border-radius: 0; background: #fff; padding: 1px 4px; }
  input[type=number] { width: 80px; }
  input[type=range] { width: 320px; accent-color: #000; }
  input[type=checkbox] { accent-color: #000; }
  button { font: inherit; border: 1px solid #000; background: #fff; padding: 1px 10px; cursor: pointer; border-radius: 0; }
  button:hover { background: #000; color: #fff; }
  button.on { background: #000; color: #fff; }
  label { cursor: pointer; }
  canvas { flex: 1; width: 100%; min-height: 0; cursor: grab; }
  canvas:active { cursor: grabbing; }
  #info { padding: 2px 22px 12px; color: #555; white-space: pre-wrap; }
  a { color: #000; }
</style></head><body>
<header>__TITLE__</header>
<div class="bar">
  <span>axes</span>
  <button id="mTakens">Takens (delay)</button>
  <button id="mChan">channels</button>
  <span id="srcBox">source <select id="src"></select></span>
  <span id="axBox" style="display:none">x <select id="ax0"></select> y <select id="ax1"></select> <span id="ax2Box">z <select id="ax2"></select></span></span>
  <span>view <button id="d2">2D</button><button id="d3">3D</button></span>
</div>
<div class="bar" id="tauBar">
  <span>τ</span>
  <input type="range" id="tauR" min="1" step="1">
  <input type="number" id="tauN" min="1" step="1">
  <span id="tauMs" class="dim"></span>
  <button id="tauAuto">auto</button>
</div>
<div class="bar">
  <label><input type="checkbox" id="box" checked> box</label>
  <label><input type="checkbox" id="fade" checked> fade (old = light)</label>
  <a href="#" id="save">save PNG</a>
  <span class="dim">drag = rotate (3D) · wheel = zoom · double-click = reset</span>
</div>
<canvas id="c"></canvas>
<div id="info"></div>
<script>
"use strict";
const D = __DATA__;
const $ = id => document.getElementById(id);
function decode(b64) {
  const s = atob(b64), u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new Float32Array(u.buffer);
}
const CH = D.channels.map(decode);
const NCH = CH.length;
// per-channel normalised copies for the Takens view; the channel view keeps
// the relative levels (one common scale)
const NORM = CH.map(c => { let m = 0; for (const v of c) m = Math.max(m, Math.abs(v)); return m > 0 ? c.map(v => v / m) : c; });
const MIX = (() => { if (NCH === 1) return NORM[0]; const n = CH[0].length, o = new Float32Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (const c of CH) s += c[i]; o[i] = s / NCH; }
  let m = 0; for (const v of o) m = Math.max(m, Math.abs(v)); return m > 0 ? o.map(v => v / m) : o; })();

const S = { mode: "takens", src: 0, tau: D.tau, dims: 3, ax: [0, Math.min(1, NCH - 1), Math.min(2, NCH - 1)],
            yaw: -0.7, pitch: 0.42, zoom: 1, busy: false };
const maxTau = Math.max(8, Math.min(Math.floor(CH[0].length / 6), Math.max(400, 8 * D.autoTau)));

// ---------------------------------------------------------------- controls
const opt = (sel, items) => { sel.innerHTML = ""; items.forEach(([v, t]) => { const o = document.createElement("option"); o.value = v; o.textContent = t; sel.append(o); }); };
opt($("src"), [...CH.map((_, i) => [i, "ch " + (i + 1)]), ...(NCH > 1 ? [["mix", "mix"]] : [])]);
["ax0", "ax1", "ax2"].forEach((id, k) => { opt($(id), CH.map((_, i) => [i, "ch " + (i + 1)])); $(id).value = S.ax[k]; });
$("tauR").max = maxTau; $("tauN").max = maxTau;
if (NCH < 2) { $("mChan").disabled = true; $("mChan").title = "needs at least 2 channels"; }

function sync() {
  $("mTakens").classList.toggle("on", S.mode === "takens");
  $("mChan").classList.toggle("on", S.mode === "channels");
  $("srcBox").style.display = S.mode === "takens" ? "" : "none";
  $("tauBar").style.display = S.mode === "takens" ? "" : "none";
  $("axBox").style.display = S.mode === "channels" ? "" : "none";
  const can3 = S.mode === "takens" || NCH >= 3;
  if (!can3) S.dims = 2;
  $("d3").disabled = !can3;
  $("ax2Box").style.display = S.dims === 3 ? "" : "none";
  $("d2").classList.toggle("on", S.dims === 2);
  $("d3").classList.toggle("on", S.dims === 3);
  $("tauR").value = S.tau; $("tauN").value = S.tau;
  $("tauMs").textContent = `= ${(S.tau / D.sr * 1000).toFixed(3)} ms` + (S.dims === 3 ? ` · z = x(t+${2 * S.tau})` : "");
  info(); draw(false);
}
$("mTakens").onclick = () => { S.mode = "takens"; sync(); };
$("mChan").onclick = () => { if (NCH > 1) { S.mode = "channels"; sync(); } };
$("d2").onclick = () => { S.dims = 2; sync(); };
$("d3").onclick = () => { S.dims = 3; sync(); };
$("src").onchange = e => { S.src = e.target.value === "mix" ? "mix" : +e.target.value; sync(); };
["ax0", "ax1", "ax2"].forEach((id, k) => $(id).onchange = e => { S.ax[k] = +e.target.value; sync(); });
$("tauR").oninput = e => { S.tau = +e.target.value; $("tauN").value = S.tau; $("tauMs").textContent = `= ${(S.tau / D.sr * 1000).toFixed(3)} ms`; draw(true); settle(); };
$("tauN").onchange = e => { S.tau = Math.max(1, Math.min(maxTau, Math.round(+e.target.value) || 1)); sync(); };
$("tauAuto").onclick = () => { S.tau = D.autoTau; sync(); };
$("box").onchange = () => draw(false);
$("fade").onchange = () => draw(false);

// ---------------------------------------------------------------- geometry
function series() {
  // returns [getter(axis, i), n] for the current mode
  if (S.mode === "takens") {
    const x = S.src === "mix" ? MIX : NORM[S.src], t = S.tau;
    const n = x.length - (S.dims - 1) * t;
    return [(a, i) => x[i + a * t], Math.max(0, n)];
  }
  const n = CH[0].length;
  return [(a, i) => CH[S.ax[a]][i], n];
}

function projector(W, H) {
  const s0 = Math.min(W, H) * (S.dims === 2 ? 0.42 : 0.27) * S.zoom;
  if (S.dims === 2) return (x, y) => [W / 2 + x * s0, H / 2 - y * s0];
  const cy = Math.cos(S.yaw), sy = Math.sin(S.yaw), cp = Math.cos(S.pitch), sp = Math.sin(S.pitch);
  return (x, y, z) => {
    const x1 = x * cy - y * sy, y1 = x * sy + y * cy;
    const y2 = y1 * cp - z * sp, z2 = y1 * sp + z * cp;
    const d = 5.5, s = s0 * d / (d + y2);
    return [W / 2 + x1 * s, H / 2 - z2 * s];
  };
}

// ---------------------------------------------------------------- drawing
const cv = $("c"), ctx = cv.getContext("2d");
function draw(fast) {
  const r = window.devicePixelRatio || 1;
  const W = cv.width = Math.round(cv.clientWidth * r), H = cv.height = Math.round(cv.clientHeight * r);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  const P = projector(W, H);
  const [g, n] = series();
  if ($("box").checked) {
    ctx.strokeStyle = "rgba(0,0,0,0.22)"; ctx.lineWidth = r; ctx.beginPath();
    const L = (a, b) => { const p = P(...a), q = P(...b); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); };
    if (S.dims === 2) { L([-1, -1], [1, -1]); L([1, -1], [1, 1]); L([1, 1], [-1, 1]); L([-1, 1], [-1, -1]); L([-1, 0], [1, 0]); L([0, -1], [0, 1]); }
    else { const c = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
      [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(e => L(c[e[0]], c[e[1]])); }
    ctx.stroke();
    ctx.fillStyle = "#555"; ctx.font = (11 * r) + "px Menlo, monospace";
    const names = S.mode === "takens"
      ? ["x(t)", `x(t+${S.tau})`, `x(t+${2 * S.tau})`]
      : S.ax.map(a => "ch " + (a + 1));
    const lp = S.dims === 2 ? [[1.03, -1.0], [-1.0, 1.05]] : [[1.1, -1, -1], [-1, 1.1, -1], [-1, -1, 1.1]];
    lp.forEach((p, k) => { const q = P(...p); ctx.fillText(names[k], q[0], q[1]); });
  }
  if (n < 2) return;
  // while interacting, a decimated preview; the full trajectory when idle
  const stride = Math.max(1, Math.ceil(n / (fast ? 30000 : 600000)));
  const G = $("fade").checked ? 16 : 1;
  ctx.lineWidth = 0.6 * r; ctx.lineJoin = "round";
  const per = Math.ceil(n / G);
  for (let k = 0; k < G; k++) {
    const a = k * per, b = Math.min(n - 1, (k + 1) * per);
    if (a >= b) break;
    ctx.strokeStyle = G > 1 ? `rgba(0,0,0,${(0.12 + 0.83 * k / (G - 1)).toFixed(3)})` : "rgba(0,0,0,0.85)";
    ctx.beginPath();
    for (let i = a; i <= b; i += stride) {
      const p = S.dims === 2 ? P(g(0, i), g(1, i)) : P(g(0, i), g(1, i), g(2, i));
      if (i === a) ctx.moveTo(p[0], p[1]); else ctx.lineTo(p[0], p[1]);
    }
    ctx.stroke();
  }
}
let settleT = null;
function settle() { clearTimeout(settleT); settleT = setTimeout(() => { info(); draw(false); }, 160); }

function info() {
  const fnn = D.fnn.map((f, i) => `${i + 1}D ${f == null ? "–" : (100 * f).toFixed(1) + "%"}`).join("  ");
  const dimTxt = D.dim == null
    ? "no dimension up to " + D.fnn.length + " removes the false neighbours: noise-like, or a high-dimensional system: any 3D view is a projection."
    : D.dim <= 3 ? `${D.dim} dimension${D.dim > 1 ? "s" : ""} are enough: the ${D.dim <= 2 ? "2D" : "3D"} view shows the shape without false crossings.`
    : `${D.dim} dimensions needed: the 3D view is a projection, some crossings are not in the system.`;
  const lines = [];
  if (S.mode === "takens") {
    lines.push(`automatic τ = ${D.autoTau} samples (${(D.autoTau / D.sr * 1000).toFixed(3)} ms): ${D.tauMethod}.`);
    lines.push(`false nearest neighbours (ch 1, τ = ${D.tau}): ${fnn}  →  ${dimTxt}`);
  } else {
    lines.push("channels as axes, one common scale (relative levels kept). 2 channels in phase = a line, 90° apart = a circle.");
  }
  if (D.used < D.total) lines.push(`only the first ${D.used.toLocaleString("en")} of ${D.total.toLocaleString("en")} samples: select a shorter chunk to see the rest.`);
  lines.push("closed loop = periodic · band / torus = quasi-periodic · folded, never closing = possibly chaotic · cloud = noise or more dimensions. A picture, not a proof.");
  $("info").textContent = lines.join("\n");
}

// ---------------------------------------------------------------- mouse
let drag = null;
cv.addEventListener("mousedown", e => { if (S.dims === 3) drag = [e.clientX, e.clientY, S.yaw, S.pitch]; });
window.addEventListener("mouseup", () => { if (drag) { drag = null; draw(false); } });
window.addEventListener("mousemove", e => {
  if (!drag) return;
  S.yaw = drag[2] + (e.clientX - drag[0]) * 0.01;
  S.pitch = Math.max(-1.5, Math.min(1.5, drag[3] + (e.clientY - drag[1]) * 0.01));
  draw(true);
});
cv.addEventListener("wheel", e => { e.preventDefault(); S.zoom *= Math.exp(-e.deltaY * 0.0015); draw(true); settle(); }, { passive: false });
cv.addEventListener("dblclick", () => { S.yaw = -0.7; S.pitch = 0.42; S.zoom = 1; draw(false); });
$("save").onclick = e => { e.preventDefault(); draw(false); cv.toBlob(b => window.mirlabSave(b, D.file + ".png"), "image/png"); };
window.addEventListener("resize", () => draw(false));
sync();
</script></body></html>
"""


if __name__ == "__main__":
    from mirlab import webplot

    filename, (tau,) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.phase_portrait <audio_file> [tau]", PARAMS)
    data = compute(filename, tau)
    title = webplot.title_for(NAME, filename, data["sr"], data["total"])
    data["file"] = webplot.file_slug(title)
    html = PAGE.replace("__DATA__", json.dumps(data)).replace("__TITLE__", webplot._esc(title))
    webplot.show_html(html)
