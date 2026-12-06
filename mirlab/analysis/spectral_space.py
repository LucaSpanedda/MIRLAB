#!/usr/bin/env python3
"""Spectral space: how a sound moves through time in a 3D state space.

Axes after the Machine Milieu booklet (Di Scipio & Sanfilippo):
- loudness: RMS level of the frame, dBFS;
- brightness: spectral centroid on a log axis (octaves);
- noisiness: spectral flatness, dB (0 dB = white noise, very negative =
  a few peaks: tonal / self-oscillating).
These three are fairly independent (amount / where / how organised), so the
trajectory uses the volume instead of collapsing onto a plane. Brightness
and noisiness are measured in the audible band (20 Hz - 20 kHz) only: at
192 kHz the ultrasonic noise floor would dominate them. The fixed scale is
the same box for every file, so figures are comparable.

Two layers in the same space:
- frames: every analysis frame, points and thin lines (the MIRLAB 1 view):
  the texture, how much the sound fluctuates from moment to moment;
- path: the frames averaged over smooth_s seconds: the form, where the
  sound goes. smooth_s = -1 (default) grows with the duration: duration /
  60, at most 1 s; 0 = frames only.

Below the 3D view: speed (frame to frame, and of the path), recurrence of
the path (black = same state: blocks = stable regimes, diagonals = repeated
sequences, white = new states), share of the box visited (8 x 8 x 8 cells)
and how far the frames stay from the path on average.

Frames quieter than gate_db are left out (their centroid and flatness are
meaningless). spectral_space_pca.py shows the same layers on PCA axes.
"""
import json
import json

import numpy as np
import soundfile as sf

NAME = "Spectral Space (loudness / brightness / noisiness)"
CATEGORY = "Dynamical Systems"
# smooth_s: -1 = auto (duration / 60, at most 1 s: 60 s -> 1 s, 6 s -> 0.1 s), 0 = none
PARAMS = [("frame_ms", 50.0), ("hop_ms", 25.0), ("smooth_s", -1.0), ("gate_db", -70.0)]

BLOCK_FRAMES = 256        # frames per FFT block (bounds the memory use)
N_MEL = 40
N_MFCC = 12               # coefficients 1..12 (0 = level, already an axis)
EPS = 1e-12
MAX_FRAMES = 20000
# spectral descriptors only in the audible band: at 192 kHz the ultrasonic
# noise floor would pull the centroid up and the flatness towards 'noise'
F_LO, F_HI = 20.0, 20000.0       # longer selections get a larger hop (said in the page)

FEATURES = ["level", "brightness", "noisiness", "spread", "roll-off", "flux"] + \
           [f"MFCC {k}" for k in range(1, N_MFCC + 1)]


# ==============================================================================
# reading
# ==============================================================================

def read(filename):
    """(frames, channels) float32 and sr; librosa only for formats soundfile can't read."""
    try:
        data, sr = sf.read(filename, dtype="float32", always_2d=True)
    except Exception:
        import librosa
        y, sr = librosa.load(filename, sr=None, mono=False)
        data = np.atleast_2d(y).T.astype(np.float32)
    return data, int(sr)


# ==============================================================================
# descriptors
# ==============================================================================

def mel_filters(sr, n_fft, n_mel=N_MEL, f_hi=F_HI):
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    pts = mel2hz(np.linspace(hz2mel(30.0), hz2mel(min(sr / 2, f_hi)), n_mel + 2))
    fb = np.zeros((n_mel, len(freqs)))
    for i in range(n_mel):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / max(c - lo, EPS)
        down = (hi - freqs) / max(hi - c, EPS)
        fb[i] = np.maximum(0, np.minimum(up, down))
    return fb


def dct_matrix(n_in, n_out):
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    m = np.cos(np.pi * k * (2 * n + 1) / (2 * n_in)) * np.sqrt(2 / n_in)
    m[0] /= np.sqrt(2)
    return m


def descriptors(x, sr, frame, hop, n_fft):
    """Per frame: level dB, log2 centroid, flatness dB, log2 spread,
    log2 roll-off (85 %), log flux, MFCC 1..12. Returns (frames, 18), times."""
    n_frames = 1 + max(0, (len(x) - frame) // hop)
    win = np.hanning(frame)
    all_freqs = np.fft.rfftfreq(n_fft, 1 / sr)
    band = (all_freqs >= F_LO) & (all_freqs <= min(F_HI, sr / 2))
    freqs = all_freqs[band]
    fb = mel_filters(sr, n_fft)[:, band]
    dct = dct_matrix(N_MEL, N_MFCC + 1)
    out = np.full((n_frames, len(FEATURES)), np.nan)
    prev = None
    for b0 in range(0, n_frames, BLOCK_FRAMES):
        b1 = min(n_frames, b0 + BLOCK_FRAMES)
        idx = (np.arange(b0, b1) * hop)[:, None] + np.arange(frame)[None, :]
        seg = x[idx].astype(np.float64)
        level = 10 * np.log10(np.mean(seg * seg, axis=1) + EPS)
        mag = np.abs(np.fft.rfft(seg * win, n_fft, axis=1))[:, band]
        power = mag * mag
        msum = mag.sum(axis=1) + EPS
        centroid = (mag * freqs).sum(axis=1) / msum
        spread = np.sqrt((mag * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / msum)
        floor = power.max(axis=1, keepdims=True) * 1e-10 + EPS
        p = power + floor
        flatness = 10 * np.log10(np.exp(np.mean(np.log(p), axis=1)) / np.mean(p, axis=1))
        cum = np.cumsum(power, axis=1)
        roll = freqs[np.argmax(cum >= 0.85 * cum[:, -1:], axis=1)]
        shape = mag / msum[:, None]           # spectral shape only, level removed
        ref = np.vstack([shape[:1] if prev is None else prev, shape[:-1]])
        flux = np.sqrt((np.maximum(shape - ref, 0) ** 2).sum(axis=1))
        prev = shape[-1:]
        mfcc = (np.log(power @ fb.T + EPS) @ dct.T)[:, 1:]
        out[b0:b1] = np.column_stack([
            level,
            np.log2(np.maximum(centroid, freqs[0])),
            flatness,
            np.log2(np.maximum(spread, freqs[0])),
            np.log2(np.maximum(roll, freqs[0])),
            np.log10(flux + 1e-6),
            mfcc,
        ])
    times = (np.arange(n_frames) * hop + frame / 2) / sr
    return out, times


def smooth(feat, frames):
    """NaN-aware triangular moving average over about `frames` frames (two
    box passes of half the length): a box alone turns every single jump into
    a step as wide as the window, in the path and in its speed."""
    if frames <= 1:
        return feat
    half = max(1, int(frames) // 2)
    k = np.ones(half)
    out = feat
    for _ in range(2):
        ok = ~np.isnan(out)
        num = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, np.where(ok, out, 0.0))
        den = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, ok.astype(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(den > 0, num / den, np.nan)
    # frames that were silent stay out of the path
    return np.where(np.isnan(feat), np.nan, out)


def pca(raw, smoothed):
    """Robust z-score and SVD of the raw frames; the smoothed frames are
    projected on the same axes, with the same scaling, so the two layers
    share one space. Scores are mapped to about [-1, 1] by the raw
    0.5th-99.5th percentile (rare excursions stay in the box)."""
    ok = ~np.isnan(raw).any(axis=1)
    X = raw[ok]
    if len(X) < 4:
        return None
    med = np.median(X, axis=0)
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    scale = (q3 - q1) / 1.349
    scale = np.where(scale > EPS, scale, X.std(axis=0) + EPS)
    Z = (X - med) / scale
    mean = Z.mean(axis=0)
    _, s, vt = np.linalg.svd(Z - mean, full_matrices=False)
    var = s ** 2 / max(np.sum(s ** 2), EPS)
    comps = vt[:3]
    for i in range(len(comps)):                  # sign: largest loading positive
        if comps[i, np.argmax(np.abs(comps[i]))] < 0:
            comps[i] = -comps[i]
    sc = (Z - mean) @ comps.T
    lo, hi = np.percentile(sc, [0.5, 99.5], axis=0)
    span = np.maximum(hi - lo, EPS)

    def project(feat):
        out = np.full((len(feat), len(comps)), np.nan)
        good = ~np.isnan(feat).any(axis=1)
        out[good] = 2 * ((((feat[good] - med) / scale) - mean) @ comps.T - lo) / span - 1
        return out

    loads = []
    for i in range(len(comps)):
        w = comps[i] ** 2
        order = np.argsort(w)[::-1][:4]
        loads.append([[FEATURES[k], round(float(w[k]), 3), 1 if comps[i, k] > 0 else -1] for k in order])
    return {"raw": project(raw), "smooth": project(smoothed),
            "explained": [round(float(v), 4) for v in var[:3]],
            "cumulative": [round(float(v), 4) for v in np.cumsum(var)[:6]], "loadings": loads}


def r(a, d=4):
    """JSON list with NaN as null."""
    return [None if v != v else round(float(v), d) for v in a]


def layer(feat):
    return {"level": r(feat[:, 0], 2), "bright": r(feat[:, 1], 4), "noise": r(feat[:, 2], 2)}


def pca_layer(scores):
    return {"x": r(scores[:, 0]), "y": r(scores[:, 1]),
            "z": r(scores[:, 2]) if scores.shape[1] > 2 else None}


def compute(filename, frame_ms=50.0, hop_ms=25.0, smooth_s=-1.0, gate_db=-70.0, axes="mm"):
    """axes: "mm" (loudness / brightness / noisiness) or "pca"."""
    data, sr = read(filename)
    if data.shape[0] == 0:
        raise ValueError("no audio samples")
    frame_ms = frame_ms if frame_ms > 0 else 50.0           # 0 = default
    hop_ms = hop_ms if hop_ms > 0 else frame_ms / 2
    frame = max(64, int(round(frame_ms / 1000 * sr)))
    hop = max(1, int(round(hop_ms / 1000 * sr)))
    asked_hop = hop
    hop = max(hop, -(-max(0, data.shape[0] - frame) // (MAX_FRAMES - 1)))
    if data.shape[0] < frame:
        raise ValueError(f"the selection is shorter than one frame ({frame_ms} ms)")
    n_fft = 1 << int(np.ceil(np.log2(frame)))
    if smooth_s < 0:
        smooth_s = round(min(1.0, data.shape[0] / sr / 60), 3)
    sources = [("mix", data.mean(axis=1))] if data.shape[1] > 1 else []
    sources += [(f"ch {c + 1}" if data.shape[1] > 1 else "mono", data[:, c]) for c in range(data.shape[1])]
    out, times = [], None
    for name, x in sources:
        raw, times = descriptors(x, sr, frame, hop, n_fft)
        raw[raw[:, 0] < gate_db] = np.nan
        sm = smooth(raw, round(smooth_s / (hop / sr)) if smooth_s > 0 else 0)
        src = {"name": name}
        if axes == "pca":
            p = pca(raw, sm)
            src["pca"] = None if p is None else {
                "raw": pca_layer(p["raw"]), "smooth": pca_layer(p["smooth"]),
                "explained": p["explained"], "cumulative": p["cumulative"], "loadings": p["loadings"]}
        else:
            src["raw"], src["smooth"] = layer(raw), layer(sm)
        out.append(src)
    return {"axes": axes, "sr": sr, "frames": int(data.shape[0]), "hop": hop / sr, "frame": frame / sr,
            "smooth": smooth_s, "gate": gate_db, "hopRaised": hop != asked_hop,
            "band": [F_LO, min(F_HI, sr / 2)], "t": r(times, 4), "sources": out}


# ==============================================================================
# viewer
# ==============================================================================

PAGE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; background: #fff; color: #000; }
  body { display: flex; flex-direction: column; font: 12px/1.45 Menlo, Consolas, 'DejaVu Sans Mono', monospace; }
  header { padding: 14px 22px 4px; font-size: 13px; }
  .bar { padding: 4px 22px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  .dim { color: #777; }
  select { font: inherit; border: 1px solid #000; border-radius: 0; background: #fff; padding: 1px 4px; }
  button { font: inherit; border: 1px solid #000; background: #fff; padding: 1px 10px; cursor: pointer; border-radius: 0; }
  button:hover, button.on { background: #000; color: #fff; }
  input[type=checkbox] { accent-color: #000; }
  label { cursor: pointer; }
  a { color: #000; }
  #main { flex: 1; min-height: 0; display: flex; }
  #c { flex: 1; min-width: 0; cursor: grab; }
  #c:active { cursor: grabbing; }
  #side { width: 250px; padding: 0 22px 0 0; display: flex; flex-direction: column; gap: 4px; overflow: auto; }
  #rp { width: 250px; height: 250px; flex: none; border: 1px solid #000; cursor: crosshair; image-rendering: pixelated; }
  #sp { height: 110px; margin: 0 22px; border-top: 1px solid #000; cursor: crosshair; }
  #info, #side .txt { color: #555; white-space: pre-wrap; }
  #info { padding: 2px 22px 12px; }
  /* narrow window: recurrence under the 3D view, the page scrolls */
  @media (max-width: 900px) {
    html, body { height: auto; }
    #main { flex: none; flex-direction: column; }
    #c { flex: none; height: 440px; }
    #side { width: auto; padding: 4px 22px; flex-direction: row; align-items: flex-start; gap: 12px; overflow: visible; }
    #rp { width: 150px; height: 150px; }
  }
</style></head><body>
<header>__TITLE__</header>
<div class="bar">
  <span id="scaleBox">scale <button id="sFix">fixed</button><button id="sFit">fitted</button></span>
  <span>source <select id="src"></select></span>
</div>
<div class="bar">
  <label><input type="checkbox" id="box" checked> box</label>
  <label><input type="checkbox" id="raw" checked> frames (texture)</label>
  <label id="pathBox"><input type="checkbox" id="path" checked> path (form)</label>
  <label><input type="checkbox" id="fade" checked> fade (old = light)</label>
  <a href="#" id="save">save PNG</a>
  <span class="dim">drag = rotate · wheel = zoom · double-click = reset · hover speed / recurrence = find the moment in 3D</span>
</div>
<div id="main">
  <canvas id="c"></canvas>
  <div id="side">
    <span>recurrence</span>
    <canvas id="rp"></canvas>
    <div class="txt" id="rpTxt"></div>
  </div>
</div>
<canvas id="sp"></canvas>
<div id="info"></div>
<script>
"use strict";
const D = __DATA__;
const $ = id => document.getElementById(id);
const PCA = D.axes === "pca", SMOOTH = D.smooth > 0;
const AVG_S = SMOOTH ? D.smooth : 1;   // averaging time of the black speed curve
const T = D.t.map(t => t + (D.offset || 0)), N = T.length;
// fixed physical ranges, the same for every piece (comparable across files)
const FIXED = { level: [-60, 0], bright: [Math.log2(31.25), Math.log2(16000)], noise: [-60, 0] };
const S = { scale: "fixed", src: 0, yaw: -0.75, pitch: 0.38, zoom: 1, cur: [] };

D.sources.forEach((s, i) => { const o = document.createElement("option"); o.value = i; o.textContent = s.name; $("src").append(o); });
if (D.sources.length > 1) { const o = document.createElement("option"); o.value = "all"; o.textContent = "all channels (overlay)"; $("src").append(o); }
if (PCA) $("scaleBox").style.display = "none";
if (!SMOOTH) $("pathBox").style.display = "none";   // no smoothing: the frames are the path

function pct(a, p) { const v = a.filter(x => x != null).sort((x, y) => x - y); if (!v.length) return 0; return v[Math.min(v.length - 1, Math.max(0, Math.round(p / 100 * (v.length - 1))))]; }
const fmtHz = l => { const f = Math.pow(2, l); return f >= 1000 ? (f / 1000).toFixed(f >= 10000 ? 0 : 1) + " kHz" : f.toFixed(0) + " Hz"; };

// coordinates in [-1, 1] of one layer ("raw" or "smooth") of one source
function coords(src, which) {
  if (PCA) {
    const p = src.pca; if (!p) return null; const l = p[which];
    return { x: l.x, y: l.y, z: l.z || l.x.map(() => 0),
      names: [0, 1, 2].map(k => `PC${k + 1} ${p.explained[k] != null ? (100 * p.explained[k]).toFixed(0) + "%" : ""}`), ticks: null };
  }
  const keys = ["bright", "noise", "level"];   // x = brightness, y = noisiness, z (vertical) = loudness
  const ranges = keys.map(k => S.scale === "fixed" ? FIXED[k] : (() => {
    // fitted: one range over all sources, from the raw frames
    let lo = Infinity, hi = -Infinity;
    D.sources.forEach(s => { lo = Math.min(lo, pct(s.raw[k], 1)); hi = Math.max(hi, pct(s.raw[k], 99)); });
    return hi - lo > 1e-9 ? [lo, hi] : [lo - 1, hi + 1];
  })());
  const l = src[which];
  const map = (a, [lo, hi]) => a.map(v => v == null ? null : 2 * (v - lo) / (hi - lo) - 1);
  const lab = (k, v) => k === "bright" ? fmtHz(v) : v.toFixed(0) + " dB";
  return { x: map(l.bright, ranges[0]), y: map(l.noise, ranges[1]), z: map(l.level, ranges[2]),
    names: ["brightness", "noisiness", "loudness"],
    ticks: keys.map((k, i) => [lab(k, ranges[i][0]), lab(k, ranges[i][1])]) };
}
function shown() { return S.src === "all" ? D.sources.filter((s, i) => i > 0 || D.sources.length === 1) : [D.sources[S.src]]; }
const ok3 = (c, i) => c.x[i] != null && c.y[i] != null && c.z[i] != null;

// ---------------------------------------------------------------- 3D
const cv = $("c"), ctx = cv.getContext("2d");
function projector(W, H) {
  const s0 = Math.min(W, H) * 0.23 * S.zoom;
  const cy = Math.cos(S.yaw), sy = Math.sin(S.yaw), cp = Math.cos(S.pitch), sp = Math.sin(S.pitch);
  return (x, y, z) => {
    const x1 = x * cy - y * sy, y1 = x * sy + y * cy;
    const y2 = y1 * cp - z * sp, z2 = y1 * sp + z * cp;
    const d = 5.5, s = s0 * d / (d + y2);
    return [W / 2 + x1 * s, H * 0.46 - z2 * s];
  };
}
function trail(pts, grey, alpha, width, dense, fade) {
  // polyline in G segments, older = lighter; broken where a frame is missing
  const G = fade ? 12 : 1, per = Math.ceil(N / G), r = window.devicePixelRatio || 1;
  ctx.lineWidth = width * r;
  for (let g = 0; g < G; g++) {
    const a = (fade ? 0.15 + 0.85 * (G > 1 ? g / (G - 1) : 1) : 1) * alpha * dense;
    ctx.strokeStyle = `rgba(${grey},${grey},${grey},${a.toFixed(3)})`; ctx.beginPath();
    let pen = false;
    for (let i = g * per; i <= Math.min(N - 1, (g + 1) * per); i++) {
      const p = pts[i]; if (!p) { pen = false; continue; }
      if (pen) ctx.lineTo(p[0], p[1]); else { ctx.moveTo(p[0], p[1]); pen = true; }
    }
    ctx.stroke();
  }
}
function draw3d() {
  const r = window.devicePixelRatio || 1;
  const W = cv.width = Math.round(cv.clientWidth * r), H = cv.height = Math.round(cv.clientHeight * r);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, W, H);
  const P = projector(W, H);
  const srcs = shown();
  const first = coords(srcs[0], "raw"); if (!first) return;
  if ($("box").checked) {
    ctx.strokeStyle = "rgba(0,0,0,0.22)"; ctx.lineWidth = r; ctx.beginPath();
    const c = [[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]];
    [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]].forEach(e => {
      const p = P(...c[e[0]]), q = P(...c[e[1]]); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); });
    ctx.stroke();
    ctx.font = (11 * r) + "px Menlo, monospace";
    const n = first.names, t = first.ticks;
    // each label: 3D anchor + pixel offset + alignment, so labels sharing a corner don't overlap
    const put = (txt, p, col, dx, dy, align) => { const q = P(...p); ctx.fillStyle = col; ctx.textAlign = align;
      ctx.fillText(txt, q[0] + dx * r, q[1] + dy * r); };
    put(n[0], [0, -1, -1], "#000", 0, 34, "center");
    put(n[1], [1, 0, -1], "#000", 14, 30, "left");
    put(n[2], [-1, -1, 1], "#000", 0, -12, "center");
    if (t) {
      put(t[0][0], [-1, -1, -1], "#777", 0, 16, "center"); put(t[0][1], [1, -1, -1], "#777", 0, 16, "center");
      put(t[1][0], [1, -1, -1], "#777", 10, -2, "left");   put(t[1][1], [1, 1, -1], "#777", 10, 0, "left");
      put(t[2][0], [-1, -1, -1], "#777", -10, 0, "right"); put(t[2][1], [-1, -1, 1], "#777", -10, 4, "right");
    }
    ctx.textAlign = "left";
  }
  const fade = $("fade").checked, showRaw = $("raw").checked, showPath = SMOOTH && $("path").checked;
  const dense = Math.min(1, Math.sqrt(1500 / Math.max(1, N)));   // many frames: lighter
  srcs.forEach((src, si) => {
    const grey = si === 0 ? 0 : 120;    // overlay: second channel grey
    const proj = c => { const out = new Array(N); for (let i = 0; i < N; i++) out[i] = ok3(c, i) ? P(c.x[i], c.y[i], c.z[i]) : null; return out; };
    const raw = proj(coords(src, "raw"));
    const path = SMOOTH ? proj(coords(src, "smooth")) : raw;
    if (showRaw) {
      // every frame: thin lines + points (the MIRLAB 1 view); lighter when the path is drawn on top
      const k = showPath ? 0.55 : 1;
      trail(raw, grey, 0.45 * k, 0.6, dense, fade);
      const s = 2.2 * r;
      for (let i = 0; i < N; i++) { const p = raw[i]; if (!p) continue;
        const a = (fade ? 0.2 + 0.8 * i / Math.max(1, N - 1) : 0.8) * k * Math.min(1, 1500 / N + 0.25);
        ctx.fillStyle = `rgba(${grey},${grey},${grey},${a.toFixed(3)})`; ctx.fillRect(p[0] - s / 2, p[1] - s / 2, s, s); }
    }
    if (showPath) trail(path, grey, 1, 1.6, 1, fade);
    // cursor(s) from the speed line / recurrence plot
    const ref = showPath || !SMOOTH ? path : raw;
    S.cur.forEach((i, k) => { const p = ref[i]; if (!p) return;
      ctx.beginPath(); ctx.arc(p[0], p[1], 6 * r, 0, 7); ctx.lineWidth = 1.5 * r; ctx.strokeStyle = "#000"; ctx.stroke();
      if (si === 0) { ctx.fillStyle = "#000"; ctx.font = (11 * r) + "px Menlo, monospace"; ctx.fillText(T[i].toFixed(2) + " s", p[0] + 9 * r, p[1] - 6 * r + 14 * r * k); } });
  });
}

// ---------------------------------------------------------------- speed, recurrence, stats
let RAWSPEED = [], PATHSPEED = [], RP = null, STATS = "";
function speedOf(c) {
  const v = new Array(N).fill(null);
  for (let i = 1; i < N; i++) if (ok3(c, i) && ok3(c, i - 1))
    v[i] = Math.hypot(c.x[i] - c.x[i - 1], c.y[i] - c.y[i - 1], c.z[i] - c.z[i - 1]) / D.hop;
  return v;
}
function movingAvg(a, k) {
  const out = new Array(N).fill(null);
  for (let i = 0; i < N; i++) { let s = 0, n = 0;
    for (let j = Math.max(0, i - (k >> 1)); j <= Math.min(N - 1, i + (k >> 1)); j++) if (a[j] != null) { s += a[j]; n++; }
    if (n) out[i] = s / n; }
  return out;
}
function analyse() {
  const src = shown()[0], raw = coords(src, "raw"); if (!raw) return;
  const path = SMOOTH ? coords(src, "smooth") : raw;
  RAWSPEED = speedOf(raw);
  // the speed of the averaged path would ripple with the averaging window
  // itself: the black curve is the frame-to-frame speed averaged instead
  PATHSPEED = movingAvg(RAWSPEED, Math.max(1, Math.round(AVG_S / D.hop)));
  // visited share of the box (8 x 8 x 8 cells), by the frames
  const cells = new Set(); let valid = 0, spread = 0, ns = 0;
  const q = v => Math.max(0, Math.min(7, Math.floor((v + 1) / 2 * 8)));
  for (let i = 0; i < N; i++) { if (!ok3(raw, i)) continue; valid++;
    cells.add(q(raw.x[i]) * 64 + q(raw.y[i]) * 8 + q(raw.z[i]));
    if (SMOOTH && ok3(path, i)) { spread += Math.hypot(raw.x[i] - path.x[i], raw.y[i] - path.y[i], raw.z[i] - path.z[i]); ns++; } }
  const mean = a => { const v = a.filter(x => x != null); return v.reduce((s, x) => s + x, 0) / Math.max(1, v.length); };
  STATS = `visited: ${(100 * cells.size / 512).toFixed(1)} % of the box (${cells.size} of 512 cells)`
    + (SMOOTH ? ` · texture: frames ${(spread / Math.max(1, ns)).toFixed(3)} from the path on average`
              : "") + ` · mean speed ${mean(RAWSPEED).toFixed(3)} /s`
    + ` · silent (below ${D.gate} dB): ${(100 * (1 - valid / N)).toFixed(1)} % of the frames`
    + (!PCA && S.scale === "fitted" ? " · fitted scale: not comparable across files" : "");
  // recurrence of the path (the form), on at most M states
  const M = Math.min(N, 300), idx = Array.from({ length: M }, (_, k) => Math.floor(k * N / M));
  const dist = new Float32Array(M * M); const all = [];
  for (let a = 0; a < M; a++) for (let b = a; b < M; b++) {
    const i = idx[a], j = idx[b], good = ok3(path, i) && ok3(path, j);
    const d = good ? Math.hypot(path.x[i] - path.x[j], path.y[i] - path.y[j], path.z[i] - path.z[j]) : NaN;
    dist[a * M + b] = dist[b * M + a] = d; if (good && a !== b) all.push(d);
  }
  all.sort((a, b) => a - b);
  RP = { M, idx, dist, ref: all.length ? all[Math.floor(0.95 * (all.length - 1))] : 1 };
  $("rpTxt").textContent = `time → both axes (${T[0].toFixed(1)} – ${T[N - 1].toFixed(1)} s), black = same state`
    + (SMOOTH ? " (of the path)" : "") + `\nblocks = stable regime · diagonals = repeated paths · white = new states`;
}
function drawRP() {
  const c = $("rp"), x = c.getContext("2d"); if (!RP) return;
  c.width = RP.M; c.height = RP.M;
  const img = x.createImageData(RP.M, RP.M);
  for (let k = 0; k < RP.M * RP.M; k++) {
    const d = RP.dist[k];
    const v = isNaN(d) ? 255 : Math.round(255 * Math.min(1, Math.sqrt(d / (RP.ref || 1))));
    img.data[4 * k] = img.data[4 * k + 1] = img.data[4 * k + 2] = v; img.data[4 * k + 3] = 255;
  }
  x.putImageData(img, 0, 0);
}
const spc = $("sp");
function drawSpeed() {
  const r = window.devicePixelRatio || 1, W = spc.width = Math.round(spc.clientWidth * r), H = spc.height = Math.round(spc.clientHeight * r);
  const x = spc.getContext("2d"); x.fillStyle = "#fff"; x.fillRect(0, 0, W, H);
  const pad = 18 * r, h = H - pad - 4 * r;
  const v = RAWSPEED.filter(a => a != null).sort((a, b) => a - b), top = v.length ? v[Math.floor(0.99 * (v.length - 1))] || 1 : 1;
  [[RAWSPEED, "#b5b5b5", r], [PATHSPEED, "#000", 1.5 * r]].forEach(([arr, col, lw]) => {
    x.strokeStyle = col; x.lineWidth = lw; x.beginPath(); let pen = false;
    for (let i = 0; i < N; i++) { const s = arr[i]; if (s == null) { pen = false; continue; }
      const px = i / Math.max(1, N - 1) * W, py = 4 * r + h - Math.min(1, s / top) * h;
      if (pen) x.lineTo(px, py); else { x.moveTo(px, py); pen = true; } }
    x.stroke(); });
  x.fillStyle = "#555"; x.font = (11 * r) + "px Menlo, monospace";
  x.fillText(`speed (state change per second) · grey = frame to frame · black = average over ${AVG_S} s`, 4 * r, 14 * r);
  const t0 = T[0], span = Math.max(1e-9, T[N - 1] - t0), step = niceStep(span);
  for (let t = Math.ceil(t0 / step) * step; t <= t0 + span * 0.98; t += step)
    x.fillText(t.toFixed(step < 1 ? 1 : 0), (t - t0) / span * W + 2 * r, H - 4 * r);
  S.cur.forEach(i => { const px = i / Math.max(1, N - 1) * W; x.fillStyle = "#000"; x.fillRect(px - r / 2, 0, r, H - pad); });
}
function niceStep(T) { const raw = T / 10, p = Math.pow(10, Math.floor(Math.log10(raw))); return [1, 2, 5, 10].map(m => m * p).find(s => s >= raw); }

// ---------------------------------------------------------------- info
function info() {
  const lines = [STATS];
  lines.push(`frame ${(D.frame * 1000).toFixed(0)} ms · hop ${(D.hop * 1000).toFixed(0)} ms · ${N} frames`
    + (SMOOTH ? ` · path = frames averaged over ${D.smooth} s (smooth_s; 0 = frames only)` : " · not smoothed")
    + (D.hopRaised ? ` · hop raised to stay under 20000 frames: select a shorter chunk for finer detail` : ""));
  if (SMOOTH) lines.push("light points and lines = every frame: the texture, how much the sound fluctuates · black line = the path: the form, where it goes");
  if (!PCA) {
    lines.push("x = brightness (spectral centroid, octaves) · y = noisiness (spectral flatness: 0 dB = noise, low = few peaks) · z = loudness (RMS dBFS)");
    lines.push(`brightness and noisiness measured in ${D.band[0]} Hz – ${(D.band[1] / 1000).toFixed(D.band[1] % 1000 ? 1 : 0)} kHz (the audible band, whatever the sample rate)`);
    lines.push(S.scale === "fixed" ? "fixed scale: 31 Hz – 16 kHz, -60 – 0 dB: the same box for every file, figures are comparable." : "fitted scale: 1st–99th percentile of this selection: fills the box, not comparable across files.");
  } else {
    const s = shown()[0], p = s.pca;
    if (p) {
      lines.push(`PCA over 18 descriptors of ${s.name} (level, brightness, noisiness, spread, roll-off, flux, MFCC 1–12): the 3 axes hold ${(100 * p.cumulative[2]).toFixed(0)} % of the variation `
        + `(1: ${(100 * p.cumulative[0]).toFixed(0)} %, 2: ${(100 * p.cumulative[1]).toFixed(0)} %, 6: ${(100 * p.cumulative[5]).toFixed(0)} %). `
        + (p.cumulative[2] >= 0.9 ? "The sound really moves in about 3 dimensions." : p.cumulative[2] >= 0.7 ? "Most of the movement is in the view." : "It moves in many directions: the view shows only part of it."));
      p.loadings.forEach((l, k) => lines.push(`PC${k + 1} = ` + l.map(([n, w, sg]) => `${sg > 0 ? "+" : "−"}${n} ${(100 * w).toFixed(0)}%`).join("  ")));
      lines.push("the axes are this selection's own: figures of different files are not comparable.");
    }
  }
  $("info").textContent = lines.join("\n");
}

// ---------------------------------------------------------------- controls
function all() {
  $("sFix").classList.toggle("on", S.scale === "fixed"); $("sFit").classList.toggle("on", S.scale === "fitted");
  analyse(); drawRP(); drawSpeed(); draw3d(); info();
}
$("sFix").onclick = () => { S.scale = "fixed"; all(); };
$("sFit").onclick = () => { S.scale = "fitted"; all(); };
$("src").onchange = e => { S.src = e.target.value === "all" ? "all" : +e.target.value; all(); };
["box", "raw", "path", "fade"].forEach(id => $(id).onchange = draw3d);

let drag = null;
cv.addEventListener("mousedown", e => drag = [e.clientX, e.clientY, S.yaw, S.pitch]);
window.addEventListener("mouseup", () => drag = null);
window.addEventListener("mousemove", e => { if (!drag) return;
  S.yaw = drag[2] + (e.clientX - drag[0]) * 0.01; S.pitch = Math.max(-1.5, Math.min(1.5, drag[3] + (e.clientY - drag[1]) * 0.01)); draw3d(); });
cv.addEventListener("wheel", e => { e.preventDefault(); S.zoom *= Math.exp(-e.deltaY * 0.0015); draw3d(); }, { passive: false });
cv.addEventListener("dblclick", () => { S.yaw = -0.75; S.pitch = 0.38; S.zoom = 1; draw3d(); });
spc.addEventListener("mousemove", e => { const b = spc.getBoundingClientRect();
  S.cur = [Math.max(0, Math.min(N - 1, Math.round((e.clientX - b.left) / b.width * (N - 1))))]; drawSpeed(); draw3d(); });
spc.addEventListener("mouseleave", () => { S.cur = []; drawSpeed(); draw3d(); });
$("rp").addEventListener("mousemove", e => { if (!RP) return; const b = $("rp").getBoundingClientRect();
  const a = Math.floor((e.clientX - b.left) / b.width * RP.M), c = Math.floor((e.clientY - b.top) / b.height * RP.M);
  S.cur = [RP.idx[Math.max(0, Math.min(RP.M - 1, a))], RP.idx[Math.max(0, Math.min(RP.M - 1, c))]];
  $("rpTxt").textContent = `${T[S.cur[0]].toFixed(2)} s ↔ ${T[S.cur[1]].toFixed(2)} s`; drawSpeed(); draw3d(); });
$("rp").addEventListener("mouseleave", () => { S.cur = []; analyse(); drawSpeed(); draw3d(); });
$("save").onclick = e => { e.preventDefault(); draw3d(); cv.toBlob(b => window.mirlabSave(b, D.file + ".png"), "image/png"); };
window.addEventListener("resize", () => { drawSpeed(); draw3d(); });
all();
</script></body></html>
"""


def main(name, axes):
    """Entry point shared with spectral_space_pca.py."""
    from mirlab import webplot

    module = "spectral_space" if axes == "mm" else "spectral_space_pca"
    filename, (frame_ms, hop_ms, smooth_s, gate_db) = webplot.parse_args(
        f"Usage: python3 -m mirlab.analysis.{module} <audio_file> [frame_ms] [hop_ms] [smooth_s] [gate_db]", PARAMS)
    try:
        data = compute(filename, frame_ms, hop_ms, smooth_s, gate_db, axes)
    except ValueError as e:
        webplot.fail(f"Error: {e}")
    title = webplot.title_for(name, filename, data["sr"], data["frames"])
    data["file"] = webplot.file_slug(title)
    data["offset"] = webplot.offset_seconds(data["sr"])   # selection start, for absolute times
    html = PAGE.replace("__DATA__", json.dumps(data, allow_nan=False)).replace("__TITLE__", webplot._esc(title))
    webplot.show_html(html)


if __name__ == "__main__":
    main(NAME, "mm")
