"""Shared helpers for the analyses: Bokeh style, output, selection context.

Output (show / show_html):
- launched by the app (environment variable MIRLAB_OUT set): writes a
  self-contained HTML file (Bokeh inlined, works offline) that the app
  opens in a new window;
- launched by hand from the terminal: writes the page to a temporary file
  and opens it in the default browser.

Selection context: when the app runs an analysis on a selected chunk, the
analysis receives a temporary file holding only that chunk, plus these
environment variables:
    MIRLAB_FILENAME        original file name
    MIRLAB_OFFSET_SAMPLES  index of the chunk's first sample in the file
    MIRLAB_SR              sample rate of the file
so time axes can show the position in the original file.
"""
import os
import re
import sys
import tempfile
import webbrowser

import numpy as np
from bokeh.embed import file_html
from bokeh.models import Div
from bokeh.plotting import figure
from bokeh.resources import INLINE

FONT = "Menlo, Consolas, 'DejaVu Sans Mono', monospace"
PLOT_WIDTH = 1100

PAGE_STYLE = """<style>
  html, body { margin: 0; background: #fff; color: #000; }
  body { padding: 18px 22px; font: 12px/1.4 Menlo, Consolas, 'DejaVu Sans Mono', monospace; }
</style>"""

# Saving from a plot page. In a browser, Bokeh's save button (and
# mirlabSave below) are plain downloads. In the app window, WebKit cannot
# download the blob: links they create, so the click is intercepted and the
# file goes to Python (window.pywebview.api.save_file), which opens a native
# save dialog and writes it.
SAVE_SCRIPT = """<script>
(function () {
  const EXT = {"image/png": ".png", "image/svg+xml": ".svg", "text/plain": ".txt", "text/csv": ".csv"};
  function viaApp(a) {
    return a instanceof HTMLAnchorElement && a.hasAttribute("download") &&
           window.pywebview && window.pywebview.api && window.pywebview.api.save_file;
  }
  async function send(a) {
    const blob = await (await fetch(a.href)).blob();
    let name = a.download || "mirlab";
    const ext = EXT[blob.type] || "";
    if (ext && !name.toLowerCase().endsWith(ext)) name += ext;
    const b64 = await new Promise(r => { const f = new FileReader(); f.onload = () => r(f.result.split(",")[1]); f.readAsDataURL(blob); });
    await window.pywebview.api.save_file(name, b64);
  }
  const dispatch = EventTarget.prototype.dispatchEvent;
  EventTarget.prototype.dispatchEvent = function (ev) {
    if (ev && ev.type === "click" && viaApp(this)) { send(this); return true; }
    return dispatch.call(this, ev);
  };
  const click = HTMLAnchorElement.prototype.click;
  HTMLAnchorElement.prototype.click = function () {
    if (viaApp(this)) { send(this); return; }
    return click.call(this);
  };
  // save a Blob under a file name (used by the 3D viewer and the info table)
  window.mirlabSave = function (blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name; a.click();
  };
})();
</script>"""


# ------------------------------------------------------------------------------
# selection context
# ------------------------------------------------------------------------------
def source_name(path):
    return os.environ.get("MIRLAB_FILENAME") or os.path.basename(path)


def offset_samples():
    try:
        return int(os.environ.get("MIRLAB_OFFSET_SAMPLES", "0"))
    except ValueError:
        return 0


def offset_seconds(sr):
    return offset_samples() / sr


def title_for(analysis_name, path, sr, n_samples):
    """'FFT (dB) — file.wav — 1.200000–1.450000 s' (range only for a chunk)."""
    name = source_name(path)
    off = offset_samples()
    if "MIRLAB_OFFSET_SAMPLES" in os.environ:
        t0 = off / sr
        t1 = (off + n_samples) / sr
        return f"{analysis_name} — {name} — {t0:.6f}–{t1:.6f} s"
    return f"{analysis_name} — {name}"


def with_channel(title, path, channel):
    """Append 'mix of 2 ch' / 'ch 1 of 2' to a title (nothing for a mono file)."""
    from mirlab.audio import channel_label
    label = channel_label(path, channel)
    return f"{title} — {label}" if label else title


# ------------------------------------------------------------------------------
# style
# ------------------------------------------------------------------------------
def new_figure(width=PLOT_WIDTH, height=360, **kw):
    """Minimal black-on-white Bokeh figure: no grid, no outline."""
    kw.setdefault("tools", "pan,xwheel_zoom,box_zoom,reset,save,crosshair")
    kw.setdefault("active_scroll", "xwheel_zoom")
    kw.setdefault("toolbar_location", "above")
    p = figure(width=width, height=height, **kw)
    style(p)
    return p


def style(p):
    p.background_fill_color = "white"
    p.border_fill_color = "white"
    p.outline_line_color = None
    p.xgrid.grid_line_color = None
    p.ygrid.grid_line_color = None
    for ax in p.xaxis + p.yaxis:
        ax.axis_line_color = "black"
        ax.major_tick_line_color = "black"
        ax.minor_tick_line_color = None
        ax.major_label_text_color = "black"
        ax.major_label_text_font = FONT
        ax.axis_label_text_color = "black"
        ax.axis_label_text_font = FONT
        ax.axis_label_text_font_style = "normal"
    if p.title is not None:
        p.title.text_font = FONT
        p.title.text_font_style = "normal"
        p.title.text_color = "black"
    if p.toolbar is not None:
        p.toolbar.logo = None
    return p


def heading(text, width=PLOT_WIDTH):
    return Div(text=f'<div style="font:13px {FONT};color:#000;margin:0 0 6px">{_esc(text)}</div>',
               width=width)


def note(text, width=PLOT_WIDTH):
    return Div(text=f'<div style="font:12px {FONT};color:#555;margin:4px 0">{_esc(text)}</div>',
               width=width)


def _esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ------------------------------------------------------------------------------
# data reduction for long signals
# ------------------------------------------------------------------------------
def minmax_envelope(x, max_points=20000):
    """Reduce a long signal to a min/max envelope of about max_points points,
    so a plot of millions of samples stays light but keeps every peak.
    Returns (index, values) with index in samples (float)."""
    n = len(x)
    if n <= max_points:
        return np.arange(n, dtype=float), x
    block = int(np.ceil(n / (max_points / 2)))
    m = n // block
    head = x[:m * block].reshape(m, block)
    lo = head.min(axis=1)
    hi = head.max(axis=1)
    idx = np.repeat(np.arange(m) * block + block / 2, 2).astype(float)
    vals = np.empty(2 * m, dtype=x.dtype)
    vals[0::2] = lo
    vals[1::2] = hi
    return idx, vals


def peak_decimate(freqs, values, max_points=20000):
    """Keep the maximum of each block (spectra: peaks must survive)."""
    n = len(values)
    if n <= max_points:
        return freqs, values
    block = int(np.ceil(n / max_points))
    m = n // block
    v = values[:m * block].reshape(m, block)
    arg = v.argmax(axis=1) + np.arange(m) * block
    return freqs[arg], values[arg]


# ------------------------------------------------------------------------------
# output
# ------------------------------------------------------------------------------
def file_slug(title):
    """'FFT (dB) — a.wav — 0.4–0.6 s' -> 'FFT_dB_a.wav_0.4-0.6s' (for file names)."""
    t = title.replace("—", " ").replace("–", "-")
    # drop the audio extension: 'a.wav.png' would look like an audio file
    t = re.sub(r"\.(wav|wave|aiff?|flac|ogg|oga|mp3|m4a|caf|w64)\b", "", t, flags=re.I)
    t = re.sub(r"[^\w.\-]+", "_", t)
    t = re.sub(r"_?-_?", "-", t)
    return re.sub(r"_+", "_", t).strip("_.")[:120] or "mirlab"


def show(layout, title="MIRLAB"):
    # name the saved images after the plot, so Bokeh does not ask for one
    from bokeh.models import SaveTool
    for tool in layout.select({"type": SaveTool}):
        tool.filename = file_slug(title)
    _guard_zoom(layout)
    html = file_html(layout, INLINE, title)
    show_html(_into_head(html, PAGE_STYLE))


def _guard_zoom(layout):
    """Give every axis range a smallest interval (a millionth of its data
    span): many wheel steps otherwise shrink a Bokeh range to zero, it turns
    NaN and the plot disappears. Ranges that already have one are kept."""
    from bokeh.models import GlyphRenderer, Plot, Range1d
    for p in layout.select({"type": Plot}):
        for rng, fields in ((p.x_range, ("x", "left", "right")), (p.y_range, ("y", "bottom", "top"))):
            if getattr(rng, "min_interval", None) is not None:
                continue
            if isinstance(rng, Range1d) and rng.start is not None and rng.end is not None:
                lo, hi = min(rng.start, rng.end), max(rng.start, rng.end)
            else:
                vals = []
                for r in p.renderers:
                    if not isinstance(r, GlyphRenderer):
                        continue
                    for f in fields:
                        name = getattr(r.glyph, f, None)
                        col = r.data_source.data.get(name) if isinstance(name, str) else None
                        if col is not None and len(col):
                            a = np.asarray(col, dtype=float)
                            a = a[np.isfinite(a)]
                            if a.size:
                                vals += [a.min(), a.max()]
                if not vals:
                    continue
                lo, hi = min(vals), max(vals)
            if hi > lo:
                rng.min_interval = (hi - lo) * 1e-6


def _into_head(html, snippet):
    # Insert right after the document's opening <head> tag. Not before the
    # first "</head>": inlined Bokeh JS (3.10+) contains that string itself,
    # and splicing there broke the script and showed the JS as page text.
    m = re.search(r"<head\b[^>]*>", html, re.I)
    return html[:m.end()] + snippet + html[m.end():] if m else snippet + html


def show_html(html):
    html = _into_head(html, SAVE_SCRIPT)
    out = os.environ.get("MIRLAB_OUT")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(html)
        return
    fd, path = tempfile.mkstemp(prefix="mirlab_", suffix=".html")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(html)
    webbrowser.open("file://" + path)


def fail(message):
    """Print an error for the user and exit (the app shows stderr)."""
    print(message, file=sys.stderr)
    sys.exit(1)


def parse_args(usage, params):
    """argv: <audio_file> [param values in PARAMS order]. Returns
    (path, [values]) with the defaults' types; exits with usage on error."""
    if len(sys.argv) < 2:
        fail(usage)
    values = []
    for i, (name, default) in enumerate(params):
        raw = sys.argv[2 + i] if len(sys.argv) > 2 + i else None
        if raw is None:
            values.append(default)
            continue
        try:
            values.append(type(default)(float(raw)) if isinstance(default, int) else type(default)(raw))
        except ValueError:
            fail(f"Error: {name} should be a number ({type(default).__name__})")
    return sys.argv[1], values


# ------------------------------------------------------------------------------
# axes and readouts
# ------------------------------------------------------------------------------
def plain_numbers(*axes):
    """No scientific notation (sample indices are large: 9011554, not 9.01e+6)."""
    from bokeh.models import BasicTickFormatter
    for group in axes:
        for ax in (group if isinstance(group, (list, tuple)) else [group]):
            ax.formatter = BasicTickFormatter(use_scientific=False)


def readout(p, renderers, tooltips, mode="vline"):
    """Values under the mouse pointer: a hover tool on the given renderers
    (mode "vline": the point of the curve nearest to the pointer's x)."""
    from bokeh.models import HoverTool
    if not isinstance(renderers, (list, tuple)):
        renderers = [renderers]
    p.add_tools(HoverTool(renderers=list(renderers), tooltips=tooltips, mode=mode))


def _b64(values):
    import base64
    return base64.b64encode(np.ascontiguousarray(values, dtype="<f4").tobytes()).decode("ascii")


# ------------------------------------------------------------------------------
# full-resolution views: the page redraws from all the data at every zoom
# ------------------------------------------------------------------------------
# Embedded data are capped (the page carries them): above this many values a
# waveform launched by hand keeps only the initial envelope. In the app the
# waveform never embeds: it asks the app's server (/api/peaks) at every zoom.
EMBED_LIMIT = 4_000_000

WAVE_JS = r"""
// Redraw the waveform for the visible range: min/max per pixel column when
// zoomed out, the real samples as a zero-order hold (plus markers) up close.
const st = window.__mirlabWave || (window.__mirlabWave = {data: null, seq: 0, busy: false, again: false});
if (cfg.b64 && !st.data) {
  st.data = cfg.b64.map(b => { const s = atob(b); const u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Float32Array(u.buffer); });
}
if (!cfg.b64 && !cfg.server) return;              // static envelope only
if (!isFinite(xr.start) || !isFinite(xr.end) || xr.end <= xr.start) return;
const W = Math.max(100, Math.round(fig.inner_width || 1000));
const toIdx = x => (x - cfg.ax0) / cfg.axk;
let a = Math.max(0, Math.floor(toIdx(xr.start)) - 1);
let b = Math.min(cfg.n, Math.ceil(toIdx(xr.end)) + 2);
if (b <= a) b = Math.min(cfg.n, a + 1);
const ax = k => cfg.ax0 + k * cfg.axk;

function draw(res) {
  const spp = (b - a) / W;
  res.forEach((r, c) => {
    const x = [], y = [], idx = [], fidx = [], t = [], mx = [], my = [], mi = [], mf = [], mt = [];
    if (r.mode === "samples") {
      for (let j = 0; j < r.vals.length; j++) {
        const k = r.start + j, v = r.vals[j];
        // hold: the value stays until the next sample
        x.push(ax(k), ax(k + 1)); y.push(v, v);
        idx.push(k, k); fidx.push(cfg.off + k, cfg.off + k);
        t.push((cfg.off + k) / cfg.sr, (cfg.off + k) / cfg.sr);
        if (spp <= 0.25) { mx.push(ax(k)); my.push(v); mi.push(k); mf.push(cfg.off + k); mt.push((cfg.off + k) / cfg.sr); }
      }
    } else {
      for (let j = 0; j < r.x.length; j++) {
        const k = r.x[j];
        x.push(ax(k), ax(k)); y.push(r.lo[j], r.hi[j]);
        idx.push(k, k); fidx.push(cfg.off + k, cfg.off + k);
        t.push((cfg.off + k) / cfg.sr, (cfg.off + k) / cfg.sr);
      }
    }
    srcs[c].data = {x, y, idx, fidx, t};
    msrcs[c].data = {x: mx, y: my, idx: mi, fidx: mf, t: mt};
  });
}

function local() {
  const spp = (b - a) / W;
  return st.data.map(d => {
    if (spp <= 4) return {mode: "samples", start: a, vals: d.subarray(a, b)};
    const x = [], lo = [], hi = [];
    for (let j = 0; j < W; j++) {
      const i0 = a + Math.floor(j * (b - a) / W), i1 = Math.max(i0 + 1, a + Math.floor((j + 1) * (b - a) / W));
      let mn = Infinity, mxv = -Infinity;
      for (let i = i0; i < i1; i++) { const v = d[i]; if (v < mn) mn = v; if (v > mxv) mxv = v; }
      x.push(i0); lo.push(mn); hi.push(mxv);
    }
    return {mode: "minmax", x, lo, hi};
  });
}

if (st.data) { draw(local()); return; }

// in the app: ask the server, latest request wins
if (st.busy) { st.again = true; return; }
st.busy = true;
const seq = ++st.seq;
fetch(`/api/peaks?start=${cfg.off + a}&end=${cfg.off + b}&width=${W}&gen=${cfg.gen}`)
  .then(r => r.ok ? r.json() : r.text().then(m => { throw new Error(m); }))
  .then(j => {
    if (seq !== st.seq) return;
    if (j.mode === "samples")
      draw(j.channels.slice(0, srcs.length).map(v => ({mode: "samples", start: j.start - cfg.off, vals: v})));
    else
      draw(j.min.slice(0, srcs.length).map((lo, c) => ({mode: "minmax", x: j.x.map(v => v - cfg.off), lo, hi: j.max[c]})));
  })
  .catch(e => { msg.text = '<div style="font:12px Menlo,monospace;color:#555">Detail not available: ' +
                 String(e.message || e) + '</div>'; })
  .finally(() => { st.busy = false; if (st.again) { st.again = false; xr.change.emit(); } });
"""

SPECTRUM_JS = r"""
// Redraw a spectrum for the visible frequency range: the maximum of each
// pixel column when zoomed out (peaks survive), every bin up close.
const key = "__mirlabSpec" + cfg.id;
if (!window[key]) { const s = atob(cfg.b64); const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); window[key] = new Float32Array(u.buffer); }
const d = window[key], n = d.length;
if (!isFinite(xr.start) || !isFinite(xr.end) || xr.end <= xr.start) return;
const W = Math.max(100, Math.round(fig.inner_width || 1000));
let a = Math.max(0, Math.floor(xr.start / cfg.df) - 1), b = Math.min(n, Math.ceil(xr.end / cfg.df) + 2);
if (b <= a) b = Math.min(n, a + 1);
const x = [], y = [];
if ((b - a) / W <= 1) {
  for (let k = a; k < b; k++) { x.push(k * cfg.df); y.push(d[k]); }
} else {
  for (let j = 0; j < W; j++) {
    const i0 = a + Math.floor(j * (b - a) / W), i1 = Math.max(i0 + 1, a + Math.floor((j + 1) * (b - a) / W));
    let best = i0;
    for (let i = i0 + 1; i < i1; i++) if (d[i] > d[best]) best = i;
    x.push(best * cfg.df); y.push(d[best]);
  }
}
src.data = {x, y};
"""


def wave_view(p_list, channels, sr, ax0, axk, msg):
    """Full-resolution waveform on figures sharing one x range.

    channels: list of 1-D arrays (the chunk); axis value of chunk sample k is
    ax0 + k * axk. Returns [(line renderer, marker renderer)] per figure."""
    from bokeh.events import DocumentReady
    from bokeh.models import ColumnDataSource, CustomJS
    off = offset_samples()
    n = len(channels[0])
    gen = os.environ.get("MIRLAB_GEN")
    server = gen is not None
    embed = (not server) and n * len(channels) <= EMBED_LIMIT
    srcs, msrcs, out = [], [], []
    for p, y in zip(p_list, channels):
        idx, vals = minmax_envelope(y)       # initial view, replaced by the script
        src = ColumnDataSource(dict(x=ax0 + idx * axk, y=vals, idx=idx, fidx=idx + off, t=(idx + off) / sr))
        msrc = ColumnDataSource(dict(x=[], y=[], idx=[], fidx=[], t=[]))
        line = p.line("x", "y", source=src, line_color="black", line_width=0.8)
        dots = p.scatter("x", "y", source=msrc, size=4, color="black")
        srcs.append(src)
        msrcs.append(msrc)
        out.append((line, dots))
    # zoom stops at a few samples on screen, panning stays on the chunk (an
    # unbounded wheel zoom collapsed the range to NaN)
    xr = p_list[0].x_range
    xr.min_interval = 8 * axk
    xr.bounds = (ax0 - 0.02 * n * axk, ax0 + 1.02 * n * axk)
    cfg = dict(n=n, sr=sr, off=off, ax0=ax0, axk=axk, gen=gen or "", server=server,
               b64=[_b64(c) for c in channels] if embed else None)
    cb = CustomJS(args=dict(xr=p_list[0].x_range, fig=p_list[0], srcs=srcs, msrcs=msrcs, cfg=cfg, msg=msg),
                  code=WAVE_JS)
    p_list[0].x_range.js_on_change("start", cb)
    p_list[0].x_range.js_on_change("end", cb)
    p_list[0].js_on_event(DocumentReady, cb)
    if not server and not embed:
        msg.text = ('<div style="font:12px Menlo,monospace;color:#555">Too many samples to embed in this page: '
                    'zoom shows the envelope only. In the MIRLAB app the zoom reaches every sample.</div>')
    return out


def spectrum_view(p, values, df, line_width=1):
    """Full-resolution spectrum line: values[k] at frequency k * df."""
    from bokeh.events import DocumentReady
    from bokeh.models import ColumnDataSource, CustomJS
    values = np.asarray(values, dtype=np.float32)
    f, s = peak_decimate(np.arange(len(values)) * df, values)   # initial view
    src = ColumnDataSource(dict(x=f, y=s))
    r = p.line("x", "y", source=src, line_color="black", line_width=line_width)
    p.x_range.min_interval = 8 * df
    p.x_range.bounds = (-0.02 * len(values) * df, 1.02 * len(values) * df)
    cfg = dict(df=float(df), b64=_b64(values), id=secrets_token())
    cb = CustomJS(args=dict(xr=p.x_range, fig=p, src=src, cfg=cfg), code=SPECTRUM_JS)
    p.x_range.js_on_change("start", cb)
    p.x_range.js_on_change("end", cb)
    p.js_on_event(DocumentReady, cb)
    return r


def secrets_token():
    import secrets
    return secrets.token_hex(4)
