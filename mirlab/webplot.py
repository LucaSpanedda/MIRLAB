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
    html = file_html(layout, INLINE, title)
    show_html(_into_head(html, PAGE_STYLE))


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
