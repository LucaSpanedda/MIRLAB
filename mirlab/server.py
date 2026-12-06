"""MIRLAB local server: loads one audio file, serves the waveform and runs
the analyses on a selected chunk.

Only listens on 127.0.0.1. Standard library only (plus numpy/soundfile
already needed by the analyses).

API
  GET  /                          the page (mirlab/ui/index.html)
  GET  /api/analyses              list of analyses (registry.discover)
  GET  /api/current               the file already loaded (or null)
  POST /api/load?name=...         body = file bytes; returns info rows and shape
  GET  /api/peaks?start&end&width[&gen]
                                  waveform for a range: min/max per pixel, or
                                  raw samples when zoomed in close; with gen,
                                  only if that file is still the loaded one
                                  (analysis pages ask for their own file)
  GET  /api/audio                 the original file (for playback)
  POST /api/run?analysis&start&end&args
                                  writes the chunk, runs the analysis as a
                                  subprocess, returns {id} of the plot page
  GET  /plot/<id>                 a plot page
  POST /api/bye                   page closed (browser mode: stop when idle)
"""
import json
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import soundfile as sf

from mirlab import registry
from mirlab.analysis import audio_info

UI_FILE = registry.PACKAGE_DIR / "ui" / "index.html"
TIMEOUT_S = 600
MAX_PLOTS = 40            # plot pages kept in memory (oldest dropped first)
MIN_BLOCK_LEVEL = 4       # smallest precomputed min/max block: 2**4 samples

# subtypes a chunk can be written back with, unchanged, in a WAV file
WAV_SUBTYPES = {"PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE"}


class Session:
    """The one loaded file (the app analyses one file at a time)."""

    def __init__(self, workdir):
        self.workdir = Path(workdir)
        self.lock = threading.Lock()
        self.path = None          # file on disk (copy of the dropped file)
        self.name = None          # original file name
        self.data = None          # float32 (frames, channels)
        self.sr = None
        self.info = None          # soundfile info, None if decoded with librosa
        self.levels = []          # [(block, min (ch, m), max (ch, m))]
        self.owned = False        # True when self.path is our temporary copy
        self.current = None       # the last load result (for a page reload)
        self.gen = 0              # increases with every file loaded

    def load(self, name, payload):
        """Load from bytes (drag and drop): kept as a temporary copy."""
        safe = re.sub(r"[^\w.\- ]", "_", Path(name).name) or "audio"
        folder = self.workdir / secrets.token_hex(4)
        folder.mkdir()
        path = folder / safe
        path.write_bytes(payload)
        try:
            return self._open(path, name, owned=True)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise

    def load_path(self, path):
        """Load a file in place (file dialog): only read, never copied or written."""
        path = Path(path)
        return self._open(path, path.name, owned=False)

    def _open(self, path, name, owned):
        data, sr, info = audio_info.read(str(path))
        if data.shape[0] == 0:
            raise ValueError("the file contains no audio samples")
        rows = audio_info.gather(str(path), name, data, sr, info)
        levels = build_levels(data)
        with self.lock:
            old, old_owned = self.path, self.owned
            self.path, self.name, self.data, self.sr, self.info = path, name, data, sr, info
            self.levels, self.owned = levels, owned
            self.gen += 1
        if old is not None and old_owned and old != path:
            shutil.rmtree(old.parent, ignore_errors=True)
        self.current = {"name": name, "sr": sr, "frames": int(data.shape[0]),
                        "channels": int(data.shape[1]), "rows": rows}
        return self.current

    def peaks(self, start, end, width):
        """Waveform of [start, end) for a view `width` pixels wide."""
        with self.lock:
            data, levels = self.data, self.levels
        if data is None:
            raise ValueError("no file loaded")
        n = data.shape[0]
        start = max(0, min(int(start), n))
        end = max(start + 1, min(int(end), n))
        width = max(1, min(int(width), 8000))
        span = end - start
        spp = span / width  # samples per pixel
        if spp <= 4:
            # close zoom: the real samples (drawn as a zero-order hold)
            seg = data[start:end].T
            return {"mode": "samples", "start": start,
                    "channels": [np.round(c, 7).tolist() for c in seg]}
        # pick the coarsest precomputed level whose block still fits in a pixel
        block, mins, maxs = 1, None, None
        for b, lo, hi in levels:
            if b <= spp:
                block, mins, maxs = b, lo, hi
        if mins is None:
            src_lo = src_hi = data[start:end].T
            base = start
            block = 1
        else:
            i0, i1 = start // block, max(start // block + 1, -(-end // block))
            src_lo, src_hi = mins[:, i0:i1], maxs[:, i0:i1]
            base = i0 * block
        # reduce to `width` columns
        m = src_lo.shape[1]
        edges = np.linspace(0, m, width + 1).astype(int)
        edges = np.unique(np.clip(edges, 0, m - 1))
        lo = np.minimum.reduceat(src_lo, edges, axis=1)
        hi = np.maximum.reduceat(src_hi, edges, axis=1)
        x = (base + edges * block).tolist()
        return {"mode": "minmax", "x": x, "block": block,
                "min": [np.round(c, 6).tolist() for c in lo],
                "max": [np.round(c, 6).tolist() for c in hi]}

    def write_chunk(self, start, end, folder):
        """Write samples [start, end) to a file in `folder`, keeping the
        original sample rate and, when possible, the original encoding.
        The whole file is passed as is."""
        with self.lock:
            path, data, sr, info = self.path, self.data, self.sr, self.info
        n = data.shape[0]
        if start <= 0 and end >= n:
            return path, False
        out = Path(folder) / "selection.wav"
        if info is not None:
            # re-read the chunk from the file in double precision: exact for
            # every PCM depth, and the original subtype is kept
            chunk, _ = sf.read(str(path), start=start, stop=end, dtype="float64", always_2d=True)
            subtype = info.subtype if info.subtype in WAV_SUBTYPES else "FLOAT"
        else:
            chunk = data[start:end]
            subtype = "FLOAT"
        sf.write(str(out), chunk, sr, subtype=subtype, format="WAV")
        return out, True


def build_levels(data):
    """Min/max pyramid: blocks of 2**k samples, down to a few thousand blocks."""
    levels = []
    x = data.T  # (channels, frames)
    block = 2 ** MIN_BLOCK_LEVEL
    m = x.shape[1] // block
    if m < 2:
        return levels
    lo = x[:, :m * block].reshape(x.shape[0], m, block).min(axis=2)
    hi = x[:, :m * block].reshape(x.shape[0], m, block).max(axis=2)
    levels.append((block, lo, hi))
    while lo.shape[1] >= 4000:
        m = lo.shape[1] // 2
        lo = np.minimum(lo[:, 0:2 * m:2], lo[:, 1:2 * m:2])
        hi = np.maximum(hi[:, 0:2 * m:2], hi[:, 1:2 * m:2])
        block *= 2
        levels.append((block, lo, hi))
    return levels


class App:
    """Server state: session, plot pages, activity (for the idle exit)."""

    def __init__(self):
        self.workdir = Path(tempfile.mkdtemp(prefix="mirlab_"))
        self.session = Session(self.workdir)
        self.plots = OrderedDict()
        self.plots_lock = threading.Lock()
        self.last_request = time.time()
        self.bye_at = None
        self.httpd = None

    # --------------------------------------------------------------------------
    def run_analysis(self, analysis_id, raw_args, start, end):
        analyses = {a["id"]: a for a in registry.discover()}
        if analysis_id not in analyses:
            return 404, "unknown analysis"
        if self.session.path is None:
            return 400, "drop an audio file first"
        try:
            args = registry.cast_args(analyses[analysis_id], raw_args)
        except ValueError as e:
            return 400, f"invalid parameter: {e}"

        n = self.session.data.shape[0]
        start = max(0, min(int(start), n - 1))
        end = n if end is None else max(start + 1, min(int(end), n))
        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            audio, is_chunk = self.session.write_chunk(start, end, tmp)
            out = Path(tmp) / "plot.html"
            env = dict(os.environ,
                       MIRLAB_OUT=str(out),
                       MIRLAB_FILENAME=self.session.name,
                       MIRLAB_SR=str(self.session.sr),
                       MIRLAB_GEN=str(self.session.gen),
                       PYTHONPATH=str(registry.ROOT_DIR) + os.pathsep + os.environ.get("PYTHONPATH", ""))
            if is_chunk:
                env["MIRLAB_OFFSET_SAMPLES"] = str(start)
            else:
                env.pop("MIRLAB_OFFSET_SAMPLES", None)
            try:
                r = subprocess.run([sys.executable, "-m", f"mirlab.analysis.{analysis_id}", str(audio), *args],
                                   cwd=str(registry.ROOT_DIR), env=env, capture_output=True, text=True,
                                   timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired:
                return 500, f"timeout after {TIMEOUT_S} s"
            if r.returncode != 0 or not out.exists():
                msg = clean_stderr(r.stderr) or r.stdout.strip() or "the analysis did not produce a plot"
                return 500, msg
            html = out.read_text(encoding="utf-8")
        token = secrets.token_urlsafe(8)
        with self.plots_lock:
            self.plots[token] = html
            while len(self.plots) > MAX_PLOTS:
                self.plots.popitem(last=False)
        return 200, token

    def cleanup(self):
        shutil.rmtree(self.workdir, ignore_errors=True)


def clean_stderr(text):
    """Keep the useful part of a traceback: its last line, or a plain message."""
    lines = [l for l in text.strip().splitlines()
             if l.strip() and "Warning" not in l and not l.startswith("  warnings.warn")]
    if not lines:
        return ""
    if any(l.startswith("Traceback") for l in lines):
        return lines[-1]
    return "\n".join(lines[-6:])


def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, ctype, body, extra=None):
            data = body.encode("utf-8") if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(code, "application/json", json.dumps(obj))

        def do_GET(self):
            app.last_request = time.time()
            app.bye_at = None
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if url.path == "/":
                self._send(200, "text/html; charset=utf-8", UI_FILE.read_text(encoding="utf-8"))
            elif url.path == "/api/analyses":
                self._json(registry.discover())
            elif url.path == "/api/current":
                self._json(app.session.current)
            elif url.path == "/api/peaks":
                try:
                    if "gen" in q and int(q["gen"][0]) != app.session.gen:
                        return self._send(409, "text/plain; charset=utf-8",
                                          "another file is now loaded in MIRLAB: run the analysis again.")
                    self._json(app.session.peaks(int(q["start"][0]), int(q["end"][0]), int(q["width"][0])))
                except (KeyError, ValueError) as e:
                    self._send(400, "text/plain; charset=utf-8", str(e))
            elif url.path == "/api/audio":
                path = app.session.path
                if path is None:
                    return self._send(404, "text/plain", "no file")
                ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                self._send(200, ctype, path.read_bytes())
            elif url.path.startswith("/plot/"):
                with app.plots_lock:
                    html = app.plots.get(url.path[len("/plot/"):])
                if html is None:
                    self._send(404, "text/plain; charset=utf-8",
                               "This plot is no longer available: run the analysis again.")
                else:
                    self._send(200, "text/html; charset=utf-8", html)
            else:
                self._send(404, "text/plain", "not found")

        def do_POST(self):
            app.last_request = time.time()
            url = urlparse(self.path)
            q = parse_qs(url.query)
            body = self.rfile.read(int(self.headers.get("Content-Length", 0) or 0))
            if url.path == "/api/bye":
                app.bye_at = time.time()
                return self._send(204, "text/plain", b"")
            app.bye_at = None
            if url.path == "/api/load":
                name = q.get("name", ["audio"])[0]
                try:
                    self._json(app.session.load(name, body))
                except Exception as e:
                    self._send(400, "text/plain; charset=utf-8",
                               f"Could not read this file as audio ({type(e).__name__}: {e})")
            elif url.path == "/api/run":
                raw_args = q.get("args", [""])[0].split(",") if q.get("args", [""])[0] else []
                start = int(q.get("start", ["0"])[0] or 0)
                end_raw = q.get("end", [""])[0]
                end = int(end_raw) if end_raw else None
                code, out = app.run_analysis(q.get("analysis", [""])[0], raw_args, start, end)
                if code == 200:
                    self._json({"id": out})
                else:
                    self._send(code, "text/plain; charset=utf-8", out)
            else:
                self._send(404, "text/plain", "not found")

        def log_message(self, *a):  # silence the per-request log
            pass

    return Handler


def start_server(app, port=0):
    """Start the HTTP server in a background thread; returns its URL."""
    httpd = ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
    httpd.daemon_threads = True
    app.httpd = httpd
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{httpd.server_address[1]}"
