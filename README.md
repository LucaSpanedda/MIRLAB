<p align="center"><img src="docs/logo.png" width="200" alt="MIRLAB logo"></p>

# MIRLAB

**MIRLAB** is a minimal audio analysis toolkit for inspecting audio files
(WAV, AIFF, FLAC, Ogg, MP3, ...). It runs as a small desktop app: drop a
file, look at its waveform and file information, select a chunk with the
mouse and run any analysis on it. Each plot opens in its own window.

Works on macOS, Linux and Windows. Black on white, nothing else.

---

## Requirements

- Python **3.9+**

```bash
pip install -r requirements.txt
```

or, to also get a `mirlab` command that works from any folder:

```bash
pip install -e .      # from the project root; -e keeps it linked to this folder,
                      # so analyses added to mirlab/analysis/ are found
mirlab                # same as python3 -m mirlab (same options)
```

To get exactly the library versions MIRLAB was last tested with
(Python 3.12), install from the lock file in a fresh virtual environment:

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
.venv/bin/pip install -e .
```

`macos/make_app.sh` builds an app that uses this `.venv` when present.

`pywebview` gives the app its own window. Without it MIRLAB opens in the
default browser instead. On Linux pywebview needs a GUI backend: either
`pip install pywebview[qt]` or the GTK packages of your distribution
(e.g. `sudo apt install python3-gi gir1.2-webkit2-4.1`).

---

## Usage

From the project root:

```bash
python3 -m mirlab              # app window
python3 -m mirlab --browser    # in the default browser
python3 -m mirlab --mute       # playback disabled
```

(On Windows use `python` if `python3` is not found.)

1. Drop an audio file on the window, or click to choose one.
2. The waveform appears, with the file information listed below it.
3. Drag on the waveform to select a chunk (drag its edges to adjust it).
   With no selection, analyses run on the whole file.
4. Click an analysis in the left column: it runs on the selection and the
   plot opens in a new window. Edit the parameters and press **Run** to run
   it again.

| Action | |
|---|---|
| drag on the waveform | select a chunk |
| drag an edge of the selection | adjust it |
| click on the waveform / Esc | clear the selection |
| double-click | select the whole file |
| wheel, trackpad pinch, + / - | zoom (down to single samples) |
| horizontal scroll, shift + wheel | move |
| bottom strip | the whole file: click or drag to move the view |
| Space | play / stop the selection |
| Z / F | zoom to the selection / show the whole file |

Closing the main window closes the plot windows and stops the server.
In browser mode the server stops a few seconds after the page is closed.

A file chosen with the file dialog is read in place (only read, never
modified). A dropped file is copied to a temporary folder, deleted when the
app closes. The server only listens on `127.0.0.1`.

### macOS app

```bash
./macos/make_app.sh
```

builds `MIRLAB.app` in the project folder (it starts `python3 -m mirlab`
from this folder, with `.venv/bin/python` if present). Move it wherever
you like, e.g. the Dock.

### Terminal menu

```bash
python3 main.py
```

The text menu of MIRLAB 1: pick a file and an analysis, the plot opens in
the browser.

---

## Analyses

| Category | Analysis | Parameters |
|---|---|---|
| File Info | Audio Info: format, encoding, bit depth, sample rate, duration, peak / RMS / crest factor / DC offset / clipped samples per channel | |
| Levels & Dynamics | RMS (dBFS) over time | `hop_ms` |
| | Silence & Clipping Timeline: silent = every channel silent, clipped = any channel clipped | `hop_ms` (0 = auto), `silence_db`, `clip_threshold`, `channel` |
| Spectral | FFT (linear), FFT (dB), FFT + LPC envelope (dB) | `frame_length` (0 = the whole selection), `lpc_order` |
| | Spectrogram | `hop_length`, `n_fft` |
| | Spectral Centroid & Spread | `hop_ms` |
| | Spectral Centroid Recurrence Plot | `hop_ms` |
| Time Domain | Waveform (scope): min/max per pixel zoomed out, every sample (zero-order hold, dots on the samples) zoomed in | `x_in_samples` (0 = seconds in the file, 1 = samples from 0 in the chunk) |
| | Sample Zoom: the same view, opened on a range of samples | `first_sample`, `last_sample` (from 0 at the selection start; 0 = 20000 samples) |
| | Zero-Crossing Rate (Hz) | `frame_duration` |
| Dynamical Systems | Phase Portrait: Takens delay embedding of one channel, or channels as axes (x, y, z of a Faust system); τ chosen automatically (first minimum of the mutual information), dimension checked with false nearest neighbours; τ adjustable live, 2D / 3D | `tau` (0 = automatic) |
| | Spectral Space: loudness / brightness / noisiness in 3D (after the *Machine Milieu* booklet, replaces the MIRLAB 1 Spectral Phase Space); every frame (texture) and the averaged path (form) in the same space; speed, recurrence, share of the space visited; fixed scale, comparable across files | `frame_ms`, `hop_ms`, `smooth_s` (-1 = auto, 0 = frames only), `gate_db` |
| | Spectral Space PCA: same view on the three directions along which the selection varies most (18 descriptors), with what each axis is made of and how much of the variation the view holds | same |
| Stereo | Stereo Correlation (L/R) | `hop_ms`, `frame_ms` |

The time axes of every plot show the position in the original file, also
when the analysis ran on a chunk; sample axes count from 0 in the chunk.
Moving the mouse over a plot shows the values under the pointer (sample
index in the chunk and in the file, time, value, Hz, dB...).

Waveform, Sample Zoom and the FFTs redraw from the full data at every zoom:
the zoom reaches single samples and single FFT bins. In the app the waveform
asks the samples of the visible range to MIRLAB itself, so there is no size
limit; an analysis launched by hand embeds at most 4 million samples.

The analyses of one signal (FFTs, spectrogram, RMS, centroid, recurrence,
ZCR) have a `channel` parameter: 0 = the mix of all channels (as in MIRLAB 1),
1, 2, ... = that channel alone. A mix can hide what happens in one channel.

FFTs of very long selections (over 2^20 samples, e.g. 22 s at 48 kHz) show
the average spectrum of 2^18-sample windows (Welch) instead of one huge FFT.

---

## Adding an analysis

Add a `.py` file to `mirlab/analysis/` (files starting with `_` are
ignored). It appears in the app and in the terminal menu automatically.

```python
NAME = "My analysis"                         # label in the menus
CATEGORY = "Spectral"                        # menu group
PARAMS = [("frame_length", 2048), ("k", 0.5)]  # (name, default): int or float

if __name__ == "__main__":
    from mirlab import webplot
    filename, (frame_length, k) = webplot.parse_args("Usage: ...", PARAMS)
    ...                                      # compute, build a Bokeh layout
    webplot.show(layout, title="My analysis")
```

It is run as `python3 -m mirlab.analysis.my_analysis <audio_file> [params...]`.
The app passes a temporary file holding only the selected chunk (same sample
rate and encoding as the original); `webplot.offset_seconds(sr)` gives the
chunk's position in the original file. `webplot.new_figure()` gives a figure
in the MIRLAB style. `NAME`, `CATEGORY` and `PARAMS` are read without
importing the module, so they must be plain literals.

---

## Folder structure

```
MIRLAB/
├── main.py                 terminal menu
├── requirements.txt
├── macos/make_app.sh       builds MIRLAB.app
└── mirlab/
    ├── __main__.py         python3 -m mirlab
    ├── app.py              window (pywebview) or browser, start / stop
    ├── server.py           local server: file, waveform, chunks, runs
    ├── registry.py         finds the analyses and their parameters
    ├── webplot.py          plot style and output shared by the analyses
    ├── ui/index.html       the app page
    └── analysis/           one file per analysis
```

---

## License

GNU GENERAL PUBLIC LICENSE
Version 3, 29 June 2007
Copyright (C) 2025 Luca Spanedda

---

## Contributing

Pull requests and forks are welcome.
Open an issue for suggestions or bugs.

The logo is the Spectral Space (loudness / brightness / noisiness) of the
first minute of an excerpt of *In/Finite*, as MIRLAB draws it.
