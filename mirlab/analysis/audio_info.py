#!/usr/bin/env python3

import os
import numpy as np
import soundfile as sf
import librosa

NAME = "Audio Info"
CATEGORY = "File Info"
PARAMS = []

# libsndfile subtype -> bit depth (anything else: compressed / not applicable)
BIT_DEPTH = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
             "FLOAT": 32, "DOUBLE": 64, "ULAW": 8, "ALAW": 8}

# samples with |x| at or above this value are counted as clipped
CLIP_THRESHOLD = 0.99999


def format_duration(frames, sr):
    # duration as hours / minutes / seconds / milliseconds
    total_ms = round(frames * 1000 / sr)
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h} h {m} min {s} s {ms} ms    ({h:02d}:{m:02d}:{s:02d}.{ms:03d})"


def dbfs(x):
    return f"{20 * np.log10(x):.2f} dBFS" if x > 0 else "-inf dBFS"


def read(filename):
    """Read the whole file as float32 (frames, channels). Returns
    (data, sr, info) where info is the soundfile info or None when the
    file had to be decoded with librosa (e.g. m4a / aac)."""
    try:
        info = sf.info(filename)
        data, sr = sf.read(filename, dtype="float32", always_2d=True)
    except Exception:
        info = None
        y, sr = librosa.load(filename, sr=None, mono=False)
        data = np.atleast_2d(y).T.astype(np.float32, copy=False)
    return data, sr, info


def gather(filename, shown_name=None, data=None, sr=None, info=None, file_rows=True):
    """Rows (property, value) describing the file and its levels.
    data/sr/info can be passed when the caller has already read the file.
    file_rows=False leaves out size and bitrate (meaningless for a chunk)."""
    shown_name = shown_name or os.path.basename(filename)
    if data is None:
        data, sr, info = read(filename)
    frames, channels = data.shape
    if frames == 0:
        raise ValueError("the file contains no audio samples")
    seconds = frames / sr
    depth = BIT_DEPTH.get(info.subtype) if info else None
    size = os.path.getsize(filename)

    rows = [("File name", shown_name)]
    if file_rows:
        rows.append(("File size", f"{size:,} bytes  ({size / 1024**2:.2f} MiB)"))
    rows += [
        ("Container format", info.format_info if info else "n/a (decoded with librosa)"),
        ("Encoding", f"{info.subtype}  ({info.subtype_info})" if info else "n/a"),
        ("Bit depth", f"{depth} bit" if depth else "n/a (compressed or unknown)"),
        ("Sample rate", f"{sr} Hz"),
        ("Nyquist frequency", f"{sr / 2:g} Hz"),
        ("Channels", str(channels)),
        ("Samples per channel", f"{frames:,}"),
        ("Total samples", f"{frames * channels:,}"),
        ("Duration", format_duration(frames, sr)),
        ("Duration (seconds)", f"{seconds:.6f} s"),
    ]
    if file_rows:
        rows.append(("Average bitrate (file)", f"{size * 8 / seconds / 1000:.1f} kbit/s"))
    if info and info.endian in ("LITTLE", "BIG"):
        rows.insert(rows.index(next(r for r in rows if r[0] == "Bit depth")) + 1,
                    ("Byte order", info.endian.lower() + "-endian"))
    if depth:
        rows.append(("Uncompressed data rate", f"{sr * depth * channels / 1000:.1f} kbit/s"))

    for c in range(channels):
        x = data[:, c]
        peak = float(np.max(np.abs(x)))
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        dc = float(np.mean(x, dtype=np.float64))
        clipped = int(np.count_nonzero(np.abs(x) >= CLIP_THRESHOLD))
        crest = f"{20 * np.log10(peak / rms):.2f} dB" if peak > 0 and rms > 0 else "n/a"
        tag = f", ch {c + 1}" if channels > 1 else ""
        rows += [
            (f"Peak level{tag}", dbfs(peak)),
            (f"RMS level{tag}", dbfs(rms)),
            (f"Crest factor{tag}", crest),
            (f"DC offset{tag}", f"{dc:.3e}"),
            (f"Clipped samples{tag}", f"{clipped:,}"),
        ]
    return rows


# ==============================================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    from bokeh.models import Button, ColumnDataSource, CustomJS, DataTable, TableColumn
    from bokeh.layouts import column
    from mirlab import webplot

    filename, _ = webplot.parse_args("Usage: python3 -m mirlab.analysis.audio_info <audio_file>", PARAMS)
    is_chunk = "MIRLAB_OFFSET_SAMPLES" in os.environ
    try:
        data, sr, info = read(filename)
        rows = gather(filename, webplot.source_name(filename), data, sr, info, file_rows=not is_chunk)
    except Exception as e:
        webplot.fail(f"Error: could not read this file as audio ({type(e).__name__}: {e})")

    table = DataTable(
        source=ColumnDataSource(dict(prop=[r[0] for r in rows], value=[r[1] for r in rows])),
        columns=[TableColumn(field="prop", title="Property", width=260),
                 TableColumn(field="value", title="Value", width=620)],
        width=900, height=26 * len(rows) + 30, row_height=26,
        index_position=None, editable=False)
    title = webplot.title_for(NAME, filename, sr, data.shape[0])
    width = max(len(k) for k, _ in rows)
    text = title + "\n\n" + "\n".join(f"{k.ljust(width)} : {v}" for k, v in rows) + "\n"
    save = Button(label="save as text", width=120, button_type="default")
    save.js_on_click(CustomJS(args=dict(text=text, name=webplot.file_slug(title) + ".txt"),
                              code="window.mirlabSave(new Blob([text], {type: 'text/plain'}), name);"))
    webplot.show(column(webplot.heading(title, 900), table, save), title=title)
