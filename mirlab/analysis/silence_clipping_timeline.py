#!/usr/bin/env python3

import numpy as np
import librosa

NAME = "Silence & Clipping Timeline"
CATEGORY = "Levels & Dynamics"
# hop_ms 0 = auto (scaled to the duration, about TARGET_WINDOWS windows)
# channel 0 = every channel: silent = all channels silent, clipped = any
# channel clipped (a mix would hide a clipped channel); k = channel k only
PARAMS = [("hop_ms", 0.0), ("silence_db", -60.0), ("clip_threshold", 0.99), ("channel", 0)]

# target window count when hop_ms is left on auto: short files get a
# fine hop, long files get a coarse one
TARGET_WINDOWS = 200


# flags, per window, whether the block is digital silence or contains a
# clipped sample
def compute(filename, hop_ms=None, silence_db=-60.0, clip_threshold=0.99, channel=0):
    y, sr = librosa.load(filename, sr=None, mono=False)
    y = np.atleast_2d(y)                     # (channels, samples)
    if channel > 0:
        if channel > y.shape[0]:
            raise ValueError(f"channel {channel}: the file has {y.shape[0]} channel(s)")
        y = y[channel - 1:channel]
    duration = y.shape[1] / sr

    if not hop_ms:
        hop_ms = max(5.0, min(200.0, (duration * 1000) / TARGET_WINDOWS))
    hop_length = max(1, int(sr * hop_ms / 1000))

    # the last window may be shorter: it is analysed too (a clip in the last
    # milliseconds must not be missed)
    n_frames = max(1, -(-y.shape[1] // hop_length))
    silent = np.zeros(n_frames, dtype=bool)
    clipped = np.zeros(n_frames, dtype=bool)

    for i in range(n_frames):
        seg = y[:, i * hop_length:(i + 1) * hop_length]
        rms = np.sqrt(np.mean(np.square(seg, dtype=np.float64), axis=1))   # per channel
        loudest = rms.max()
        db = 20 * np.log10(loudest) if loudest > 0 else -np.inf
        silent[i] = db < silence_db
        clipped[i] = np.any(np.abs(seg) >= clip_threshold)

    edges = np.minimum(np.arange(n_frames + 1) * hop_length, y.shape[1]) / sr
    return edges, silent, clipped, hop_ms, duration, sr, y.shape[1]


if __name__ == "__main__":
    from bokeh.layouts import column
    from bokeh.models import FixedTicker
    from mirlab import audio, webplot

    filename, (hop_ms, silence_db, clip_threshold, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.silence_clipping_timeline <audio_file> "
        "[hop_ms] [silence_db] [clip_threshold] [channel] (0 = every channel)", PARAMS)
    try:
        edges, silent, clipped, hop_ms, duration, sr, n = compute(
            filename, hop_ms, silence_db, clip_threshold, channel)
    except ValueError as e:
        webplot.fail(f"Error: {e}")
    edges = edges + webplot.offset_seconds(sr)
    n_frames = len(silent)

    title = webplot.title_for(NAME, filename, sr, n)
    label = audio.channel_label(filename, channel)
    if label:
        title += " — " + (label if channel > 0 else label.replace("mix of", "every channel of"))
    p = webplot.new_figure(height=200, y_range=(0, 2), x_axis_label="Time (s)",
                           tools="pan,xwheel_zoom,box_zoom,reset,save")
    from bokeh.models import ColumnDataSource
    cells = []
    for row, flags, what in ((0, silent, "silent"), (1, clipped, "clipped")):
        colors = np.where(flags, "black", "white")
        src = ColumnDataSource(dict(left=edges[:-1], right=edges[1:], bottom=np.full(n_frames, row),
                                    top=np.full(n_frames, row + 1), color=list(colors),
                                    state=[what if f else "not " + what for f in flags]))
        # bordered cells, visible even when there are only a handful of windows
        cells.append(p.quad(left="left", right="right", bottom="bottom", top="top", source=src,
                            fill_color="color", line_color="#d9d9d9", line_width=0.4))
    webplot.readout(p, cells, [("window", "@left{0.000}–@right{0.000} s"), ("", "@state")], mode="mouse")
    p.yaxis.ticker = FixedTicker(ticks=[0.5, 1.5])
    p.yaxis.major_label_overrides = {0.5: "Silent", 1.5: "Clipped"}
    stats = (f"Window size: {hop_ms:.1f} ms -> {n_frames} windows over {duration:.2f} s.  "
             f"Silent windows: {silent.sum()}/{n_frames} ({100 * silent.mean():.1f}%) "
             f"[below {silence_db:.0f} dBFS" + (" in every channel" if channel <= 0 else "") + "].  "
             f"Clipped windows: {clipped.sum()}/{n_frames} ({100 * clipped.mean():.1f}%) "
             f"[|sample| >= {clip_threshold}" + (" in any channel" if channel <= 0 else "") + "].")
    webplot.show(column(webplot.heading(title), p, webplot.note(stats)), title=title)
