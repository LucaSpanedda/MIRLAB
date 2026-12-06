#!/usr/bin/env python3

import numpy as np
import librosa

NAME = "Stereo Correlation (L/R)"
CATEGORY = "Stereo"
PARAMS = [("hop_ms", 100), ("frame_ms", 200)]


# per-frame Pearson correlation between L and R: +1 mono-compatible, 0
# uncorrelated, -1 out of phase (risky for mono fold-down)
def compute(filename, hop_ms=100, frame_ms=200):
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1 or y.shape[0] < 2:
        return None, None, sr, (len(y) if y.ndim == 1 else y.shape[1])

    L, R = y[0], y[1]
    hop_length = max(1, int(sr * hop_ms / 1000))
    frame_length = max(1, int(sr * frame_ms / 1000))

    n_frames = 1 + max(0, (len(L) - frame_length) // hop_length)
    corr = np.zeros(n_frames)

    for i in range(n_frames):
        s = i * hop_length
        l_seg = L[s:s + frame_length]
        r_seg = R[s:s + frame_length]
        if l_seg.std() < 1e-9 or r_seg.std() < 1e-9:
            corr[i] = 0.0  # silence/DC: correlation undefined, treat as neutral
        else:
            corr[i] = np.corrcoef(l_seg, r_seg)[0, 1]

    times = (np.arange(n_frames) * hop_length + min(frame_length, len(L)) / 2) / sr   # frame centers
    return times, corr, sr, len(L)


if __name__ == "__main__":
    from bokeh.layouts import column
    from bokeh.models import Span
    from mirlab import webplot

    filename, (hop_ms, frame_ms) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.stereo_correlation <audio_file> [hop_ms] [frame_ms]", PARAMS)
    times, corr, sr, n = compute(filename, hop_ms, frame_ms)
    if corr is None:
        webplot.fail("This file has only one channel: stereo correlation needs at least 2.")
    times = times + webplot.offset_seconds(sr)

    title = webplot.title_for(NAME, filename, sr, n)
    p = webplot.new_figure(height=320, y_range=(-1.05, 1.05),
                           x_axis_label="Time (s)", y_axis_label="L/R Correlation")
    p.add_layout(Span(location=0, dimension="width", line_color="black", line_alpha=0.3, line_width=0.5))
    r = p.line(times, corr, line_color="black", line_width=1)
    webplot.readout(p, r, [("time", "@x{0.000} s"), ("correlation", "@y{0.000}")])
    webplot.show(column(webplot.heading(title), p,
                        webplot.note(f"Channels 1 and 2. Frames of {frame_ms} ms every {hop_ms} ms; "
                                     f"+1 = mono-compatible, 0 = uncorrelated, -1 = out of phase.")),
                 title=title)
