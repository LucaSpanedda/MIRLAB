#!/usr/bin/env python3

import numpy as np
import librosa

NAME = "Sample Zoom (scope)"
CATEGORY = "Time Domain"
# first/last sample counted from the start of the selection (or file), inclusive;
# last_sample 0 = up to the end (at most MAX_SAMPLES samples are shown in detail)
PARAMS = [("first_sample", 0), ("last_sample", 0)]

MAX_SAMPLES = 20000


def compute(filename, start=0, end=0):
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]
    total = y.shape[1]
    start_idx = max(0, min(int(start), total - 1))
    end_idx = total - 1 if end <= 0 else int(end)
    end_idx = max(start_idx, min(end_idx, total - 1, start_idx + MAX_SAMPLES - 1))  # inclusive
    return y, sr, start_idx, end_idx


if __name__ == "__main__":
    from bokeh.layouts import column, gridplot
    from bokeh.models import Span
    from mirlab import webplot

    filename, (first, last) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.sample_zoom <audio_file> [first_sample] [last_sample]", PARAMS)
    y, sr, s0, s1 = compute(filename, first, last)
    num_channels, total = y.shape
    off = webplot.offset_samples()

    title = webplot.title_for(NAME, filename, sr, total)
    plots = []
    for i in range(num_channels):
        kw = {"x_range": plots[0].x_range} if plots else {"x_range": (s0 + off - 0.5, s1 + off + 0.5)}
        p = webplot.new_figure(height=max(200, 480 // num_channels),
                               y_axis_label=f"ch {i + 1}" if num_channels > 1 else "Amplitude", **kw)
        p.add_layout(Span(location=0, dimension="width", line_color="black", line_alpha=0.3, line_width=0.5))
        # context: the rest of the signal, as a thin envelope (pan/zoom out to reach it)
        idx, vals = webplot.minmax_envelope(y[i])
        p.line(idx + off, vals, line_color="black", line_width=0.4, line_alpha=0.5)
        # requested range: zero-order hold (each sample holds its value until
        # the next one, as a DAC does) with markers at the real sample points
        n = np.arange(s0, s1 + 1)
        p.step(n + off, y[i, s0:s1 + 1], mode="after", line_color="black", line_width=1)
        p.scatter(n + off, y[i, s0:s1 + 1], size=4, color="black")
        plots.append(p)
    plots[-1].xaxis.axis_label = "Sample index (in the file)"
    grid = gridplot([[p] for p in plots], merge_tools=True, toolbar_location="above")
    note = (f"Samples {s0 + off}–{s1 + off} (inclusive, {s1 - s0 + 1} samples) "
            f"as a zero-order hold with sample markers.")
    if last <= 0 and total - s0 > MAX_SAMPLES:
        note += f" Detail limited to {MAX_SAMPLES} samples: select a shorter chunk or set last_sample."
    webplot.show(column(webplot.heading(title), grid, webplot.note(note)), title=title)
