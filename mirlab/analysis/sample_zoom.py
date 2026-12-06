#!/usr/bin/env python3

import numpy as np
import librosa

NAME = "Sample Zoom (scope)"
CATEGORY = "Time Domain"
# first/last sample counted from 0 at the start of the selection (or file),
# inclusive; last_sample 0 = up to first_sample + MAX_SAMPLES - 1. That range is
# the initial view: zoom out to see the rest of the chunk, in full resolution.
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
    from bokeh.models import Div, Span
    from mirlab import webplot

    filename, (first, last) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.sample_zoom <audio_file> [first_sample] [last_sample]", PARAMS)
    y, sr, s0, s1 = compute(filename, first, last)
    num_channels, total = y.shape
    off = webplot.offset_samples()

    title = webplot.title_for(NAME, filename, sr, total)
    plots = []
    for i in range(num_channels):
        kw = {"x_range": plots[0].x_range} if plots else {"x_range": (s0 - 0.5, s1 + 1.5)}
        p = webplot.new_figure(height=max(200, 480 // num_channels),
                               y_axis_label=f"ch {i + 1}" if num_channels > 1 else "Amplitude", **kw)
        p.add_layout(Span(location=0, dimension="width", line_color="black", line_alpha=0.3, line_width=0.5))
        webplot.plain_numbers(p.xaxis, p.yaxis)
        plots.append(p)
    msg = Div(text="", width=webplot.PLOT_WIDTH)
    views = webplot.wave_view(plots, list(y), sr, 0.0, 1.0, msg)
    tips = [("sample (chunk)", "@idx{0,0}"), ("sample (file)", "@fidx{0,0}"),
            ("time (file)", "@t{0.000000} s"), ("value", "@y{0.000000}")]
    for p, (line, dots) in zip(plots, views):
        webplot.readout(p, [line], tips)
    plots[-1].xaxis.axis_label = "Sample (from 0 in the chunk)"
    grid = gridplot([[p] for p in plots], merge_tools=True, toolbar_location="above")
    note = (f"Shown: samples {s0:,}–{s1:,} of the chunk ({s1 - s0 + 1:,} samples) = "
            f"{s0 + off:,}–{s1 + off:,} of the file. Each sample is a zero-order hold (the value "
            f"holds until the next sample) with a dot on the real sample; zoom out to see the whole "
            f"chunk ({total:,} samples).")
    webplot.show(column(webplot.heading(title), grid, webplot.note(note), msg), title=title)
