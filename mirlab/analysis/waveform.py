#!/usr/bin/env python3

import numpy as np
import librosa

NAME = "Waveform (scope)"
CATEGORY = "Time Domain"
# x_in_samples: 0 = time axis in seconds, 1 = sample index
PARAMS = [("x_in_samples", 0)]


def compute(filename):
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]
    return y, sr


if __name__ == "__main__":
    from bokeh.layouts import column, gridplot
    from bokeh.models import Span
    from mirlab import webplot

    filename, (x_in_samples,) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.waveform <audio_file> [x_in_samples]", PARAMS)
    y, sr = compute(filename)
    num_channels, num_samples = y.shape
    off = webplot.offset_samples()

    title = webplot.title_for(NAME, filename, sr, num_samples)
    plots = []
    for i in range(num_channels):
        # min/max envelope keeps every peak while staying light on long files
        idx, vals = webplot.minmax_envelope(y[i])
        x = idx + off if x_in_samples else (idx + off) / sr
        kw = {"x_range": plots[0].x_range} if plots else {}
        p = webplot.new_figure(height=max(160, 420 // num_channels), y_range=(-1.05, 1.05),
                               y_axis_label=f"ch {i + 1}" if num_channels > 1 else "Amplitude", **kw)
        p.add_layout(Span(location=0, dimension="width", line_color="black", line_alpha=0.25, line_width=0.5))
        p.line(x, vals, line_color="black", line_width=0.6)
        plots.append(p)
    plots[-1].xaxis.axis_label = "Samples" if x_in_samples else "Time (s)"
    grid = gridplot([[p] for p in plots], merge_tools=True, toolbar_location="above")
    webplot.show(column(webplot.heading(title), grid), title=title)
