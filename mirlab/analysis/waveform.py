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
    from bokeh.models import Div, Span
    from mirlab import webplot

    filename, (x_in_samples,) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.waveform <audio_file> [x_in_samples]", PARAMS)
    y, sr = compute(filename)
    num_channels, num_samples = y.shape
    off = webplot.offset_samples()

    title = webplot.title_for(NAME, filename, sr, num_samples)
    # x axis: samples counted from 0 in the chunk, or seconds in the file
    ax0, axk = (0.0, 1.0) if x_in_samples else (off / sr, 1.0 / sr)
    plots = []
    for i in range(num_channels):
        kw = {"x_range": plots[0].x_range} if plots else {"x_range": (ax0, ax0 + num_samples * axk)}
        p = webplot.new_figure(height=max(160, 420 // num_channels), y_range=(-1.05, 1.05),
                               y_axis_label=f"ch {i + 1}" if num_channels > 1 else "Amplitude", **kw)
        p.add_layout(Span(location=0, dimension="width", line_color="black", line_alpha=0.25, line_width=0.5))
        webplot.plain_numbers(p.xaxis, p.yaxis)
        plots.append(p)
    msg = Div(text="", width=webplot.PLOT_WIDTH)
    views = webplot.wave_view(plots, list(y), sr, ax0, axk, msg)
    tips = [("sample (chunk)", "@idx{0,0}"), ("sample (file)", "@fidx{0,0}"),
            ("time (file)", "@t{0.000000} s"), ("value", "@y{0.000000}")]
    for p, (line, dots) in zip(plots, views):
        webplot.readout(p, [line], tips)
    plots[-1].xaxis.axis_label = "Sample (from 0 in the chunk)" if x_in_samples else "Time in the file (s)"
    grid = gridplot([[p] for p in plots], merge_tools=True, toolbar_location="above")
    note = (f"Chunk = samples {off:,}–{off + num_samples - 1:,} of the file ({num_samples:,} samples). "
            f"Zoomed out: min/max per pixel; zoomed in: every sample as a zero-order hold "
            f"(the value holds until the next sample), dots on the real samples.")
    webplot.show(column(webplot.heading(title), grid, webplot.note(note), msg), title=title)
