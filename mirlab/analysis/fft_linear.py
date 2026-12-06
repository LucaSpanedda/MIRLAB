#!/usr/bin/env python3

import numpy as np
from mirlab.analysis import _spectrum

NAME = "FFT (linear)"
CATEGORY = "Spectral"
# frame_length 0 = the whole selection (or file); > 0 = that many samples at its center
PARAMS = [("frame_length", 0), ("channel", 0)]


# same windowed FFT as fft_db.py, but on a linear magnitude scale
def compute(filename, frame_length=0, center_time=None, channel=0):
    frame, sr, n_total, fl = _spectrum.load_frame(filename, frame_length, center_time, channel)
    freqs, spectrum, _, _ = _spectrum.magnitude(frame, sr, fl)
    # normalize to the peak instead of converting to dB
    spectrum = spectrum / (np.max(spectrum) + 1e-12)
    return freqs, spectrum, sr, n_total, fl


if __name__ == "__main__":
    from bokeh.layouts import column
    from mirlab import webplot

    filename, (frame_length, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.fft_linear <audio_file> [frame_length] [channel] (0 = mix of all channels)", PARAMS)
    freqs, spectrum, sr, n_total, fl = compute(filename, frame_length, channel=channel)

    title = webplot.title_for(NAME, filename, sr, n_total)
    title = webplot.with_channel(title, filename, channel)
    p = webplot.new_figure(x_range=(0, sr / 2), y_range=(0, 1.05),
                           x_axis_label="Hz", y_axis_label="FFT Magnitude (linear)")
    r = webplot.spectrum_view(p, spectrum, freqs[1] - freqs[0])
    webplot.readout(p, r, [("frequency", "@x{0,0.00} Hz"), ("magnitude", "@y{0.000000}")])
    webplot.plain_numbers(p.xaxis)
    webplot.show(column(webplot.heading(title), p, webplot.note(_spectrum.frame_note(fl, n_total, sr))),
                 title=title)
