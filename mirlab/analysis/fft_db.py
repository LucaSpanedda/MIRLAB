#!/usr/bin/env python3

import numpy as np
from mirlab.analysis import _spectrum

NAME = "FFT (dB)"
CATEGORY = "Spectral"
# frame_length 0 = the whole selection (or file); > 0 = that many samples at its center
PARAMS = [("frame_length", 0), ("channel", 0)]


# windowed FFT magnitude in dB, no LPC envelope (see fft_lpc.py for that)
def compute(filename, frame_length=0, center_time=None, channel=0):
    frame, sr, n_total, fl = _spectrum.load_frame(filename, frame_length, center_time, channel)
    freqs, spectrum, _, _ = _spectrum.magnitude(frame, sr, fl)
    return freqs, _spectrum.to_db(spectrum), sr, n_total, fl


if __name__ == "__main__":
    from bokeh.layouts import column
    from mirlab import webplot

    filename, (frame_length, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.fft_db <audio_file> [frame_length] [channel] (0 = mix of all channels)", PARAMS)
    freqs, spectrum_db, sr, n_total, fl = compute(filename, frame_length, channel=channel)

    title = webplot.title_for(NAME, filename, sr, n_total)
    title = webplot.with_channel(title, filename, channel)
    p = webplot.new_figure(x_range=(0, sr / 2), y_range=(-100, 0),
                           x_axis_label="Hz", y_axis_label="FFT dB")
    r = webplot.spectrum_view(p, spectrum_db, freqs[1] - freqs[0])
    webplot.readout(p, r, [("frequency", "@x{0,0.00} Hz"), ("level", "@y{0.00} dB")])
    webplot.plain_numbers(p.xaxis)
    webplot.show(column(webplot.heading(title), p, webplot.note(_spectrum.frame_note(fl, n_total, sr))),
                 title=title)
