#!/usr/bin/env python3

from mirlab.audio import load_mono
import librosa
import numpy as np

NAME = "Spectral Centroid & Spread"
CATEGORY = "Spectral"
PARAMS = [("hop_ms", 100), ("channel", 0)]


def compute(filename, hop_ms=100, channel=0):
    y, sr = load_mono(filename, channel)
    hop_length = max(1, int(sr * hop_ms / 1000))

    # window at least one hop long (power of 2): a fixed 2048 skipped most of
    # the signal at high sample rates; reflect padding keeps the first and
    # last frames from dipping
    n_fft = max(2048, 1 << int(np.ceil(np.log2(hop_length))))
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length, n_fft=n_fft, pad_mode="reflect")[0]
    spread = librosa.feature.spectral_bandwidth(y=y, sr=sr, hop_length=hop_length, n_fft=n_fft, pad_mode="reflect")[0]
    times = librosa.frames_to_time(np.arange(len(centroid)), sr=sr, hop_length=hop_length)
    return times, centroid, spread, sr, len(y), n_fft


if __name__ == "__main__":
    from bokeh.layouts import column, gridplot
    from mirlab import webplot

    filename, (hop_ms, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.spectral_centroid <audio_file> [hop_ms] [channel] (0 = mix of all channels)", PARAMS)
    times, centroid, spread, sr, n, n_fft = compute(filename, hop_ms, channel=channel)
    times = times + webplot.offset_seconds(sr)

    title = webplot.title_for(NAME, filename, sr, n)
    title = webplot.with_channel(title, filename, channel)
    p1 = webplot.new_figure(height=300, y_range=(0, sr / 2), y_axis_label="Spectral Centroid (Hz)")
    r1 = p1.line(times, centroid, line_color="black", line_width=1)
    webplot.readout(p1, r1, [("time", "@x{0.000} s"), ("centroid", "@y{0,0.0} Hz")])
    p2 = webplot.new_figure(height=300, x_range=p1.x_range, y_range=(0, sr / 2),
                            x_axis_label="Time (s)", y_axis_label="Spectral Spread (Hz)")
    r2 = p2.line(times, spread, line_color="black", line_width=1)
    webplot.readout(p2, r2, [("time", "@x{0.000} s"), ("spread", "@y{0,0.0} Hz")])
    webplot.plain_numbers(p1.yaxis, p2.yaxis)
    webplot.show(column(webplot.heading(title),
                        gridplot([[p1], [p2]], merge_tools=True, toolbar_location="above"),
                        webplot.note(f"Hop {hop_ms} ms, n_fft {n_fft}.")),
                 title=title)
