#!/usr/bin/env python3

from mirlab.audio import load_mono
import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

NAME = "RMS (dB)"
CATEGORY = "Levels & Dynamics"
PARAMS = [("hop_ms", 50), ("channel", 0)]


def compute(filename, hop_ms=50, smooth=True, channel=0):
    y, sr = load_mono(filename, channel)
    hop_length = max(1, int(sr * hop_ms / 1000))

    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    rms_db = librosa.amplitude_to_db(rms, ref=np.max)

    if smooth:
        rms_db = gaussian_filter1d(rms_db, sigma=1)

    times = librosa.frames_to_time(np.arange(len(rms_db)), sr=sr, hop_length=hop_length)
    return times, rms_db, sr, len(y)


if __name__ == "__main__":
    from bokeh.layouts import column
    from mirlab import webplot

    filename, (hop_ms, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.rms <audio_file> [hop_ms] [channel] (0 = mix of all channels)", PARAMS)
    times, rms_db, sr, n = compute(filename, hop_ms, channel=channel)
    times = times + webplot.offset_seconds(sr)

    title = webplot.title_for(NAME, filename, sr, n)
    title = webplot.with_channel(title, filename, channel)
    p = webplot.new_figure(height=320, x_axis_label="Time (s)", y_axis_label="RMS dB (0 = loudest frame)")
    p.line(times, rms_db, line_color="black", line_width=1)
    webplot.show(column(webplot.heading(title), p,
                        webplot.note(f"Hop {hop_ms} ms, frame 2048 samples, Gaussian smoothing (sigma 1 frame).")),
                 title=title)
