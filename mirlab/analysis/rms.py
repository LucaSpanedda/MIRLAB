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

    # the frame covers at least one hop, so no sample is skipped at any sample
    # rate (a fixed 2048 skipped most of the signal at 96-192 kHz); reflect
    # padding keeps the first and last frames from dipping
    frame_length = max(2048, hop_length)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length, pad_mode="reflect")[0]
    # dBFS (0 dB = full scale), comparable between files and selections
    rms_db = 20 * np.log10(np.maximum(rms, 1e-10))

    if smooth:
        rms_db = gaussian_filter1d(rms_db, sigma=1)

    times = librosa.frames_to_time(np.arange(len(rms_db)), sr=sr, hop_length=hop_length)
    return times, rms_db, sr, len(y), frame_length


if __name__ == "__main__":
    from bokeh.layouts import column
    from mirlab import webplot

    filename, (hop_ms, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.rms <audio_file> [hop_ms] [channel] (0 = mix of all channels)", PARAMS)
    times, rms_db, sr, n, frame_length = compute(filename, hop_ms, channel=channel)
    times = times + webplot.offset_seconds(sr)

    title = webplot.title_for(NAME, filename, sr, n)
    title = webplot.with_channel(title, filename, channel)
    p = webplot.new_figure(height=320, x_axis_label="Time (s)", y_axis_label="RMS dBFS")
    r = p.line(times, rms_db, line_color="black", line_width=1)
    webplot.readout(p, r, [("time", "@x{0.000} s"), ("RMS", "@y{0.00} dBFS")])
    webplot.show(column(webplot.heading(title), p,
                        webplot.note(f"Hop {hop_ms} ms, frame {frame_length} samples ({frame_length / sr * 1000:.1f} ms), "
                                     f"Gaussian smoothing (sigma 1 frame). 0 dBFS = full scale.")),
                 title=title)
