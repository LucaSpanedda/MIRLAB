#!/usr/bin/env python3

from mirlab.audio import load_mono
import numpy as np
import librosa

NAME = "Zero-Crossing Rate (Hz)"
CATEGORY = "Time Domain"
PARAMS = [("frame_duration", 0.05), ("channel", 0)]


def compute(filepath, frame_duration=0.05, channel=0):
    y, sr = load_mono(filepath, channel)

    frame_length = max(1, int(sr * frame_duration))
    hop_length = frame_length  # no overlap

    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length, center=False)[0]
    # each value at the center of its frame (frames start at 0, no padding)
    times = (np.arange(len(zcr)) * hop_length + frame_length / 2) / sr

    # a sinusoid at f Hz crosses zero 2f times per second, so
    # (crossings per frame / frame_length) * sr / 2 estimates the dominant
    # frequency. This is an approximation: it's most meaningful on
    # near-monophonic/pitched material (e.g. a single Faust oscillator), and
    # gets noisy on noisy or polyphonic signals.
    zcr_hz = zcr * sr / 2
    return times, zcr_hz, sr, len(y)


if __name__ == "__main__":
    from bokeh.layouts import column
    from mirlab import webplot

    filename, (frame_duration, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.zcr <audio_file> [frame_duration] [channel] (0 = mix of all channels)", PARAMS)
    times, zcr_hz, sr, n = compute(filename, frame_duration, channel=channel)
    if len(times) == 0:
        webplot.fail(f"The signal is shorter than one frame ({frame_duration} s): select a longer chunk "
                     f"or lower frame_duration.")
    times = times + webplot.offset_seconds(sr)

    title = webplot.title_for(NAME, filename, sr, n)
    title = webplot.with_channel(title, filename, channel)
    p = webplot.new_figure(height=320, x_axis_label="Time (s)", y_axis_label="Estimated Frequency (Hz)")
    r = p.line(times, zcr_hz, line_color="black", line_width=1)
    webplot.readout(p, r, [("time", "@x{0.000} s"), ("estimate", "@y{0,0.0} Hz")])
    webplot.plain_numbers(p.yaxis)
    webplot.show(column(webplot.heading(title), p,
                        webplot.note(f"Frames of {frame_duration} s, no overlap. Frequency = crossings per second / 2: "
                                     f"meaningful on near-monophonic, pitched signals.")),
                 title=title)
