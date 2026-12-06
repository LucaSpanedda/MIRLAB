#!/usr/bin/env python3

from mirlab.audio import load_mono
import sys
import librosa
import numpy as np

NAME = "Spectral Centroid Recurrence Plot"
CATEGORY = "Spectral"
PARAMS = [("hop_ms", 100), ("channel", 0)]

# frame counts above this make the NxN matrix slow/heavy; just warn, don't block
WARN_FRAMES = 4000
# matrices larger than this are block-averaged for display (grey = partial recurrence)
MAX_DISPLAY = 1500


def recurrence_matrix(data, threshold=None):
    N = len(data)
    if N > WARN_FRAMES:
        print(f"Warning: {N} frames -> a {N}x{N} recurrence matrix. "
              f"Consider a larger hop_ms to speed this up.", file=sys.stderr)
    dist = np.abs(data.reshape(-1, 1) - data.reshape(1, -1))
    if threshold is None:
        threshold = np.median(dist)
    R = dist <= threshold  # bool matrix
    return R, threshold


def compute(filename, hop_ms=100, channel=0):
    y, sr = load_mono(filename, channel)
    hop_length = max(1, int(sr * hop_ms / 1000))
    n_fft = max(2048, hop_length)

    centroids = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length, n_fft=n_fft)[0]
    R, threshold = recurrence_matrix(centroids)
    return R, threshold, sr, len(y), hop_length


def block_average(R, max_size=MAX_DISPLAY):
    N = R.shape[0]
    if N <= max_size:
        return R.astype(np.float32), 1
    block = int(np.ceil(N / max_size))
    m = N // block
    small = R[:m * block, :m * block].reshape(m, block, m, block).mean(axis=(1, 3))
    return small.astype(np.float32), block


if __name__ == "__main__":
    from bokeh.layouts import column
    from bokeh.models import LinearColorMapper
    from bokeh.palettes import Greys256
    from mirlab import webplot

    filename, (hop_ms, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.spectral_centroid_recurrence_plot <audio_file> [hop_ms] [channel] (0 = mix of all channels)", PARAMS)
    R, threshold, sr, n, hop_length = compute(filename, hop_ms, channel=channel)
    N = R.shape[0]
    img, block = block_average(R)

    title = webplot.title_for(NAME, filename, sr, n)
    title = webplot.with_channel(title, filename, channel)
    mapper = LinearColorMapper(palette=list(reversed(Greys256)), low=0, high=1)
    size = 640
    p = webplot.new_figure(width=size, height=size, x_range=(0, N), y_range=(0, N),
                           x_axis_label="Frame Index", y_axis_label="Frame Index",
                           tools="pan,wheel_zoom,box_zoom,reset,save", active_scroll="wheel_zoom")
    p.image(image=[img], x=0, y=0, dw=N, dh=N, color_mapper=mapper)
    msg = (f"{N} frames, hop {hop_ms} ms ({hop_length} samples). Black = |centroid_i - centroid_j| "
           f"<= {threshold:.1f} Hz (median distance).")
    if block > 1:
        msg += f" Display: {block}x{block} blocks averaged (grey = partly recurrent)."
    webplot.show(column(webplot.heading(title, size), p, webplot.note(msg, size)), title=title)
