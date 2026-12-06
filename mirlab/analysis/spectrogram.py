#!/usr/bin/env python3

from mirlab.audio import load_mono
import numpy as np
import librosa

NAME = "Spectrogram"
CATEGORY = "Spectral"
PARAMS = [("hop_length", 512), ("n_fft", 2048), ("channel", 0)]

# columns above this are max-pooled for display (keeps the HTML light)
MAX_COLUMNS = 3000


def compute(filename, n_fft=2048, hop_length=512, channel=0):
    y, sr = load_mono(filename, channel)

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    S_db = 20 * np.log10(S + 1e-12)
    S_db -= np.max(S_db)  # normalise to 0 dB

    times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)
    freqs = np.linspace(0, sr / 2, S.shape[0])
    return S_db, times, freqs, sr, len(y)


def pool_columns(S_db, max_columns=MAX_COLUMNS):
    """Max-pool the time axis down to max_columns (loud events survive)."""
    n = S_db.shape[1]
    if n <= max_columns:
        return S_db, 1
    block = int(np.ceil(n / max_columns))
    m = n // block
    pooled = S_db[:, :m * block].reshape(S_db.shape[0], m, block).max(axis=2)
    return pooled, block


if __name__ == "__main__":
    from bokeh.layouts import column
    from bokeh.models import LinearColorMapper, ColorBar
    from bokeh.palettes import Greys256
    from mirlab import webplot

    filename, (hop_length, n_fft, channel) = webplot.parse_args(
        "Usage: python3 -m mirlab.analysis.spectrogram <audio_file> [hop_length] [n_fft] [channel] (0 = mix of all channels)", PARAMS)
    S_db, times, freqs, sr, n = compute(filename, n_fft=n_fft, hop_length=hop_length, channel=channel)
    img, block = pool_columns(S_db)
    # frame i is centered at i * hop (librosa pads half a window): each image
    # column spans one hop (block hops when pooled) around its frame; row k is
    # centered on bin k * sr / n_fft
    off = webplot.offset_seconds(sr)
    hop_s = hop_length / sr
    x0 = off - hop_s / 2
    dw = img.shape[1] * block * hop_s
    df = sr / n_fft
    y0, dh = -df / 2, img.shape[0] * df
    t0, t_end = off, off + n / sr

    title = webplot.title_for(NAME, filename, sr, n)
    title = webplot.with_channel(title, filename, channel)
    # gray_r: white = quiet, black = loud
    mapper = LinearColorMapper(palette=list(reversed(Greys256)), low=-80, high=0)
    p = webplot.new_figure(height=480, x_range=(t0, t_end), y_range=(0, sr / 2),
                           x_axis_label="Time (s)", y_axis_label="Frequency (Hz)")
    r = p.image(image=[img.astype(np.float32)], x=x0, y=y0, dw=dw, dh=dh, color_mapper=mapper)
    webplot.readout(p, r, [("time", "$x{0.000} s"), ("frequency", "$y{0,0} Hz"), ("level", "@image{0.0} dB")],
                    mode="mouse")
    webplot.plain_numbers(p.yaxis)
    bar = ColorBar(color_mapper=mapper, width=10, title="dB", title_text_font_style="normal",
                   major_label_text_font=webplot.FONT, title_text_font=webplot.FONT)
    p.add_layout(bar, "right")
    msg = f"n_fft {n_fft}, hop {hop_length} samples, range -80..0 dB."
    if block > 1:
        msg += f" Display: every {block} frames max-pooled into one column."
    webplot.show(column(webplot.heading(title), p, webplot.note(msg)), title=title)
