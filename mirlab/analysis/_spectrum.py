"""Shared by fft_linear, fft_db and fft_lpc (not listed in the menus).

The math is the one of MIRLAB 1 (Hann window, 4x zero-padding, peak
normalisation). New in v2: frame_length = 0 means "the whole file", which
in the app is the whole selected chunk; bin k is at exactly k * sr / n_fft
(MIRLAB 1 spread the bins over 0..sr/2, about one bin too wide).
"""
import numpy as np
import librosa

from mirlab.audio import load_mono
from scipy.signal import freqz

# Above this many samples a single FFT (4x zero-padded) gets too slow and too
# big (a 3-minute file at 192 kHz would be a 150-million-point FFT): the
# spectrum becomes the average of Hann windows of WELCH_SEG samples (50 %
# overlap), still zero-padded 4x. Below it, exactly the MIRLAB 1 math.
MAX_EXACT = 2 ** 20
WELCH_SEG = 2 ** 18


def load_frame(filename, frame_length=0, center_time=None, channel=0):
    """Return (frame, sr, n_total, frame_length_used)."""
    y, sr = load_mono(filename, channel)
    if frame_length <= 0 or frame_length >= len(y):
        # whole file / selection
        return y, sr, len(y), len(y)

    # default: center of the file. Otherwise, center_time (seconds) picks the window.
    if center_time is None:
        center = len(y) // 2
    else:
        center = max(0, min(int(round(center_time * sr)), len(y) - 1))
    start = max(0, center - frame_length // 2)
    end = min(len(y), start + frame_length)
    return y[start:end], sr, len(y), frame_length


def magnitude(frame, sr, frame_length):
    """Hann-windowed FFT magnitude, zero-padded to 4x frame_length.
    Returns (freqs, spectrum, windowed, n_fft). Frames longer than MAX_EXACT:
    averaged spectrum (see welch); `windowed` is then the central segment."""
    if len(frame) > MAX_EXACT:
        return welch(frame, sr)
    windowed = frame * np.hanning(len(frame))
    n_fft = frame_length * 4
    spectrum = np.abs(np.fft.fft(windowed, n=n_fft))[:n_fft // 2]
    freqs = np.arange(n_fft // 2) * sr / n_fft
    return freqs, spectrum, windowed, n_fft


def welch(x, sr, seg=WELCH_SEG):
    """Mean magnitude of Hann windows of `seg` samples, 50 % overlap,
    zero-padded 4x (amplitude average, same scale as a single frame)."""
    win = np.hanning(seg)
    n_fft = seg * 4
    hop = seg // 2
    starts = range(0, len(x) - seg + 1, hop)
    acc = np.zeros(n_fft // 2 + 1)
    for s0 in starts:
        acc += np.abs(np.fft.rfft(x[s0:s0 + seg] * win, n=n_fft))
    spectrum = (acc / len(starts))[:n_fft // 2]
    freqs = np.arange(n_fft // 2) * sr / n_fft
    mid = max(0, len(x) // 2 - seg // 2)
    return freqs, spectrum, x[mid:mid + seg] * win, n_fft


def to_db(spectrum):
    db = 20 * np.log10(spectrum + 1e-12)
    return db - np.max(db)


def lpc_envelope(windowed, sr, n_fft, lpc_order):
    """LPC spectral envelope in dB, normalised to 0 dB. Returns (w, env_db)."""
    a = librosa.lpc(windowed, order=lpc_order)
    w, h = freqz([1], a, worN=n_fft // 2, fs=sr)
    env = 20 * np.log10(np.abs(h) + 1e-12)
    return w, env - np.max(env)


def frame_note(frame_length, n_total, sr, lpc=False):
    if frame_length > MAX_EXACT:
        n_win = (frame_length - WELCH_SEG) // (WELCH_SEG // 2) + 1
        return (f"Spectrum: average of {n_win} Hann windows of {WELCH_SEG} samples "
                f"({WELCH_SEG / sr:.3f} s, 50 % overlap, 4x zero-padding) over the whole signal, "
                f"{n_total} samples ({n_total / sr:.3f} s): one FFT of it would be too large."
                + (" LPC envelope: on the central window." if lpc else ""))
    if frame_length >= n_total:
        return f"Window: the whole signal, {n_total} samples ({n_total / sr:.6f} s), Hann, 4x zero-padding."
    return (f"Window: {frame_length} samples ({frame_length / sr * 1000:.2f} ms) at the center "
            f"of {n_total} samples, Hann, 4x zero-padding.")
