#!/usr/bin/env python3

import sys
import numpy as np
import matplotlib.pyplot as plt
import librosa

# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

# same windowed FFT as fft_db.py, but plotted on a linear magnitude scale
# instead of dB (see fft_db.py / fft_lpc.py for the dB versions)
def plot_fft_linear(filename, frame_length=2048, center_time=None):
    y, sr = librosa.load(filename, sr=None)

    # default: center of the file. Otherwise, center_time (seconds) picks the window.
    if center_time is None:
        center = len(y) // 2
    else:
        center = max(0, min(int(round(center_time * sr)), len(y) - 1))

    start = max(0, center - frame_length // 2)
    end = min(len(y), start + frame_length)
    frame = y[start:end]

    windowed = frame * np.hanning(len(frame))

    n_fft = frame_length * 4
    spectrum = np.abs(np.fft.fft(windowed, n=n_fft))[:n_fft // 2]
    # normalize to the peak instead of converting to dB
    spectrum /= (np.max(spectrum) + 1e-12)
    freqs = np.linspace(0, sr / 2, n_fft // 2)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(freqs, spectrum, color="black", linewidth=1)
    ax.set_xlabel("Hz", color='black')
    ax.set_ylabel("FFT Magnitude (linear)", color='black')
    ax.set_xlim(0, sr / 2)
    ax.set_ylim(0, 1.05)

    ax.set_facecolor('white')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')
    ax.tick_params(colors='black')
    ax.grid(False)

    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.fft_linear <audio_file> [frame_length] [center_time]")
        sys.exit(1)
    filename = sys.argv[1]

    frame_length = 2048
    if len(sys.argv) > 2:
        try:
            frame_length = int(sys.argv[2])
        except ValueError:
            print("Error: frame_length should be an int")
            sys.exit(1)

    center_time = None
    if len(sys.argv) > 3:
        try:
            center_time = float(sys.argv[3])
        except ValueError:
            print("Error: center_time should be a number of seconds")
            sys.exit(1)

    plot_fft_linear(filename, frame_length, center_time)
