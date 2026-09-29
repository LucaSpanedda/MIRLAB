#!/usr/bin/env python3

import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

# per-frame Pearson correlation between L and R: +1 mono-compatible, 0
# uncorrelated, -1 out of phase (risky for mono fold-down)
def plot_stereo_correlation(filename, hop_ms=100, frame_ms=200):
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1 or y.shape[0] < 2:
        print("This file has only one channel — stereo correlation needs at least 2.")
        return

    L, R = y[0], y[1]
    hop_length = int(sr * hop_ms / 1000)
    frame_length = int(sr * frame_ms / 1000)

    n_frames = 1 + max(0, (len(L) - frame_length) // hop_length)
    corr = np.zeros(n_frames)

    for i in range(n_frames):
        s = i * hop_length
        l_seg = L[s:s + frame_length]
        r_seg = R[s:s + frame_length]
        if l_seg.std() < 1e-9 or r_seg.std() < 1e-9:
            corr[i] = 0.0  # silence/DC: correlation undefined, treat as neutral
        else:
            corr[i] = np.corrcoef(l_seg, r_seg)[0, 1]

    times = np.arange(n_frames) * hop_length / sr

    plt.figure(figsize=(10, 4), facecolor='white')
    plt.axhline(0, color='black', linewidth=0.5, alpha=0.3)
    plt.plot(times, corr, color='black', linewidth=1)
    plt.ylim(-1.05, 1.05)
    plt.xlabel("Time (s)", color='black')
    plt.ylabel("L/R Correlation", color='black')

    ax = plt.gca()
    ax.set_facecolor('white')
    ax.tick_params(colors='black')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')

    plt.tight_layout()
    plt.show()


# ==============================================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.stereo_correlation <audio_file> [hop_ms] [frame_ms]")
        sys.exit(1)
    filename = sys.argv[1]

    hop_ms = 100
    if len(sys.argv) > 2:
        try:
            hop_ms = int(sys.argv[2])
        except ValueError:
            print("Error: hop_ms should be an int")
            sys.exit(1)

    frame_ms = 200
    if len(sys.argv) > 3:
        try:
            frame_ms = int(sys.argv[3])
        except ValueError:
            print("Error: frame_ms should be an int")
            sys.exit(1)

    plot_stereo_correlation(filename, hop_ms, frame_ms)
