#!/usr/bin/env python3

import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

# view raw samples from `start` to `end` INCLUSIVE as a zero-order-hold
# staircase (each sample holds its real value until the next one — no
# interpolation between them, matching what a DAC actually does), with dot
# markers at the real sample points. Good for spotting single-sample
# clicks/discontinuities that a full-file waveform view hides.
def plot_sample_zoom(filename, start=0, end=200, unit="samples"):
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]

    num_channels, total_samples = y.shape

    if unit == "seconds":
        start_idx = int(round(start * sr))
        end_idx = int(round(end * sr))
    else:
        start_idx = int(round(start))
        end_idx = int(round(end))

    start_idx = max(0, min(start_idx, total_samples - 1))
    end_idx = max(start_idx, min(end_idx, total_samples - 1))  # inclusive

    all_indices = np.arange(total_samples)
    zoom_indices = np.arange(start_idx, end_idx + 1)

    fig, axes = plt.subplots(num_channels, 1, figsize=(10, 2.5 * num_channels), sharex=True, facecolor='white')
    if num_channels == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.axhline(0, color='black', linewidth=0.5, alpha=0.3)
        # full-file context (thin step line): pan/zoom out with the toolbar to reach it
        ax.step(all_indices, y[i], where='post', color='black', linewidth=0.5)
        # requested window: held (staircase) value per sample, with real-value markers
        ax.step(zoom_indices, y[i, start_idx:end_idx + 1], where='post', color='black', linewidth=1)
        ax.scatter(zoom_indices, y[i, start_idx:end_idx + 1], color='black', s=14, zorder=3)
        ax.set_xlim(start_idx, end_idx)
        ax.set_facecolor('white')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('black')
        ax.spines['bottom'].set_color('black')
        ax.tick_params(colors='black')

    axes[-1].set_xlabel("Sample index", color='black')
    fig.suptitle(f"Samples {start_idx}–{end_idx} of {total_samples} (inclusive) "
                 f"— use the toolbar to pan/zoom for more", color='black')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.sample_zoom <audio_file> [first_sample] [last_sample] [seconds|samples]")
        sys.exit(1)
    filename = sys.argv[1]

    start = 0.0
    if len(sys.argv) > 2:
        try:
            start = float(sys.argv[2])
        except ValueError:
            print("Error: first_sample should be a number")
            sys.exit(1)

    end = None
    if len(sys.argv) > 3:
        try:
            end = float(sys.argv[3])
        except ValueError:
            print("Error: last_sample should be a number")
            sys.exit(1)
    if end is None:
        end = start + 200

    unit = "samples"
    if len(sys.argv) > 4:
        unit = sys.argv[4].lower()
        if unit not in ("seconds", "samples"):
            print("Error: unit must be 'seconds' or 'samples'")
            sys.exit(1)

    plot_sample_zoom(filename, start, end, unit)
