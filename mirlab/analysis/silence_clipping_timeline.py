#!/usr/bin/env python3

import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

# target window count when hop_ms is left on auto (None): short files get a
# fine hop, long files get a coarse one, instead of a fixed hop_ms producing
# only a handful of (nearly unreadable) windows on a short file
TARGET_WINDOWS = 200

# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

# flags, per window, whether the block is digital silence or contains a
# clipped sample, and shows both as a black/white raster over time
def plot_silence_clipping_timeline(filename, hop_ms=None, silence_db=-60.0, clip_threshold=0.99):
    y, sr = librosa.load(filename, sr=None, mono=True)
    duration = len(y) / sr

    if hop_ms is None:
        hop_ms = max(5.0, min(200.0, (duration * 1000) / TARGET_WINDOWS))
    hop_length = max(1, int(sr * hop_ms / 1000))

    n_frames = max(1, len(y) // hop_length)
    silent = np.zeros(n_frames, dtype=bool)
    clipped = np.zeros(n_frames, dtype=bool)

    for i in range(n_frames):
        seg = y[i * hop_length:(i + 1) * hop_length]
        rms = np.sqrt(np.mean(np.square(seg, dtype=np.float64)))
        db = 20 * np.log10(rms) if rms > 0 else -np.inf
        silent[i] = db < silence_db
        clipped[i] = np.any(np.abs(seg) >= clip_threshold)

    print(f"Window size: {hop_ms:.1f} ms -> {n_frames} windows over {duration:.2f} s")
    print(f"Silent windows:  {silent.sum()}/{n_frames} ({100 * silent.mean():.1f}%)  "
          f"[threshold: below {silence_db:.0f} dBFS]")
    print(f"Clipped windows: {clipped.sum()}/{n_frames} ({100 * clipped.mean():.1f}%)  "
          f"[threshold: |sample| >= {clip_threshold}]")

    edges = np.arange(n_frames + 1) * hop_length / sr
    raster = np.vstack([silent, clipped]).astype(float)

    fig, ax = plt.subplots(figsize=(12, 2.2), facecolor='white')
    # pcolormesh (not imshow) so each window gets a visible bordered cell,
    # even when there are only a handful of them
    ax.pcolormesh(edges, [0, 1, 2], raster, cmap='binary', vmin=0, vmax=1,
                  edgecolors='0.85', linewidth=0.4)
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Silent", "Clipped"], color='black')
    ax.set_xlabel("Time (s)", color='black')
    ax.tick_params(colors='black')
    for spine in ax.spines.values():
        spine.set_color('black')

    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.show()


# ==============================================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.silence_clipping_timeline <audio_file> [hop_ms] [silence_db] [clip_threshold]")
        print("  hop_ms defaults to auto (scaled to the file's duration) if omitted.")
        sys.exit(1)
    filename = sys.argv[1]

    hop_ms = None
    if len(sys.argv) > 2:
        try:
            hop_ms = float(sys.argv[2])
        except ValueError:
            print("Error: hop_ms should be a number")
            sys.exit(1)

    silence_db = -60.0
    if len(sys.argv) > 3:
        try:
            silence_db = float(sys.argv[3])
        except ValueError:
            print("Error: silence_db should be a number")
            sys.exit(1)

    clip_threshold = 0.99
    if len(sys.argv) > 4:
        try:
            clip_threshold = float(sys.argv[4])
        except ValueError:
            print("Error: clip_threshold should be a number")
            sys.exit(1)

    plot_silence_clipping_timeline(filename, hop_ms, silence_db, clip_threshold)
