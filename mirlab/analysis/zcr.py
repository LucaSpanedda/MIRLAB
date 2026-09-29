import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

def plot_zcr(filepath, frame_duration=0.05):
    y, sr = librosa.load(filepath, sr=None, mono=True)

    frame_length = max(1, int(sr * frame_duration))
    hop_length = frame_length  # no overlap

    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length, center=False)[0]
    times = librosa.frames_to_time(np.arange(len(zcr)), sr=sr, hop_length=hop_length)

    # a sinusoid at f Hz crosses zero 2f times per second, so
    # (crossings per frame / frame_length) * sr / 2 estimates the dominant
    # frequency. This is an approximation: it's most meaningful on
    # near-monophonic/pitched material (e.g. a single Faust oscillator), and
    # gets noisy on noisy or polyphonic signals.
    zcr_hz = zcr * sr / 2

    plt.figure(figsize=(12, 4), facecolor='white')
    plt.plot(times, zcr_hz, color='black', linewidth=1)
    plt.xlabel("Time (s)", color='black')
    plt.ylabel("Estimated Frequency (Hz)", color='black')
    plt.grid(False)
    ax = plt.gca()
    ax.set_facecolor("white")
    ax.tick_params(axis='both', colors='black')
    for spine in ax.spines.values():
        spine.set_color('black')

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.zcr <audio_file> [frame_duration]")
        sys.exit(1)
    filename = sys.argv[1]

    frame_duration = 0.05  # default
    if len(sys.argv) > 2:
        try:
            frame_duration = float(sys.argv[2])
        except ValueError:
            print("Error: frame_duration must be a number (seconds).")
            sys.exit(1)

    plot_zcr(filename, frame_duration)
