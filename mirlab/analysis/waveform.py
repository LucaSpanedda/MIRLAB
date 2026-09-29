import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

def plot_oscilloscope(filename, unit="seconds"):
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1:
        y = y[np.newaxis, :]

    num_channels, num_samples = y.shape

    if unit == "samples":
        x = np.arange(num_samples)
        x_label = "Samples"
    else:
        x = np.arange(num_samples) / sr
        x_label = "Time (s)"

    fig, axes = plt.subplots(num_channels, 1, figsize=(10, 2 * num_channels), sharex=True, facecolor='white')
    if num_channels == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.plot(x, y[i], color='black', linewidth=0.5)
        ax.set_facecolor('white')
        ax.spines['bottom'].set_color('black')
        ax.spines['top'].set_color('black')
        ax.spines['left'].set_color('black')
        ax.spines['right'].set_color('black')
        ax.tick_params(axis='both', colors='black')

    axes[-1].set_xlabel(x_label, color='black')
    fig.patch.set_facecolor('white')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.waveform <audio_file> [seconds|samples]")
        sys.exit(1)
    filename = sys.argv[1]

    unit = "seconds"
    if len(sys.argv) > 2:
        unit = sys.argv[2].lower()
        if unit not in ("seconds", "samples"):
            print("Error: unit must be 'seconds' or 'samples'")
            sys.exit(1)

    plot_oscilloscope(filename, unit)
