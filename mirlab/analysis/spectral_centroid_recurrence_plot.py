import sys
import librosa
import numpy as np
import matplotlib.pyplot as plt

# frame counts above this make the NxN matrix slow/heavy; just warn, don't block
WARN_FRAMES = 4000

def recurrence_matrix(data, threshold=None):
    N = len(data)
    if N > WARN_FRAMES:
        print(f"Warning: {N} frames -> a {N}x{N} recurrence matrix. "
              f"Consider a larger hop_ms to speed this up.", file=sys.stderr)
    dist = np.abs(data.reshape(-1,1) - data.reshape(1,-1))
    if threshold is None:
        threshold = np.median(dist)
    R = dist <= threshold  # bool matrix: 8x less memory than the old int version
    return R

def plot_recurrence_centroid(filename, hop_ms=100):
    y, sr = librosa.load(filename, sr=None)
    hop_length = int(sr * hop_ms / 1000)
    n_fft = max(2048, hop_length)

    centroids = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length, n_fft=n_fft)[0]

    R = recurrence_matrix(centroids)

    plt.figure(figsize=(8,8), facecolor="white")
    plt.imshow(R, origin='lower', cmap='binary', interpolation='none')
    plt.title("Recurrence Plot of Spectral Centroid", color='black')
    plt.xlabel("Frame Index", color='black')
    plt.ylabel("Frame Index", color='black')
    plt.xticks(color='black')
    plt.yticks(color='black')
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.spectral_centroid_recurrence_plot <audio_file> [hop_ms]")
        sys.exit(1)
    filename = sys.argv[1]

    hop_ms = 100  # default
    if len(sys.argv) > 2:
        try:
            hop_ms = int(sys.argv[2])
        except ValueError:
            print("Errore: hop_ms deve essere un intero.")
            sys.exit(1)

    plot_recurrence_centroid(filename, hop_ms)
