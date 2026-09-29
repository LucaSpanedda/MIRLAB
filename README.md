# MIRLAB

**Mirlab** is a minimal, terminal-based audio analysis toolkit for inspecting
audio files (WAV, MP3, FLAC, ...).

---

## What It Does

- Scans this folder for audio files (or lets you type a custom path) and asks you to pick one
- Shows a numbered terminal menu of all available analyses
- Each analysis is a standalone Python module in `mirlab/analysis/`
- The menu is **automatically populated** with all available analysis scripts — no GUI dependencies required

---

## Requirements

- Python **3.8+**

```bash
pip install -r requirements.txt
```

---

## Usage

From the project root:

```bash
python3 main.py
```

1. Pick an audio file from the list (or enter a custom path).
2. Pick an analysis from the menu.
3. A plot window opens (via matplotlib). Close it to return to the menu and pick another analysis, or exit.

---

## Folder Structure

```
MIRLAB-main/
│
├── main.py                # Entry point — run this
├── requirements.txt
│
└── mirlab/
    └── analysis/                       # Drop your custom analysis scripts here
        ├── audio_info.py               # File/stream stats: format, bit depth, levels, DC offset, clipping
        ├── fft_linear.py               # Windowed FFT, linear magnitude, no LPC
        ├── fft_db.py                   # Windowed FFT, dB magnitude, no LPC
        ├── fft_lpc.py                  # Windowed FFT + LPC spectral envelope, dB
        ├── rms.py                      # RMS level over time (dB)
        ├── sample_zoom.py              # Raw-sample scope: zoom into N samples with per-sample markers, pan/zoom for more
        ├── silence_clipping_timeline.py# Silent / clipped windows over time
        ├── spectral_centroid.py        # Spectral centroid + spectral spread over time
        ├── spectral_centroid_recurrence_plot.py  # Recurrence plot of the spectral centroid
        ├── spectral_evolution_phase_space.py     # 3D centroid/bandwidth/RMS phase space
        ├── spectrogram.py              # STFT spectrogram
        ├── stereo_correlation.py       # L/R correlation over time (stereo files only)
        ├── waveform.py                 # Full-file oscilloscope view (time or sample axis)
        └── zcr.py                      # Estimated dominant frequency over time (Hz), from zero-crossings
```

---

## Adding New Analyses

Add a new `.py` script to `mirlab/analysis/`. It must be runnable as:

```bash
python3 -m mirlab.analysis.your_script <audio_file> [optional args...]
```

Its name will appear automatically in the menu, formatted in a readable way.

---

## License

GNU GENERAL PUBLIC LICENSE
Version 3, 29 June 2007
Copyright (C) 2025 Luca Spanedda

---

## Contributing

Pull requests and forks are welcome.
Open an issue for suggestions or bugs.
