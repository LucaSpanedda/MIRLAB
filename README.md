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
    └── analysis/           # Drop your custom analysis scripts here
        ├── fft.py
        ├── rms.py
        ├── spectral_centroid.py
        ├── spectral_centroid_recurrence_plot.py
        ├── spectral_evolution_phase_space.py
        ├── spectrogram.py
        ├── waveform.py
        └── zcr.py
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
