#!/usr/bin/env python3

import os
import sys
import numpy as np
import soundfile as sf
import librosa

# libsndfile subtype -> bit depth (anything else: compressed / not applicable)
BIT_DEPTH = {"PCM_S8": 8, "PCM_U8": 8, "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
             "FLOAT": 32, "DOUBLE": 64, "ULAW": 8, "ALAW": 8}

# samples with |x| at or above this value are counted as clipped
CLIP_THRESHOLD = 0.99999


def format_duration(frames, sr):
    # duration as hours / minutes / seconds / milliseconds
    total_ms = round(frames * 1000 / sr)
    h, rem = divmod(total_ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h} h {m} min {s} s {ms} ms    ({h:02d}:{m:02d}:{s:02d}.{ms:03d})"


def dbfs(x):
    return f"{20 * np.log10(x):.2f} dBFS" if x > 0 else "-inf dBFS"


def gather(filename):
    shown_name = os.path.basename(filename)
    size = os.path.getsize(filename)
    try:
        info = sf.info(filename)
        data, sr = sf.read(filename, dtype="float32", always_2d=True)
    except Exception:
        # libsndfile cannot read it (e.g. m4a / aac): decode with librosa instead
        info = None
        y, sr = librosa.load(filename, sr=None, mono=False)
        data = np.atleast_2d(y).T
    frames, channels = data.shape
    if frames == 0:
        raise ValueError("the file contains no audio samples")
    seconds = frames / sr
    depth = BIT_DEPTH.get(info.subtype) if info else None

    rows = [
        ("File name", shown_name),
        ("File size", f"{size:,} bytes  ({size / 1024**2:.2f} MiB)"),
        ("Container format", info.format_info if info else "n/a (decoded with librosa)"),
        ("Encoding", f"{info.subtype}  ({info.subtype_info})" if info else "n/a"),
        ("Bit depth", f"{depth} bit" if depth else "n/a (compressed or unknown)"),
        ("Sample rate", f"{sr} Hz"),
        ("Nyquist frequency", f"{sr / 2:g} Hz"),
        ("Channels", str(channels)),
        ("Samples per channel", f"{frames:,}"),
        ("Total samples", f"{frames * channels:,}"),
        ("Duration", format_duration(frames, sr)),
        ("Duration (seconds)", f"{seconds:.6f} s"),
        ("Average bitrate (file)", f"{size * 8 / seconds / 1000:.1f} kbit/s"),
    ]
    if info and info.endian in ("LITTLE", "BIG"):
        rows.insert(5, ("Byte order", info.endian.lower() + "-endian"))
    if depth:
        rows.append(("Uncompressed data rate", f"{sr * depth * channels / 1000:.1f} kbit/s"))

    for c in range(channels):
        x = data[:, c]
        peak = float(np.max(np.abs(x)))
        rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
        dc = float(np.mean(x, dtype=np.float64))
        clipped = int(np.count_nonzero(np.abs(x) >= CLIP_THRESHOLD))
        crest = f"{20 * np.log10(peak / rms):.2f} dB" if peak > 0 and rms > 0 else "n/a"
        tag = f", ch {c + 1}" if channels > 1 else ""
        rows += [
            (f"Peak level{tag}", dbfs(peak)),
            (f"RMS level{tag}", dbfs(rms)),
            (f"Crest factor{tag}", crest),
            (f"DC offset{tag}", f"{dc:.3e}"),
            (f"Clipped samples{tag}", f"{clipped:,}"),
        ]
    return rows


# ==============================================================================
# TERMINAL OUTPUT
# ==============================================================================

def print_table(rows):
    width = max(len(key) for key, _ in rows)
    print()
    for key, value in rows:
        print(f"  {key.ljust(width)} : {value}")
    print()


# ==============================================================================
# COMMAND-LINE ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 -m mirlab.analysis.audio_info <audio_file>")
        sys.exit(1)
    filename = sys.argv[1]

    try:
        rows = gather(filename)
    except Exception as e:
        print(f"Error: could not read this file as audio ({type(e).__name__}: {e})")
        sys.exit(1)

    print_table(rows)
