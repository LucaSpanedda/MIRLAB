#!/usr/bin/env python3
"""Spectral space on PCA axes: the three directions along which THIS
selection varies most, from 18 descriptors (level, brightness, noisiness,
spread, roll-off, flux, MFCC 1-12, robust z-scores). The page says what each
axis is made of and how much of the variation the 3D view holds (if the 3
axes hold 90 %, the sound really moves in about 3 dimensions). The axes are
the selection's own, so figures of different files are not comparable: for
that, use spectral_space.py (loudness / brightness / noisiness, fixed scale).
Same layers, speed and recurrence as spectral_space.py.
"""
NAME = "Spectral Space PCA (most variation)"
CATEGORY = "Dynamical Systems"
# smooth_s: -1 = auto (duration / 60, at most 1 s), 0 = frames only
PARAMS = [("frame_ms", 50.0), ("hop_ms", 25.0), ("smooth_s", -1.0), ("gate_db", -70.0)]

if __name__ == "__main__":
    from mirlab.analysis.spectral_space import main
    main(NAME, "pca")
