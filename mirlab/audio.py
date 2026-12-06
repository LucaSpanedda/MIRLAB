"""Channel selection shared by the analyses that work on one signal.

channel = 0 is the mix of all channels (the mean, exactly what
librosa.load(mono=True) returns: the results of MIRLAB 1), channel = k is
channel k alone (1-based). A mix can hide what happens in one channel
(clipping, a channel out of phase, one microphone silent): choose a channel
to see it.
"""
import librosa
import soundfile as sf


def load_mono(filename, channel=0):
    """Return (y, sr): the mix (channel 0) or one channel, float32, native sr."""
    y, sr = librosa.load(filename, sr=None, mono=False)
    if y.ndim == 1:
        if channel > 1:
            raise ValueError(f"channel {channel}: the file is mono")
        return y, sr
    if channel <= 0:
        return librosa.to_mono(y), sr
    if channel > y.shape[0]:
        raise ValueError(f"channel {channel}: the file has {y.shape[0]} channels")
    return y[channel - 1], sr


def channel_label(filename, channel=0):
    """Text for the title: '' for a mono file, 'mix of N ch' or 'ch k of N'."""
    try:
        n = sf.info(filename).channels
    except Exception:
        n = 1 if channel <= 0 else channel
    if n <= 1:
        return ""
    return f"mix of {n} ch" if channel <= 0 else f"ch {channel} of {n}"
