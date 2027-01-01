"""Turn sound into the pictures and numbers the models see.

Training and the service both use this file, and it needs nothing but NumPy and SciPy. So the
service cannot compute its features differently, and the Docker image does not need PyTorch.
"""

from functools import lru_cache

import numpy as np
from scipy.fft import dct, rfft

from whalevoice.catalogue import CLIP_SECONDS
from whalevoice.download import SAMPLE_RATE

WINDOW = 1024  # 64 ms, a compromise between the pitch and the timing of killer whale calls
HOP = 256  # 16 ms
BANDS = 96
LOWEST, HIGHEST = 50.0, 7600.0  # Hz; several recorders stop at 8 kHz
CLIP_SAMPLES = round(CLIP_SECONDS * SAMPLE_RATE)
FRAMES = (CLIP_SAMPLES - WINDOW) // HOP + 1


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    """Slaney's mel scale: linear below 1 kHz, logarithmic above."""
    hz = np.asarray(hz, dtype=float)
    return np.where(
        hz < 1000, 3 * hz / 200, 15 + 27 * np.log(np.maximum(hz, 1) / 1000) / np.log(6.4)
    )


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    """Inverse of :func:`hz_to_mel`."""
    mel = np.asarray(mel, dtype=float)
    return np.where(mel < 15, 200 * mel / 3, 1000 * np.exp(np.log(6.4) * (mel - 15) / 27))


@lru_cache
def mel_filters() -> np.ndarray:
    """Triangular filters, one row per band, that turn a power spectrum into mel bands."""
    edges = mel_to_hz(np.linspace(hz_to_mel(LOWEST), hz_to_mel(HIGHEST), BANDS + 2))
    bins = np.fft.rfftfreq(WINDOW, 1 / SAMPLE_RATE)
    low, centre, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    triangles = np.minimum((bins - low) / (centre - low), (high - bins) / (high - centre))
    return (np.maximum(triangles, 0) * 2 / (high - low)).astype(np.float32)


@lru_cache
def _hann() -> np.ndarray:
    return np.hanning(WINDOW + 1)[:-1].astype(np.float32)


def mel_decibels(sound: np.ndarray) -> np.ndarray:
    """Mel spectrogram in decibels, ``(BANDS, frames)``."""
    frames = np.lib.stride_tricks.sliding_window_view(sound.astype(np.float32), WINDOW)[::HOP]
    power = np.abs(rfft(frames * _hann(), axis=1)) ** 2
    return 10 * np.log10(mel_filters() @ power.T + 1e-10)


def normalise(decibels: np.ndarray, remove_background: bool = True) -> np.ndarray:
    """Bring spectrograms ``(..., BANDS, frames)`` to a common scale.

    The median of a band over the clip is what the sea, ships and the recorder contribute all the
    time. Subtracting it leaves the sounds that come and go. Without background removal only the
    overall level is taken out.
    """
    axes = -1 if remove_background else (-2, -1)
    level = np.median(decibels, axis=axes, keepdims=True)
    return (np.clip(decibels - level, -40, 60) / 20).astype(np.float32)


def summary(picture: np.ndarray) -> np.ndarray:
    """A fixed list of numbers for the classic models: MFCC statistics and band activity."""
    cepstrum = dct(picture, axis=0, norm="ortho")[:20]
    change = np.diff(cepstrum, axis=1)
    groups = picture.reshape(BANDS // 4, 4, -1).mean(axis=1)
    return np.concatenate(
        [
            cepstrum.mean(axis=1),
            cepstrum.std(axis=1),
            np.abs(change).mean(axis=1),
            groups.std(axis=1),
            np.percentile(groups, 95, axis=1),
        ]
    ).astype(np.float32)
