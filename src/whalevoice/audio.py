"""Read sound files and bring them to the format the models expect."""

import io
from math import gcd

import numpy as np
import soundfile
from scipy.signal import butter, resample_poly, sosfiltfilt

SAMPLE_RATE = 16_000
LOWEST_RATE = 8_000  # killer whale calls lie above what slower recordings can hold


class UnreadableSound(ValueError):
    """The upload is not a sound file this service can work with."""


def to_mono_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    """First channel at 16 kHz, without the rumble below 50 Hz."""
    mono = samples if samples.ndim == 1 else samples[:, 0]
    divisor = gcd(rate, SAMPLE_RATE)
    mono = resample_poly(mono - mono.mean(), SAMPLE_RATE // divisor, rate // divisor)
    high_pass = butter(4, 50, "highpass", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(high_pass, mono).astype(np.float32)


def decode(data: bytes, longest_seconds: float) -> np.ndarray:
    """Turn the bytes of a WAV, FLAC, OGG or MP3 file into 16 kHz mono sound."""
    try:
        with soundfile.SoundFile(io.BytesIO(data)) as file:
            # Checked before reading: a small compressed file can hold hours of silence.
            seconds = file.frames / file.samplerate
            if seconds > longest_seconds:
                raise UnreadableSound(f"the recording is longer than {longest_seconds:.0f} seconds")
            if seconds < 0.5:
                raise UnreadableSound("the recording is shorter than half a second")
            if not LOWEST_RATE <= file.samplerate <= 1_000_000 or file.channels > 16:
                raise UnreadableSound("unsupported sampling rate or number of channels")
            samples = file.read(dtype="float32", always_2d=True)[:, 0]
            rate = file.samplerate
    except soundfile.LibsndfileError as error:
        raise UnreadableSound("the file is not a readable WAV, FLAC, OGG or MP3 file") from error
    if not np.isfinite(samples).all():
        raise UnreadableSound("the recording contains invalid samples")
    sound = to_mono_16k(samples, rate)
    peak = np.abs(sound).max()
    if peak < 1e-7:
        raise UnreadableSound("the recording is silent")
    return 0.9 * sound / peak  # the clips of the training have the same peak
