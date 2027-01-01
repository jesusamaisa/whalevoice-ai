import librosa
import numpy as np
import pytest

from whalevoice.features import (
    BANDS,
    CLIP_SAMPLES,
    FRAMES,
    HIGHEST,
    HOP,
    LOWEST,
    SAMPLE_RATE,
    WINDOW,
    hz_to_mel,
    mel_decibels,
    mel_filters,
    mel_to_hz,
    normalise,
    summary,
)


def noise(seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, CLIP_SAMPLES).astype(np.float32)


def test_filters_and_spectrogram_agree_with_librosa():
    settings = {"sr": SAMPLE_RATE, "n_fft": WINDOW, "n_mels": BANDS, "fmin": LOWEST}
    expected = librosa.filters.mel(**settings, fmax=HIGHEST)
    np.testing.assert_allclose(mel_filters(), expected, atol=1e-6)
    power = librosa.feature.melspectrogram(
        y=noise(), **settings, fmax=HIGHEST, hop_length=HOP, center=False
    )
    np.testing.assert_allclose(mel_decibels(noise()), 10 * np.log10(power + 1e-10), atol=1e-2)


def test_mel_scale_is_invertible():
    hz = np.array([10.0, 999, 1000, 1001, 7600])
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(hz)), hz)


def test_shapes():
    picture = normalise(mel_decibels(noise()))
    assert picture.shape == (BANDS, FRAMES)
    assert summary(picture).shape == (108,)
    assert np.isfinite(summary(picture)).all()


def test_background_removal_cancels_the_response_of_the_recorder():
    sound = noise()
    colour = np.linspace(-30, 10, BANDS)[:, None]  # a hydrophone that is deaf to low sounds
    flat, coloured = mel_decibels(sound), mel_decibels(sound) + colour
    np.testing.assert_allclose(normalise(flat), normalise(coloured), atol=1e-4)
    assert np.abs(normalise(flat, False) - normalise(coloured, False)).max() > 0.5


@pytest.mark.parametrize("remove_background", [True, False])
def test_volume_does_not_matter_and_silence_is_harmless(remove_background):
    loud = normalise(mel_decibels(noise()), remove_background)
    quiet = normalise(mel_decibels(0.05 * noise()), remove_background)
    np.testing.assert_allclose(loud, quiet, atol=1e-3)
    silent = normalise(mel_decibels(np.zeros(CLIP_SAMPLES)), remove_background)
    assert np.all(silent == 0)
