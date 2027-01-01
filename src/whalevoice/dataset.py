"""Spectrograms, labels and groups of all clips."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile

from whalevoice import config
from whalevoice.catalogue import TEST_SITES, Clip, read_clips
from whalevoice.features import BANDS, CLIP_SAMPLES, FRAMES, mel_decibels


@dataclass(frozen=True)
class Dataset:
    """Clips with their spectrograms in decibels, in the same order."""

    clips: list[Clip]
    decibels: np.ndarray  # (clips, BANDS, FRAMES)

    @property
    def labels(self) -> np.ndarray:
        """Class index of every clip."""
        return np.array([config.CLASSES.index(c.label) for c in self.clips])

    @property
    def sites(self) -> np.ndarray:
        """Recording site of every clip."""
        return np.array([c.site for c in self.clips])

    @property
    def encounters(self) -> np.ndarray:
        """Site and day: clips that share them show the same animals, weather and ships."""
        return np.array([f"{c.site} {c.day}" for c in self.clips])

    def select(self, chosen: np.ndarray) -> "Dataset":
        """The clips where ``chosen`` is true."""
        return Dataset(
            [c for c, keep in zip(self.clips, chosen, strict=True) if keep], self.decibels[chosen]
        )


def _spectrogram(path: Path) -> np.ndarray:
    sound, _ = soundfile.read(path, dtype="float32")
    if len(sound) != CLIP_SAMPLES:
        raise ValueError(f"{path} has {len(sound)} samples")
    return mel_decibels(sound).astype(np.float16)


def load_dataset() -> Dataset:
    """Read all clips; the spectrograms are computed once and cached."""
    clips = read_clips(config.CLIP_LIST)
    names = np.array([c.id for c in clips])
    cache = config.CACHE / "decibels.npz"
    if cache.exists():
        with np.load(cache) as stored:
            if np.array_equal(stored["names"], names):
                return Dataset(clips, stored["decibels"])
    missing = [c.id for c in clips if not (config.CLIPS / f"{c.id}.flac").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips are missing, run: whalevoice download")
    with ProcessPoolExecutor(6) as pool:
        paths = (config.CLIPS / f"{name}.flac" for name in names)
        decibels = np.stack(list(pool.map(_spectrogram, paths, chunksize=100)))
    if decibels.shape[1:] != (BANDS, FRAMES):
        raise ValueError(f"unexpected spectrogram shape {decibels.shape}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=names, decibels=decibels)
    return Dataset(clips, decibels)


def split_test(data: Dataset) -> tuple[Dataset, Dataset]:
    """Development data and the hydrophones that are only used for the final numbers."""
    test = np.isin(data.sites, TEST_SITES)
    return data.select(~test), data.select(test)
