"""Find whale calls in a recording of any length with the exported model."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime

from whalevoice.features import CLIP_SAMPLES, FRAMES, HOP, SAMPLE_RATE, mel_decibels, normalise

CELL = FRAMES // 3  # frames; about one second. A window of three cells moves on by one cell.
CELL_SECONDS = CELL * HOP / SAMPLE_RATE
KILLER, UNSURE = "killer_whale", "unsure"


@dataclass(frozen=True)
class Segment:
    """A stretch of the recording with one answer."""

    start: float
    end: float
    label: str
    probability: float


@dataclass(frozen=True)
class Scan:
    """Result for one recording."""

    seconds: float
    probabilities: np.ndarray  # (cells, classes)
    segments: list[Segment]
    decibels: np.ndarray  # mel spectrogram, (bands, frames)


class Classifier:
    """The exported network with its calibration, run by ONNX Runtime."""

    def __init__(self, path: Path, threads: int = 0) -> None:
        """Load the model; the settings of the training travel inside the file."""
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        stored = self._session.get_modelmeta().custom_metadata_map
        self.about: dict = json.loads(stored["whalevoice"])
        self.classes: list[str] = self.about["classes"]

    def predict(self, pictures: np.ndarray) -> np.ndarray:
        """Calibrated class probabilities of normalised spectrograms ``(clips, BANDS, FRAMES)``."""
        parts = [pictures[i : i + 32, None] for i in range(0, len(pictures), 32)]
        logits = np.concatenate([self._session.run(None, {"picture": p})[0] for p in parts])
        logits = logits / self.about["temperature"]
        shares = np.exp(logits - logits.max(axis=1, keepdims=True))
        return shares / shares.sum(axis=1, keepdims=True)

    def decide(self, probabilities: np.ndarray) -> tuple[str, float]:
        """The most precise answer that is still likely enough.

        The group of a killer whale is only named if it is clear; otherwise the answer is just
        "killer whale". If not even the species is clear, the answer is "unsure".
        """
        species = {name: probabilities[self.classes.index(name)] for name in ("noise", "humpback")}
        groups = {
            name: p
            for name, p in zip(self.classes, probabilities, strict=True)
            if name not in species
        }
        species[KILLER] = sum(groups.values())
        best = max(species, key=species.get)
        if species[best] < self.about["sure"]:
            return UNSURE, float(species[best])
        group = max(groups, key=groups.get)
        if best == KILLER and groups[group] >= self.about["sure"]:
            return group, float(groups[group])
        return best, float(species[best])

    def __call__(self, sound: np.ndarray) -> Scan:
        """Classify every second of a 16 kHz recording."""
        seconds = len(sound) / SAMPLE_RATE
        if len(sound) < CLIP_SAMPLES:  # repeat short recordings until they fill a window
            sound = np.resize(sound, CLIP_SAMPLES)
        decibels = mel_decibels(sound)
        last = decibels.shape[1] - FRAMES
        starts = np.append(np.arange(0, last, CELL), last)
        windows = np.stack([decibels[:, s : s + FRAMES] for s in starts])
        by_window = self.predict(normalise(windows, self.about["remove_background"]))
        cells = self._average(by_window, starts, max(round(seconds / CELL_SECONDS), 1))
        return Scan(seconds, cells, self._merge(cells, seconds), decibels)

    @staticmethod
    def _average(by_window: np.ndarray, starts: np.ndarray, count: int) -> np.ndarray:
        """Mean of all windows that contain the middle of a cell."""
        middles = (np.arange(count) + 0.5) * CELL
        covers = (starts[None] <= middles[:, None]) & (middles[:, None] < starts[None] + FRAMES)
        covers[~covers.any(axis=1), -1] = True
        return covers @ by_window / covers.sum(axis=1, keepdims=True)

    def _merge(self, cells: np.ndarray, seconds: float) -> list[Segment]:
        answers = [self.decide(p) for p in cells]
        edges = np.linspace(0, seconds, len(cells) + 1)
        segments: list[Segment] = []
        first = 0
        for i in range(1, len(cells) + 1):
            if i == len(cells) or answers[i][0] != answers[first][0]:
                mean = float(np.mean([p for _, p in answers[first:i]]))
                segments.append(
                    Segment(float(edges[first]), float(edges[i]), answers[first][0], mean)
                )
                first = i
        return segments
