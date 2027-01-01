"""Check whether the published marks lie on the sounds they describe.

A clip is active where its spectrogram rises above the background. If the marks of a site are
right, the activity is highest inside them; if it is highest when all marks are moved by a second,
they are a second off. At Carmanah Point this is the case for the recordings of March 2022.

It was found after the test had been run. The clip list and the test set stay as they were; the
test report shows what the score is without the clips that miss their call.
"""

from collections import defaultdict

import numpy as np

from whalevoice import config
from whalevoice.catalogue import CLIP_SECONDS, SITES, Annotation, Clip, read_annotations
from whalevoice.dataset import Dataset
from whalevoice.features import FRAMES, HOP, WINDOW, normalise

LATE_RECORDINGS = "dfo_wdlp/audio/carmanahpt/ST6249.2203"  # March 2022
LATE_SECONDS = 1.05  # measured with `mark_shift`, see reports/marks.json
SHIFTS = np.round(np.arange(-1.5, 1.51, 0.05), 2)
FRAME_TIMES = (np.arange(FRAMES) * HOP + WINDOW / 2) / 16_000
LEAST_CLIPS = 30


def delay(source: str) -> float:
    """Seconds by which the marks of a recording are late."""
    return LATE_SECONDS if source.startswith(LATE_RECORDINGS) else 0.0


def marks_by_source() -> dict[str, list[Annotation]]:
    """All published marks, by the path of their recording."""
    marks = defaultdict(list)
    for row in read_annotations(config.RAW / "annotations.csv"):
        marks[f"{SITES[row.dataset][1]}/{row.file}"].append(row)
    return marks


def seconds_inside(clip: Clip, marks: list[Annotation]) -> float:
    """Longest stretch of a call of the clip's class inside the clip, with corrected marks."""
    late = delay(clip.source)
    return max(
        (
            min(m.end - late, clip.start + CLIP_SECONDS) - max(m.begin - late, clip.start)
            for m in marks
            if m.label == clip.label
        ),
        default=0.0,
    )


def activity(decibels: np.ndarray) -> np.ndarray:
    """Loudness above the background per frame, as z-scores, for spectrograms ``(clips, ...)``."""
    above = 20 * normalise(decibels.astype(np.float32)) - 8
    level = np.clip(above, 0, 20)[:, 12:].mean(axis=1)  # without the lowest bands, ships and wind
    level = level - level.mean(axis=1, keepdims=True)
    return level / np.maximum(level.std(axis=1, keepdims=True), 1e-6)


def mark_shift(level: np.ndarray, marks: list[list[tuple[float, float]]]) -> dict[str, float]:
    """The shift of all marks that fits the sounds best, and how well both positions fit.

    ``marks`` holds begin and end relative to the clip. The fit is the mean activity inside the
    marks minus the activity outside.
    """
    fit = []
    for shift in SHIFTS:
        differences = []
        for clip, pairs in zip(level, marks, strict=True):
            inside = np.zeros(FRAMES, dtype=bool)
            for begin, end in pairs:
                inside |= (begin + shift <= FRAME_TIMES) & (end + shift >= FRAME_TIMES)
            if 5 < inside.sum() < FRAMES - 5:
                differences.append(clip[inside].mean() - clip[~inside].mean())
        fit.append(np.mean(differences) if differences else -np.inf)
    best = int(np.argmax(fit))
    return {
        "shift": float(SHIFTS[best]),
        "fit": float(fit[best]),
        "fit_unmoved": float(fit[int(np.argmin(np.abs(SHIFTS)))]),
    }


def marks_report(data: Dataset) -> dict:
    """Best shift per site and month, for all months with enough whale clips."""
    published = marks_by_source()
    groups = defaultdict(list)
    for i, clip in enumerate(data.clips):
        if clip.label != "noise":
            groups[clip.site, clip.day[:7]].append(i)
    report: dict[str, dict] = defaultdict(dict)
    for (site, month), members in sorted(groups.items()):
        if len(members) < LEAST_CLIPS:
            continue
        relative = [
            [
                (m.begin - data.clips[i].start, m.end - data.clips[i].start)
                for m in published[data.clips[i].source]
            ]
            for i in members
        ]
        shift = mark_shift(activity(data.decibels[members]), relative)
        report[site][month] = {"clips": len(members), **shift}
    return report
