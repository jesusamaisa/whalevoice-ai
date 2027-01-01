"""Examples for the demo page: longer passages from the test hydrophones with their annotations.

They are picked by the annotations alone, before any model has heard them. A passage where the
model is wrong stays in.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile

from whalevoice import config
from whalevoice.audio import SAMPLE_RATE
from whalevoice.catalogue import SITES, Annotation, read_annotations
from whalevoice.download import cut, list_recordings, piece_reader
from whalevoice.marks import delay

SECONDS = 40.0
MARGIN = 0.25  # read a little more, so that the filters do not start inside the passage
# One hydrophone per class; each belongs to a test site.
WANTED = {
    "humpback": ("Humpback", "CarmanahPt"),
    "southern_resident": ("Southern residents", "HaroStraitNorth"),
    "northern_resident": ("Northern residents", "CarmanahPt"),
    "transient": ("Transients", "KB_67424266"),
    "offshore": ("Offshores", "MS_6897"),
    "noise": ("No whale", "LimeKiln"),
}
TARGET = Path(__file__).parent / "static" / "samples"


def best_passage(files: dict[str, list[Annotation]], label: str) -> tuple[str, float]:
    """The file and start with most annotated calls of one class and nothing else.

    For noise, a stretch between the annotations of a recording in which whales do occur.
    """
    best = (-1.0, "", 0.0)
    for name in sorted(files):
        rows = files[name]
        begins = np.array([row.begin for row in rows])
        ends = np.array([row.end for row in rows])
        foreign = np.array([row.label != label for row in rows])
        marked = np.zeros(int(ends.max() * 10) + 1, dtype=bool)  # tenths of a second
        for begin, end in zip(begins, ends, strict=True):
            marked[int(begin * 10) : int(end * 10)] = True
        total = np.append(0, marked.cumsum())
        for start in np.arange(0, max(ends.max() - SECONDS, 0), 5.0):
            near = (begins < start + SECONDS + 5) & (ends > start - 5)
            if label == "noise":
                if not near.any():
                    return name, float(start)
            elif near.any() and not foreign[near].any():
                # Calls that fill the whole passage would show nothing but one long answer.
                first, last = int(start * 10), int((start + SECONDS) * 10)
                share = (total[last] - total[first]) / (last - first)
                best = max(best, (min(share, 1.2 - share), name, float(start)))
    if best[0] < 0:
        raise LookupError(f"no passage for {label}")
    return best[1], best[2]


def make_samples() -> None:
    """Write the sound files, their description for the page and the list of sources."""
    available = list_recordings()
    by_dataset: dict[str, dict[str, list[Annotation]]] = defaultdict(lambda: defaultdict(list))
    for row in read_annotations(config.RAW / "annotations.csv"):
        if f"{SITES[row.dataset][1]}/{row.file}" in available:
            by_dataset[row.dataset][row.file].append(row)
    TARGET.mkdir(parents=True, exist_ok=True)
    described = []
    for label, (title, dataset) in WANTED.items():
        files = by_dataset[dataset]
        name, start = best_passage(files, label)
        site, folder = SITES[dataset]
        begin = max(start - MARGIN, 0)
        samples, rate = piece_reader(f"{folder}/{name}")(begin, start + SECONDS + MARGIN)
        sound = cut(samples, rate, start - begin, SECONDS)
        soundfile.write(TARGET / f"{label}.flac", sound, SAMPLE_RATE, subtype="PCM_16")
        late = start + delay(f"{folder}/{name}")
        calls = [(r.begin - late, r.end - late) for r in files[name] if r.label == label != "noise"]
        described.append(
            {
                "file": f"{label}.flac",
                "title": title,
                "label": label,
                "site": site,
                "day": files[name][0].day,
                "source": f"{folder}/{name}",
                "start": start,
                "annotations": sorted(
                    [round(max(begin, 0), 2), round(min(end, SECONDS), 2)]
                    for begin, end in calls
                    if begin < SECONDS and end > 0
                ),
            }
        )
    text = json.dumps(described, indent=1) + "\n"
    (TARGET / "samples.json").write_text(text, encoding="utf-8", newline="\n")
