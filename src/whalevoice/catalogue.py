"""Choose the clips of the project from the public annotation table.

The source holds more than 1.5 TB of recordings. Every clip is three seconds long, so the list
written here, ``configs/clips.csv``, decides which few seconds are downloaded.
"""

import csv
import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

CLIP_SECONDS = 3.0

# Recorders of one project in one body of water count as one site: same people, same instrument,
# same background. Left out are the Alaskan field recordings, the only source of southern Alaska
# residents (nobody could tell the whale from the recorder there), and SIMRES, whose files are
# 40 MB for five minutes of one pod that five other sites recorded as well.
SITES = {
    "NorthBc": ("north_bc", "dfo_crp/audio/northbc"),
    "WVanIsl": ("west_vancouver_island", "dfo_crp/audio/wvanisl"),
    "CarmanahPt": ("carmanah_point", "dfo_wdlp/audio/carmanahpt"),
    "StrGeoN1": ("strait_of_georgia", "dfo_wdlp/audio/strgeon1"),
    "StrGeoN2": ("strait_of_georgia", "dfo_wdlp/audio/strgeon1"),
    "StrGeoS1": ("strait_of_georgia", "dfo_wdlp/audio/strgeos1"),
    "StrGeoS2": ("strait_of_georgia", "dfo_wdlp/audio/strgeos1"),
    "SwanChan": ("swanson_channel", "dfo_wdlp/audio/swanchan"),
    "orcasound_lab": ("orcasound", "orcasound/audio/orcasound_lab"),
    "port_townsend": ("orcasound", "orcasound/audio/port_townsend"),
    "bush_point": ("orcasound", "orcasound/audio/bush_point"),
    "BarkleyCanyon": ("barkley_canyon", "onc/audio/barkleycanyon"),
    "Cpe_Elz": ("cape_elizabeth", "scripps/audio/ce"),
    "Quin_Can": ("quinault_canyon", "scripps/audio/qc"),
    "BoundaryPass": ("boundary_pass", "vfpa/audio/boundarypass"),
    "HaroStraitNorth": ("haro_strait", "vfpa/audio/vfpa-harostrait-nb"),
    "HaroStraitSouth": ("haro_strait", "vfpa/audio/vfpa-harostrait-sb"),
    "StraitofGeorgia": ("roberts_bank", "vfpa/audio/straitofgeorgia_globus-robertsbank"),
    "LimeKiln": ("lime_kiln", "smru/audio/lime-kiln"),
    "HE_67391498": ("alaska", "uaf/audio/he"),
    "HE_67424266": ("alaska", "uaf/audio/he"),
    "KB_5354": ("alaska", "uaf/audio/kb"),
    "KB_67383303": ("alaska", "uaf/audio/kb"),
    "KB_67424266": ("alaska", "uaf/audio/kb"),
    "MS_5360": ("alaska", "uaf/audio/ms"),
    "MS_6897": ("alaska", "uaf/audio/ms"),
    "MS_671879205": ("alaska", "uaf/audio/ms"),
    "RB_335826997": ("alaska", "uaf/audio/rb"),
    "RB_67424266": ("alaska", "uaf/audio/rb"),
}
# Fixed before any model was trained. Together they contain all six classes.
TEST_SITES = ("carmanah_point", "haro_strait", "lime_kiln", "alaska")

ECOTYPES = {
    "SRKW": "southern_resident",
    "NRKW": "northern_resident",
    "TKW": "transient",
    "OKW": "offshore",
}
PER_SITE = {"noise": 150, "northern_resident": 450, "offshore": 450}  # others: 220
PER_FILE = {"northern_resident": 15, "offshore": 15}  # others: 5
PER_DAY = {"northern_resident": 90, "offshore": 200}  # others: 50
BACKGROUND_PER_SITE = 150
# Sampled at 256 kHz with 24 bits, a clip from these two sites costs 2.6 MB. They get half as many.
EXPENSIVE_SITES = ("strait_of_georgia", "swanson_channel")


@dataclass(frozen=True)
class Clip:
    """Three seconds of one recording."""

    id: str
    label: str
    site: str
    day: str
    source: str  # path of the recording below the data set folder
    start: float  # seconds from the beginning of the file
    background: bool  # True: nobody annotated anything here; False: centred on an annotation


@dataclass(frozen=True)
class Annotation:
    """One marked sound."""

    dataset: str
    file: str
    day: str
    begin: float
    end: float
    label: str  # a class name, or "other" for sounds that must not appear in a clip


def read_annotations(path: Path) -> Iterator[Annotation]:
    """Rows of the published table at the sites used here."""
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["Dataset"] not in SITES:
                continue
            species = row["ClassSpecies"]
            if species == "KW":
                label = ECOTYPES.get(row["Ecotype"], "other")
                if row["KW_certain"] != "1":
                    label = "other"
            else:
                label = {"HW": "humpback", "AB": "noise"}.get(species, "other")
            begin, end = float(row["FileBeginSec"]), float(row["FileEndSec"])
            if row["AnnotationLevel"] == "File":
                begin, end = 0.0, 60.0
            yield Annotation(
                row["Dataset"], row["Soundfile"], row["UTC"][:10], begin, max(begin, end), label
            )


def call_windows(rows: list[Annotation], rng: np.random.Generator) -> Iterator[tuple[str, float]]:
    """Clip candidates of one recording: label and start, without overlap, in random order.

    The annotated sound lies anywhere in the clip, so that its position carries no information. A
    clip never contains sounds of two classes or sounds that could not be identified.
    """
    begins = np.array([r.begin for r in rows])
    ends = np.array([r.end for r in rows])
    labels = np.array([r.label for r in rows])
    taken: list[float] = []
    for i in rng.permutation(len(rows)):
        if labels[i] == "other":
            continue
        if ends[i] - begins[i] >= CLIP_SECONDS:
            start = rng.uniform(begins[i], ends[i] - CLIP_SECONDS)
        else:
            start = rng.uniform(ends[i] - CLIP_SECONDS, begins[i])
        start = max(round(float(start), 2), 0.0)
        inside = (begins < start + CLIP_SECONDS) & (ends > start)
        if (labels[inside] != labels[i]).any() or any(abs(start - t) < CLIP_SECONDS for t in taken):
            continue
        taken.append(start)
        yield str(labels[i]), start


def background_window(rows: list[Annotation], rng: np.random.Generator) -> float | None:
    """Start of a clip that is at least five seconds away from every annotation, if there is one."""
    begins = np.array([r.begin for r in rows])
    ends = np.array([r.end for r in rows])
    for start in rng.uniform(0, max(ends.max() - CLIP_SECONDS, 0.01), 40):
        if ((begins > start + CLIP_SECONDS + 5) | (ends < start - 5)).all():
            return round(float(start), 2)
    return None


def choose_clips(
    annotations: Iterable[Annotation], available: set[str], seed: int = 0
) -> list[Clip]:
    """Draw a varied selection: few clips per recording and day, all sites, all classes.

    ``available`` holds the paths of the published recordings; a few annotated files are missing.
    """
    rng = np.random.default_rng(seed)
    by_file: dict[tuple[str, str], list[Annotation]] = defaultdict(list)
    for a in annotations:
        if f"{SITES[a.dataset][1]}/{a.file}" in available:
            by_file[a.dataset, a.file].append(a)
    used: Counter[tuple[str, ...]] = Counter()
    clips: list[Clip] = []

    def add(label: str, start: float, first: Annotation, background: bool) -> None:
        site, folder = SITES[first.dataset]
        source = f"{folder}/{first.file}"
        name = hashlib.sha256(f"{source} {start}".encode()).hexdigest()[:12]
        clips.append(Clip(name, label, site, first.day, source, start, background))

    files = [by_file[key] for key in sorted(by_file)]
    for position in rng.permutation(len(files)):
        rows = files[position]
        first = rows[0]
        site = SITES[first.dataset][0]
        share = 0.5 if site in EXPENSIVE_SITES else 1
        in_file: Counter[str] = Counter()
        for label, start in call_windows(rows, rng):
            if (
                used[site, label] >= PER_SITE.get(label, 220) * share
                or used[site, label, first.day] >= PER_DAY.get(label, 50)
                or in_file[label] >= PER_FILE.get(label, 5)
            ):
                continue
            in_file[label] += 1
            used[site, label] += 1
            used[site, label, first.day] += 1
            add(label, start, first, background=False)
        whales = set(in_file) - {"noise"}
        if whales and used[site, "background"] < BACKGROUND_PER_SITE * share:
            start = background_window(rows, rng)
            if start is not None:
                used[site, "background"] += 1
                add("noise", start, first, background=True)
    return sorted(clips, key=lambda c: (c.site, c.source, c.start))


def write_clips(clips: list[Clip], path: Path) -> None:
    """Save the list."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        table = csv.DictWriter(file, [f.name for f in fields(Clip)], lineterminator="\n")
        table.writeheader()
        table.writerows(asdict(c) | {"background": int(c.background)} for c in clips)


def read_clips(path: Path) -> list[Clip]:
    """Load the list."""
    with path.open(encoding="utf-8", newline="") as file:
        return [
            Clip(**(row | {"start": float(row["start"]), "background": row["background"] == "1"}))
            for row in csv.DictReader(file)
        ]
