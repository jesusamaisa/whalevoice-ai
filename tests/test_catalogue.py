import numpy as np
import pytest

from whalevoice.catalogue import (
    CLIP_SECONDS,
    SITES,
    TEST_SITES,
    Annotation,
    background_window,
    call_windows,
    choose_clips,
    read_annotations,
    read_clips,
    write_clips,
)
from whalevoice.config import CLASSES, CLIP_LIST


def sound(begin, end, label="humpback", file="a.flac", day="2020-01-01"):
    return Annotation("WVanIsl", file, day, begin, end, label)


def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("length", [0.3, 2.9, 3.0, 12.0])
def test_a_clip_overlaps_its_annotation_as_far_as_possible(length):
    for seed in range(20):
        windows = list(call_windows([sound(20, 20 + length)], np.random.default_rng(seed)))
        ((_, start),) = windows
        overlap = min(start + CLIP_SECONDS, 20 + length) - max(start, 20)
        assert overlap == pytest.approx(min(length, CLIP_SECONDS), abs=0.02)


def test_a_clip_never_mixes_classes_or_contains_unidentified_sounds():
    kinds = ["humpback", "transient", "other"]
    for seed in range(50):
        random = np.random.default_rng(seed)
        begins = np.sort(random.uniform(0, 120, 40))
        rows = [sound(b, b + random.uniform(0.1, 4), random.choice(kinds)) for b in begins]
        for label, start in call_windows(rows, random):
            inside = {r.label for r in rows if r.begin < start + CLIP_SECONDS and r.end > start}
            assert inside == {label}
            assert label != "other"


def test_clips_of_one_recording_do_not_overlap():
    rows = [sound(10 + i / 2, 10.3 + i / 2) for i in range(60)]
    starts = sorted(start for _, start in call_windows(rows, rng()))
    assert len(starts) > 3
    assert min(np.diff(starts)) >= CLIP_SECONDS


def test_background_keeps_its_distance():
    rows = [sound(30, 31), sound(60, 61)]
    for seed in range(20):
        start = background_window(rows, np.random.default_rng(seed))
        assert all(r.begin > start + CLIP_SECONDS + 5 or r.end < start - 5 for r in rows)
    assert background_window([sound(i, i + 1) for i in range(60)], rng()) is None


def test_limits_per_recording_and_missing_files():
    rows = [sound(10 * i, 10 * i + 1) for i in range(1, 50)] + [sound(5, 6, file="gone.flac")]
    clips = choose_clips(rows, {"dfo_crp/audio/wvanisl/a.flac"})
    assert sum(c.label == "humpback" for c in clips) == 5
    assert {c.source for c in clips} == {"dfo_crp/audio/wvanisl/a.flac"}


def test_the_table_is_read_with_the_documented_labels(tmp_path):
    header = (
        "Soundfile,Dataset,FileEndSec,UTC,FileBeginSec,ClassSpecies,KW_certain,Ecotype,"
        "AnnotationLevel\n"
    )
    rows = [
        "a.wav,LimeKiln,2,2020-01-01 10:00:00,1,KW,1,SRKW,Call",
        "a.wav,LimeKiln,4,2020-01-01 10:00:00,3,KW,0,SRKW,Call",
        "a.wav,LimeKiln,6,2020-01-01 10:00:00,5,KW,1,NA,Call",
        "a.wav,LimeKiln,8,2020-01-01 10:00:00,7,HW,NA,NA,Call",
        "b.wav,bush_point,0,2020-01-01 10:00:00,0,AB,NA,NA,File",
        "c.wav,Field_HTI,8,2020-01-01 10:00:00,7,KW,1,SAR,Call",
    ]
    (tmp_path / "t.csv").write_text(header + "\n".join(rows), encoding="utf-8")
    result = list(read_annotations(tmp_path / "t.csv"))
    labels = [a.label for a in result]
    assert labels == ["southern_resident", "other", "other", "humpback", "noise"]
    assert (result[-1].begin, result[-1].end) == (0, 60)


def test_the_list_survives_a_round_trip(tmp_path):
    clips = choose_clips([sound(20, 21)], {"dfo_crp/audio/wvanisl/a.flac"})
    write_clips(clips, tmp_path / "clips.csv")
    assert read_clips(tmp_path / "clips.csv") == clips


def test_the_published_list():
    clips = read_clips(CLIP_LIST)
    assert len({c.id for c in clips}) == len(clips)
    sites = {site for site, _ in SITES.values()}
    assert {c.site for c in clips} == sites
    assert set(TEST_SITES) < sites
    for group in (set(TEST_SITES), sites - set(TEST_SITES)):
        assert {c.label for c in clips if c.site in group} == set(CLASSES)
