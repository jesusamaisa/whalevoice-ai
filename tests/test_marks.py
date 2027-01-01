import numpy as np
import pytest

from whalevoice.catalogue import Annotation, Clip
from whalevoice.features import BANDS, FRAMES
from whalevoice.marks import (
    FRAME_TIMES,
    LATE_RECORDINGS,
    LATE_SECONDS,
    activity,
    delay,
    mark_shift,
    seconds_inside,
)


@pytest.mark.parametrize("late", [0.0, 0.6, -0.4])
def test_finds_by_how_much_marks_are_off(late):
    rng = np.random.default_rng(0)
    decibels = rng.normal(-60, 2, (20, BANDS, FRAMES))
    marks = []
    for picture in decibels:
        begin = rng.uniform(0.8, 1.6)
        picture[30:50, (begin <= FRAME_TIMES) & (begin + 0.5 >= FRAME_TIMES)] += 30
        marks.append([(begin + late, begin + 0.5 + late)])
    result = mark_shift(activity(decibels), marks)
    assert result["shift"] == pytest.approx(-late, abs=0.06)
    assert result["fit"] >= result["fit_unmoved"]


def call(begin: float, end: float, label: str = "transient") -> Annotation:
    return Annotation("CarmanahPt", "file.wav", "2022-03-08", begin, end, label)


def clip(source: str) -> Clip:
    return Clip("id", "transient", "carmanah_point", "2022-03-08", source, 10.0, False)


def test_only_the_recordings_of_march_2022_have_late_marks():
    assert delay(LATE_RECORDINGS + "08174941.wav") == LATE_SECONDS
    assert delay("dfo_wdlp/audio/carmanahpt/ST6249.220629235447.wav") == 0


def test_a_late_mark_can_hide_that_the_call_is_outside_the_clip():
    marks = [call(10.1, 10.9), call(11.0, 12.5, "humpback")]
    assert seconds_inside(clip("elsewhere.wav"), marks) == pytest.approx(0.8)
    assert seconds_inside(clip(LATE_RECORDINGS + "08174941.wav"), marks) < 0
