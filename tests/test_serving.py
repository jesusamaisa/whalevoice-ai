import numpy as np
import pytest

from whalevoice.config import CLASSES
from whalevoice.serving import fit_temperature, judge, sharpen


def test_temperature_undoes_overconfidence():
    rng = np.random.default_rng(0)
    honest = rng.dirichlet(np.ones(6) * 0.5, 6000)
    truth = np.array([rng.choice(6, p=p) for p in honest])
    assert fit_temperature(honest, truth) == pytest.approx(1, abs=0.1)
    assert fit_temperature(sharpen(honest, 1 / 3), truth) == pytest.approx(3, abs=0.3)


def test_judge_counts_what_users_see():
    rows = {
        "noise": ([0.9, 0.1, 0, 0, 0, 0], [0.1, 0.9, 0, 0, 0, 0]),  # right, false alarm
        "southern_resident": ([0, 0, 0.9, 0.1, 0, 0], [0, 0, 0.5, 0.5, 0, 0]),  # named, unnamed
        "offshore": ([0, 0, 0, 0, 0.9, 0.1], [0.5, 0, 0, 0, 0, 0.5]),  # wrong group, unsure
    }
    truth = np.array([CLASSES.index(name) for name in rows for _ in range(2)])
    seen = judge(np.array([p for pair in rows.values() for p in pair]), truth, 0.7)
    assert seen["answered"] == pytest.approx(5 / 6)
    assert seen["right_if_answered"] == pytest.approx(3 / 5)
    assert seen["group_named"] == pytest.approx(2 / 4)
    assert seen["right_if_group_named"] == pytest.approx(1 / 2)
    assert seen["noise_called_whale"] == pytest.approx(1 / 2)
    assert seen["calls_called_noise"] == 0
