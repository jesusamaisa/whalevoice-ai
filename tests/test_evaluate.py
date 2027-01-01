import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from whalevoice.evaluate import (
    area_under_roc,
    balanced_accuracy,
    bootstrap,
    confusion,
    interval,
    scores,
)


@pytest.fixture
def example():
    rng = np.random.default_rng(1)
    truth = rng.integers(0, 6, 400)
    probabilities = rng.dirichlet(np.ones(6), 400)
    probabilities[np.arange(400), truth] += 0.3
    return truth, probabilities / probabilities.sum(axis=1, keepdims=True)


def test_scores_agree_with_scikit_learn(example):
    truth, probabilities = example
    predicted = probabilities.argmax(axis=1)
    assert balanced_accuracy(truth, predicted) == pytest.approx(
        balanced_accuracy_score(truth, predicted)
    )
    rounded = probabilities[:, 0].round(1)  # many ties
    assert area_under_roc(truth == 0, rounded) == pytest.approx(roc_auc_score(truth == 0, rounded))


def test_weights_mean_repetition(example):
    truth, probabilities = example
    times = np.random.default_rng(0).integers(0, 4, len(truth))
    repeated = scores(np.repeat(truth, times), np.repeat(probabilities, times, axis=0))
    assert scores(truth, probabilities, times.astype(float)) == pytest.approx(repeated)


def test_the_easier_questions():
    # Right about "killer whale", wrong about which; right about noise; right about humpback.
    truth = np.array([2, 3, 0, 1])
    probabilities = np.array(
        [
            [0.1, 0.1, 0.2, 0.3, 0.2, 0.1],
            [0.3, 0.1, 0.1, 0.25, 0.15, 0.1],  # noise is the top class, killer whales win together
            [0.9, 0.1, 0, 0, 0, 0],
            [0.2, 0.5, 0.1, 0.1, 0.1, 0],
        ]
    )
    result = scores(truth, probabilities)
    assert result["species"] == 1
    assert result["whale_auc"] == 1
    assert result["ecotype"] == 0.5
    assert result["balanced_accuracy"] == 0.5


def test_intervals_are_wider_when_clips_depend_on_each_other(example):
    truth, probabilities = example
    alone = np.arange(len(truth)).astype(str)
    groups = (np.argsort(np.argsort(probabilities[np.arange(len(truth)), truth])) // 40).astype(str)
    (free,) = bootstrap(truth, [probabilities], alone, rounds=200)
    (tied,) = bootstrap(truth, [probabilities], groups, rounds=200)
    width = [np.diff(interval(d["balanced_accuracy"]))[0] for d in (free, tied)]
    assert width[1] > 1.5 * width[0]


def test_confusion_counts_every_clip(example):
    truth, probabilities = example
    matrix = confusion(truth, probabilities.argmax(axis=1))
    assert matrix.sum() == len(truth)
    np.testing.assert_array_equal(matrix.sum(axis=1), np.bincount(truth, minlength=6))
