"""Scores and their uncertainty.

Clips of one day at one site show the same animals, ships and weather, so they are not independent.
Every interval here comes from resampling such encounters, not single clips.
"""

import numpy as np

from whalevoice.config import CLASSES

NOISE = CLASSES.index("noise")
HUMPBACK = CLASSES.index("humpback")


def balanced_accuracy(truth: np.ndarray, predicted: np.ndarray, weight=None) -> float:
    """Mean of the shares of each class that were recognised; guessing gives 1/6."""
    weight = np.ones(len(truth)) if weight is None else weight
    shares = []
    for label in range(len(CLASSES)):
        of_class = weight * (truth == label)
        if of_class.sum() > 0:
            shares.append((of_class * (predicted == label)).sum() / of_class.sum())
    return float(np.mean(shares))


def area_under_roc(positive: np.ndarray, score: np.ndarray, weight=None) -> float:
    """Chance that a positive example gets a higher score than a negative one."""
    weight = np.ones(len(score)) if weight is None else weight
    values, place = np.unique(score, return_inverse=True)
    up = np.bincount(place, weight * positive, len(values))
    down = np.bincount(place, weight * ~positive, len(values))
    if up.sum() == 0 or down.sum() == 0:
        return float("nan")
    below = np.cumsum(down) - down
    return float((up * (below + down / 2)).sum() / (up.sum() * down.sum()))


def _species(labels: np.ndarray) -> np.ndarray:
    """0 noise, 1 humpback, 2 killer whale of any kind."""
    return np.select([labels == NOISE, labels == HUMPBACK], [0, 1], 2)


def scores(truth: np.ndarray, probabilities: np.ndarray, weight=None) -> dict[str, float]:
    """The numbers every model is compared by.

    ``whale_auc`` asks the easier question whether there is a whale at all, ``species`` whether
    noise, humpback and killer whale are told apart, ``ecotype`` which killer whale it is, given
    that it is one.
    """
    weight = np.ones(len(truth)) if weight is None else weight
    predicted = probabilities.argmax(axis=1)
    merged = np.stack(
        [
            probabilities[:, NOISE],
            probabilities[:, HUMPBACK],
            np.delete(probabilities, [NOISE, HUMPBACK], axis=1).sum(axis=1),
        ],
        axis=1,
    )
    killer = _species(truth) == 2
    among_killers = probabilities.copy()
    among_killers[:, [NOISE, HUMPBACK]] = -1
    return {
        "balanced_accuracy": balanced_accuracy(truth, predicted, weight),
        "whale_auc": area_under_roc(truth != NOISE, 1 - probabilities[:, NOISE], weight),
        "species": balanced_accuracy(_species(truth), merged.argmax(axis=1), weight),
        "ecotype": balanced_accuracy(
            truth[killer], among_killers[killer].argmax(axis=1), weight[killer]
        ),
    }


def bootstrap(
    truth: np.ndarray,
    probabilities: list[np.ndarray],
    encounters: np.ndarray,
    rounds: int = 1000,
    seed: int = 0,
) -> list[dict[str, np.ndarray]]:
    """Scores of several models on the same resampled encounters, one array per score."""
    rng = np.random.default_rng(seed)
    _, group = np.unique(encounters, return_inverse=True)
    count = group.max() + 1
    draws: list[dict[str, list[float]]] = [{} for _ in probabilities]
    for _ in range(rounds):
        weight = np.bincount(rng.integers(0, count, count), minlength=count)[group].astype(float)
        for draw, p in zip(draws, probabilities, strict=True):
            for name, value in scores(truth, p, weight).items():
                draw.setdefault(name, []).append(value)
    return [{name: np.array(values) for name, values in draw.items()} for draw in draws]


def interval(values: np.ndarray) -> list[float]:
    """Middle 95 percent."""
    return np.nanpercentile(values, [2.5, 97.5]).tolist()


def confusion(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Number of clips by true class (row) and predicted class (column)."""
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    return matrix
