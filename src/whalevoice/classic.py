"""Classic models on a fixed list of numbers per clip."""

from collections.abc import Callable

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from whalevoice.dataset import Dataset
from whalevoice.features import normalise, summary

MODELS: dict[str, Callable] = {
    "logistic": lambda seed: make_pipeline(
        StandardScaler(), LogisticRegression(alpha=10, class_weight="balanced", max_iter=3000)
    ),
    "svm": lambda seed: make_pipeline(
        StandardScaler(),
        CalibratedClassifierCV(SVC(C=3, class_weight="balanced"), ensemble=False),
    ),
    "forest": lambda seed: RandomForestClassifier(
        500, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=6, random_state=seed
    ),
}


def table(data: Dataset, remove_background: bool) -> np.ndarray:
    """Summary features of all clips."""
    return np.stack(
        [summary(normalise(d.astype(np.float32), remove_background)) for d in data.decibels]
    )


def fit_predict(
    name: str, train: np.ndarray, labels: np.ndarray, test: np.ndarray, seed: int = 0
) -> np.ndarray:
    """Train on one table and return class probabilities for another."""
    return MODELS[name](seed).fit(train, labels).predict_proba(test)
