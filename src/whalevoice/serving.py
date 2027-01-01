"""Turn the chosen recipe into the model of the service and check that very file."""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from whalevoice import config
from whalevoice.classifier import KILLER, UNSURE, Classifier, decide
from whalevoice.dataset import load_dataset, split_test
from whalevoice.evaluate import scores
from whalevoice.experiments import SERVED, cross_validate, network_predictor, save, softmax
from whalevoice.features import SAMPLE_RATE, normalise

GROUPS = [name for name in config.CLASSES if name not in ("noise", "humpback")]
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9)
THREADS = (1, 2, 4, 8)


def sharpen(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Probabilities after dividing the logits by ``temperature``."""
    return softmax(np.log(np.maximum(probabilities, 1e-12)) / temperature)


def fit_temperature(probabilities: np.ndarray, truth: np.ndarray) -> float:
    """The temperature with the lowest log loss, every class counting the same."""
    weight = 1 / np.bincount(truth, minlength=probabilities.shape[1]).clip(1)[truth]

    def loss(log_temperature: float) -> float:
        p = sharpen(probabilities, np.exp(log_temperature))[np.arange(len(truth)), truth]
        return float(-(weight * np.log(np.maximum(p, 1e-12))).sum())

    return float(np.exp(minimize_scalar(loss, bounds=(-2, 3), method="bounded").x))


def judge(probabilities: np.ndarray, truth: np.ndarray, sure: float) -> dict:
    """What users see: how often there is an answer and how often it is right.

    "Killer whale, group unclear" counts as right for every killer whale, but not as a named group.
    """
    answers = np.array([decide(p, config.CLASSES, sure)[0] for p in probabilities])
    names = np.array(config.CLASSES)[truth]
    killer = np.isin(names, GROUPS)
    right = (answers == names) | ((answers == KILLER) & killer)
    named = np.isin(answers, GROUPS)
    whale = (answers != "noise") & (answers != UNSURE)
    return {
        "answered": float(np.mean(answers != UNSURE)),
        "right_if_answered": float(right[answers != UNSURE].mean()),
        "group_named": float(named[killer].mean()),
        "right_if_group_named": float(right[named].mean()) if named.any() else None,
        "noise_called_whale": float(whale[names == "noise"].mean()),
        "calls_called_noise": float((answers == "noise")[names != "noise"].mean()),
    }


def speed(model: Path, threads: int, repeats: int = 9) -> float:
    """Median seconds for one minute of sound, from the samples to the answers."""
    classifier = Classifier(model, threads)
    minute = np.random.default_rng(0).normal(0, 0.1, 60 * SAMPLE_RATE).astype(np.float32)
    times = []
    for _ in range(repeats + 2):  # the first two are slower
        start = time.perf_counter()
        classifier(minute)
        times.append(time.perf_counter() - start)
    return float(np.median(times[2:]))


def serving_report(sure: float) -> None:
    """Calibrate on the development hydrophones, export, and score the file on the test clips."""
    from whalevoice import network
    from whalevoice.export import export_onnx

    development, test = split_test(load_dataset())
    folds = cross_validate(development, "site", "efficientnet", 0, network_predictor(SERVED))
    temperature = fit_temperature(folds, development.labels)
    calibrated = sharpen(folds, temperature)
    target = config.Settings().model_path
    about = {
        "temperature": round(temperature, 3),
        "sure": sure,
        "trained_clips": len(development.clips),
        "trained_sites": sorted(set(development.sites)),
    }
    error = export_onnx(network.train(development, SERVED), SERVED, about, target)

    classifier = Classifier(target)
    probabilities = classifier.predict(
        normalise(test.decibels.astype(np.float32), SERVED.remove_background)
    )
    save(
        "serving",
        {
            "file_mb": target.stat().st_size / 1e6,
            "largest_difference_to_pytorch": error,
            "temperature": temperature,
            "sure": sure,
            "development": {str(t): judge(calibrated, development.labels, t) for t in THRESHOLDS},
            "test": judge(probabilities, test.labels, sure),
            "test_scores": scores(test.labels, probabilities),
            "cpu_seconds_per_minute_of_sound": {n: speed(target, n) for n in THREADS},
        },
    )
