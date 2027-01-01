"""All comparisons, first on the development hydrophones, then once on the test hydrophones."""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, replace

import numpy as np

from whalevoice import classic, config
from whalevoice.dataset import Dataset, load_dataset, split_test
from whalevoice.evaluate import bootstrap, confusion, interval, scores
from whalevoice.marks import marks_by_source, marks_report, seconds_inside
from whalevoice.network import Recipe
from whalevoice.split import KINDS, halves

Predictor = Callable[[Dataset, Dataset], np.ndarray]  # train on the first, predict the second
SERVED = Recipe()
SEEDS = (0, 1, 2)
NETWORKS = {
    "cnn_small": replace(SERVED, backbone="small"),
    "efficientnet": SERVED,
    "efficientnet_no_pretraining": replace(SERVED, pretrained=False),
    "efficientnet_background_kept": replace(SERVED, remove_background=False),
    "efficientnet_no_mixing": replace(SERVED, mix_noise=False),
}


def softmax(logits: np.ndarray) -> np.ndarray:
    """Probabilities from logits."""
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


def classic_predictor(name: str, remove_background: bool) -> Predictor:
    """A classic model on summary features."""

    def run(train: Dataset, test: Dataset) -> np.ndarray:
        tables = (classic.table(d, remove_background) for d in (train, test))
        return classic.fit_predict(name, next(tables), train.labels, next(tables))

    return run


def audioset_predictor() -> Predictor:
    """Logistic regression on the embeddings of the AudioSet transformer."""

    def run(train: Dataset, test: Dataset) -> np.ndarray:
        from whalevoice.audioset import embeddings

        return classic.fit_predict("logistic", embeddings(train), train.labels, embeddings(test))

    return run


def network_predictor(recipe: Recipe) -> Predictor:
    """A network trained on spectrograms."""

    def run(train: Dataset, test: Dataset) -> np.ndarray:
        from whalevoice import network

        return softmax(network.predict(network.train(train, recipe), test.decibels, recipe))

    return run


def predictors() -> dict[str, list[Predictor]]:
    """Every model; networks come as several runs with different random numbers."""
    models: dict[str, list[Predictor]] = {}
    for name in classic.MODELS:
        models[name] = [classic_predictor(name, True)]
        models[f"{name}_background_kept"] = [classic_predictor(name, False)]
    models["audioset_transformer"] = [audioset_predictor()]
    for name, recipe in NETWORKS.items():
        models[name] = [network_predictor(replace(recipe, seed=seed)) for seed in SEEDS]
    return models


def _cached(key: str, compute: Callable[[], np.ndarray]) -> np.ndarray:
    path = config.CACHE / "predictions" / f"{key}.npy"
    if not path.exists():
        start = time.time()
        result = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, result)
        print(f"{key}: {time.time() - start:.0f} s", flush=True)
    return np.load(path)


def cross_validate(data: Dataset, kind: str, name: str, run: int, predictor: Predictor):
    """Predict each half of the development clips with a model trained on the other half."""
    half = halves(data, kind)

    def compute() -> np.ndarray:
        result = np.zeros((len(half), len(config.CLASSES)))
        for number in (0, 1):
            result[half == number] = predictor(
                data.select(half != number), data.select(half == number)
            )
        return result

    return _cached(f"{kind}-{name}-{run}", compute)


def _mean_scores(truth: np.ndarray, runs: list[np.ndarray]) -> dict:
    """Average score of the runs of one model, and the single values."""
    each = [scores(truth, p) for p in runs]
    return {
        **{key: float(np.mean([e[key] for e in each])) for key in each[0]},
        "runs": [e["balanced_accuracy"] for e in each],
    }


def _mean_draws(draws: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {key: np.mean([d[key] for d in draws], axis=0) for key in draws[0]}


def compare(data: Dataset, predictions: dict[str, list[np.ndarray]], baseline: str) -> dict:
    """Scores with intervals, and differences to a baseline on the same resampled encounters."""
    truth = data.labels
    flat = [p for runs in predictions.values() for p in runs]
    draws = iter(bootstrap(truth, flat, data.encounters))
    by_model = {
        name: _mean_draws([next(draws) for _ in runs]) for name, runs in predictions.items()
    }
    return {
        name: {
            **_mean_scores(truth, runs),
            "interval": {key: interval(values) for key, values in by_model[name].items()},
            "minus_baseline": interval(
                by_model[name]["balanced_accuracy"] - by_model[baseline]["balanced_accuracy"]
            ),
        }
        for name, runs in predictions.items()
    }


def save(name: str, report: dict) -> None:
    """Write a report with rounded numbers."""

    def tidy(value):
        if isinstance(value, dict):
            return {str(k): tidy(v) for k, v in value.items()}
        if isinstance(value, list | tuple | np.ndarray):
            return [tidy(v) for v in value]
        if isinstance(value, float | np.floating):
            return None if np.isnan(value) else round(float(value), 4)
        return int(value) if isinstance(value, np.integer) else value

    config.REPORTS.mkdir(exist_ok=True)
    text = json.dumps(tidy(report), indent=2) + "\n"
    (config.REPORTS / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def alignment_report() -> None:
    """Check the published marks against the sounds."""
    save("marks", marks_report(load_dataset()))


def validation_report() -> None:
    """Compare all models on development hydrophones they were not trained on."""
    data, _ = split_test(load_dataset())
    models = predictors()
    by_site = {
        name: [cross_validate(data, "site", name, i, p) for i, p in enumerate(runs)]
        for name, runs in models.items()
    }
    by_split = {
        kind: {
            name: _mean_scores(
                data.labels,
                [cross_validate(data, kind, name, i, p) for i, p in enumerate(models[name])],
            )
            for name in ("svm", "efficientnet")
        }
        for kind in KINDS
    }
    save(
        "validation",
        {
            "clips": len(data.clips),
            "encounters": len(set(data.encounters)),
            "models": compare(data, by_site, "efficientnet"),
            "splits": by_split,
        },
    )


def test_report() -> None:
    """Train on all development hydrophones and predict the test hydrophones."""
    development, test = split_test(load_dataset())
    predictions = {
        name: [
            _cached(f"test-{name}-{i}", lambda p=p: p(development, test))
            for i, p in enumerate(runs)
        ]
        for name, runs in predictors().items()
    }
    served = predictions["efficientnet"]
    sites = {}
    for site in sorted(set(test.sites)):
        here = test.sites == site
        sites[site] = {
            "clips": {
                label: int((test.labels[here] == i).sum()) for i, label in enumerate(config.CLASSES)
            },
            "encounters": len(set(test.encounters[here])),
            **_mean_scores(test.labels[here], [p[here] for p in served]),
        }
    quiet = test.labels == config.CLASSES.index("noise")
    nothing_marked = np.array([c.background for c in test.clips])
    published = marks_by_source()
    complete = quiet | np.array([seconds_inside(c, published[c.source]) >= 0.2 for c in test.clips])
    save(
        "test",
        {
            "clips": len(test.clips),
            "encounters": len(set(test.encounters)),
            "recipe": asdict(SERVED),
            "models": compare(test, predictions, "efficientnet"),
            "sites": sites,
            "without_clips_that_miss_their_call": {
                "left_out": int((~complete).sum()),
                **_mean_scores(test.labels[complete], [p[complete] for p in served]),
            },
            "noise_called_whale": {
                kind: float(np.mean([(p[chosen].argmax(axis=1) != 0).mean() for p in served]))
                for kind, chosen in {
                    "marked_as_other_sound": quiet & ~nothing_marked,
                    "nothing_marked": quiet & nothing_marked,
                }.items()
            },
            "confusion": sum(confusion(test.labels, p.argmax(axis=1)) for p in served),
        },
    )
