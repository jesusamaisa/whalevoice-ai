"""Draw the figures of the README from the reports."""

import json
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from whalevoice import config
from whalevoice.catalogue import TEST_SITES, read_clips
from whalevoice.dataset import load_dataset
from whalevoice.features import HIGHEST, LOWEST, normalise

FIGURES = config.REPORTS / "figures"
INK, MUTED, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#b6d5f8", "#257de0", "#0e3d7e"])
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c2c2c2",
    "axes.titlesize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "grid.color": "#e7e7e7",
}
SHORT = {
    "noise": "no whale",
    "humpback": "humpback",
    "southern_resident": "southern resident",
    "northern_resident": "northern resident",
    "transient": "transient",
    "offshore": "offshore",
}
NAMES = {
    "logistic": "Logistic regression",
    "svm": "SVM",
    "forest": "Random forest",
    "audioset_transformer": "AudioSet transformer, frozen",
    "cnn_small": "Small CNN from scratch",
    "efficientnet": "EfficientNet-B0",
    "efficientnet_no_pretraining": "EfficientNet-B0, no pretraining",
    "efficientnet_background_kept": "EfficientNet-B0, background kept",
    "efficientnet_no_mixing": "EfficientNet-B0, no noise mixing",
}


def load(name: str) -> dict:
    """Read a report."""
    return json.loads((config.REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def _save(figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / f"{name}.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def _frequency_axis(axis) -> None:
    def band(hertz: float) -> float:
        def mel(f: float) -> float:
            return 3 * f / 200 if f < 1000 else 15 + 27 * np.log(f / 1000) / np.log(6.4)

        return 95 * (mel(hertz) - mel(LOWEST)) / (mel(HIGHEST) - mel(LOWEST))

    axis.set_yticks([band(f) for f in (500, 1000, 2000, 4000)], ["0.5", "1", "2", "4"])


def examples(seed: int = 3) -> None:
    """Three random development clips of every class."""
    data = load_dataset()
    rng = np.random.default_rng(seed)
    usable = ~np.isin(data.sites, TEST_SITES)
    figure, axes = plt.subplots(3, 6, figsize=(12.5, 5), sharex=True, sharey=True)
    for column, label in enumerate(config.CLASSES):
        mine = np.nonzero((data.labels == column) & usable)[0]
        for row, i in enumerate(rng.choice(mine, 3, replace=False)):
            axis = axes[row, column]
            picture = normalise(data.decibels[i].astype(np.float32))
            axis.imshow(
                picture, origin="lower", aspect="auto", cmap=BLUES, vmin=-0.2, vmax=1.5,
                extent=(0, 3, 0, 95),
            )  # fmt: skip
            axis.tick_params(length=0, labelsize=8)
            _frequency_axis(axis)
        axes[0, column].set_title(SHORT[label])
    axes[1, 0].set_ylabel("kHz")
    axes[2, 0].set_xlabel("seconds")
    figure.subplots_adjust(wspace=0.06, hspace=0.08)
    _save(figure, "examples")


def splits() -> None:
    """The same models and clips, judged with three ways of splitting."""
    rows = load("validation")["splits"]
    kinds = {
        "clip": "Random clips",
        "recording": "Separate recordings",
        "site": "Separate hydrophones",
    }
    figure, axis = plt.subplots(figsize=(7.6, 2.9))
    for y, kind in enumerate(kinds):
        for shift, (model, color) in enumerate([("efficientnet", BLUE), ("svm", ORANGE)]):
            value = rows[kind][model]["balanced_accuracy"]
            axis.barh(y + 0.38 * shift, value, height=0.34, color=color, label=NAMES[model])
            axis.text(value + 0.01, y + 0.38 * shift, f"{value:.2f}", va="center")
    axis.axvline(1 / 6, color=MUTED, lw=1, ls=(0, (4, 3)))
    axis.text(1 / 6 + 0.008, -0.42, "guessing", color=MUTED, fontsize=8, va="center")
    axis.set_yticks(np.arange(3) + 0.19, kinds.values())
    axis.set_ylim(2.75, -0.6)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Balanced accuracy over six classes, development data")
    axis.grid(axis="x")
    axis.tick_params(length=0)
    handles, labels = axis.get_legend_handles_labels()
    axis.legend(
        handles[:2], labels[:2], frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1)
    )
    _save(figure, "splits")


def models() -> None:
    """All models on the test hydrophones with their intervals."""
    rows = load("test")["models"]
    shown = sorted(NAMES, key=lambda n: -rows[n]["balanced_accuracy"])
    figure, axis = plt.subplots(figsize=(7.6, 3.7))
    for y, name in enumerate(shown):
        low, high = rows[name]["interval"]["balanced_accuracy"]
        value = rows[name]["balanced_accuracy"]
        color = BLUE if name == "efficientnet" else "#8a8a8a"
        axis.plot([low, high], [y, y], color=color, lw=2, solid_capstyle="round")
        axis.scatter(value, y, s=64, color=color, ec="white", zorder=3)
        axis.text(high + 0.012, y, f"{value:.2f}", va="center")
    axis.axvline(1 / 6, color=MUTED, lw=1, ls=(0, (4, 3)))
    axis.text(1 / 6 + 0.008, -0.55, "guessing", color=MUTED, fontsize=8, va="center")
    axis.set_yticks(range(len(shown)), [NAMES[n] for n in shown])
    axis.set_ylim(len(shown) - 0.5, -0.9)
    axis.set_xlim(0, 1)
    axis.set_xlabel("Balanced accuracy on four unheard hydrophone sites, with 95 % intervals")
    axis.grid(axis="x")
    axis.tick_params(length=0)
    _save(figure, "models")


def confusion() -> None:
    """Share of each true class that received each answer."""
    counts = np.array(load("test")["confusion"], dtype=float)
    shares = counts / counts.sum(axis=1, keepdims=True)
    clips = Counter(c.label for c in read_clips(config.CLIP_LIST) if c.site in TEST_SITES)
    names = [SHORT[c] for c in config.CLASSES]
    figure, axis = plt.subplots(figsize=(6.6, 4.5))
    axis.imshow(shares, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for row, column in np.ndindex(shares.shape):
        value = shares[row, column]
        axis.text(
            column, row, f"{value * 100:.0f}", ha="center", va="center",
            color="white" if value > 0.45 else INK,
        )  # fmt: skip
    axis.set_xticks(range(6), [n.replace(" ", "\n") for n in names])
    axis.set_yticks(
        range(6), [f"{n} ({clips[c]})" for n, c in zip(names, config.CLASSES, strict=True)]
    )
    axis.set_xlabel("Answer of the model, % of the row")
    axis.set_ylabel("True class (test clips)")
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    _save(figure, "confusion")


def draw_all() -> None:
    """Draw every figure."""
    with plt.rc_context(STYLE):
        examples()
        splits()
        models()
        confusion()
