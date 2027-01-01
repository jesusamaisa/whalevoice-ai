"""Divide the development clips into two halves, in three ways.

All three ways train on about half of the clips and predict the other half, then swap. The only
difference is what the halves share, so the scores show what each kind of split hides.
"""

import numpy as np

from whalevoice.dataset import Dataset

# Each half contains all six classes, large and small sites, and both expensive recorder types.
FIRST_HALF = ("north_bc", "cape_elizabeth", "swanson_channel", "roberts_bank", "orcasound")
KINDS = ("clip", "recording", "site")


def _halves_of(groups: np.ndarray, seed: int) -> np.ndarray:
    """0 or 1 for every clip; clips of one group always get the same half."""
    names, place = np.unique(groups, return_inverse=True)
    order = np.random.default_rng(seed).permutation(len(names))
    return (order[place] % 2).astype(int)


def halves(data: Dataset, kind: str, seed: int = 0) -> np.ndarray:
    """Number of the half in which each clip is predicted."""
    if kind == "clip":  # neighbours from one recording end up on both sides
        return _halves_of(np.array([c.id for c in data.clips]), seed)
    if kind == "recording":  # same hydrophone, other files
        return _halves_of(np.array([c.source for c in data.clips]), seed)
    if kind == "site":  # hydrophones that were not in the training half
        return (~np.isin(data.sites, FIRST_HALF)).astype(int)
    raise ValueError(f"unknown split: {kind}")
