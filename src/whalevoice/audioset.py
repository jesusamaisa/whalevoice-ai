"""A large transformer that learned from two million YouTube clips, used as it is.

The Audio Spectrogram Transformer never saw this data set. It only turns every clip into 768
numbers; a logistic regression on top learns the whales. That shows how far general knowledge about
sound gets without training a network.
"""

import numpy as np
import soundfile
import torch

from whalevoice import config
from whalevoice.audio import SAMPLE_RATE
from whalevoice.dataset import Dataset

CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"


def embeddings(data: Dataset) -> np.ndarray:
    """768 numbers per clip, computed once and cached."""
    names = [c.id for c in data.clips]
    cache = config.CACHE / "audioset.npz"
    known: dict[str, np.ndarray] = {}
    if cache.exists():
        with np.load(cache) as stored:
            known = dict(zip(stored["names"].tolist(), stored["vectors"], strict=True))
    missing = [name for name in names if name not in known]
    if missing:
        known |= dict(zip(missing, _embed(missing), strict=True))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, names=list(known), vectors=np.stack(list(known.values())))
    return np.stack([known[name] for name in names])


def _embed(names: list[str]) -> np.ndarray:
    from transformers import ASTFeatureExtractor, ASTModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = ASTFeatureExtractor.from_pretrained(CHECKPOINT)
    model = ASTModel.from_pretrained(CHECKPOINT, attn_implementation="sdpa").to(device).eval()
    vectors = []
    for first in range(0, len(names), 32):
        sounds = [
            soundfile.read(config.CLIPS / f"{name}.flac", dtype="float32")[0]
            for name in names[first : first + 32]
        ]
        # The model expects ten seconds; repeating the clip is closer to real sound than silence.
        sounds = [np.tile(s, 4)[: 10 * SAMPLE_RATE] for s in sounds]
        batch = extractor(sounds, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
        with torch.no_grad(), torch.autocast(device, enabled=device == "cuda"):
            vectors.append(model(**batch).pooler_output.float().cpu().numpy())
    return np.concatenate(vectors)
