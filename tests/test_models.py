import numpy as np
import pytest
import torch

from whalevoice import classic, features
from whalevoice.catalogue import Clip
from whalevoice.config import CLASSES
from whalevoice.dataset import Dataset, split_test
from whalevoice.network import Recipe, augment, build, mix, normalise, predict, train
from whalevoice.split import FIRST_HALF, KINDS, halves

SITES = ("north_bc", "west_vancouver_island", "haro_strait")


@pytest.fixture(scope="module")
def data():
    """Six classes that differ by the band in which something happens."""
    rng = np.random.default_rng(0)
    clips, pictures = [], []
    for i in range(180):
        label = i % 6
        site = SITES[i % 3 if i < 90 else i // 60]
        picture = rng.normal(-60, 2, (features.BANDS, features.FRAMES))
        picture[10 * label + 5 : 10 * label + 12, 60:90] += 25 if label else 0
        pictures.append(picture.astype(np.float16))
        source = f"{site}/{i // 6}.wav"
        clips.append(Clip(str(i), CLASSES[label], site, str(i // 12), source, 0.0, False))
    return Dataset(clips, np.stack(pictures))


def test_test_sites_never_reach_development(data):
    development, test = split_test(data)
    assert set(test.sites) == {"haro_strait"}
    assert "haro_strait" not in development.sites
    assert len(development.clips) + len(test.clips) == len(data.clips)


@pytest.mark.parametrize("kind", KINDS)
def test_what_the_halves_share(data, kind):
    development, _ = split_test(data)
    half = halves(development, kind)
    assert 0.3 < half.mean() < 0.7
    shared = {
        "recording": {c.source for c, h in zip(development.clips, half, strict=True) if h}
        & {c.source for c, h in zip(development.clips, half, strict=True) if not h},
        "site": set(development.sites[half == 1]) & set(development.sites[half == 0]),
    }
    assert bool(shared["recording"]) == (kind == "clip")
    assert bool(shared["site"]) == (kind != "site")
    if kind == "site":
        assert set(development.sites[half == 0]) <= set(FIRST_HALF)


@pytest.mark.parametrize("remove_background", [True, False])
def test_both_normalisations_agree(data, remove_background):
    batch = data.decibels[:4].astype(np.float32)
    on_tensor = normalise(torch.from_numpy(batch), remove_background)[:, 0].numpy()
    np.testing.assert_allclose(on_tensor, features.normalise(batch, remove_background), atol=1e-5)


@pytest.mark.parametrize("name", classic.MODELS)
def test_classic_models_learn(data, name):
    table = classic.table(data, True)
    probabilities = classic.fit_predict(name, table[:120], data.labels[:120], table[120:])
    assert (probabilities.argmax(axis=1) == data.labels[120:]).mean() > 0.9
    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)


def test_the_network_learns(data):
    recipe = Recipe(backbone="small", epochs=6, batch=16, mix_noise=True, learning_rate=3e-3)
    model = train(data.select(np.arange(180) < 120), recipe, device="cpu")
    logits = predict(model, data.decibels[120:], recipe)
    assert (logits.argmax(axis=1) == data.labels[120:]).mean() > 0.8


def test_the_pretrained_layout_accepts_one_channel():
    model = build(Recipe(pretrained=False)).eval()
    picture = torch.zeros(2, 1, features.BANDS, features.FRAMES)
    assert model(picture).shape == (2, len(CLASSES))


def test_augmentation_changes_pictures_but_not_their_shape(data):
    generator = torch.Generator().manual_seed(0)
    batch = torch.from_numpy(data.decibels[:8]).float()
    changed = augment(batch, generator)
    assert changed.shape == batch.shape
    assert not torch.equal(changed, batch)
    louder = mix(batch, batch.roll(1, 0), generator)
    assert (louder >= batch - 1e-3).all()
