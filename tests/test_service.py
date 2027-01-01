import io

import numpy as np
import pytest
import soundfile
import torch
from fastapi.testclient import TestClient

from whalevoice.api import NAMES, create_app
from whalevoice.audio import UnreadableSound, decode
from whalevoice.classifier import CELL_SECONDS, Classifier
from whalevoice.config import CLASSES, Settings
from whalevoice.export import export_onnx
from whalevoice.features import BANDS, FRAMES
from whalevoice.network import Recipe


class LoudestBand(torch.nn.Module):
    """A stand-in for the network: class i wins if something happens in the i-th part of the bands.

    Its answers are known in advance, so the tests can check times and labels exactly.
    """

    def forward(self, picture):
        parts = picture.reshape(-1, len(CLASSES), BANDS // len(CLASSES), FRAMES)
        peaks = parts.amax(dim=2).topk(8, dim=2).values.mean(dim=2)
        quiet = torch.zeros_like(peaks)
        quiet[:, 0] = 1.5
        return 8 * (peaks + quiet)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "classifier.onnx"
    error = export_onnx(LoudestBand(), Recipe(), {"temperature": 1.0, "sure": 0.5}, path)
    assert error < 1e-4
    return path


@pytest.fixture(scope="session")
def client(model_path):
    settings = Settings(model_path=model_path, max_upload_mb=2, max_seconds=60, _env_file=None)
    with TestClient(create_app(settings)) as client:
        yield client


def recording(seconds=20.0, rate=48_000, tones=(), kind="WAV", volume=1.0, subtype=None):
    """Noise with tones given as (start, end, Hz)."""
    time = np.arange(round(seconds * rate)) / rate
    sound = np.random.default_rng(0).normal(0, 0.01, len(time))
    for start, end, hertz in tones:
        sound += 0.3 * np.sin(2 * np.pi * hertz * time) * ((time >= start) & (time < end))
    file = io.BytesIO()
    soundfile.write(file, volume * sound, rate, subtype, format=kind)
    return file.getvalue()


def post(client, data, **params):
    return client.post("/api/v1/classify", files={"file": ("x.wav", data)}, params=params)


def test_a_call_is_found_where_it_is(client):
    # 7 kHz lies in the top sixth of the bands, 700 Hz in the second: humpback in the stand-in.
    body = post(client, recording(tones=[(4, 5, 700), (14, 15, 7000)])).json()
    found = {s["label"]: s for s in body["segments"] if s["label"] != "noise"}
    assert set(found) == {"humpback", "offshore"}
    for label, start in (("humpback", 4), ("offshore", 14)):
        assert found[label]["start"] <= start + 0.6
        assert found[label]["end"] >= start + 0.4
        assert found[label]["end"] - found[label]["start"] <= 5.1
        assert found[label]["name"] == NAMES[label]


def test_segments_cover_the_recording_without_gaps(client):
    body = post(client, recording(seconds=17.3, tones=[(8, 9, 700)])).json()
    segments = body["segments"]
    assert segments[0]["start"] == 0
    assert segments[-1]["end"] == pytest.approx(17.3, abs=0.01)
    for before, after in zip(segments, segments[1:], strict=False):
        assert before["end"] == after["start"]
        assert before["label"] != after["label"]
    assert len(body["probabilities"]) == round(17.3 / CELL_SECONDS)
    assert np.allclose(np.sum(body["probabilities"], axis=1), 1, atol=0.01)


@pytest.mark.parametrize("seconds", [0.6, 2.9, 3.0, 3.1, 5.0])
def test_short_recordings(client, seconds):
    body = post(client, recording(seconds=seconds, tones=[(0, seconds, 440)])).json()
    assert body["seconds"] == pytest.approx(seconds, abs=0.01)
    assert body["segments"][-1]["end"] == pytest.approx(seconds, abs=0.01)


def test_the_volume_of_a_recording_does_not_matter(client):
    loud, quiet = (
        post(client, recording(seconds=9, tones=[(4, 5, 700)], volume=v, subtype="FLOAT")).json()
        for v in (1.0, 1e-5)
    )
    assert loud["segments"] == quiet["segments"]
    assert "silent" in post(client, recording(seconds=4, volume=0)).json()["detail"]


@pytest.mark.parametrize("kind", ["WAV", "FLAC", "OGG", "MP3"])
def test_formats(client, kind):
    assert post(client, recording(seconds=4, kind=kind)).status_code == 200


def test_the_picture_is_small_and_complete(client):
    import base64

    picture = post(client, recording(seconds=58, rate=16_000), picture=True).json()["picture"]
    assert picture["bands"] == BANDS
    assert 800 < picture["frames"] <= 1600
    assert len(base64.b64decode(picture["data"])) == picture["bands"] * picture["frames"]


def test_bad_uploads_get_an_explanation(client):
    assert post(client, b"this is not sound").status_code == 422
    assert post(client, b"").status_code == 422
    assert "longer" in post(client, recording(seconds=70, rate=8000)).json()["detail"]
    assert "shorter" in post(client, recording(seconds=0.2)).json()["detail"]
    assert post(client, bytes(2 * 2**20 + 1)).status_code == 413


def test_invalid_samples_are_refused():
    file = io.BytesIO()
    soundfile.write(file, np.full(48_000, np.nan, np.float32), 48_000, "FLOAT", format="WAV")
    with pytest.raises(UnreadableSound, match="invalid"):
        decode(file.getvalue(), 60)


def test_answers_become_less_precise_when_the_model_is_unsure(model_path):
    decide = Classifier(model_path).decide
    assert decide(np.array([0.9, 0.1, 0, 0, 0, 0])) == ("noise", 0.9)
    assert decide(np.array([0.1, 0.1, 0.6, 0.1, 0.1, 0]))[0] == "southern_resident"
    label, probability = decide(np.array([0.1, 0.1, 0.3, 0.3, 0.2, 0]))
    assert (label, round(probability, 6)) == ("killer_whale", 0.8)
    assert decide(np.array([0.4, 0.3, 0.1, 0.1, 0.1, 0]))[0] == "unsure"


def test_pages_and_metrics(client):
    assert client.get("/api/v1/health").json() == {"status": "ok"}
    assert client.get("/api/v1/model").json()["classes"] == list(CLASSES)
    assert set(CLASSES) < set(client.get("/api/v1/model").json()["names"])
    post(client, recording(seconds=4))
    client.get("/no/such/page")
    text = client.get("/metrics").text
    assert 'whalevoice_answer_seconds_total{label="noise"}' in text
    assert 'route="unknown",status="404"' in text
