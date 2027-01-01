import io

import numpy as np
import pytest
import soundfile

from whalevoice import download
from whalevoice.catalogue import CLIP_SECONDS, Clip
from whalevoice.download import SAMPLE_RATE, cut, download_clips, wav_layout


def tone(seconds, rate, frequency=1000.0):
    return 0.1 * np.sin(2 * np.pi * frequency * np.arange(round(seconds * rate)) / rate)


def encode(samples, rate, kind="WAV", subtype="PCM_24"):
    file = io.BytesIO()
    soundfile.write(file, samples, rate, format=kind, subtype=subtype)
    return file.getvalue()


@pytest.fixture
def server(monkeypatch):
    """Serve byte ranges from memory and remember what was requested."""
    files, sizes = {}, []

    def fetch(url, first=None, last=None):
        data = files[url.rsplit("/", 1)[1]]
        part = data if first is None else data[first : last + 1]
        sizes.append(len(part))
        return part

    monkeypatch.setattr(download, "fetch", fetch)
    return files, sizes


def clip(source, start):
    return Clip(f"{source}-{start}".replace("/", "_"), "noise", "s", "d", source, start, False)


@pytest.mark.parametrize("rate", [16_000, 48_000, 64_000, 250_000, 256_000])
def test_partial_download_equals_cutting_the_whole_file(server, tmp_path, rate):
    files, sizes = server
    rng = np.random.default_rng(0)
    sound = tone(20, rate) * np.repeat(rng.uniform(0.2, 1, 200), rate // 10)
    files["a.wav"] = encode(sound, rate)
    assert download_clips([clip("x/a.wav", 7.5)], tmp_path) == {}
    saved, saved_rate = soundfile.read(next(tmp_path.glob("*.flac")))
    expected = cut(sound[round(6.5 * rate) : round(12 * rate)], rate, 1.0)
    assert saved_rate == SAMPLE_RATE
    assert len(saved) == CLIP_SECONDS * SAMPLE_RATE
    assert np.abs(saved - expected).max() < 0.02
    assert sum(sizes) < len(files["a.wav"]) / 4


def test_flac_stereo_and_odd_rates(server, tmp_path):
    files, _ = server
    both = np.stack([tone(10, 16_384), np.zeros(163_840)], axis=1)
    files["b.flac"] = encode(both, 16_384, "FLAC", "PCM_16")
    assert download_clips([clip("x/b.flac", 0.0)], tmp_path) == {}
    saved, _ = soundfile.read(next(tmp_path.glob("*.flac")))
    spectrum = np.abs(np.fft.rfft(saved))
    assert np.argmax(spectrum) / CLIP_SECONDS == pytest.approx(1000, abs=1)
    assert np.abs(saved).max() == pytest.approx(0.9, abs=0.01)


def test_one_bad_clip_does_not_stop_the_others(server, tmp_path):
    files, _ = server
    files["a.wav"] = encode(tone(10, 48_000), 48_000)
    files["broken.wav"] = b"<html>not found</html>" * 200
    clips = [clip("x/a.wav", 8.0), clip("x/a.wav", 2.0), clip("x/broken.wav", 1.0)]
    problems = download_clips(clips, tmp_path)
    assert set(problems) == {clips[0].id, clips[2].id}
    assert [p.stem for p in tmp_path.iterdir()] == [clips[1].id]


def test_finished_clips_are_not_requested_again(server, tmp_path):
    files, sizes = server
    files["a.wav"] = encode(tone(10, 48_000), 48_000)
    download_clips([clip("x/a.wav", 2.0)], tmp_path)
    before = len(sizes)
    download_clips([clip("x/a.wav", 2.0)], tmp_path)
    assert len(sizes) == before


def test_the_header_may_contain_other_chunks():
    data = encode(tone(1, 48_000), 48_000, subtype="PCM_16")
    extra = b"LIST" + (5).to_bytes(4, "little") + b"hello\0"
    at = data.index(b"data")
    assert wav_layout(data[:at] + extra + data[at:]) == (48_000, 2, at + len(extra) + 8)
    with pytest.raises(ValueError, match="not a WAV"):
        wav_layout(b"fLaC" + bytes(100))
