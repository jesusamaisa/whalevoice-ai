"""Fetch three-second clips out of long public recordings.

The recordings are in a public bucket of NOAA. A WAV file can be read from any position, so only
the bytes of a clip are requested: 2 MB instead of up to 1.9 GB. FLAC files cannot be cut that way
and are downloaded whole, but they are small.
"""

import io
import json
import struct
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from math import gcd
from pathlib import Path

import numpy as np
import soundfile
from scipy.signal import butter, resample_poly, sosfiltfilt

from whalevoice.catalogue import CLIP_SECONDS, Clip

BUCKET = "noaa-passive-bioacoustic"
FOLDER = "dclde/2027/dclde_2027_killer_whales/"
SAMPLE_RATE = 16_000
MARGIN = 0.2  # seconds around a clip, so that filters have settled at its edges


def fetch(url: str, first: int | None = None, last: int | None = None, retries: int = 5) -> bytes:
    """Download a URL or a range of its bytes, retrying on network errors."""
    headers = {} if first is None else {"Range": f"bytes={first}-{last}"}
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                if first is not None and response.status != 206:
                    raise ValueError("the server does not support partial downloads")
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code < 500 and error.code != 429:
                raise
            failure: Exception = error
        except OSError as error:
            failure = error
        time.sleep(2**attempt)
    raise failure


def audio_url(source: str) -> str:
    """Address of a recording."""
    return f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(FOLDER + source)}"


def list_recordings() -> set[str]:
    """Paths of all published recordings, relative to the data set folder."""
    names: set[str] = set()
    token = ""
    while True:
        query = {"prefix": FOLDER, "fields": "nextPageToken,items(name)", "pageToken": token}
        url = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?" + urllib.parse.urlencode(
            {key: value for key, value in query.items() if value}
        )
        page = json.loads(fetch(url))
        names.update(item["name"].removeprefix(FOLDER) for item in page.get("items", []))
        token = page.get("nextPageToken", "")
        if not token:
            return {name for name in names if name.lower().endswith((".wav", ".flac"))}


def wav_layout(header: bytes) -> tuple[int, int, int]:
    """Sampling rate, bytes per frame and position of the first sample of a WAV file."""
    if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    position, rate, frame = 12, 0, 0
    while position + 8 <= len(header):
        name, size = struct.unpack_from("<4sI", header, position)
        if name == b"fmt ":
            _, _, rate, _, frame, _ = struct.unpack_from("<HHIIHH", header, position + 8)
        if name == b"data":
            if not rate:
                break
            return rate, frame, position + 8
        position += 8 + size + size % 2
    raise ValueError("no sound data in the first bytes of the file")


def wrap_samples(header: bytes, data_start: int, samples: bytes) -> bytes:
    """Turn a piece out of the middle of a WAV file into a WAV file of its own."""
    head = bytearray(header[:data_start])
    struct.pack_into("<I", head, 4, data_start - 8 + len(samples))
    struct.pack_into("<I", head, data_start - 4, len(samples))
    return bytes(head) + samples


def to_mono_16k(samples: np.ndarray, rate: int) -> np.ndarray:
    """First channel at 16 kHz, without the rumble below 50 Hz."""
    mono = samples if samples.ndim == 1 else samples[:, 0]
    divisor = gcd(rate, SAMPLE_RATE)
    mono = resample_poly(mono - mono.mean(), SAMPLE_RATE // divisor, rate // divisor)
    high_pass = butter(4, 50, "highpass", fs=SAMPLE_RATE, output="sos")
    return sosfiltfilt(high_pass, mono).astype(np.float32)


def cut(samples: np.ndarray, rate: int, offset: float) -> np.ndarray:
    """The clip that begins ``offset`` seconds into ``samples``, scaled to a common peak."""
    sound = to_mono_16k(samples, rate)
    first = round(offset * SAMPLE_RATE)
    length = round(CLIP_SECONDS * SAMPLE_RATE)
    clip = sound[first : first + length]
    if len(clip) < length or not np.any(clip):
        raise ValueError("the recording ends before the clip does, or it is silent")
    return 0.9 * clip / np.abs(clip).max()


def piece_reader(source: str) -> Callable[[float, float], tuple[np.ndarray, int]]:
    """Open a recording; the result reads the samples between two times and their rate."""
    url = audio_url(source)
    if source.lower().endswith(".flac"):
        whole, rate = soundfile.read(io.BytesIO(fetch(url)), dtype="float32")
        return lambda begin, end: (whole[round(begin * rate) : round(end * rate)], rate)

    header = fetch(url, 0, 4095)
    rate, frame, data_start = wav_layout(header)

    def read(begin: float, end: float) -> tuple[np.ndarray, int]:
        first = data_start + round(begin * rate) * frame
        samples = fetch(url, first, first + round((end - begin) * rate) * frame - 1)
        samples = samples[: len(samples) // frame * frame]
        wav = io.BytesIO(wrap_samples(header, data_start, samples))
        return soundfile.read(wav, dtype="float32")

    return read


def download_clips(clips: list[Clip], destination: Path, workers: int = 16) -> dict[str, str]:
    """Save every missing clip as 16-bit FLAC; return the problems by clip id."""
    destination.mkdir(parents=True, exist_ok=True)
    by_source: dict[str, list[Clip]] = defaultdict(list)
    for clip in clips:
        if not (destination / f"{clip.id}.flac").exists():
            by_source[clip.source].append(clip)
    problems: dict[str, str] = {}

    def save(source: str) -> None:
        read = None
        for clip in by_source[source]:
            try:
                read = read or piece_reader(source)
                begin = max(clip.start - MARGIN, 0.0)
                piece, rate = read(begin, clip.start + CLIP_SECONDS + MARGIN)
                sound = cut(piece, rate, clip.start - begin)
            except (OSError, ValueError, soundfile.LibsndfileError) as error:
                problems[clip.id] = f"{source} at {clip.start} s: {error}"
                continue
            partial = destination / f"{clip.id}.part"
            soundfile.write(partial, sound, SAMPLE_RATE, format="FLAC", subtype="PCM_16")
            partial.replace(destination / f"{clip.id}.flac")

    with ThreadPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(save, by_source), start=1):
            if done % 200 == 0:
                print(f"{done}/{len(by_source)} recordings", flush=True)
    return problems
