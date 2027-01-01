"""Prometheus metrics of the service and of its input data."""

import numpy as np
from prometheus_client import Counter, Histogram

from whalevoice.classifier import Scan

REQUESTS = Counter("whalevoice_requests_total", "HTTP requests", ["route", "status"])
REQUEST_SECONDS = Histogram("whalevoice_request_seconds", "Time per HTTP request", ["route"])
SPEED = Histogram(
    "whalevoice_seconds_per_audio_minute",
    "Computing time for one minute of sound",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
)
ANSWERS = Counter("whalevoice_answer_seconds_total", "Seconds of sound by answer", ["label"])

# Nobody labels the sound in production, so accuracy cannot be watched directly. A broken or
# different hydrophone shows up as a changed balance between low and high sounds, and a place the
# model does not know as a growing share of "unsure".
TILT = Histogram(
    "whalevoice_spectral_tilt_db",
    "Level below 1 kHz minus level above 3 kHz",
    buckets=list(range(-20, 61, 10)),
)


def observe(scan: Scan, elapsed: float) -> None:
    """Record one classified recording."""
    SPEED.observe(elapsed / scan.seconds * 60)
    for segment in scan.segments:
        ANSWERS.labels(segment.label).inc(segment.end - segment.start)
    level = np.median(scan.decibels, axis=1)
    TILT.observe(float(level[:32].mean() - level[-32:].mean()))
