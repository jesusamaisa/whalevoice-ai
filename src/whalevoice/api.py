"""HTTP API and demo page."""

import base64
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from whalevoice import monitoring
from whalevoice.audio import UnreadableSound, decode
from whalevoice.classifier import CELL_SECONDS, KILLER, UNSURE, Classifier, Scan
from whalevoice.config import LABELS, Settings
from whalevoice.features import HIGHEST, LOWEST, normalise

STATIC = Path(__file__).parent / "static"
NAMES = LABELS | {KILLER: "Killer whale, group unclear", UNSURE: "Unsure"}


class SegmentResponse(BaseModel):
    """A stretch of the recording with one answer."""

    start: float
    end: float
    label: str
    name: str
    probability: float


class Picture(BaseModel):
    """Spectrogram for display: one byte per point, lowest band first, row by row."""

    bands: int
    frames: int
    lowest_hz: float
    highest_hz: float
    data: str


class ClassifyResponse(BaseModel):
    """What was heard, second by second and as segments."""

    seconds: float
    compute_ms: float
    cell_seconds: float
    classes: list[str]
    probabilities: list[list[float]]
    segments: list[SegmentResponse]
    picture: Picture | None = None


def _picture(scan: Scan, widest: int = 1600) -> Picture:
    """Shrink the spectrogram in time by keeping the loudest frame of each group."""
    shown = normalise(scan.decibels)
    group = -(-shown.shape[1] // widest)
    shown = np.pad(shown, ((0, 0), (0, -shown.shape[1] % group)), mode="edge")
    shown = shown.reshape(len(shown), -1, group).max(axis=2)
    points = (np.clip((shown - 0.15) / 1.45, 0, 1) * 255).astype(np.uint8)
    return Picture(
        bands=points.shape[0],
        frames=points.shape[1],
        lowest_hz=LOWEST,
        highest_hz=HIGHEST,
        data=base64.b64encode(points.tobytes()).decode(),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application; tests pass their own settings."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.classifier = Classifier(settings.model_path, settings.threads)
        yield

    app = FastAPI(title="WhaleVoice", version="0.1.0", lifespan=lifespan)

    def scan(data: bytes) -> tuple[Scan, float]:
        start = time.perf_counter()
        result = app.state.classifier(decode(data, settings.max_seconds))
        elapsed = time.perf_counter() - start
        monitoring.observe(result, elapsed)
        return result, elapsed

    @app.middleware("http")
    async def measure(request: Request, call_next) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        # Unknown paths share one label, so that nobody can create endless time series.
        route = getattr(request.scope.get("route"), "path", "unknown")
        monitoring.REQUESTS.labels(route, response.status_code).inc()
        monitoring.REQUEST_SECONDS.labels(route).observe(time.perf_counter() - start)
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/api/v1/health")
    def health() -> dict[str, str]:
        """Report that the model is loaded."""
        return {"status": "ok"}

    @app.get("/api/v1/model")
    def model() -> dict:
        """Describe the served model and its possible answers."""
        return {**app.state.classifier.about, "names": NAMES}

    @app.post("/api/v1/classify")
    async def classify(
        file: Annotated[UploadFile, File(description="WAV, FLAC, OGG or MP3 recording")],
        picture: Annotated[bool, Query(description="Also return the spectrogram")] = False,
    ) -> ClassifyResponse:
        """Say for every second of a recording which whale is calling, if any."""
        limit = settings.max_upload_mb * 2**20
        data = await file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"the file is larger than {settings.max_upload_mb} MB")
        try:
            result, elapsed = await run_in_threadpool(scan, data)
        except UnreadableSound as error:
            raise HTTPException(422, str(error)) from None
        return ClassifyResponse(
            seconds=round(result.seconds, 2),
            compute_ms=round(elapsed * 1000, 1),
            cell_seconds=CELL_SECONDS,
            classes=app.state.classifier.classes,
            probabilities=result.probabilities.round(3).tolist(),
            segments=[
                SegmentResponse(
                    start=round(s.start, 2),
                    end=round(s.end, 2),
                    label=s.label,
                    name=NAMES[s.label],
                    probability=round(s.probability, 3),
                )
                for s in result.segments
            ],
            picture=_picture(result) if picture else None,
        )

    return app
