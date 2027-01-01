"""Paths, classes and runtime settings."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CLIPS = ROOT / "data" / "clips"
CACHE = ROOT / "data" / "cache"
WEIGHTS = ROOT / "weights"
REPORTS = ROOT / "reports"
CLIP_LIST = ROOT / "configs" / "clips.csv"

CLASSES = ("noise", "humpback", "southern_resident", "northern_resident", "transient", "offshore")
LABELS = {
    "noise": "No whale",
    "humpback": "Humpback whale",
    "southern_resident": "Killer whale, southern resident",
    "northern_resident": "Killer whale, northern resident",
    "transient": "Killer whale, transient (Bigg's)",
    "offshore": "Killer whale, offshore",
}


class Settings(BaseSettings):
    """Settings of the API, read from ``WHALEVOICE_*`` environment variables."""

    model_config = SettingsConfigDict(env_prefix="WHALEVOICE_", env_file=".env", extra="ignore")

    model_path: Path = ROOT / "models" / "classifier.onnx"
    threads: int = 0
    max_upload_mb: int = 50
    max_seconds: int = 600
