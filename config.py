"""Central configuration for the Parkinson motor assessment prototype."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SESSION_DATA_DIR = DATA_DIR / "sessions"
MODEL_DIR = PROJECT_ROOT / "models"

UCI_DIR = RAW_DATA_DIR / "uci_spiral"
NEWHANDPD_DIR = RAW_DATA_DIR / "newhandpd"
DRAWING_OUTPUT_DIR = PROCESSED_DATA_DIR / "drawing"
TAPPING_OUTPUT_DIR = PROCESSED_DATA_DIR / "tapping"

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/395/"
    "parkinson+disease+spiral+drawings+using+digitized+graphics+tablet.zip"
)
UCI_COLUMNS = (
    "x",
    "y",
    "z",
    "pressure",
    "grip_angle",
    "timestamp",
    "test_id",
)


@dataclass(frozen=True)
class TappingConfig:
    """Runtime-independent settings for tapping signal analysis."""

    test_duration_seconds: float = 10.0
    countdown_seconds: float = 3.0
    minimum_tap_interval_seconds: float = 0.15
    hesitation_multiplier: float = 2.0
    smoothing_window: int = 5
    mediapipe_detection_confidence: float = 0.5
    mediapipe_tracking_confidence: float = 0.5
    target_camera_fps: float = 30.0
    random_seed: int = 42


def ensure_project_directories() -> None:
    """Create directories used by reproducible local runs."""

    for directory in (
        UCI_DIR,
        NEWHANDPD_DIR,
        DRAWING_OUTPUT_DIR,
        TAPPING_OUTPUT_DIR,
        SESSION_DATA_DIR,
        MODEL_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
