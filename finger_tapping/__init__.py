"""Finger-tapping measurement and signal-analysis components."""

from .measurement import LandmarkFrame, normalized_thumb_index_distance
from .signal_processing import derivative, smooth_signal
from .tap_detector import TapDetection, detect_taps
from .feature_extractor import extract_tapping_features
from .quality import TrackingQuality, assess_tracking_quality
from .filters import filter_signal

__all__ = [
    "LandmarkFrame",
    "normalized_thumb_index_distance",
    "derivative",
    "smooth_signal",
    "TapDetection",
    "detect_taps",
    "extract_tapping_features",
    "TrackingQuality",
    "assess_tracking_quality",
    "filter_signal",
]
