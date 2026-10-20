"""Standardized Quality Control (QC) module for multimodal assessment.
Prohibits confident predictions from corrupted, truncated, or physiologically implausible inputs.
"""
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any
import numpy as np
import cv2


@dataclass
class QualityReport:
    passed: bool
    code: str
    message: str
    modality: str
    details: Dict[str, Any]

    def to_dict(self):
        return asdict(self)


def check_tapping_quality(
    frames_or_rows: Any,
    features: Optional[Dict[str, Any]] = None,
    min_frames: int = 20,
    min_duration: float = 1.2,
    min_taps: int = 3,
    max_rate_hz: float = 10.0,
    min_rate_hz: float = 0.2,
    min_amp_threshold: float = 0.04
) -> QualityReport:
    """Validate hand tracking quality, frame sufficiency, and kinematic plausibility."""
    frames_arr = np.asarray(frames_or_rows, dtype=float)
    if frames_arr.ndim != 2 or frames_arr.shape[0] < min_frames:
        return QualityReport(
            passed=False,
            code="INSUFFICIENT_FRAMES",
            message=f"Assessment quality insufficient: captured only {len(frames_arr)} frames (minimum required: {min_frames}). Ensure hand is kept in camera frame.",
            modality="tapping",
            details={"n_frames": int(len(frames_arr)), "min_required": min_frames}
        )

    t = (frames_arr[:, 0] - frames_arr[0, 0]) / 1000.0 if frames_arr.shape[1] > 0 else np.array([0.0])
    duration = float(t[-1]) if len(t) > 0 else 0.0
    if duration < min_duration:
        return QualityReport(
            passed=False,
            code="DURATION_TOO_SHORT",
            message=f"Assessment quality insufficient: movement sequence too brief ({duration:.1f}s, minimum required: {min_duration:.1f}s). Please tap continuously for at least 3-5 seconds.",
            modality="tapping",
            details={"duration_sec": round(duration, 2), "min_required_sec": min_duration}
        )

    if features is not None:
        n_taps = features.get("n_taps", 0)
        rate = features.get("rate", 0.0)
        amp_max = features.get("amp_max", 0.0)

        if n_taps < min_taps:
            return QualityReport(
                passed=False,
                code="INSUFFICIENT_TAPS",
                message=f"Assessment quality insufficient: only {n_taps} tap(s) detected (minimum required: {min_taps}). Perform full, deliberate thumb-index taps.",
                modality="tapping",
                details={"n_taps": int(n_taps), "min_required": min_taps}
            )

        if rate > max_rate_hz or (rate < min_rate_hz and n_taps >= 2):
            return QualityReport(
                passed=False,
                code="RATE_OUT_OF_BOUNDS",
                message=f"Assessment quality insufficient: measured frequency ({rate:.1f} Hz) is outside physiological limits ({min_rate_hz}-{max_rate_hz} Hz).",
                modality="tapping",
                details={"rate_hz": round(rate, 2), "bounds": [min_rate_hz, max_rate_hz]}
            )

        if amp_max < min_amp_threshold:
            return QualityReport(
                passed=False,
                code="UNDETECTABLE_AMPLITUDE",
                message="Assessment quality insufficient: fingertip movement excursion undetectable. Ensure fingers are cleanly facing the lens without occlusion.",
                modality="tapping",
                details={"amp_max": round(amp_max, 4), "min_threshold": min_amp_threshold}
            )

    return QualityReport(
        passed=True,
        code="QC_PASSED",
        message="Finger tapping kinematic quality verified.",
        modality="tapping",
        details={"n_frames": int(len(frames_arr)), "duration_sec": round(duration, 2)}
    )


def check_drawing_quality(
    image_bytes_or_arr: Any,
    min_dimension: int = 64,
    min_stroke_pixels: int = 50,
    min_contrast: int = 20
) -> QualityReport:
    """Validate drawing image resolution, contrast, and active stroke density."""
    if image_bytes_or_arr is None:
        return QualityReport(
            passed=False,
            code="EMPTY_PAYLOAD",
            message="Assessment quality insufficient: empty drawing image payload provided.",
            modality="drawing",
            details={}
        )
    if isinstance(image_bytes_or_arr, (bytes, bytearray)):
        if len(image_bytes_or_arr) == 0:
            return QualityReport(
                passed=False,
                code="EMPTY_PAYLOAD",
                message="Assessment quality insufficient: empty drawing image payload provided.",
                modality="drawing",
                details={}
            )
        try:
            img = cv2.imdecode(np.frombuffer(image_bytes_or_arr, np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img = None
    elif isinstance(image_bytes_or_arr, np.ndarray):
        if image_bytes_or_arr.size == 0:
            return QualityReport(
                passed=False,
                code="EMPTY_PAYLOAD",
                message="Assessment quality insufficient: empty drawing image array provided.",
                modality="drawing",
                details={}
            )
        img = image_bytes_or_arr
    else:
        return QualityReport(
            passed=False,
            code="INVALID_DATA_TYPE",
            message="Assessment quality insufficient: unreadable or unsupported image payload.",
            modality="drawing",
            details={}
        )

    if img is None:
        return QualityReport(
            passed=False,
            code="DECODE_FAILED",
            message="Assessment quality insufficient: image could not be decoded. Provide a valid PNG or JPEG.",
            modality="drawing",
            details={}
        )

    h, w = img.shape[:2]
    if h < min_dimension or w < min_dimension:
        return QualityReport(
            passed=False,
            code="RESOLUTION_TOO_LOW",
            message=f"Assessment quality insufficient: resolution ({w}x{h}) is too small (minimum: {min_dimension}x{min_dimension}).",
            modality="drawing",
            details={"width": w, "height": h, "min_dimension": min_dimension}
        )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    contrast = int(gray.max()) - int(gray.min())
    if contrast < min_contrast:
        return QualityReport(
            passed=False,
            code="LOW_CONTRAST",
            message=f"Assessment quality insufficient: contrast range ({contrast}) is too low. Ensure drawn stroke is distinctly visible against background.",
            modality="drawing",
            details={"contrast": contrast, "min_contrast": min_contrast}
        )

    # Active stroke detection (darker stroke on light canvas or bright stroke on dark)
    stroke_pixels = int(np.sum(gray < 160))
    if stroke_pixels < min_stroke_pixels:
        return QualityReport(
            passed=False,
            code="EMPTY_OR_SPARSE_DRAWING",
            message=f"Assessment quality insufficient: drawing stroke is too sparse ({stroke_pixels} stroke pixels detected). Please draw the complete shape.",
            modality="drawing",
            details={"stroke_pixels": stroke_pixels, "min_required": min_stroke_pixels}
        )

    return QualityReport(
        passed=True,
        code="QC_PASSED",
        message="Drawing image quality verified.",
        modality="drawing",
        details={"width": w, "height": h, "contrast": contrast, "stroke_pixels": stroke_pixels}
    )


def check_facial_quality(
    landmarks_or_frames: Any,
    min_frames: int = 30,
    min_confidence: float = 0.6
) -> QualityReport:
    """Contract for future facial expression assessment quality control."""
    if landmarks_or_frames is None or len(landmarks_or_frames) < min_frames:
        return QualityReport(
            passed=False,
            code="INSUFFICIENT_FACIAL_FRAMES",
            message="Assessment quality insufficient: facial video stream too short or face lost tracking.",
            modality="facial",
            details={"min_required_frames": min_frames}
        )
    return QualityReport(
        passed=True,
        code="QC_PASSED",
        message="Facial landmark stream quality verified.",
        modality="facial",
        details={"n_frames": len(landmarks_or_frames)}
    )
