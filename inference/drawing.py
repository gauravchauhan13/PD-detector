"""Stateless inference module for Shape Drawing analysis (Spiral / Wave).
Uses EfficientNet-B0 with ImageNet initialization, Platt probability calibration,
and Grad-CAM visual attention mapping.
"""
import base64
import json
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import cv2
import joblib

from preprocessing.quality_control import check_drawing_quality
from utils.common import DRAW_MODEL, DRAW_META, ROOT

_m = None
_calibrator = None
CALIBRATOR_PATH = ROOT / "models/drawing/calibrator.joblib"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def _load_model():
    global _m, _calibrator
    if _m is None and DRAW_MODEL.exists():
        import torch
        import torchvision
        m = torchvision.models.efficientnet_b0()
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 1)
        m.load_state_dict(torch.load(DRAW_MODEL, map_location="cpu"))
        _m = m.eval()
    if _calibrator is None and CALIBRATOR_PATH.exists():
        _calibrator = joblib.load(CALIBRATOR_PATH)


def status() -> Dict[str, Any]:
    meta = json.loads(DRAW_META.read_text()) if DRAW_META.exists() else None
    return {
        "trained": DRAW_MODEL.exists(),
        "has_calibrator": CALIBRATOR_PATH.exists(),
        "metrics": meta
    }


def visual_irregularity_index(p: float) -> int:
    """Non-clinical visualization index (0-4) for UI display only.
    NOT a clinical severity rating or UPDRS score.
    """
    return int(min(4, max(0, int(p // 0.2))))


def load_image(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unreadable or corrupted image format.")
    return img


def preprocess(img: np.ndarray, size: int = 224) -> np.ndarray:
    """Standardized preprocessing: Grayscale -> Gaussian blur -> Median blur illumination
    correction -> Active stroke bounding crop -> Square white pad -> 224x224 resize.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    g = cv2.GaussianBlur(g, (5, 5), 0)
    bg = cv2.medianBlur(g, 51)  # illumination correction
    g = cv2.normalize(cv2.divide(g, bg, scale=255), None, 0, 255, cv2.NORM_MINMAX)
    ys, xs = np.where(g < 128)  # crop to active drawing stroke
    if len(xs) > 50:
        m = 10
        g = g[max(ys.min() - m, 0):ys.max() + m, max(xs.min() - m, 0):xs.max() + m]
    h, w = g.shape
    s = max(h, w)
    pad = np.full((s, s), 255, np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)


def predict(data: bytes) -> Optional[Dict[str, Any]]:
    """Runs drawing inference with quality control, calibrated scoring, and Grad-CAM."""
    if not DRAW_MODEL.exists():
        return None

    # Quality Control Gate
    qc = check_drawing_quality(data)
    if not qc.passed:
        raise ValueError(qc.message)

    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    _load_model()
    raw_img = load_image(data)
    g = preprocess(raw_img)
    rgb = np.stack([g] * 3, -1).astype(np.float32) / 255.0
    x = torch.tensor(((rgb - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32)

    with torch.no_grad():
        raw_p = float(torch.sigmoid(_m(x))[0, 0])

    # Calibrate probability using Platt scaling if available
    calibrated_p = raw_p
    if _calibrator is not None:
        p_clip = np.clip(raw_p, 1e-4, 1.0 - 1e-4)
        logit = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)
        calibrated_p = float(_calibrator.predict_proba(logit)[0, 1])

    drawing_score = round(float(np.clip(calibrated_p, 0.0, 1.0)), 4)
    raw_score = round(raw_p, 4)

    # Grad-CAM Attention Map (regions contributing strongly to prediction)
    cam = GradCAM(model=_m, target_layers=[_m.features[-1]])
    heat = cam(input_tensor=x, targets=None)[0]
    over = show_cam_on_image(rgb, heat, use_rgb=True)

    enc = lambda a: base64.b64encode(cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))[1]).decode()

    return {
        "drawing_model_score": drawing_score,
        "raw_score": raw_score,
        "probability": drawing_score,  # backward compatibility
        "score": visual_irregularity_index(drawing_score),  # non-clinical visualization index
        "visual_irregularity_index": visual_irregularity_index(drawing_score),
        "non_clinical_index": True,
        "quality": qc.to_dict(),
        "processed": enc((rgb * 255).astype(np.uint8)),
        "gradcam": enc(over),
        "explanation": "Regions contributing strongly to the model prediction (Grad-CAM feature attribution)"
    }
