"""MediaPipe hand tracking adapter with lazy optional dependency loading."""

from __future__ import annotations

from .measurement import LandmarkFrame

"""MediaPipe hand tracking adapter for legacy and current MediaPipe APIs."""

from pathlib import Path
from urllib.request import urlopen

import cv2

from config import MODEL_DIR


HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


class HandTrackingUnavailableError(RuntimeError):
    """Raised when MediaPipe or its hand model cannot initialize."""


class HandTracker:
    """Extract all 21 landmarks using MediaPipe Solutions or Tasks."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_path: Path | None = None,
        input_is_mirrored: bool = False,
    ) -> None:
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise HandTrackingUnavailableError(
                "MediaPipe is not installed; install requirements.txt to enable tracking"
            ) from exc
        self._mp = mp
        self._input_is_mirrored = input_is_mirrored
        self._legacy = hasattr(mp, "solutions")
        if self._legacy:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = None
        else:
            try:
                from mediapipe.tasks.python import BaseOptions
                from mediapipe.tasks.python.vision import (
                    HandLandmarker,
                    HandLandmarkerOptions,
                    RunningMode,
                )

                asset = _ensure_model(model_path or MODEL_DIR / "hand_landmarker.task")
                options = HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(asset)),
                    running_mode=RunningMode.IMAGE,
                    num_hands=2,
                    min_hand_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                )
                self._landmarker = HandLandmarker.create_from_options(options)
                self._hands = None
            except Exception as exc:
                raise HandTrackingUnavailableError(
                    f"MediaPipe Tasks hand model could not initialize: {exc}"
                ) from exc

    def process(self, frame, timestamp: float, frame_number: int) -> list[LandmarkFrame]:
        """Process a BGR frame, draw its skeleton, and return typed hands."""

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._legacy:
            result = self._hands.process(rgb)
            hand_results = result.multi_hand_landmarks or []
            handedness = result.multi_handedness or []
            for landmarks in hand_results:
                self._mp.solutions.drawing_utils.draw_landmarks(
                    frame, landmarks, self._mp.solutions.hands.HAND_CONNECTIONS
                )
            points_for_hand = [
                [(point.x, point.y, point.z) for point in landmarks.landmark]
                for landmarks in hand_results
            ]
            labels = [
                item.classification[0].label if item.classification else "Unknown"
                for item in handedness
            ]
        else:
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect(image)
            points_for_hand = [
                [(point.x, point.y, point.z) for point in landmarks]
                for landmarks in result.hand_landmarks
            ]
            labels = [
                item[0].category_name if item else "Unknown"
                for item in result.handedness
            ]
            self._draw_tasks_landmarks(frame, points_for_hand)

        frames: list[LandmarkFrame] = []
        for index, points in enumerate(points_for_hand):
            if len(points) < 21:
                continue
            label = labels[index] if index < len(labels) else "Unknown"
            if not self._input_is_mirrored and label in {"Left", "Right"}:
                label = "Left" if label == "Right" else "Right"
            frames.append(
                LandmarkFrame(
                    timestamp=timestamp,
                    frame_number=frame_number,
                    handedness=label if label in {"Left", "Right"} else "Unknown",
                    thumb_tip=points[4],
                    index_tip=points[8],
                    wrist=points[0],
                    index_mcp=points[5],
                    middle_mcp=points[9],
                    landmarks=tuple(points),
                )
            )
        return frames

    def _draw_tasks_landmarks(self, frame, hands: list[list[tuple[float, float, float]]]) -> None:
        from mediapipe.tasks.python.vision import HandLandmarksConnections

        height, width = frame.shape[:2]
        for points in hands:
            for connection in HandLandmarksConnections.HAND_CONNECTIONS:
                start = points[connection.start]
                end = points[connection.end]
                cv2.line(
                    frame,
                    (int(start[0] * width), int(start[1] * height)),
                    (int(end[0] * width), int(end[1] * height)),
                    (0, 255, 0),
                    2,
                )
            for point in points:
                cv2.circle(frame, (int(point[0] * width), int(point[1] * height)), 2, (255, 255, 255), -1)

    def close(self) -> None:
        if self._legacy:
            self._hands.close()
        else:
            self._landmarker.close()


def _ensure_model(path: Path) -> Path:
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(HAND_LANDMARKER_URL, timeout=30) as response:
            path.write_bytes(response.read())
    except Exception as exc:
        raise HandTrackingUnavailableError(
            f"could not download MediaPipe hand model to {path}: {exc}"
        ) from exc
    return path
