"""Thread-safe webcam frame processing for the Streamlit UI."""

from __future__ import annotations

from threading import Lock
from time import perf_counter

import cv2
import pandas as pd

from config import TappingConfig
from .hand_tracker import HandTracker
from .measurement import landmark_frame_to_record, normalized_thumb_index_distance


class TappingFrameProcessor:
    """Process browser webcam frames without touching Streamlit state."""

    def __init__(
        self,
        selected_hand: str = "Right",
        max_duration_seconds: float | None = None,
        input_is_mirrored: bool = False,
    ) -> None:
        settings = TappingConfig()
        self.selected_hand = selected_hand
        self.max_duration_seconds = max_duration_seconds or settings.test_duration_seconds
        self.countdown_seconds = settings.countdown_seconds
        self._tracker = HandTracker(
            min_detection_confidence=settings.mediapipe_detection_confidence,
            min_tracking_confidence=settings.mediapipe_tracking_confidence,
            input_is_mirrored=input_is_mirrored,
        )
        self._lock = Lock()
        self._started_at: float | None = None
        self._frame_number = 0
        self._rows: list[dict[str, float | int | str]] = []
        self._last_error: str | None = None
        self._total_frames = 0
        self._recording_start_frame: int | None = None
        self._recording_end_frame: int | None = None
        self._hand_ready_at: float | None = None
        self._last_detected_hands: tuple[str, ...] = ()

    def recv(self, frame):
        """Process one av.VideoFrame and return it for browser display."""

        image = frame.to_ndarray(format="bgr24")
        now = perf_counter()
        with self._lock:
            if self._started_at is not None and now - self._started_at > self.max_duration_seconds:
                if self._recording_end_frame is None:
                    self._recording_end_frame = self._frame_number
                cv2.putText(image, "RECORDING COMPLETE (10s)", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                return frame
            self._frame_number += 1
            self._total_frames += 1
            frame_number = self._frame_number
        landmarks = []
        if self._started_at is None or now - self._started_at <= self.max_duration_seconds:
            try:
                preview_time = 0.0 if self._started_at is None else now - self._started_at
                landmarks = self._tracker.process(image, preview_time, frame_number)
                self._last_detected_hands = tuple(hand.handedness for hand in landmarks)
                selected = [hand for hand in landmarks if hand.handedness == self.selected_hand]
                if len(selected) == 1:
                    if self._started_at is None:
                        if self._hand_ready_at is None:
                            self._hand_ready_at = now
                        countdown_elapsed = now - self._hand_ready_at
                        if countdown_elapsed < self.countdown_seconds:
                            remaining = max(1, int(self.countdown_seconds - countdown_elapsed) + 1)
                            cv2.putText(image, f"READY {remaining}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
                            self._last_error = None
                            return frame
                        with self._lock:
                            self._started_at = now
                            self._recording_start_frame = frame_number
                        elapsed = 0.0
                    else:
                        elapsed = now - self._started_at
                    raw, normalized = normalized_thumb_index_distance(selected[0])
                    if elapsed <= self.max_duration_seconds:
                        row = landmark_frame_to_record(
                            selected[0],
                            raw_distance=raw,
                            normalized_distance=normalized,
                            frame_width=image.shape[1],
                            frame_height=image.shape[0],
                        )
                        row["timestamp"] = elapsed
                        with self._lock:
                            self._rows.append(row)
                        height, width = image.shape[:2]
                        thumb = (int(selected[0].thumb_tip[0] * width), int(selected[0].thumb_tip[1] * height))
                        index = (int(selected[0].index_tip[0] * width), int(selected[0].index_tip[1] * height))
                        cv2.line(image, thumb, index, (0, 255, 255), 2)
                        cv2.circle(image, thumb, 7, (255, 0, 0), -1)
                        cv2.circle(image, index, 7, (0, 255, 0), -1)
                        cv2.putText(image, f"{self.selected_hand} {normalized:.3f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                else:
                    self._hand_ready_at = None
                self._last_error = None
            except (ValueError, RuntimeError) as exc:
                self._last_error = str(exc)
        return frame

    def snapshot(self) -> pd.DataFrame:
        """Return a copy of all valid tracked samples collected so far."""

        with self._lock:
            return pd.DataFrame(self._rows)

    @property
    def elapsed_seconds(self) -> float:
        with self._lock:
            if self._started_at is None:
                return 0.0
            return min(perf_counter() - self._started_at, self.max_duration_seconds)

    @property
    def total_frames(self) -> int:
        with self._lock:
            return self._total_frames

    @property
    def recording_frames(self) -> int:
        with self._lock:
            if self._recording_start_frame is None:
                return 0
            return self._total_frames - self._recording_start_frame + 1

    @property
    def recording_complete(self) -> bool:
        return self.elapsed_seconds >= self.max_duration_seconds

    @property
    def status(self) -> str:
        if self._started_at is None:
            if self._hand_ready_at is not None:
                return "COUNTDOWN"
            return "WAITING FOR SELECTED HAND"
        if self.recording_complete:
            return "RECORDING COMPLETE"
        return "RECORDING"

    @property
    def camera_fps(self) -> float:
        elapsed = self.elapsed_seconds
        return (self._total_frames - 1) / elapsed if elapsed > 0 and self._total_frames > 1 else 0.0

    @property
    def wrong_hand_detected(self) -> bool:
        return bool(self._last_detected_hands) and self.selected_hand not in self._last_detected_hands

    @property
    def detected_hands(self) -> tuple[str, ...]:
        return self._last_detected_hands

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def close(self) -> None:
        self._tracker.close()
