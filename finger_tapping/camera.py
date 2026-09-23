"""OpenCV camera access with explicit resource cleanup."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Iterator


class CameraUnavailableError(RuntimeError):
    """Raised when a camera cannot be opened or read."""


class Camera(AbstractContextManager["Camera"]):
    """Small context-managed OpenCV camera adapter."""

    def __init__(self, index: int = 0) -> None:
        self.index = index
        self._capture = None

    def __enter__(self) -> "Camera":
        import cv2

        self._capture = cv2.VideoCapture(self.index)
        if not self._capture.isOpened():
            self.close()
            raise CameraUnavailableError(f"camera {self.index} could not be opened")
        return self

    def frames(self) -> Iterator[object]:
        if self._capture is None:
            raise CameraUnavailableError("camera must be opened before reading frames")
        while True:
            ok, frame = self._capture.read()
            if not ok:
                raise CameraUnavailableError("camera frame could not be read")
            yield frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
