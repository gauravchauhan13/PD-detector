"""Anonymous filesystem persistence for assessment results."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class SessionStore:
    """Persist raw signals and extracted features without personal identifiers."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def create_session(self, participant_id: str | None = None) -> str:
        session_id = uuid.uuid4().hex
        metadata = {
            "session_id": session_id,
            "participant_id": participant_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        session_dir = self._session_dir(session_id)
        session_dir.mkdir(parents=True)
        self._write_json(session_dir / "metadata.json", metadata)
        return session_id

    def save_tapping(
        self,
        session_id: str,
        hand: str,
        raw_signal: pd.DataFrame,
        features: dict[str, Any],
    ) -> None:
        self._require_session(session_id)
        if hand not in {"Left", "Right"}:
            raise ValueError("hand must be Left or Right")
        raw_signal.to_csv(self._session_dir(session_id) / f"{hand.lower()}_tapping_raw.csv", index=False)
        self._write_json(self._session_dir(session_id) / f"{hand.lower()}_tapping_features.json", features)

    def save_drawing(self, session_id: str, features: dict[str, Any]) -> None:
        self._require_session(session_id)
        self._write_json(self._session_dir(session_id) / "drawing_features.json", features)

    def has_tapping(self, session_id: str, hand: str) -> bool:
        """Return whether a hand-specific tapping assessment is saved."""

        if hand not in {"Left", "Right"}:
            raise ValueError("hand must be Left or Right")
        self._require_session(session_id)
        directory = self._session_dir(session_id)
        return (directory / f"{hand.lower()}_tapping_raw.csv").exists() and (
            directory / f"{hand.lower()}_tapping_features.json"
        ).exists()

    def read_tapping_features(self, session_id: str, hand: str) -> dict[str, Any]:
        """Read a saved hand-specific tapping feature vector."""

        if not self.has_tapping(session_id, hand):
            raise FileNotFoundError(f"no saved {hand} tapping assessment")
        path = self._session_dir(session_id) / f"{hand.lower()}_tapping_features.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def read_metadata(self, session_id: str) -> dict[str, Any]:
        self._require_session(session_id)
        return json.loads((self._session_dir(session_id) / "metadata.json").read_text(encoding="utf-8"))

    def session_path(self, session_id: str) -> Path:
        self._require_session(session_id)
        return self._session_dir(session_id)

    def _session_dir(self, session_id: str) -> Path:
        if not session_id or Path(session_id).name != session_id:
            raise ValueError("invalid session ID")
        return self.root / session_id

    def _require_session(self, session_id: str) -> None:
        if not self._session_dir(session_id).is_dir():
            raise FileNotFoundError(f"session does not exist: {session_id}")

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        path.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
