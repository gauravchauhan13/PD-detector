import pandas as pd

from assessment.session import SessionStore


def test_session_store_persists_raw_and_features(tmp_path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session_id = store.create_session()
    raw = pd.DataFrame({"timestamp": [0.0, 0.1], "normalized_distance": [0.4, 0.5]})

    store.save_tapping(session_id, "Left", raw, {"tap_count": 2})
    store.save_drawing(session_id, {"path_length": 12.5})

    session_path = store.session_path(session_id)
    assert (session_path / "metadata.json").exists()
    assert (session_path / "left_tapping_raw.csv").exists()
    assert (session_path / "left_tapping_features.json").exists()
    assert (session_path / "drawing_features.json").exists()
    assert store.read_metadata(session_id)["session_id"] == session_id
    assert store.has_tapping(session_id, "Left") is True
    assert store.has_tapping(session_id, "Right") is False
    assert store.read_tapping_features(session_id, "Left")["tap_count"] == 2
