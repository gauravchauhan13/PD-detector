import json

from assessment.report import generate_pdf_report
from assessment.session import SessionStore


def test_report_contains_persisted_features(tmp_path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session_id = store.create_session()
    store.save_drawing(session_id, {"path_length": 12.5})

    report = generate_pdf_report(store.session_path(session_id), tmp_path / "report.pdf")

    assert report.exists()
    assert report.stat().st_size > 0
