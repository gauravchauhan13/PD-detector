"""Research-oriented PDF report generation from persisted session artifacts."""

from __future__ import annotations

import json
from pathlib import Path


DISCLAIMER = (
    "This application is a research and educational prototype. It does not diagnose "
    "Parkinson's disease and does not replace evaluation by a qualified healthcare professional."
)


def generate_pdf_report(session_dir: Path, destination: Path) -> Path:
    """Create a PDF containing stored features and explicit limitations."""

    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
    except ImportError as exc:
        raise RuntimeError("PDF export requires reportlab") from exc

    session_dir = Path(session_dir)
    metadata_path = session_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError("session metadata does not exist")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Parkinson's Motor Assessment Research Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph(f"Session ID: {metadata.get('session_id', 'unknown')}", styles["BodyText"]),
        Paragraph(f"Created: {metadata.get('created_at', 'unknown')}", styles["BodyText"]),
        Spacer(1, 12),
    ]
    for path in sorted(session_dir.glob("*_features.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        story.append(Paragraph(path.stem.replace("_", " ").title(), styles["Heading2"]))
        for key, value in payload.items():
            story.append(Paragraph(f"{key}: {value}", styles["BodyText"]))
        story.append(Spacer(1, 8))
    story.extend(
        [
            Paragraph("No clinical diagnosis or combined score is produced.", styles["Heading2"]),
            Paragraph(DISCLAIMER, styles["BodyText"]),
        ]
    )
    SimpleDocTemplate(str(destination), pagesize=letter).build(story)
    return destination
