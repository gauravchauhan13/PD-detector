from io import BytesIO

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas


def pdf(r, p, hands=()):
    buf = BytesIO()
    c = Canvas(buf, pagesize=A4)
    c.setTitle("NeuroTrace | Motor measurements")

    tasks = [*hands, r]
    for i, task in enumerate(tasks, 1):
        page(c, task, p if task is r else None, i, len(tasks), r.id)
    c.save()
    return buf.getvalue()


def page(c, r, p, number, total, report_id):
    def label(x, y, s, size=10, bold=False, color="#162e47"):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, s)

    c.setFillColor("#10263d")
    c.rect(0, 725, 596, 120, fill=1, stroke=0)
    label(40, 785, "NeuroTrace", 25, True, "white")
    label(
        40,
        750,
        "SYNTHETIC DEMO" if r.synthetic else "RESEARCH RECORD",
        11,
        True,
        "#72e6cf",
    )
    label(332, 785, str(report_id), 9, False, "white")
    label(332, 751, r.date.isoformat(timespec="seconds"), 10, False, "white")
    tap = r.kind in ("Left", "Right")
    label(40, 681, r.kind + (" hand  /  Tapping" if tap else "  /  Drawing"), 20, True)
    label(
        40,
        654,
        "8 seconds  |  Image-plane palm normalization"
        if tap
        else "Pointer trajectory  |  500 x 500 reference space",
    )
    label(
        40,
        632,
        f"{r.protocol}  /  {r.device}  /  User-supplied measurements  /  Prediction and fusion unavailable",
    )
    label(40, 591, "MEASUREMENT", 10, True)
    label(246, 591, "CURRENT", 10, True)
    if p:
        label(348, 591, "PREVIOUS   " + p.date.date().isoformat(), 10, True)
    for i, (key, v) in enumerate(r.values.items()):
        y = 565 - min(20, 405 / max(1, len(r.values) - 1)) * i
        label(40, y, key)
        label(246, y, f"{v:.2f}", 10, True, "#05746e")
        if p and key in p.values:
            label(348, y, f"{p.values[key]:.2f}")
        if tap and key in ("Visible (%)", "Rhythm CV (%)", "Amplitude CV (%)"):
            c.setFillColor("#0a9286")
            c.rect(440, y, min(100, max(0, v)), 7, fill=1, stroke=0)
    if r.points and not tap and len(r.values) <= 10:
        label(40, 310, "Stroke trajectory", 12, True)
        c.setStrokeColor("#087c71")
        for (x, y, _), (u, v, start) in zip(r.points, r.points[1:]):
            if not start:
                c.line(240 + x * 0.35, 320 - y * 0.35, 240 + u * 0.35, 320 - v * 0.35)
    if tap:
        label(
            40,
            136,
            "Bars show variability or visibility on a 0-100% scale. CV = standard deviation / mean.",
        )
    label(
        40,
        115,
        "This motor assessment cannot confirm or rule out Parkinson's disease.",
        10,
        True,
    )
    label(
        40,
        90,
        "Changes may reflect device or technique. This report cannot establish disease or progression.",
    )
    label(
        40,
        60,
        "RESEARCH ONLY   /   Not a medical device or substitute for professional evaluation.",
        9,
        True,
        "#05746e",
    )
    label(40, 33, f"Motor assessment   /   {number} of {total}", 9)
    c.showPage()
