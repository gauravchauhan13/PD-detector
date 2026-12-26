"""Single-page brief with measured contrasts only."""

from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
import pandas as pd

P = Path(__file__).resolve().parents[1]
c = Canvas(str(P / "NeuroTrace-Research-Summary.pdf"), pagesize=(612, 792))
c.setTitle("NeuroTrace | Faculty research brief")
c.setAuthor("Gaurav Chauhan")
ink = "#142D44"
teal = "#006A62"


def line(x, y, t, size=10, font="Helvetica", color=ink):
    c.setFillColor(HexColor(color))
    c.setFont(font, size)
    assert c.stringWidth(t, font, size) < 582 - x, t
    c.drawString(x, y, t)


def para(y, t):
    for s in simpleSplit(t, "Helvetica", 10.5, 518):
        line(46, y, s, 10.5)
        y -= 14
    return y


def head(y, t):
    line(46, y, t, 13, "Helvetica-Bold", teal)


line(46, 751, "NEUROTRACE     /     FACULTY RESEARCH BRIEF", 9, "Helvetica-Bold", teal)
line(438, 751, "DRAFT     26 DEC 2026", 9)
line(46, 704, "Can finger tapping and drawing share", 26, "Times-Bold")
line(46, 675, "a Parkinson's motor signal?", 26, "Times-Bold")
para(
    646,
    "The two tasks were recorded in separate studies. We tested whether sharing model weights benefits either task and whether any gain depends on the other study’s labels. No individuals were joined across datasets.",
)
head(588, "What we measured")
para(
    566,
    "We held out entire groups across five folds. The camera study supplied 230 bilateral groups with self-reported status. The tablet study supplied 75 steady spiral files with dataset class labels. Of these, 68 files also had a valid blinking-guide trace. A file is a proxy for a participant.",
)
m = pd.read_csv(P / "data/new_metrics.csv").set_index(["scope", "arm"])
d = (
    pd.read_csv(P / "data/new_delta.csv")
    .query('scope=="tap" and arm=="plus" and ref=="nuisance" and metric=="auc"')
    .iloc[0]
)
u = pd.read_csv(P / "data/auxiliary.csv")
c.setFillColor(HexColor("#EDF4F5"))
c.roundRect(42, 372, 528, 135, 8, fill=1, stroke=0)
for i, (metric, desc) in enumerate(
    [
        (
            f"{d['diff']:+.3f}",
            f"Change in tapping AUROC after adding motor features to demographics.\nPaired 95% interval from {d.lo:.3f} to {d.hi:+.3f}. No clear added value.",
        ),
        (
            " / ".join(
                str(sum(g.mean_fold_auc.values[1:] >= g.mean_fold_auc.values[0]))
                for _, g in u.groupby("domain", sort=False)
            ),
            "Of 39 shuffles per task, 20 for tapping and 39 for drawing matched or\nexceeded the observed ranking. Disease-specific transfer remains unproven.",
        ),
        (
            f"{int(m.loc['steady68', 'shared'].tn)} to {int(m.loc['blink', 'shared'].tn)}",
            "Controls correctly rejected out of 15 when the spiral guide changed.\nThe pressure-free model lost specificity despite a higher AUROC.",
        ),
    ]
):
    y = 479 - 42 * i
    line(55, y, metric, 17, "Helvetica-Bold", teal)
    for j, s in enumerate(desc.splitlines()):
        line(160, y + 5 - 13 * j, s, 10)
head(340, "Collaboration sought")
para(
    318,
    "We seek a clinical partner to evaluate an independent cohort with clinician-confirmed Parkinson’s disease and examined controls. The ideal protocol captures camera thumb–index opposition and timestamped spiral or wave trajectories in one visit. A data dictionary and aggregate feasibility counts are the first step.",
)
head(256, "What would make the analysis possible")
para(
    234,
    "Stable pseudonymous participant and visit identifiers, motor ratings, affected and dominant hand, age, recorded sex, disease duration, medication timing, site and device would support grouped validation. We would compare motor and demographic models before considering any paired model.",
)
head(171, "Data handling and scope")
para(
    149,
    "We prefer holder-run evaluation or derived features without identifiable video. Any access would follow institutional review, the agreed permissions, restricted storage and deletion terms. Results would be reviewed for disclosure risk. No clinical score is enabled and no ethics approval is claimed.",
)
c.setStrokeColor(HexColor(teal))
c.line(46, 81, 566, 81)
line(
    46,
    61,
    "Research manuscript in preparation     /     Independent clinical validation needed",
    9,
    "Helvetica-Bold",
)
line(46, 44, "Gaurav Chauhan     /     UPES, Dehradun, India     /     gauravchauhan2318@gmail.com", 9)
c.save()
