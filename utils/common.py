from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DRAW_MODEL = ROOT / "models/drawing/effnet_b0.pt"
DRAW_META = ROOT / "models/drawing/meta.json"
TAP_MODEL = ROOT / "models/tapping/rf.joblib"
TAP_META = ROOT / "models/tapping/meta.json"
DISCLAIMER = ("This system is developed for academic research and educational screening purposes. "
              "It is not a medical diagnostic device and should not be used as a substitute for "
              "assessment by a qualified healthcare professional.")
