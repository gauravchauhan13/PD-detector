> **Historical prototype document.** For current NeuroTrace commands, model evidence and limitations, see the [project overview](../README.md). Earlier risk tiers and cross-task weighting are retired.

# Development Guidelines & Engineering Standards
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

**Document Version:** 1.0.0  
**Status:** Mandatory Engineering Policy

---

## 1. Engineering Philosophy & Core Rules

1. **Honesty Over Optimism:** Never mark a component complete because a stub, mock, or planned interface exists. If model weights are not trained, the system must declare `"model not trained"`.
2. **Clinical Safety & Non-Diagnostic Boundary:** Every user-facing interface, report, and export must display the research/educational disclaimer. Never present screening heuristics as official MDS-UPDRS diagnostic scores.
3. **Single Source of Truth:** Preprocessing transformations used in training must be the exact same functions called by the real-time inference server. Never maintain duplicate mathematical logic across `training/` and `inference/`.

---

## 2. Standard Development Lifecycle

Every code change must adhere to the standardized verification loop:

```text
       IMPLEMENT
           │
           ▼
        VERIFY   (Static analysis, linting, manual validation)
           │
           ▼
         TEST    (Pytest test suite, synthetic signal verification)
           │
           ▼
        REVIEW   (Leakage check, participant-grouping audit)
           │
           ▼
       OPTIMIZE  (Latency benchmarks, memory profiling)
           │
           ▼
       DOCUMENT  (Update PROGRESS.md, Architecture, SRS, ADRs)
           │
           ▼
       CONTINUE
```

---

## 3. Machine Learning Standards & Reproducibility

### 3.1 Deterministic Randomness
Every training routine, split generator, and cross-validation loop must explicitly accept and seed all pseudo-random number generators:

```python
import random, numpy as np, torch

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
```

### 3.2 Participant-Level Grouping (Zero Data Leakage Rule)
Under NO circumstances may random sample-level splitting be performed when multiple samples (drawings, tapping recordings, or video frames) originate from the same individual.
- **Mandatory Algorithm:** `sklearn.model_selection.StratifiedGroupKFold` using `subject_id` as the grouping vector and clinical label as stratification target.
- **Automated Leakage Assertion:** Every training pipeline must assert zero set intersection between splits:

```python
assert not (set(sp[sp.split == "train"].subject_id) & set(sp[sp.split != "train"].subject_id)), "LEAKAGE DETECTED: Train-Test subject overlap"
assert not (set(sp[sp.split == "val"].subject_id) & set(sp[sp.split == "test"].subject_id)), "LEAKAGE DETECTED: Val-Test subject overlap"
```

### 3.3 Experiment Metadata & Artifact Versioning
When a training script executes, it must atomically write:
1. Model binary weights: `models/<modality>/<model_name>.<ext>`
2. Metadata JSON sidecar: `models/<modality>/meta.json` containing:
   - Git commit hash or pipeline version
   - Random seed
   - Training hyperparameters (batch size, learning rate schedule, epochs)
   - Cross-validation metrics (accuracy, QWK, MAE, ROC-AUC, sensitivity, specificity, confusion matrix)
   - Validation-derived optimal threshold (e.g., Youden's J statistic)
   - Class and subject distribution counts

---

## 4. Code Quality & Modularity Standards

### 4.1 Python Standards
- **Python Version:** 3.10–3.12 compatibility.
- **Type Annotations:** Public API endpoints, feature extractors, and transformation pipelines must include Python type hints.
- **Minimal Dependencies:** Do not add third-party libraries to `requirements.txt` unless strictly necessary and verified for cross-platform support.
- **Stateless Inference:** Inference modules (`inference/`) must never retain mutable per-session state. Session state is managed exclusively by the FastAPI session store.

### 4.2 Web & JavaScript Standards
- **Vanilla ES Modules:** Keep client-side logic clean and framework-free using standard ES6+ modules (`import/export`) and modern web APIs (`requestAnimationFrame`, `getUserMedia`, `CanvasRenderingContext2D`).
- **CSS Variable Tokens:** Use existing theme variables (`var(--bg)`, `var(--card)`, `var(--tx)`, `var(--ac)`, `var(--bd)`) for all styles. Do not introduce ad-hoc hex colors.
- **Defensive Frame Execution:** When calling computer vision models (e.g. MediaPipe `detectForVideo`), ALWAYS verify video frame readiness (`videoWidth > 0`, `readyState >= 2`, and active tracks) to prevent OpenCV / MediaPipe "ROI width and height must be > 0" crashes.

---

## 5. Testing & Quality Assurance Requirements

1. **Automated Test Suite:** Run `pytest -q tests` before every commit. All tests must pass.
2. **Synthetic Data Generators:** Use deterministic mathematical signal generators (such as `synth()` in `tests/test_tapping.py`) to test signal processing, peak detectors, and classifiers without relying on real patient video files in CI/CD.
3. **Endpoint Validation:** Ensure all API endpoints (`/api/status`, `/api/tapping`, `/api/drawing`, `/api/final/{sid}`) have test coverage for:
   - Happy path with valid input
   - Model absence graceful handling
   - Malformed/empty input handling (HTTP 400/422)

---

## 6. Privacy & Responsible Data Handling

1. **Edge-First Video Processing:** Video streams captured via webcam for finger tapping or facial analysis must be processed in the client browser using WebAssembly. Do NOT record or transmit continuous raw video to the server unless explicitly requested by an authorized clinical data collection workflow with participant consent.
2. **Anonymized Session Identifiers:** Never use participant names, medical record numbers, or personal identifying information as session keys. Use pseudonymous identifiers (e.g., `S-<timestamp>`).
3. **Local File Storage:** Store downloaded raw datasets in `data/raw/<dataset_name>/`. Raw clinical datasets must be kept in `.gitignore` to prevent committing sensitive clinical data to version control.
