# Engineering Documentation Index
## AI-Based Parkinson's Disease Motor Screening System (`parkinsons_ai`)

This directory contains the complete technical, architectural, machine learning, and operational documentation suite for `parkinsons_ai`.

---

## 1. Core System Documentation

| Document | Purpose | Key Content |
| :--- | :--- | :--- |
| **[SRS.md](file:///e:/PD/parkinsons_ai/docs/SRS.md)** | **Software Requirements Specification** | Project scope, regulatory disclaimer, FRs, NFRs, acceptance criteria. |
| **[Architecture.md](file:///e:/PD/parkinsons_ai/docs/Architecture.md)** | **System Architecture Specification** | Edge-backend topology, component decomposition, data flows, latency budgets. |
| **[design.md](file:///e:/PD/parkinsons_ai/docs/design.md)** | **User Experience & Interaction Design** | Visual tokens, caliper rendering mechanics, camera preview, facial UI. |
| **[DEVELOPMENT_GUIDELINES.md](file:///e:/PD/parkinsons_ai/docs/DEVELOPMENT_GUIDELINES.md)** | **Development & Engineering Standards** | Development lifecycle, zero-leakage splitting, coding standards, privacy rules. |
| **[IMPLEMENTATION_PLAN.md](file:///e:/PD/parkinsons_ai/docs/IMPLEMENTATION_PLAN.md)** | **Implementation Plan & Roadmap** | Historical completed phases (1-4) and planned ML phases (5-15). |
| **[PROGRESS.md](file:///e:/PD/parkinsons_ai/docs/PROGRESS.md)** | **Project Progress & Status Tracker** | Uninflated status dashboard, component checklist, blockers, next tasks. |
| **[decision.md](file:///e:/PD/parkinsons_ai/docs/decision.md)** | **Architecture Decision Records (ADR)** | DEC-001 through DEC-006: WebAssembly vision, signal truth, leakage prevention. |
| **[tech.md](file:///e:/PD/parkinsons_ai/docs/tech.md)** | **Technology Stack Audit** | Implemented libraries and versions vs planned ML candidate frameworks. |
| **[flow.md](file:///e:/PD/parkinsons_ai/docs/flow.md)** | **System & Modality Flowcharts** | ASCII flowcharts for Tapping, Drawing, Facial, Fusion, and Training. |

---

## 2. Machine Learning & Data Documentation

| Document | Purpose | Key Content |
| :--- | :--- | :--- |
| **[ML_ARCHITECTURE.md](file:///e:/PD/parkinsons_ai/docs/ML_ARCHITECTURE.md)** | **ML Subsystem Architecture** | Tapping RF, Drawing EfficientNet, Facial classifier, Multimodal fusion. |
| **[DATASET_SPECIFICATION.md](file:///e:/PD/parkinsons_ai/docs/DATASET_SPECIFICATION.md)** | **Dataset Schemas & Management** | Ingestion schemas, subject ID tracking, augmentation, leakage prevention. |
| **[MODEL_TRAINING_PLAN.md](file:///e:/PD/parkinsons_ai/docs/MODEL_TRAINING_PLAN.md)** | **Training, Evaluation & Ablation Plan** | Hyperparameters, QWK/ROC-AUC metrics, 7-experiment ablation study matrix. |
| **[MODEL_CARD.md](file:///e:/PD/parkinsons_ai/docs/MODEL_CARD.md)** | **Living Model Cards** | Clinical boundaries, inputs/outputs, intended uses, failure modes, honest metrics. |
| **[DATASETS.md](file:///e:/PD/parkinsons_ai/docs/DATASETS.md)** | **External Dataset Guide** | Links and acquisition guidelines for HandPD, Kaggle, and PD4T. |

---

## 3. Regulatory Notice

> **Academic Research & Educational Screening Only**  
> This system is developed for academic research and educational screening purposes. It is not a medical diagnostic device and should not be used as a substitute for assessment by a qualified healthcare professional.
