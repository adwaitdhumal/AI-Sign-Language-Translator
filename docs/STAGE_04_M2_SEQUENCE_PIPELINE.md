# Stage 4 Milestone 2: Temporal Sequence & Windowing Pipeline

**Document Version:** 1.0.0  
**Status:** IMPLEMENTATION COMPLETE — PENDING LEAD REVIEW  
**Date:** September 2026  
**Milestone:** Stage 4 Milestone 2 (M2)  
**Parent Architecture:** [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
**Data Contract Baseline:** [`docs/STAGE_04_M1_DATA_CONTRACT_AND_INGESTION.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M1_DATA_CONTRACT_AND_INGESTION.md)  
**Baseline Git Commit:** `7eb05f0adb362b93c3d908b8ac557c0bc49f4ddd` (`stage4-m1`)  

---

## 1. Executive Summary & Objective

Following the completion and formal approval of Stage 4 Milestone 1 (data contracts, ingestion adapter, validation, and signer sequestration), **Milestone 2 (M2)** implements the deterministic temporal sequence and sliding window construction layer.

The objective of M2 is to transform validated continuous streams of `TemporalFrameInput` instances into structured, fixed-size `TemporalWindow` instances with uniform shape:

$$\mathbf{X}_{\text{window}} \in \mathbb{R}^{W \times D}$$

where:
- $W$ is the configurable temporal window size (candidate target: $W = 8–12\text{ frames}$).
- $D$ is the feature dimension preserved from the underlying feature extractor (for schema `4.0.0`, $D = 111$).

This layer prepares model-ready input tensors for future sequence modeling (GRU, TCN, Transformers, or CTC decoders) without implementing, training, or tuning the models themselves.

---

## 2. Scope & Governance Boundaries

### Strict Governance Invariants
1. **Zero Model Training:** No temporal ML models, neural networks, or sequence classifiers were instantiated, fitted, or evaluated.
2. **Zero Synthetic Training Generation:** No synthetic samples or stitched static samples from `fingerspelling5` were fabricated for training purposes. Synthetic fixtures were restricted exclusively to unit tests and structural manual verification.
3. **Static Dataset Protection:** `backend/data/asl_static_landmarks.parquet` was never accessed, loaded, or modified.
4. **Permanent Signer D Sequestration:** Signer D remains strictly sealed. Any attempt to window sequences belonging to Signer D triggers an immediate, unconditional `SignerSequestrationError`.
5. **No Invented Padding:** Following M0 architecture, the pipeline does not invent arbitrary padding schemes. Sequences with incomplete windows are handled explicitly via configuration policies (default: reject/drop trailing incomplete frames).
6. **Hexagonal Architecture Preservation:** All domain models and window builders are pure Python standard library value objects with zero third-party ML runtime dependencies (no NumPy, PyTorch, or scikit-learn in domain code).

---

## 3. Architecture & Module Design

Milestone 2 cleanly integrates into the established hexagonal architecture:

```
src/asl_translator/
├── domain/temporal/                    <-- PURE DOMAIN (ZERO HEAVY DEPENDENCIES)
│   ├── __init__.py                     # Package exports
│   ├── errors.py                       # Domain exception hierarchy (windowing errors added)
│   ├── models.py                       # Value objects: TemporalWindow, TemporalWindowConfig, etc.
│   ├── validation.py                   # Invariant validators: validate_temporal_window, etc.
│   └── builder.py                      # Pure domain TemporalWindowBuilder
├── application/
│   ├── ports/
│   │   └── temporal_window.py          # TemporalWindowingPort interface
│   └── services/
│       └── temporal_window.py          # TemporalWindowingService with sequestration guards
└── infrastructure/temporal/
    └── local_dataset_adapter.py        # M1 filesystem ingestion adapter
```

---

## 4. Temporal Window Contract & Specifications

### 4.1 Window Size ($W$) and Stride ($S$) Semantics

| Parameter | Type | Default | Domain Constraints | Semantic Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `window_size` ($W$) | `int` | `12` | $W \ge 1$, candidate $W \in [8, 12]$ | Number of consecutive frames captured in a window |
| `stride` ($S$) | `int` | `1` | $S \ge 1$ | Step size between successive window start frames |
| `max_missing_hands` | `int` | `0` | $0 \le M \le W$ | Allowed missing-hand frames before policy triggers |
| `missing_hand_policy` | `MissingHandPolicy` | `SKIP_WINDOW` | `SKIP_WINDOW`, `REJECT`, `ALLOW` | Handling of frames with undetected hands |
| `max_gap_duration_ms` | `float` | `200.0` | $> 0.0\text{ ms}$ | Maximum permitted inter-frame timestamp delta |
| `allow_cross_segment_boundaries` | `bool` | `True` | `bool` | Whether windows may span across annotated segments |
| `drop_incomplete_windows` | `bool` | `True` | `bool` | Whether trailing frames $< W$ are discarded or rejected |
| `target_feature_schema` | `str` | `"4.0.0"` | Valid schema string | Expected feature schema version |
| `expected_feature_dimension` | `int \| None` | `111` | $\ge 1$ or inferred | Expected dimensionality of each frame vector |

### 4.2 Mathematical Formulas & Timing Definitions

Following the approved Stage 4 M0 architecture corrections:

1. **Temporal Window Span:**
   $$\text{temporal\_span} = (W - 1) \times \Delta t$$
   For 30 FPS ($\Delta t \approx 33.33\text{ ms}$):
   - $W = 8 \implies \text{span} = 7 \times 33.33\text{ ms} \approx 233.3\text{ ms}$
   - $W = 10 \implies \text{span} = 9 \times 33.33\text{ ms} \approx 300.0\text{ ms}$
   - $W = 12 \implies \text{span} = 11 \times 33.33\text{ ms} \approx 366.7\text{ ms}$

2. **Initial Buffer Fill Time (Warmup Horizon):**
   $$\text{buffer\_fill\_time} = W \times \Delta t$$
   (e.g., $12 \times 33.33\text{ ms} \approx 400.0\text{ ms}$).

3. **Incremental Stride Step Duration:**
   $$\Delta t_{\text{step}} = S \times \Delta t$$
   (for $S=1 \implies \sim 33.3\text{ ms}$; for $S=2 \implies \sim 66.7\text{ ms}$).

---

## 5. Boundary & Discontinuity Handling

### 5.1 Temporal Discontinuity & Sensor Jitter (> 200 ms Gap)
Per Section 9 of `STAGE_04_TEMPORAL_ARCHITECTURE.md`, if the hardware timestamp delta between consecutive frames exceeds $200\text{ ms}$ ($\Delta t > 200\text{ ms}$, caused by dropped camera frames, OS thread stalling, or backgrounded browser tabs), a temporal discontinuity is declared.
- **Builder Behavior:** The sliding window will not cross the gap. Windows spanning across the gap are skipped, preserving kinematic velocity integrity.
- **Validation Rule:** Attempting to validate a window containing an inter-frame gap $> 200\text{ ms}$ raises an explicit `TemporalDiscontinuityError`.

### 5.2 Annotated Segment Boundaries
Continuous signing datasets feature steady-state hold intervals interspersed with transition movements.
- **`allow_cross_segment_boundaries = False`:** Windows are constrained entirely within the bounds of a single annotated segment. Candidate windows spanning two segments are dropped.
- **`allow_cross_segment_boundaries = True` (Default):** Windows can slide freely across boundaries. Windows crossing between signs or overlapping transition intervals are automatically flagged in their metadata:
  - `is_transition_window = True`
  - `primary_segment_type = TemporalSegmentType.TRANSITION`
  - `primary_label = None` (or transition token)

### 5.3 Missing Hand & Occlusion Policy
When MediaPipe hand tracking fails ($0$ hands detected):
1. **`SKIP_WINDOW` (Default):** Any window containing more than `max_missing_hands` (default: 0) is discarded during sliding window generation.
2. **`REJECT`:** Raises `WindowMissingHandPolicyError` if missing hand frames exceed the threshold.
3. **`ALLOW`:** Retains the window, recording `missing_hand_count` in metadata.
1. **`SKIP_WINDOW` (Default):** Any candidate window containing more than `max_missing_hands` (default: 0) missing-hand frames is discarded during sliding window generation.
2. **`REJECT`:** Raises `WindowMissingHandPolicyError` if missing-hand frames exceed `max_missing_hands`.
3. **`ALLOW`:** Permits construction and emission of a structurally valid `TemporalWindow` containing missing-hand frames, recording `missing_hand_count` in metadata.

#### Explicit `MissingHandPolicy.ALLOW` Semantics:
- **Structural Validity vs. Model Readiness:** `ALLOW` guarantees the structural integrity of the emitted `TemporalWindow` (exact window length $W$, consecutive frame indices, monotonic timestamps, no gap discontinuities $> 200\text{ ms}$, and accurate `missing_hand_count`). However, **`ALLOW` does NOT mean the window is automatically model-ready**.
- **Zero Silent Feature Fabrication:** In strict adherence to project governance, frames where `is_hand_detected is False` strictly retain `feature_vector = None`. The domain layer strictly prohibits silent zero-filling, mean-filling, or synthetic interpolation of missing feature vectors.
- **Strict Matrix Extraction Contract:** Calling `TemporalWindow.to_feature_matrix()` defaults to `pad_missing=False`. If any frame in the window lacks a feature vector, it strictly raises `MissingFeatureVectorError`. Callers or downstream consumers requiring dense tensors must explicitly supply an intentional representation or padding policy (e.g., passing `pad_missing=True, pad_value=0.0` or providing attention masks).

---

## 6. Incomplete Window & Trailing Frame Policy

In continuous video streaming or fixed-length clip ingestion, the sequence frame count $N$ is rarely an exact multiple of stride $S$:

$$N \not\equiv 0 \pmod S$$

- **`drop_incomplete_windows = True` (Default):** Trailing frames numbering $< W$ are discarded. The pipeline emits $\lfloor \frac{N - W}{S} \rfloor + 1$ complete windows.
- **`drop_incomplete_windows = False`:** If trailing frames exist after the final full window, an `IncompleteWindowError` is raised.
- **Padding Behavior:** The pipeline strictly avoids inventing padding (e.g. zero-padding or frame replication) at the windowing layer, ensuring that future models only train or infer on genuine optical frames.

---

## 7. Identity & Schema Isolation

To prevent subtle cross-contamination in ML pipelines:
1. **Sequence Isolation:** Windows are extracted strictly per-sequence. No window ever contains frames from different `sequence_id`s, `session_id`s, or `signer_id`s.
2. **Signer Sequestration:** If a sequence belongs to a sealed signer (Signer D), `TemporalWindowingService` aborts before processing and raises `SignerSequestrationError`.
3. **Schema Homogeneity:** All frames within a window must share the exact same `feature_schema_version` (e.g. `"4.0.0"`) and feature vector dimensionality (111-D). Mixed schemas raise `InconsistentFeatureSchemaError`.

---

## 8. What M2 Explicitly Does NOT Implement

To maintain rigorous stage-gate boundaries, the following components are strictly excluded from M2 and deferred to future milestones:
- **Temporal ML Models:** No GRU, LSTM, TCN, or Transformer architectures were implemented.
- **CTC Decoders:** No Connectionist Temporal Classification loss or decoding was implemented.
- **Model Training / Fitting:** No model weights, checkpoints, or training pipelines were created.
- **Hyperparameter Optimization:** No grid search or tuning of window size $W$ or stride $S$ was performed.
- **Production Streaming WebSocket:** Real-time WebSocket handlers for streaming windows remain deferred to Stage 5.

---

## 9. Verification Summary

All 27 required test and boundary conditions have been validated:
- **M2 Unit Tests:** 25/25 passing (`test_temporal_window.py`, `test_temporal_builder.py`, `test_temporal_window_service.py`).
- **All Temporal Tests:** 51/51 passing across domain, application, and infrastructure layers.
- **Full Backend Suite:** 238/238 passing across all unit and integration tests.
- **Type Checking:** 0 errors across 61 source files via `mypy`.
- **Formatting & Linting:** 100% clean on all M2 targets via `black` and `ruff`.
- **Manual Verification:** Synthetic CLI demonstration (`backend/scripts/verify_temporal_windowing.py`) executed with zero errors.

