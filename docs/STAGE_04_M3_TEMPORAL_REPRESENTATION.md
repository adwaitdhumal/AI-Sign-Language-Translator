# Stage 4 Milestone 3: Temporal Representation & Model Interface

**Document Version:** 1.0.0  
**Milestone:** Stage 4 Milestone 3 (M3)  
**Parent Architecture:** [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
**Pipeline Baseline:** [`docs/STAGE_04_M2_SEQUENCE_PIPELINE.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M2_SEQUENCE_PIPELINE.md)  
**Git Baseline Commit:** `6ff4716cb91fdb6470f14c4922b36dd88452ea76` (`stage4-m2`)  
**Status:** IMPLEMENTATION COMPLETE — PENDING LEAD REVIEW  

---

## 1. Executive Summary & Objective

Following the completion and formal approval of Stage 4 Milestone 2 (deterministic temporal sequence slicing and windowing pipeline), **Milestone 3 (M3)** establishes the deterministic, model-ready temporal representation layer and an implementation-independent temporal model abstraction for future temporal sequence learning.

M3 is strictly an **architectural and engineering foundation milestone**:
- It establishes the formal contracts and transformation logic converting validated `TemporalWindow` instances into dense, model-ready `TemporalModelInput` tensors ($[W, 111]$ for schema 4.0.0 and $[W, 63]$ for raw 3D landmarks).
- It establishes the abstract `TemporalModelPort` contract and a minimal typed `TemporalSignPrediction` result.
- It supplies a deterministic synthetic stub adapter to verify the end-to-end interface without introducing ML framework dependencies.
- It strictly enforces zero silent data fabrication (no zero-padding, mean-padding, or coordinate interpolation).

---

## 2. Scope & Governance Boundaries

### Strict Governance Invariants:
1. **Zero Production Model Training:** No temporal ML models, recurrent networks (GRU, LSTM), convolutional networks (TCN), or Transformers were instantiated, fitted, or evaluated.
2. **Zero Hyperparameter Sweeps:** No optimization or tuning of window size $W$, stride $S$, learning rates, or model capacity was performed.
3. **Zero Model Selection Claims:** No competitive benchmarking or accuracy claims were made between candidate representations.
4. **Zero Missing-Hand Padding / Fabrication:** Unresolved missing-hand frames are strictly rejected. No silent zero-filling, mean-filling, coordinate interpolation, or neighbor duplication was introduced.
5. **Static Dataset Isolation:** `backend/data/asl_static_landmarks.parquet` was never accessed, loaded, queried, or modified.
6. **Permanent Signer D Sequestration:** Reuses the existing M1/M2 deterministic domain-level `SignerSplitDefinition.is_signer_sealed(signer_id)` invariant. No independent or hardcoded `"D"` detection rule exists; all representation transformations, model-ingress validations, and model adapters delegate strictly to `split_def.is_signer_sealed(signer_id)`. Any attempt to transform or evaluate windows belonging to sealed signers triggers an immediate `SignerSequestrationError`.
7. **Hexagonal Architecture Decoupling:** Domain models and application ports are pure standard library abstractions with zero third-party ML runtime dependencies (no PyTorch, TensorFlow, CUDA, or scikit-learn in domain/application layers).

---

## 3. Architecture & Data Flow

M3 integrates into the established pragmatic hexagonal architecture, adding representation transformation and model ingress ports:

```
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 4 Milestone 2: Temporal Windowing (Preserved)                   │
│                                                                        │
│   TemporalSequence ──> [ TemporalWindowBuilder ] ──> TemporalWindow    │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │ (W frames, metadata, schema)
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 4 Milestone 3: Representation & Model Interface                  │
│                                                                        │
│   [ TemporalRepresentationPort ]                                       │
│          │                                                             │
│          ├── FeatureVectorTemporalRepresentation ──> [W, 111] (Schema 4.0.0)
│          └── LandmarkTemporalRepresentation      ──> [W, 63]  (Raw 3D Landmarks)
│                                                                        │
│                                   │                                    │
│                                   ▼                                    │
│                        [ TemporalModelInput ]                          │
│                                   │                                    │
│                                   ▼                                    │
│                          [ TemporalModelPort ]                         │
│                                   │                                    │
│                                   ▼                                    │
│                       [ TemporalSignPrediction ]                       │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 4. Approved Representations

Both representations are implemented behind the single unified `TemporalRepresentationPort` application protocol:

### 4.1 Primary Representation: `FeatureVectorTemporalRepresentation` (Option E / V4)
- **Input:** `TemporalFrameInput.feature_vector` across $W$ frames.
- **Output Tensor Shape:** $[W, 111]$ for Stage 3 feature schema `4.0.0` (or $[W, D]$ for validated schemas).
- **Properties:**
  - Preserves continuous geometric features (inter-finger distances, planar palm angles, finger curls) engineered and validated in Stage 3.
  - Guarantees $W$ preservation ($W \in [8, 12]$) and exact dimensionality ($D = 111$).
  - Preserves chronological frame ordering ($t_k > t_{k-1}$).
  - Strictly rejects mixed schema versions within a window.

### 4.2 Secondary Representation: `LandmarkTemporalRepresentation` (Option A / Raw 3D)
- **Input:** `TemporalFrameInput.hand.landmarks` across $W$ frames.
- **Output Tensor Shape:** $[W, 63]$ representing 21 normalized 3D landmarks $\times$ $(x, y, z)$ coordinates.
- **Properties:**
  - Preserves full spatial degrees of freedom directly from the Stage 2 hand normalizer.
  - Validates that every frame contains exactly 21 normalized landmarks.
  - Decoupled from static feature engineering schemas (`feature_schema_version = None`).

---

## 5. Temporal Contracts

### 5.1 `TemporalModelInput`
Standardized, immutable value object representing a model-ready tensor and its lineage:

| Field | Type | Description |
| :--- | :--- | :--- |
| `features` | `tuple[tuple[float, ...], ...]` | Dense immutable matrix of shape $[W, D]$ |
| `window_id` | `str` | Unique deterministic window identifier |
| `signer_id` | `str` | Signer identifier for partition isolation |
| `session_id` | `str` | Recording session identifier |
| `sequence_id` | `str` | Source continuous sequence identifier |
| `start_frame` | `int` | Initial frame index |
| `end_frame` | `int` | Terminal frame index |
| `start_timestamp_ns` | `int` | Initial hardware capture timestamp |
| `end_timestamp_ns` | `int` | Terminal hardware capture timestamp |
| `window_size` | `int` | Number of temporal steps $W$ |
| `feature_dimension` | `int` | Feature vector dimension $D$ ($111$ or $63$) |
| `representation_name` | `str` | `'feature_vector_v4'` or `'raw_landmarks'` |
| `feature_schema_version` | `str \| None` | Schema version string or `None` |

### 5.2 Minimal `TemporalSignPrediction`
Minimal typed result emitted by `TemporalModelPort`:

| Field | Type | Description |
| :--- | :--- | :--- |
| `predicted_label` | `str` | Predicted character or sign class (e.g. `'A'`, `'B'`) |
| `window_id` | `str` | Evaluated window identifier |
| `signer_id` | `str` | Signer identifier |
| `session_id` | `str` | Session identifier |
| `sequence_id` | `str` | Sequence identifier |
| `start_frame` | `int` | Evaluated initial frame index |
| `end_frame` | `int` | Evaluated terminal frame index |
| `start_timestamp_ns` | `int` | Initial window timestamp |
| `end_timestamp_ns` | `int` | Terminal window timestamp |
| `temporal_span_ms` | `float` | Continuous duration spanned by evaluated window |
| `feature_schema_version` | `str \| None` | Input feature schema version, if applicable |

---

## 6. Strict Missing-Hand Policy & Zero Silent Fabrication

Following the M2 contract, `MissingHandPolicy.ALLOW` permits the construction of structurally valid windows that record missing-hand counts. However:
1. **Model Ingress Requirement:** Temporal sequence representations require dense, complete inputs.
2. **Strict Rejection:** If a window contains any missing-hand frame (`is_hand_detected is False`, or missing feature vector/landmarks), both representation transformers strictly raise:
   ```python
   raise UnresolvedMissingHandError(...)
   ```
3. **Zero Silent Fabrication:** The pipeline strictly avoids zero-filling, mean-filling, coordinate interpolation, and frame replication. Any padding or imputation policy required for future model training must be an explicitly authorized and separate preprocessing policy.

---

## 7. Model Ingress & Validation Layering

Validation responsibilities are decoupled across milestone layers:
- **M1:** Validates frame non-negativity, landmark count (21), timestamp monotonicity, and sequence boundary non-overlap.
- **M2:** Validates window size $W$, stride $S$, inter-frame gap $\le 200\text{ ms}$, and sequence isolation.
- **M3:** Validates model-ingress tensor shape $[W, D]$, row count == $W$, row dimension == $D$, schema homogeneity, and enforces signer sequestration exclusively via the existing `split_def.is_signer_sealed(signer_id)` invariant.

---

## 8. Explicit Non-Goals & Deferred Decisions

The following capabilities are deliberately excluded from M3 and deferred to subsequent milestones:
1. **Temporal ML Model Training (M4):** Fitting TCN, GRU, or Temporal MLP weights.
2. **Temporal Model Selection & Evaluation (M4):** Cross-signer benchmarking on genuine continuous datasets.
3. **Missing-Hand Imputation / Masking Policy (M4):** Explicit masking or padding schemes for model training over tracking dropouts.
4. **Temporal Decoding & Smoothing (M5):** Hysteresis, debouncing, minimum dwell time, and inter-sign boundary detection.
5. **Confidence Calibration & Dynamic Abstention (M5):** Posterior probability margins and abstention state machines.
6. **Streaming WebSocket Integration (Stage 5):** Client-facing real-time camera buffering and WebSocket handlers.

---

## 9. Verification Evidence & Quality Gates

The M3 implementation was validated against all architectural invariants:

### 9.1 Test Suite Results
- **Targeted M3 Unit Tests:** 27 passed in 0.60s (`tests/unit/domain/temporal/test_temporal_representation.py`, `tests/unit/domain/temporal/test_temporal_model_input.py`, `tests/unit/application/test_temporal_model_port.py`).
- **Temporal Domain & Application Suite:** 94 passed in 1.17s (`tests/unit/domain/temporal`, `tests/unit/application`).
- **Full Backend Suite:** 267 passed in 22.68s (`tests/unit`, `tests/integration`), 0 regressions.

### 9.2 Code Quality & Static Analysis
- **Black Formatter:** Verified on all 13 M3 targets (0 formatting deviations).
- **Ruff Linter:** Verified on all 13 M3 targets (0 errors).
- **Mypy Static Type Checker:** Passed on all 65 source files (`Success: no issues found in 65 source files`).

### 9.3 Synthetic Pipeline Verification
Executed `backend/scripts/verify_temporal_representation.py`:
- Test 1: Feature-vector representation $[W=12, D=111]$ (schema `4.0.0`) verified.
- Test 2: Raw 3D landmark representation $[W=12, D=63]$ verified.
- Test 3: Determinism ($t_1 == t_2$) and temporal ordering ($r_k == f_k$) verified.
- Test 4: Strict missing-hand rejection (`UnresolvedMissingHandError`) verified for both representations.
- Test 5: Signer D and custom sealed-signer sequestration invariants verified via `split_def.is_signer_sealed` across representation, validation, and model adapter layers.
- Test 6: End-to-end synthetic sequence $\rightarrow$ window builder $\rightarrow$ representation $\rightarrow$ stub model $\rightarrow$ prediction pipeline verified.


