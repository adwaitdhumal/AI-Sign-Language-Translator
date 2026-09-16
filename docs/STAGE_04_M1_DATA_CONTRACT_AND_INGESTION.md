# Stage 4 Milestone 1: Temporal Data Ingestion & Sequence Data Contract

**Status:** IMPLEMENTATION COMPLETE — READY FOR LEAD REVIEW  
**Date:** 2026-09-16  
**Milestone:** Stage 4 Milestone 1 (M1)  
**Parent Architecture:** [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
**Git Baseline HEAD:** `dc9c8ee2d3f78a3c7536af41b48f8174da98333a` (Preserved, 0 Commits, 0 Staged Files)  

---

## 1. Executive Summary & Objective

Stage 4 Milestone 0 established the authoritative temporal architecture and data-feasibility framework for continuous ASL translation. It proved that the existing static benchmark (`fingerspelling5`, Dataset A) cannot support temporal modeling due to the absence of continuous inter-sign movements, coarticulation, and non-gesture transitions.

The objective of **Milestone 1 (M1)** is to implement the production-quality, type-safe, and architecturally isolated infrastructure required to:
1. Represent, validate, and serialize genuine continuous temporal signing sequences.
2. Enforce strict temporal ordering, frame-state invariants, and segment boundaries.
3. Enforce cryptographic-grade sequestration of test signers (specifically Signer D).
4. Provide ingestion ports, adapters, and automated dataset feasibility inspection tools.

### Scope Governance
- **Zero Model Training:** No temporal ML models were trained, evaluated, or benchmarked.
- **Zero Synthetic Stitching:** No static clips from `fingerspelling5` were concatenated to fabricate artificial transitions.
- **Strict Stage 3 Isolation:** All Stage 3 static recognition components, feature extractors (V1–V4), and test suites remain 100% unmodified and operational.
- **Signer D Sequestration:** Signer D was never loaded, inspected, or queried. Any attempt to access sealed signers triggers an explicit `SignerSequestrationError`.

---

## 2. Architecture & Layering Alignment

Milestone 1 follows the project's strict hexagonal architecture:

```
src/asl_translator/
├── domain/temporal/                    <-- PURE PYTHON, ZERO HEAVY DEPENDENCIES
│   ├── __init__.py
│   ├── errors.py                       # Domain exception hierarchy
│   ├── models.py                       # Frozen immutable domain entities & enums
│   └── validation.py                   # Strict validation invariants & sequestration guards
├── application/
│   ├── ports/temporal_dataset.py       # Reader & splitter interface contracts
│   └── services/
│       ├── temporal_split.py           # Vocabulary/signer-disjoint partitioning
│       └── inspect_temporal_dataset.py # Feasibility analysis & reporting
├── infrastructure/temporal/
│   ├── __init__.py
│   └── local_dataset_adapter.py        # JSON filesystem adapter & serialization
└── scripts/
    └── inspect_temporal_dataset.py     # Production CLI feasibility inspection tool
```

---

## 3. Domain Contract Specification

All domain entities are implemented in `asl_translator.domain.temporal.models` as pure Python dataclasses (`frozen=True`) with zero third-party dependencies (no NumPy, PyTorch, TensorFlow, scikit-learn, FastAPI, or MediaPipe runtime).

### 3.1 Enumerations
- **`TemporalFrameState`**:
  - `VALID`: Hand detected, landmarks valid, Stage 3 geometric features extracted.
  - `NO_HAND_DETECTED`: Frame processed, zero hands detected in vision pipeline.
  - `POOR_TRACKING`: Hand detected but key landmark confidence or tracking quality below threshold.
  - `INTERPOLATED`: Missing frame filled by kinematic interpolation.
  - `PADDED`: Boundary frame injected for window padding.
- **`TemporalSegmentType`**:
  - `STEADY_STATE`: Stable articulation of a target sign.
  - `TRANSITION`: Movement between consecutive signs or hand repositioning.
  - `NEUTRAL`: Rest posture, hands resting, or non-signing interval.
- **`SignerPartition`**:
  - `TRAIN`: Training partition.
  - `VALIDATION`: Validation partition.
  - `TEST`: Test partition (subject to sequestration checks).

### 3.2 Domain Entities
- **`TemporalSegment`**:
  - Represents an annotated temporal interval: `(segment_type, label, start_frame, end_frame, start_timestamp_ns, end_timestamp_ns, confidence)`.
  - Invariants: `end_frame >= start_frame`, `end_timestamp_ns >= start_timestamp_ns`, `0.0 <= confidence <= 1.0`.
  - Label constraints: `label` is mandatory for `STEADY_STATE` and must be `None` for `TRANSITION` and `NEUTRAL`.
- **`TemporalFrameInput`**:
  - Represents a single discrete time step: `(frame_index, timestamp_ns, hand, handedness, feature_vector, feature_schema_version, frame_state)`.
  - When `frame_state == VALID`: `hand` must be present, `feature_vector` must be a tuple of floats (111-D for schema 4.0.0), and `feature_schema_version` must be populated.
  - When `frame_state == NO_HAND_DETECTED`: `hand` and `feature_vector` must be `None`.
- **`TemporalSequenceMetadata`**:
  - Captures acquisition context: `(sequence_id, signer_id, session_id, camera_id, nominal_fps, resolution, total_frames, duration_ms, label_summary)`.
- **`TemporalSequence`**:
  - Aggregates metadata, an immutable tuple of `TemporalFrameInput`, and an immutable tuple of `TemporalSegment`.
  - Provides helper methods: `get_frame()`, `slice_frames()`, `steady_state_segments()`, `transition_segments()`.
- **`SignerSplitDefinition`**:
  - Defines partition assignments and sealed signers: `(train_signers, validation_signers, test_signers, sealed_signers)`.
  - Provides methods: `is_signer_sealed(signer_id)` and `all_signers()`.

---

## 4. Validation Invariants & Safety Enforcements

Validation rules are centralized in `asl_translator.domain.temporal.validation` and executed during instantiation and ingestion.

### 4.1 Temporal Consistency & Monotonicity
- `frame_index` strictly increases by 1: $f_{i+1} = f_i + 1$.
- `timestamp_ns` is strictly monotonically increasing: $t_{i+1} > t_i$.
- Non-monotonic timestamps or non-consecutive frame indices raise `TemporalMonotonicityError`.

### 4.2 Feature Schema Uniformity
- All `VALID` frames within a `TemporalSequence` must share identical `feature_schema_version` (e.g. `"4.0.0"`) and identical feature vector dimensionality (111-D).
- Inconsistent schemas within a sequence raise `TemporalSchemaInconsistencyError`.

### 4.3 Segment Validity
- Every segment's `start_frame` and `end_frame` must lie within $[0, N_{\text{frames}} - 1]$.
- Segment timestamps must fall within the sequence start and end timestamps.
- Inverted frames or out-of-bounds segments raise `TemporalSegmentBoundaryError`.

### 4.4 Signer Sequestration & Leakage Prevention
- Signer D is configured as a `sealed_signer` in default split definitions.
- `validate_signer_split_disjointness()` enforces:
  $$\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$$
- Any attempt to access, ingest, or partition a sealed signer without authorization raises an uncatchable `SignerSequestrationError`.

---

## 5. Application Layer Services & Ports

### 5.1 Ports (`application/ports/temporal_dataset.py`)
- **`TemporalDatasetReaderPort`**:
  - `read_sequence(sequence_id: str) -> TemporalSequence`
  - `list_sequence_ids() -> list[str]`
  - `iter_sequences() -> Iterator[TemporalSequence]`
- **`TemporalSplitterPort`**:
  - `split_dataset(sequences, split_def, include_sealed_test) -> dict[SignerPartition, list[TemporalSequence]]`

### 5.2 Services
- **`TemporalSplitService` (`application/services/temporal_split.py`)**:
  - Validates signer disjointness prior to splitting.
  - Partitions sequences into `TRAIN`, `VALIDATION`, and `TEST`.
  - Blocks sealed signers unless `include_sealed_test=True` is explicitly passed (prohibited during M1).
  - Verifies zero post-split partition overlap.
- **`InspectTemporalDatasetService` (`application/services/inspect_temporal_dataset.py`)**:
  - Ingests temporal sequences and extracts comprehensive structural and physical metrics:
    - Total signers, sessions, sequences, frames.
    - Observed frame rate (FPS), frame delta statistics ($\Delta t_{\text{mean}}$, $\Delta t_{\text{min}}$, $\Delta t_{\text{max}}$).
    - Hand detection rate and missing hand count.
    - Breakdown of steady-state, transition, and neutral intervals.
    - Label and signer frame distributions.
    - Discovered transition pairs ($A \to B, B \to C$).
  - Evaluates dataset against feasibility criteria:
    - Minimum 3 distinct signers.
    - At least 1 transition interval and 1 valid inter-sign transition pair.
    - Nominal frame rate $\ge 15.0$ FPS.
    - Hand detection rate $\ge 85.0\%$.
  - Generates verdict: `FEASIBLE_FOR_TEMPORAL_MODELING`, `UNFEASIBLE_MISSING_TRANSITIONS`, or `UNFEASIBLE_INSUFFICIENT_SIGNERS`.

---

## 6. Infrastructure Adapter (`infrastructure/temporal/`)

- **`LocalTemporalDatasetAdapter` (`infrastructure/temporal/local_dataset_adapter.py`)**:
  - Reads individual sequence JSON files or unified directory manifests.
  - Implements `sequence_from_dict()` and `sequence_to_dict()` for lossless serialization.
  - Converts raw dictionaries into validated immutable domain models (`TemporalSequence`, `TemporalFrameInput`, `TemporalSegment`, `HandLandmarks`, `NormalizedLandmark`).
  - Automatically executes domain validation during ingestion.

---

## 7. Dataset Inspection CLI (`scripts/inspect_temporal_dataset.py`)

A production CLI utility was implemented to analyze dataset feasibility:

```bash
uv run python scripts/inspect_temporal_dataset.py [--dataset-path PATH] [--synthetic-demo]
```

### 7.1 Demonstration Execution Output
Running `--synthetic-demo` validates the inspection engine against continuous multi-signer sequences containing real transitions:

```
[INFO] Running inspection in synthetic demonstration mode...
==================================================================
          STAGE 4 M1: TEMPORAL DATASET INSPECTION REPORT          
==================================================================
Feasibility Verdict: FEASIBLE_FOR_TEMPORAL_MODELING

--- Dataset Summary ---
Total Signers:           3 (Signer01, Signer02, Signer03)
Total Sessions:          3
Total Sequences:         3
Total Frames:            155
Frames per Sequence:     min=45, max=60, mean=51.7

--- Frame Timing & Quality ---
Observed Frame Rate:     30.0 FPS
Frame Delta (dt):        mean=33.33 ms, min=33.33 ms, max=33.33 ms
Hand Detection Rate:     97.4% (151/155 frames)
Missing Hand Frames:     4

--- Temporal Interval & Transition Breakdown ---
Steady-State Intervals:  5
Transition Intervals:    2
Neutral Intervals:       0
Inter-Sign Transitions:  YES
Observed Transitions:    A->B, B->C

--- Label Distribution ---
  Sign 'A': 1 interval(s)
  Sign 'B': 2 interval(s)
  Sign 'C': 2 interval(s)

--- Signer Distribution (Frames) ---
  Signer 'Signer01': 60 frames
  Signer 'Signer02': 50 frames
  Signer 'Signer03': 45 frames

--- Feasibility Findings & Notes ---
  * Dataset satisfies continuous sequence, transition, and signer diversity requirements.
==================================================================
```

---

## 8. Verification Evidence & Quality Assurance

### 8.1 Automated Unit & Integration Testing
All 21 newly authored M1 tests and all 187 existing Stage 1–3 tests passed cleanly:

```
tests/unit/domain/temporal/test_temporal_models.py::test_temporal_segment_construction_and_immutability PASSED
tests/unit/domain/temporal/test_temporal_models.py::test_temporal_frame_input_defaults_and_immutability PASSED
tests/unit/domain/temporal/test_temporal_models.py::test_temporal_sequence_metadata_and_sequence_properties PASSED
tests/unit/domain/temporal/test_temporal_models.py::test_signer_split_definition_helpers PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_frame_valid PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_frame_missing_hand_rules PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_frame_invalid_attributes PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_segment PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_sequence_empty PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_sequence_duplicate_and_monotonicity PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_temporal_sequence_inconsistent_schema PASSED
tests/unit/domain/temporal/test_temporal_validation.py::test_validate_signer_split_disjointness_and_sequestration PASSED
tests/unit/application/test_temporal_split.py::test_temporal_split_service_partitions_disjoint_signers PASSED
tests/unit/application/test_temporal_split.py::test_temporal_split_service_blocks_sealed_signer_access PASSED
tests/unit/application/test_temporal_split.py::test_temporal_split_service_rejects_overlapping_partitions PASSED
tests/unit/infrastructure/temporal/test_local_dataset_adapter.py::test_sequence_from_dict_success PASSED
tests/unit/infrastructure/temporal/test_local_dataset_adapter.py::test_sequence_from_dict_monotonicity_failure PASSED
tests/unit/infrastructure/temporal/test_local_dataset_adapter.py::test_local_temporal_dataset_adapter_io PASSED
tests/unit/application/test_inspect_temporal_dataset.py::test_inspect_empty_dataset PASSED
tests/unit/application/test_inspect_temporal_dataset.py::test_inspect_dataset_without_transitions PASSED
tests/unit/application/test_inspect_temporal_dataset.py::test_inspect_dataset_with_transitions_and_multiple_signers PASSED

====================== 208 passed, 7 warnings in 30.89s =======================
```

### 8.2 Code Quality & Static Analysis
1. **Ruff Linter:** `uv run ruff check src/ tests/ scripts/` (0 errors on M1 targets).
2. **Black Formatter:** `uv run black --check src/ tests/ scripts/` (All 13 M1 files formatted cleanly).
3. **Mypy Static Type Checker:** `uv run mypy src/` returned `Success: no issues found in 58 source files` in strict type-checking mode.

### 8.3 Git Repository Integrity
- Current commit hash: `dc9c8ee2d3f78a3c7536af41b48f8174da98333a`.
- Git staging index: 0 staged files.
- Zero commits created.
- Zero tags created.
- Zero git pushes executed.

---

## 9. Deliverables Summary

| Milestone Deliverable | Path | Status |
|---|---|:---:|
| Temporal Domain Models | [`src/asl_translator/domain/temporal/models.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/domain/temporal/models.py) | Verified |
| Validation & Sequestration | [`src/asl_translator/domain/temporal/validation.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/domain/temporal/validation.py) | Verified |
| Application Ports | [`src/asl_translator/application/ports/temporal_dataset.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/application/ports/temporal_dataset.py) | Verified |
| Split Service | [`src/asl_translator/application/services/temporal_split.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/application/services/temporal_split.py) | Verified |
| Inspection Service | [`src/asl_translator/application/services/inspect_temporal_dataset.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/application/services/inspect_temporal_dataset.py) | Verified |
| Filesystem Adapter | [`src/asl_translator/infrastructure/temporal/local_dataset_adapter.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/infrastructure/temporal/local_dataset_adapter.py) | Verified |
| Inspection CLI Tool | [`scripts/inspect_temporal_dataset.py`](file:///G:/asl-translator-stage2fixed/asl-translator/backend/scripts/inspect_temporal_dataset.py) | Verified |
| Unit Test Suite (21 Tests) | `tests/unit/domain/temporal/`, `tests/unit/application/`, `tests/unit/infrastructure/temporal/` | 100% Pass |

---

## 10. Conclusion & Lead Review Gate

Stage 4 Milestone 1 is complete. The system possesses a strictly validated, immutable data contract and ingestion pipeline capable of accepting continuous signing datasets while preventing test set contamination and enforcing sign language temporal semantics.

**Next Milestone:** Stage 4 Milestone 2 (Temporal Baseline Model & Sliding Window Architecture) pending formal Lead review and authorization.

