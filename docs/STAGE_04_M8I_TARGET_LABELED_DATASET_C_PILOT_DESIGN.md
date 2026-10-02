# Stage 4 M8-I: Controlled Target-Labeled Dataset C Pilot Design

**Document Version:** 1.0.0  
**Milestone:** Stage 4 — Phase B Expansion / Target-Labeled Semantic Infrastructure (M8-I)  
**Author:** Antigravity (Implementation / Data-Engineering Engineer)  
**Senior Architecture / QA / Governance Reviewer:** ChatGPT (Senior Lead)  
**Final Approver:** User (Project Owner / Final Approver)  
**Date:** 2026-09-21  
**Status:** DESIGN PROPOSAL ONLY (Zero Production Code Modified / Awaiting Formal Approval)  

---

## Executive Summary & Problem Discovered

### The Problem
During Stage 4 M8-F semantic verification audits, it was authoritatively established that the existing **29 Dataset C candidate sign events** across 11 clips (signers `C-S001` through `C-S008`) possess complete temporal boundaries, valid frame accounting (1,232/1,232 frames), high inter-annotator agreement (tIoU $\ge 0.85$, $\kappa \ge 0.90$), and 100% passing tracking QC, but **lack contemporaneous prompt/target records**. 

The original collection sessions recorded continuous signing under broad repertoire categories (e.g. `continuous_words`, `confusable_sequences`) without preserving an explicit, auditable log of the intended ASL letter assigned to each physical take.

### Why Existing 29 Events Cannot Establish Semantic Ground Truth
Under non-negotiable project governance:
- **Zero Automated or Post-Hoc Label Inference:** An ASL letter cannot be derived or proposed from visual handshape appearance, MediaPipe landmarks, Stage 3 classifier predictions, or collection categories.
- **Visual Inspection Is Not Ground Truth:** Even when a handshape appears visually clear, declaring it ground truth without a contemporaneous prompt or human signer declaration violates the empirical integrity standard.
- **Current Evidence State:** The existing 29 candidate events remain `UNVERIFIED` under the current evidence state. They must not be semantically labeled from visual inference. If authoritative human semantic evidence is discovered or supplied in the future, those events may undergo the established semantic verification process. They remain untouched now; no relabeling is authorized.

### The Solution: Pre-Recording Prompt / Target Ledger
To enable genuine semantic ground truth for future Dataset C collection and evaluation, semantic targets must be established **BEFORE** recording begins:

```text
Human Target Selection (Operator)
       ↓
Authoritative Prompt/Target Record (Prompt/Target Ledger)
       ↓
Target Displayed to Signer (Cue Card / Screen)
       ↓
Physical Performance & Video Capture (Take)
       ↓
Intake Binding (Prompt ID ↔ Take ID ↔ Clip ID)
       ↓
Temporal Annotation (Tier 2 Sign Event)
       ↓
Target-to-Performance Verification (Human Confirms Target Was Executed)
       ↓
Semantic Ground Truth Binding (Tier2SignEvent.label = target_class)
```

---

## 1. Clean Architecture & Component Boundaries

The Prompt / Target Ledger integrates cleanly into the existing system following Domain-Driven Design (DDD) and Clean Architecture principles:

```text
+---------------------------------------------------------------------------------------+
| DOMAIN LAYER                                                                          |
| - prompt_models.py: PromptTargetRecord, PromptTargetState, TargetType                 |
| - prompt_validation.py: validate_prompt_target_record, validate_prompt_ledger          |
| - annotation_models.py: Tier2SignEvent.annotation_source ("PROMPT_LEDGER:<id>")       |
+---------------------------------------------------------------------------------------+
                                           ▲
                                           │ (depends on domain)
+---------------------------------------------------------------------------------------+
| APPLICATION LAYER                                                                     |
| - prompt_ledger_service.py: PromptLedgerService                                       |
|     * create_target_assignment()                                                      |
|     * record_take_capture()                                                           |
|     * verify_take_performance()                                                       |
|     * reject_take() / cancel_take() / flag_conflict()                                 |
| - semantic_annotation_service.py: SemanticAnnotationService (Extended Linkage)        |
+---------------------------------------------------------------------------------------+
                                           ▲
                                           │ (invoked by tools)
+---------------------------------------------------------------------------------------+
| INFRASTRUCTURE / PERSISTENCE / CLI LAYER                                              |
| - data/dataset_c/ledger/dataset_c_prompt_ledger.json: Persistent JSON Ledger          |
| - backend/scripts/manage_prompt_ledger.py: Operator intake/recording CLI              |
+---------------------------------------------------------------------------------------+
```

---

## 2. Domain Data Model & Schema Specification

### 2.1 Enumerations
```python
class TargetType(StrEnum):
    """Supported semantic target types."""
    STATIC_ASL_LETTER = "STATIC_ASL_LETTER"
    STATIC_WORD_SEQUENCE = "STATIC_WORD_SEQUENCE"  # Reserved for future continuous stages

class PromptTargetState(StrEnum):
    """Lifecycle state machine for prompt target records."""
    ASSIGNED = "ASSIGNED"          # Target assigned by operator prior to recording
    PERFORMED = "PERFORMED"        # Video capture completed and linked to prompt
    VERIFIED = "VERIFIED"          # Human reviewer verified signer executed intended target
    REJECTED = "REJECTED"          # Recording or performance failed QC / discarded
    CANCELLED = "CANCELLED"        # Take abandoned prior to completion
    CONFLICT = "CONFLICT"          # Conflicting targets or duplicate assignment detected
```

### 2.2 PromptTargetRecord Value Object
```python
@dataclass(frozen=True, slots=True)
class PromptTargetRecord:
    """Authoritative pre-recording prompt target assignment."""
    # Pre-Recording Identity
    prompt_id: str                   # Globally unique, e.g. 'PRM-CS009-SES01-TK001-A'
    session_id: str                  # Format 'SESxx'
    signer_id: str                   # Format 'C-Sxxx' (Signer D strictly barred)
    take_id: str                     # Format 'TKxxx'
    target_type: TargetType          # STATIC_ASL_LETTER for Stage 4
    target_class: str                # One of K=24 static ASL classes (A..Y, excluding J/Z)
    lexical_target: str | None       # null for pure single-letter takes
    operator_id: str                 # Human operator establishing target
    created_at_utc: str              # ISO-8601 UTC timestamp
    verification_state: PromptTargetState

    # Post-Capture Linkage (Populated during/after recording)
    clip_id: str | None = None               # e.g. 'C-S009-SES01-CLIP001'
    raw_video_sha256: str | None = None      # 64-char SHA-256 of raw MP4
    captured_at_utc: str | None = None       # ISO-8601 UTC timestamp of video take
    sign_event_id: str | None = None         # Tier 2 event ID, e.g. 'sign_0001'

    # Reviewer Sign-Off
    reviewer_id: str | None = None           # Human reviewer confirming execution
    reviewer_role: str | None = None         # 'Project Owner', 'Lead', 'Certified Linguist'
    reviewed_at_utc: str | None = None       # ISO-8601 UTC timestamp of verification
    notes: str = ""                          # Operational notes / rejection rationale
```

### 2.3 JSON Persistence Schema (`dataset_c_prompt_ledger.json`)
```json
{
  "schema_version": "1.0.0",
  "dataset": "Dataset C",
  "purpose": "Authoritative pre-recording semantic target ledger",
  "updated_at_utc": "2026-09-21T23:00:00Z",
  "ledger_entries": [
    {
      "prompt_id": "PRM-CS009-SES01-TK001-A",
      "session_id": "SES01",
      "signer_id": "C-S009",
      "take_id": "TK001",
      "target_type": "STATIC_ASL_LETTER",
      "target_class": "A",
      "lexical_target": null,
      "operator_id": "OP_LEAD_01",
      "created_at_utc": "2026-09-22T10:00:00Z",
      "verification_state": "VERIFIED",
      "clip_id": "C-S009-SES01-CLIP001",
      "raw_video_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "captured_at_utc": "2026-09-22T10:02:15Z",
      "sign_event_id": "sign_0001",
      "reviewer_id": "REV_LEAD_01",
      "reviewer_role": "Project Owner",
      "reviewed_at_utc": "2026-09-22T10:15:00Z",
      "notes": "Clean physical hold on A; prompt matched execution."
    }
  ]
}
```

---

## 3. Lifecycle State Machine & Provenance Chain

```mermaid
stateDiagram-v2
    [*] --> ASSIGNED: Operator creates pre-recording target (Prompt ID generated)
    ASSIGNED --> PERFORMED: Video recorded & linked to Prompt ID (Clip ID + SHA-256)
    ASSIGNED --> CANCELLED: Operator/Signer abandons take before recording
    ASSIGNED --> REJECTED: Capture failure / camera crash
    PERFORMED --> VERIFIED: Human reviewer verifies physical execution matches prompt
    PERFORMED --> REJECTED: Signer performed wrong sign / false start / framing failure
    ASSIGNED --> CONFLICT: Duplicate prompt assigned to same take
    PERFORMED --> CONFLICT: Conflicting reviewer evaluations
    VERIFIED --> [*]: Authoritative Ground Truth (Ingested into Tier 2 / Parquet)
    REJECTED --> [*]: Excluded from semantic ground truth
    CANCELLED --> [*]: Excluded from dataset
    CONFLICT --> [*]: Blocked pending governance adjudication
```

---

## 4. Failure Mode Handling & Defect Prevention

| Failure Case | Scenario | Expected State Transition | Dataset / Training Impact |
| :--- | :--- | :--- | :--- |
| **Case 1: Recording Rejected** | Target assigned, but camera drops frames, corrupts media, or crashes. | `ASSIGNED → REJECTED` | Zero training artifact generated. Video excluded or quarantined. |
| **Case 2: Missing Linkage** | Video exists in raw storage but cannot be bound to a prompt ID. | Retains `UNVERIFIED` | Fail-closed. Sign event label remains `[UNASSIGNED]`. Cannot be admitted. |
| **Case 3: Multiple Targets Assigned** | Operator accidentally logs two targets for the same take ID. | Transitions to `CONFLICT` | Both records preserved. Automated selection forbidden. Requires governance resolution. |
| **Case 4: Human Cancels Take** | Signer pauses, coughs, or take is abandoned before signing. | `ASSIGNED → CANCELLED` | No clip ingested. Prompt closed as abandoned. |
| **Case 5: No Valid Sign Event Found** | Video recorded, but MediaPipe / annotator finds no static hold (only transitions or no hand). | Retains `PERFORMED` / `REJECTED` | Cannot transition to `VERIFIED`. Semantic ground truth is never assigned without a valid sign event. |

---

## 5. 3–5 Clip Protocol-Validation Pilot

### 5.1 Pilot Scope & Objectives
The first protocol-validation pilot is intentionally small: **3–5 new clips**, not 24. The primary objective is to validate the Target Ledger workflow itself (including pre-assignment, physical take capture, prompt-to-video binding, temporal event linkage, human execution verification, and semantic provenance) before considering any larger data collection.

> [!IMPORTANT]
> **ILLUSTRATIVE TARGET EXAMPLES ONLY:**  
> Targets for the 3–5 pilot takes will be selected from the approved 24-class static vocabulary (e.g., `Clip 001 → A`, `Clip 002 → B`, `Clip 003 → C`, `Clip 004 → F`, `Clip 005 → V`). These are examples only and are NOT yet selected targets. The pilot does NOT require all 24 classes and does NOT prescribe 24 takes. Zero data is collected during this design phase.

### 5.2 Pilot Parameters
- **Signer ID:** `C-S009` (New expansion participant token; Signer D exclusion strictly enforced).
- **Session ID:** `SES01`.
- **Planned Volume:** **3 to 5 controlled clips** (`CLIP001` through `CLIP003`..`CLIP005`).
- **Target Vocabulary:** Selected from the approved 24 Stage 3 static classes (`A..Y`, excluding `J` and `Z`).
- **Target Duration:** 3.0 to 5.0 seconds per clip.
- **Framing & Setup:** Camera 1, 1280×720 @ 30 FPS, seated neutral position, 2-hand resting baseline with dominant signing hand executing prompt.

### 5.3 Core Workflow Tests
The 3–5 clip pilot must rigorously test the complete 9-point Target Ledger lifecycle:
1. Target assignment before recording (pre-recording ledger entry created in state `ASSIGNED`).
2. Deterministic prompt ID generation (e.g. `PRM-CS009-SES01-TK001-<LETTER>`).
3. Physical target presentation to signer (cue card / screen display).
4. Controlled video capture.
5. Prompt-to-video binding (linking Prompt ID ↔ Take ID ↔ Clip ID ↔ Video SHA-256 in state `PERFORMED`).
6. Tier 2 event linkage (identifying static hold interval `[start_frame, end_frame]` bound to prompt).
7. Human performance verification (human reviewer verifies signer executed the intended target, transitioning to `VERIFIED`).
8. Semantic provenance chain preservation (`Tier2SignEvent.label` populated from ledger).
9. Failure handling (deliberate validation of rejection, cancellation, and missing linkage cases).

### 5.4 Step-by-Step Execution Sequence
1. **Target Pre-Assignment:** Operator logs target in ledger before recording (`manage_prompt_ledger.py assign --signer C-S009 --session SES01 --class <LETTER>`), initializing state `ASSIGNED`.
2. **Prompt Presentation:** Visual cue card or prompt screen displays the assigned letter to the signer.
3. **Take Recording:** Camera records the physical signing take.
4. **Intake & Linkage:** Video is intaken via `intake_dataset_c.py`, computing raw SHA-256 and updating ledger to `PERFORMED`.
5. **Temporal Annotation:** Dual-pass temporal annotator identifies static hold interval and transition boundaries.
6. **Execution Verification:** Human reviewer inspects footage against prompt record. Upon human confirmation that the intended sign was performed, ledger transitions to `VERIFIED`.
7. **Semantic Annotation Binding:** `SemanticAnnotationService` consumes the verified ledger entry, populating `Tier2SignEvent.label = target_class` with `annotation_source = "PROMPT_LEDGER:<prompt_id>"`.
8. **Automated QC:** Validation suite confirms frame accounting, manifest hash invariance, and zero regressions.

---

## 6. Manifest Schema Impact Analysis

### Question: Must `data/dataset_c/manifests/dataset_c_manifest.json` schema change?
- **Analysis:**
  - `dataset_c_manifest.json` currently tracks clip-level metadata (`clip_id`, `signer_id`, `session_id`, `video_relative_path`, `raw_sha256`, `repertoire_category`, `notes`, etc.).
  - The Prompt / Target Ledger is a **manifest-adjacent artifact** (`data/dataset_c/ledger/dataset_c_prompt_ledger.json`) that maintains the bidirectional mapping `prompt_id ↔ clip_id ↔ raw_sha256`.
- **Recommendation:**
  - **Phase 1 Pilot:** **NO MANIFEST SCHEMA CHANGE REQUIRED.** The manifest remains bit-for-bit identical to baseline (`7BD8AC1...14A4C`). The ledger handles prompt-to-clip linkage externally.
  - **Future Admission (Optional):** Adding an optional field `"prompt_id": str | None = None` to `ClipManifestEntry` would be completely backwards-compatible, but should be deferred until formal Dataset C admission authorization.

---

## 7. Testing & Quality Assurance Strategy

The implementation will include comprehensive unit and integration tests:

1. **Domain Tests (`test_prompt_ledger_models.py`):**
   - `test_prompt_id_deterministic_format`: Asserts prompt ID structure.
   - `test_vocabulary_validation_k24`: Confirms 24 valid classes accept.
   - `test_reject_j_and_z`: Rejects J and Z with descriptive error.
   - `test_signer_d_exclusion_invariant`: Rejects any signer token containing 'D'.
   - `test_null_lexical_target`: Validates pure letter takes have null lexical target.
   - `test_state_machine_valid_transitions`: Validates `ASSIGNED → PERFORMED → VERIFIED`.
   - `test_state_machine_invalid_transitions`: Rejects `ASSIGNED → VERIFIED` without `PERFORMED`.

2. **Application Service Tests (`test_prompt_ledger_service.py`):**
   - `test_create_target_assignment`: Verifies ledger creation.
   - `test_record_take_capture_linkage`: Binds video SHA and clip ID.
   - `test_duplicate_prompt_rejection`: Prevents duplicate prompt IDs.
   - `test_conflicting_target_handling`: Flags conflicting targets as `CONFLICT`.
   - `test_case1_recording_rejection`: Validates failure transition to `REJECTED`.
   - `test_case2_missing_linkage_fail_closed`: Leaves unlinked events `UNVERIFIED`.
   - `test_case4_cancellation_handling`: Validates `CANCELLED` transition.
   - `test_case5_no_sign_event_handling`: Blocks verification if no Tier 2 event exists.

3. **Integration Pipeline Test (`test_prompt_semantic_integration.py`):**
   - Simulates end-to-end flow: Prompt assigned → Take captured → Tier 2 event annotated → Verified → Ingested to Parquet/JSON.

---

## 8. Governance Impact & Hard Stop Boundaries

- The existing 29 candidate events remain `UNVERIFIED` under the current evidence state. They must not be semantically labeled from visual inference. If authoritative human semantic evidence is discovered or supplied in the future, those events may undergo the established semantic verification process. They remain untouched now.
- Dataset C admission status remains `PENDING_ADMISSION`.
- Milestone M9 evaluation remains `NOT STARTED`.
- Signer D remains `SEALED`.
- Zero repository files modified in this step.
- Zero Git commits, tags, or pushes.
- **Hard Stop:** Awaiting Senior Architecture / QA Lead and Project Owner approval of this architecture before creating production code or collecting pilot footage.

