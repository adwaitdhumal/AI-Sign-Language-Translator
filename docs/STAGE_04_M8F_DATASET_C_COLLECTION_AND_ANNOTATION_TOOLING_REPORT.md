# Stage 4 — Milestone 8-F Engineering & Governance Report

## Dataset C Collection Protocol & Multi-Tier Annotation Tooling
### Governance Corrections Pass Report

**Date:** 2026-09-20  
**Baseline Git Commit:** `db2f721c55e3a9c405d065970cd80dafe82dfa90` (`stage4-m8-e`)  
**Status:** M8-F GOVERNANCE CORRECTIONS COMPLETE (PENDING LEAD REVIEW / UNCOMMITTED)  
**Admission Status:** DATASET C IS NOT ADMITTED (`admission_status = "PENDING_ADMISSION"`)  
**Downstream State:** M9 NOT AUTHORIZED — BENCHMARKING / MODEL TRAINING STRICTLY PROHIBITED  

---

## 1. Executive Summary

Milestone M8-F operationalizes the approved governance, expansion, and quality assurance framework established in M7 and M8-E. Following the Senior Architecture / QA Lead review (`M8-F CONDITIONAL — CORRECTIONS REQUIRED`), this targeted governance correction pass resolved all four identified governance ambiguities without expanding scope, collecting new data, or altering Dataset C manifest records.

### Key Governance Corrections Implemented:
1. **Disposition Proposals vs. Authoritative Dispositions:** Explicitly decoupled analysis proposals from authoritative decisions. All proposals now carry `is_authoritative = False` and use standardized wording:
   - `SES01 -> QUARANTINE — PROPOSAL / PENDING AUTHORIZATION`
   - `SES02 -> REJECT — PROPOSAL / PENDING AUTHORIZATION`
   - `SES03 -> CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW`
2. **Authorization-Token Semantics & Governance Boundaries:** Enforced the core invariant that **"software token $\ne$ governance approval"**. Application code cannot self-manufacture governance authority. Introduced `ExternalGovernanceAuthorization` dataclass requiring external approval references and evidence documents.
3. **Proposed Collection Targets Distinct from Admission Gates:** Clarified that proposed planning targets (`1080p @ 60fps`, $\ge 8$ signers, $\ge 3$ sessions, 11 categories, speed/pause tiers, semantic Kappa $\ge 0.85$) are exploratory targets and **NOT** blocking admission gates. In preflight verification, proposed target deviations are captured under `planning_target_observations` and do not mark candidates unready (`is_ready = True`).
4. **`GAP` vs. Tier-1 Semantic Labels & Frame Accounting:** Explicitly established that `GAP` is strictly an internal structural/QC diagnostic condition, **NOT** a member of `FrameAccountedState`, **NOT** in `VALID_ASL_ALPHABET`, and **NOT** an admitted semantic ground-truth label.

---

## 2. Core Governance Invariants & Operational Boundaries

| Invariant | Implementation Mechanism | Verification Result |
| :--- | :--- | :--- |
| **QC Pass $\ne$ Admission** | Passing QC/validation does not alter `admission_status` | `dataset_c_manifest.json` top-level status remains `"PENDING_ADMISSION"`; all clips remain `"pending"` |
| **Annotation Complete $\ne$ Verified Ground Truth** | Structural validity (`VALID`) is strictly decoupled from semantic completeness (`VERIFIED_SEMANTIC_GROUND_TRUTH`) | Pilot annotations retaining `[UNASSIGNED]` or `[UNVERIFIED_PILOT_SEQUENCE]` fail closed under `validate_semantic_ground_truth(allow_unassigned=False)` |
| **Disposition Proposal $\ne$ Authoritative Disposition** | Proposals are non-authoritative recommendations (`is_authoritative = False`); proposal label explicitly indicates proposal status | Standardized wording enforced: `QUARANTINE — PROPOSAL / PENDING AUTHORIZATION`, `REJECT — PROPOSAL / PENDING AUTHORIZATION`, `CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW` |
| **Software Token $\ne$ Governance Approval** | Application code cannot manufacture approval; manifest mutation requires `ExternalGovernanceAuthorization` with approver, reference, and evidence doc | Missing or incomplete authorization fails closed with `UnauthorizedAdmissionMutationError` |
| **Proposed Targets $\ne$ Admission Gates** | Proposed expansion targets (1080p@60fps, signers, categories, Kappa) are non-blocking advisory targets | Candidates failing proposed targets retain `is_ready = True`; deviations recorded in `planning_target_observations` |
| **GAP is Diagnostic Only** | `GAP` is strictly a structural/QC diagnostic condition, not in `FrameAccountedState` and not in `VALID_ASL_ALPHABET` | `FrameAccountedState` contains only `SIGN`, `TRANSITION`, `REST`, `NO_HAND`, `LOW_CONFIDENCE`, `DROPPED`; `GAP` fails closed under semantic validation |
| **Signer D Sequestration** | Deterministic domain and application gates reject `D`, `SignerD`, `Signer_D`, `C-SD` | Rejected immediately with `SignerSequestrationError` |
| **Provisional vs. Frozen Metrics** | Consensus thresholds ($tIoU \ge 0.80$, $\kappa \ge 0.90$) remain `PROVISIONAL_UNDER_REVIEW`; semantic $\kappa \ge 0.85$ is `PROPOSED_UNVALIDATED` | Flagged as non-blocking calibration metrics; `is_production_gate = False` |
| **No Unapproved Frozen Gates** | No minimum 100 ms hold duration rule is enforced as a frozen gate | Holds $< 100\text{ ms}$ (e.g., 40 ms, 66.7 ms) pass validation successfully |
| **Static Alphabet Scope** | Static manual fingerspelling alphabet is strictly $K=24$ letters | Letters `A..Y` excluding dynamic `J` and `Z` |
| **Manifest Immutability** | Manifest SHA-256 verification | Bit-for-bit hash match: `606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0` |

---

## 3. Detailed Resolution of the 4 Governance Correction Areas

### 3.1 Area 1: Disposition Proposals vs. Authoritative Dispositions
- **Domain Model:** Added `proposal_label: str` and `is_authoritative: bool = False` to `DispositionProposal`.
- **Standardized Nomenclature:**
  - `SES01`: `QUARANTINE — PROPOSAL / PENDING AUTHORIZATION`
  - `SES02`: `REJECT — PROPOSAL / PENDING AUTHORIZATION`
  - `SES03`: `CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW`
- **Application & CLI:** Updated `DatasetCDispositionService` and `propose_dataset_c_disposition.py` to ensure every generated session and clip proposal is explicitly marked non-authoritative (`is_authoritative = False`) and side-effect free.

### 3.2 Area 2: Authorization-Token Semantics & Multi-Party Governance
- **Tripartite State Separation:**
  1. *Proposal:* Read-only analysis recommendation / audit finding (`DispositionProposal`).
  2. *Authorization Evidence:* External multi-party signed record (`ExternalGovernanceAuthorization`).
  3. *Manifest Mutation:* Authorized operational execution applying an approved disposition to an isolated manifest.
- **Model Definition:**
  ```python
  @dataclass(frozen=True, slots=True)
  class ExternalGovernanceAuthorization:
      authorization_token: str
      approver_id: str
      approval_reference: str
      evidence_document: str
      issued_at_utc: str
  ```
- **Execution Safety Gate:** `DatasetCDispositionService.apply_authorized_disposition` strictly validates that the authorization token matches `GOVERNANCE_ADMISSION_AUTH_TOKEN`, the approver ID is non-empty, the formal approval reference is valid, the evidence document is specified, and the proposal has not already been applied.

### 3.3 Area 3: Proposed Collection Targets vs. Admission Gates
- **Preflight Decoupling:** In `CollectionWorkflowService.verify_clip_preflight`, diagnostic outputs are partitioned into:
  - `fatal_issues`: Hard defects (missing source files, Signer D violations, duplicate SHA-256, corrupt video, 0 frames, below minimum decodable HD baseline). These drive `is_ready = False`.
  - `planning_target_observations`: Exploratory expansion targets (1080p resolution, 60fps frame rate, speed tiers, pause tiers). These are advisory only and **never** block readiness (`is_ready = True`).
- **Planning Audit:** Added `evaluate_expansion_planning_targets` to audit signers ($\ge 8$), sessions ($\ge 3$), categories ($11$), and Kappa ($\ge 0.85$) while explicitly marking `is_admission_gate = False` and `blocking = False`.

### 3.4 Area 4: `GAP` vs. Tier-1 Semantic Labels
- **Model Invariant:** Added explicit documentation on `FrameAccountedState` establishing that `GAP` is strictly an internal structural/QC diagnostic condition indicating missing or unaccounted frame intervals.
- **Exclusion from Canonical Enums:** Verified and tested that `GAP` is:
  - **NOT** in `FrameAccountedState` (`SIGN`, `TRANSITION`, `REST`, `NO_HAND`, `LOW_CONFIDENCE`, `DROPPED`).
  - **NOT** in `VALID_ASL_ALPHABET` ($K=24$ static letters).
  - **NOT** an admitted semantic ground-truth label.
- **Validation Gate:** `validate_semantic_ground_truth` fails closed with `SemanticGroundTruthError` if any event retains label `"GAP"` when `allow_unassigned=False`.
- **Documentation Cleanliness:** Removed all casual references conflating `GAP` with canonical frame states in `semantic_annotation_service.py` docstrings and project reports.

---

## 4. Architecture & Code Modifications Summary

### 4.1 Domain Layer (`backend/src/asl_translator/domain/temporal/`)
- `annotation_models.py`:
  - Added `ExternalGovernanceAuthorization` dataclass.
  - Added `proposal_label` and `is_authoritative = False` to `DispositionProposal`.
  - Documented `GAP` governance boundary on `FrameAccountedState`.
- `annotation_validation.py`:
  - Enforced that invalid labels (including `"GAP"`) raise `SemanticGroundTruthError` when `allow_unassigned=False`.

### 4.2 Application Layer (`backend/src/asl_translator/application/services/`)
- `dataset_c_disposition_service.py`:
  - Added `LABEL_SES01_PROPOSAL`, `LABEL_SES02_PROPOSAL`, `LABEL_SES03_PROPOSAL` constants.
  - Generated proposals with `proposal_label` and `is_authoritative = False`.
  - Updated `apply_authorized_disposition` to require `ExternalGovernanceAuthorization` and enforce boundary checks.
- `collection_workflow_service.py`:
  - Updated `PreflightCheckResult` with `fatal_issues` and `planning_target_observations`.
  - Updated `verify_clip_preflight` so proposed targets (1080p, 60fps) do not set `is_ready = False`.
  - Added `evaluate_expansion_planning_targets` auditing proposed targets without blocking candidates.
- `semantic_annotation_service.py`:
  - Updated docstring to clarify Tier 1 accounting states and state that `GAP` is purely structural/QC diagnostic.

### 4.3 Operational Scripts (`backend/scripts/`)
- `propose_dataset_c_disposition.py`:
  - Aligned CLI output with exact proposal wording and explicit non-authoritative markers.

### 4.4 Test Suites (`backend/tests/`)
- `test_dataset_c_disposition_service.py`:
  - Tested proposal labels, `is_authoritative = False`, and `ExternalGovernanceAuthorization` validation.
- `test_collection_workflow_service.py`:
  - Tested that 720p @ 30fps clips pass preflight with advisory observations.
  - Tested that expansion targets are non-blocking.
- `test_semantic_annotation_models.py`:
  - Tested `ExternalGovernanceAuthorization`, `DispositionProposal` immutability, and `GAP` exclusion from `FrameAccountedState` and `VALID_ASL_ALPHABET`.
- `test_m8f_governance_separation.py`:
  - Added dedicated tests for the 4 governance areas: proposal wording, authorization boundary, non-blocking targets, and `GAP` diagnostic status.

---

## 5. Verification Evidence & Quality Assurance

### 5.1 Automated Test Results
Full test suite execution:
```text
$env:PYTHONPATH="g:\asl-translator-stage2fixed\asl-translator;g:\asl-translator-stage2fixed\asl-translator\backend\src"; uv run --project backend pytest backend/tests/unit/domain/temporal/ backend/tests/unit/application/test_semantic_annotation_service.py backend/tests/unit/application/test_dataset_c_disposition_service.py backend/tests/unit/application/test_collection_workflow_service.py backend/tests/unit/application/test_dataset_c_qc.py backend/tests/unit/application/test_pilot_annotation_service.py backend/tests/unit/governance/test_m8f_governance_separation.py backend/tests/unit/infrastructure/ml/temporal/ -q

196 passed in 25.71s
```

### 5.2 Linting & Formatting Verification
```text
uv run --project backend ruff check backend/src/asl_translator/domain/temporal/ backend/src/asl_translator/application/services/semantic_annotation_service.py backend/src/asl_translator/application/services/dataset_c_disposition_service.py backend/src/asl_translator/application/services/collection_workflow_service.py backend/scripts/annotate_dataset_c.py backend/scripts/propose_dataset_c_disposition.py backend/tests/unit/domain/temporal/ backend/tests/unit/application/test_semantic_annotation_service.py backend/tests/unit/application/test_dataset_c_disposition_service.py backend/tests/unit/application/test_collection_workflow_service.py backend/tests/unit/governance/
All checks passed!

uv run --project backend ruff format --check ...
29 files already formatted
```

### 5.3 Manifest Bit-for-Bit Integrity Check
```text
(Get-FileHash data/dataset_c/manifests/dataset_c_manifest.json -Algorithm SHA256).Hash
606A1348A018F875F4B603735E67CF08F42FC3A964836EAFF3A0C2B89155D8E0
```
Status: **PASSED (BIT-FOR-BIT MATCH)**

### 5.4 CLI Disposition Proposal Audit Evidence
```text
$env:PYTHONPATH="g:\asl-translator-stage2fixed\asl-translator;g:\asl-translator-stage2fixed\asl-translator\backend\src"; uv run --project backend python backend/scripts/propose_dataset_c_disposition.py

--- Session Disposition Proposals (3) ---
Proposal ID:      PROP-SES01-DISPOSITION-QUARANTINE
  Target:         SESSION SES01 (Signer: C-S001)
  Current Status: pending
  Proposed Status:quarantined
  Proposal Label: QUARANTINE — PROPOSAL / PENDING AUTHORIZATION
  Authoritative:  False (NON-AUTHORITATIVE PROPOSAL ONLY)
  Rationale:      Severe kinematic tracking failure: 40-50% hand loss during continuous signing, temporal discontinuity, and non-compliant framing buffers.
  Requires Auth:  True (External Governance Boundary Lock)

Proposal ID:      PROP-SES02-DISPOSITION-REJECT
  Target:         SESSION SES02 (Signer: C-S001)
  Current Status: pending
  Proposed Status:rejected
  Proposal Label: REJECT — PROPOSAL / PENDING AUTHORIZATION
  Authoritative:  False (NON-AUTHORITATIVE PROPOSAL ONLY)
  Rationale:      Non-compliant capture geometry: camera recorded at 640x480 resolution violating 1080p/720p minimum protocol requirements, missing rest buffers.
  Requires Auth:  True (External Governance Boundary Lock)

Proposal ID:      PROP-SES03-DISPOSITION-CANDIDATE
  Target:         SESSION SES03 (Signer: C-S001)
  Current Status: pending
  Proposed Status:candidate
  Proposal Label: CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW
  Authoritative:  False (NON-AUTHORITATIVE PROPOSAL ONLY)
  Rationale:      Capture compliant: passes framing preflight, 100% landmark tracking retention, multi-tier annotation pilot complete. Retained as candidate pending full semantic ground truth verification and expansion.
  Requires Auth:  True (External Governance Boundary Lock)

--- Session Disposition Proposals Summary ---
  SES01 -> QUARANTINE — PROPOSAL / PENDING AUTHORIZATION
  SES02 -> REJECT — PROPOSAL / PENDING AUTHORIZATION
  SES03 -> CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW

--- Clip Disposition Proposals Summary ---
  CANDIDATE      : 3 clips
  QUARANTINED    : 3 clips
  REJECTED       : 3 clips
  Total Clip Proposals: 9
  All clip proposals are strictly non-authoritative (is_authoritative=False).
```

---

## 6. Scope Boundaries Maintained

In strict accordance with the M8-F governance correction instructions:
- **Zero Dataset Admission:** Dataset C admission status remains `"PENDING_ADMISSION"`.
- **Zero Manifest Modification:** Manifest was not staged, edited, or mutated.
- **Zero Model Training or Benchmarking:** No continuous models were trained, evaluated, or benchmarked.
- **Zero M9 Work:** Milestone M9 has not been initiated.
- **Zero Working Tree Contamination:** All changes are strictly isolated to M8-F files. No files have been staged or committed.

---

## 7. Milestone Disposition

Milestone M8-F targeted governance corrections are **COMPLETE** and verified against all governance invariants.

All code and documentation remain **UNCOMMITTED** and **UNSTAGED** awaiting formal review and disposition from the Senior Architecture / QA Lead and Final Approver.
