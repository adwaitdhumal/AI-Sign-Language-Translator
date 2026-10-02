# Stage 4 M8-D: Dataset C Admission Closure & Governance Review

**Document Version:** 1.0.0  
**Milestone:** Stage 4 M8-D — Dataset C Admission Closure  
**Author:** Antigravity (Implementation Engineer)  
**Senior Reviewer:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Final Approver:** User  
**Date:** 2026-09-20  
**Status:** COMPLETE (Awaiting Senior Lead Review)  

---

## 1. Executive Summary

Milestone M8-D executes an authoritative, controlled admission-closure review for continuous signing data (Dataset C) and evaluates whether conditions are satisfied to transition candidate data into admitted production status.

The milestone objective is strictly bounded by two formal outcomes:
- **Outcome A:** `DATASET C ADMISSION NOT READY` (if mandatory admission conditions remain unresolved);
- **Outcome B:** `ADMISSION_PROPOSAL_READY_FOR_SENIOR_LEAD_AUTHORIZATION` (if and only if all applicable admission prerequisites are demonstrably satisfied).

**Determination:** **OUTCOME A — `DATASET C ADMISSION NOT READY`**.

The empirical and architectural evidence establishes that:
1. **Semantic Ground Truth is Absent:** 100% of physical sign event annotations remain strictly non-semantic (`label = "[UNASSIGNED]"`) and lexical sequence targets remain placeholder tokens (`lexical_target = "[UNVERIFIED_PILOT_SEQUENCE]"`). Production admission requires verified ASL alphabet classes ($K=24$) and verified words.
2. **Pilot Scope Restriction:** The three Session 3 candidate clips (`C-S001-SES03-CLIP001`, `CLIP002`, `CLIP003`) were recorded and annotated under Milestone M8-B explicitly as pilot calibration evidence to validate infrastructure, not as production training/evaluation ground truth.
3. **Session Dispositions Pending:** Prior sessions SES01 (truncated capture, duplicate SHA hashes) and SES02 (failed diagnostic framing hand detection) lack annotations and require formal Senior Lead manifest disposition (quarantine/rejection).
4. **Provisional Policy Decisions Pending:** The 1.0s lead-in/lead-out rest buffer rule and the consensus agreement thresholds ($\text{tIoU} \ge 0.80$, $\kappa \ge 0.90$) remain classified as `PROVISIONAL_UNDER_REVIEW`, awaiting Senior Lead policy determination.
5. **M9 Planned Design Blocked:** The dataset contains physical recordings from only 1 human signer (`C-S001`), which renders the planned $\mathbf{SIGNER} \to \mathbf{SESSION} \to \mathbf{CLIP} \to \mathbf{WINDOW}$ signer-held-out cross-signer evaluation design mathematically impossible.
6. **Admission Invariant Intact:** The software safety invariant `manifest_mutation_authorized = False` remains strictly enforced. Zero automated or manual mutations have been performed on the dataset manifest.

Therefore, the authoritative decisions are:
* **Dataset C Admission Decision:** **`DATASET C ADMISSION NOT READY`**
* **Milestone M9 Status:** **`M9 NOT READY`**

---

## 2. Baseline

The authoritative Git baseline was verified prior to this review:

* **HEAD Commit SHA:** `268a9039f9afaa35ccde5e9564101a18fbe99801`
* **Exact Git Tag:** `stage4-m8-b`
* **Active Branch:** `master`
* **Working Tree State:** Clean with respect to M8 deliverables. Unrelated pre-existing Stage 3 and M5 working-tree files remain untouched and unstaged.
* **Staged Changes:** Exactly 0 files staged (`git diff --cached --name-status` is empty).

---

## 3. Dataset C Current State

Physical filesystem inspection of `data/dataset_c/` and the authoritative dataset manifest (`data/dataset_c/manifests/dataset_c_manifest.json`, SHA-256: `606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0`) confirms the exact current state:

### 3.1 Registry & Status
* **Total Registered Signers:** 1 (`C-S001`).
* **Total Registered Sessions:** 3 (`C-S001-SES01`, `C-S001-SES02`, `C-S001-SES03`).
* **Total Video Clips in Manifest:** 9 clips (3 clips per session).
* **Total Admitted Clips:** **0 clips** (100% of clips remain `admission_status = "pending"` and `qc_status = "candidate"`).
* **Manifest Admission Status:** `PENDING_ADMISSION`.
* **Manifest QC State:** `PENDING_AUDIT`.
* **Manifest Collection Status:** `COLLECTION IN PROGRESS`.
* **Manifest Dataset Version:** `1.0.0-candidate`.
* **Target Resolution:** $1280 \times 720$ (720p).
* **Nominal Frame Rate:** 30.0 fps.

### 3.2 Physical Storage & Artifacts
* **Raw Video Directory (`data/dataset_c/raw/C-S001/`):**
  - `SES01/`: 3 MP4 files (`C-S001-SES01-CLIP001.mp4`, `CLIP002.mp4`, `CLIP003.mp4`), ~227 KB each.
  - `SES02/`: 3 MP4 files (`C-S001-SES02-CLIP001.mp4`, `CLIP002.mp4`, `CLIP003.mp4`), 3.2 MB – 4.2 MB each.
  - `SES03/`: 3 MP4 files (`C-S001-SES03-CLIP001.mp4`, `CLIP002.mp4`, `CLIP003.mp4`), 1.9 MB – 2.4 MB each.
* **Annotation Directory (`data/dataset_c/annotations/C-S001/`):**
  - `SES01/`: Directory absent (zero annotations).
  - `SES02/`: Directory absent (zero annotations).
  - `SES03/`: 6 verified files:
    - `C-S001-SES03-CLIP001.json` (Tier 4 sequence record, 4024 bytes)
    - `C-S001-SES03-CLIP001_tier1.parquet` (Tier 1 frame table, 4558 bytes)
    - `C-S001-SES03-CLIP002.json` (Tier 4 sequence record, 3695 bytes)
    - `C-S001-SES03-CLIP002_tier1.parquet` (Tier 1 frame table, 4230 bytes)
    - `C-S001-SES03-CLIP003.json` (Tier 4 sequence record, 3686 bytes)
    - `C-S001-SES03-CLIP003_tier1.parquet` (Tier 1 frame table, 4230 bytes)

---

## 4. SES01 / SES02 / SES03 Disposition

A comprehensive per-session audit establishes the following operational findings:

### 4.1 Session `SES01` (Clips 001, 002, 003)
* **Collection Context:** Initial continuous signing collection attempt.
* **Physical Integrity:** Severely truncated/abnormal recordings. File sizes are ~227 KB (spanning only ~147 frames of degraded encoding).
* **Cryptographic Finding:** `CLIP002` and `CLIP003` share identical SHA-256 hashes (`65eac3330feea5f5ade599015cdb834582321094e38b5579180a9f3656a86dc0`), confirming duplicate capture ingestion failure.
* **Annotation State:** Absent (`NOT FOUND`).
* **QC Coordinator Status:** `PENDING_PREREQUISITES` (`PREREQUISITES_INCOMPLETE`).
* **Disposition Finding:** **NOT ADMISSIBLE**. Requires formal Senior Lead authorization to transition manifest state to `admission_status = "quarantined"` or `"rejected"`. In accordance with M8-D rules, the manifest remains unmutated pending that explicit decision.

### 4.2 Session `SES02` (Clips 001, 002, 003)
* **Collection Context:** Second continuous signing collection attempt.
* **Preflight Verification:** Device acquisition succeeded, but diagnostic optical framing preflight failed hand detection (0/5 hands detected).
* **Recording Status:** Correctly blocked by capture safety guards; recording was aborted.
* **Annotation State:** Absent (`NOT FOUND`).
* **QC Coordinator Status:** `PENDING_PREREQUISITES` (`PREREQUISITES_INCOMPLETE`).
* **Disposition Finding:** **NOT ADMISSIBLE**. Requires formal Senior Lead authorization to transition manifest state to `admission_status = "quarantined"` or `"rejected"`. The manifest remains unmutated.

### 4.3 Session `SES03` (Clips 001, 002, 003)
* **Collection Context:** Physical framing adjusted; optical preflight passed (5/5 hands detected).
* **Physical Integrity:** 3 valid continuous signing clips (total 294 frames, ~9.8s duration at 30.0 fps, 1280x720).
* **Cryptographic Verification:** SHA-256 hashes verified bit-by-bit identical to manifest entries:
  - `CLIP001`: `b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa`
  - `CLIP002`: `e612d8f184811a9a3f261c9f9c7e93d025dc23c9970f9d93a73552c01e2cb0a1`
  - `CLIP003`: `5f83ff6bb55907f6e1354e9b046665faae6ecd3e39fae684e996747357e702b1`
* **Annotation State:** Full Tier 1–4 dual-pass audited pilot annotations exist.
* **QC Coordinator Status:** Emits `recommendation = "PILOT_QC_PASS"` and `admission_proposal_status = "ADMISSION_PROPOSAL_PENDING_REVIEW"`.
* **Disposition Finding:** **PILOT CALIBRATION EVIDENCE ONLY; NOT ADMITTED**. While SES03 successfully validated infrastructure, its non-semantic labels and pilot calibration scope preclude production admission.

---

## 5. Semantic Ground-Truth Status

The presence of verified semantic ground truth is an absolute, non-negotiable prerequisite for admitting a production machine learning dataset.

Inspection of the SES03 annotation artifacts confirms:
1. **Tier 2 Discrete Sign Events:**
   - Every sign event in `CLIP001`, `CLIP002`, and `CLIP003` (6 sign events total) is labeled:
     ```text
     "label": "[UNASSIGNED]"
     ```
2. **Tier 4 Sequence Targets:**
   - Every sequence target in `CLIP001`, `CLIP002`, and `CLIP003` is recorded as:
     ```text
     "lexical_target": "[UNVERIFIED_PILOT_SEQUENCE]"
     "ordered_sign_labels": ["[UNASSIGNED]", "[UNASSIGNED]"]
     ```
3. **Governance Compliance:**
   - In Milestone M8-B, retaining non-semantic placeholders was a mandatory governance requirement to prevent unverified capture repertoire categories from masquerading as linguistic ground truth.
4. **Admission Consequence:**
   - A dataset whose labels are entirely `[UNASSIGNED]` cannot train, calibrate, or benchmark ASL recognition models ($K=24$ alphabet classes).
   - **Critical Gate Verdict:** **SEMANTIC GROUND TRUTH IS ABSENT — DIRECT ADMISSION BLOCKER**.

---

## 6. Dataset Scale & Generalization Readiness

Evaluating the current physical dataset against the planned Milestone 9 (M9) continuous temporal evaluation design yields:

### 6.1 Cohort & Diversity Metrics
* **Signer Diversity:** Exactly 1 human signer (`C-S001`).
* **Session Diversity:** Exactly 1 valid recording session (`SES03`).
* **Repertoire Coverage:** 3 categories recorded (`continuous_words`, `repeated_signs`, `variable_speed`) out of the proposed 11 categories.
* **Repeated Sign Coverage:** Exactly 1 verified repeated-sign instance (`CLIP002` with canonical `REPEATED_SIGN_PULSE`).
* **Transition Coverage:** Exactly 3 transition instances across all clips.
* **Total Temporal Volume:** 294 frames (~9.8 seconds total duration).

### 6.2 Leakage-Safe Partitioning Feasibility
The authoritative M6/M7 data architecture specifies a strict hierarchical partitioning policy:
$$\mathbf{SIGNER} \longrightarrow \mathbf{SESSION} \longrightarrow \mathbf{CLIP} \longrightarrow \mathbf{WINDOW}$$

* **Evaluation Impact:** To evaluate cross-signer generalization without data leakage, separate human signers must be partitioned into Training, Validation, and Test sets. With only 1 human signer in the dataset:
  - Cross-signer partitioning is **mathematically impossible**;
  - Training on `C-S001` and testing on `C-S001` violates the foundational signer-held-out validation protocol established in Stage 3 and M4;
  - A held-out test split cannot be constructed without unexposed signers.
* **Governance Note:** The cohort target of $\ge 8$ signers across $\ge 3$ sessions and 11 categories is a **proposed/unvalidated design target**, not a frozen admission gate. However, because the actual dataset cannot support the planned signer-held-out evaluation design, this represents a **critical M9 readiness blocker**.

---

## 7. Provisional Policy Status

Three operational QC policies remain classified as `PROVISIONAL_UNDER_REVIEW`. Their current governance status is:

### 7.1 Lead-In / Lead-Out Rest Buffer Rule
* **Documented Rule:** Minimum 1.0s (1000 ms) of stationary neutral rest before active signing onset and after active signing release (M7 §8.2, §15.1).
* **Observed Reality (M8-B Calibration):** In natural continuous signing, signers transition rapidly into and out of articulatory space. Observed lead-in buffers ranged from 500 ms to 700 ms; lead-out buffers ranged from 333 ms to 766 ms. All 3 SES03 clips violated the strict 1000 ms rule.
* **Status:** **`POLICY DECISION PENDING`**. Senior Lead policy must formally resolve whether to relax this rule (e.g., lead-in rest $\ge 300$ ms, entry transition $\ge 150$ ms, combined buffer $\ge 500$ ms) or maintain strict studio rest buffers.

### 7.2 Inter-Annotator Boundary Agreement (tIoU)
* **Documented Reference:** $\text{tIoU} \ge 0.80$ (M6 §6.2, M7 §15.1).
* **Observed Reality (M8-B Calibration):** Dual-pass audit on SES03 achieved mean $\text{tIoU} = 0.9701$ ($\pm 1$ frame delta).
* **Status:** **`POLICY DECISION PENDING`**. Retained as an empirical reference comparison; Senior Lead has not formally adopted it as a frozen production gate.

### 7.3 Inter-Annotator State Agreement (Cohen's Kappa)
* **Documented Reference:** $\kappa \ge 0.90$ (M6 §6.2, M7 §15.1).
* **Observed Reality (M8-B Calibration):** Dual-pass audit on SES03 achieved mean $\kappa = 0.9795$.
* **Status:** **`POLICY DECISION PENDING`**. Retained as an empirical reference comparison; Senior Lead has not formally adopted it as a frozen production gate.

---

## 8. Frozen Requirement Verification

Compliance against all approved, frozen M6/M7 specifications:

| Frozen Requirement | Specification Source | Observed Status | Evidence Summary |
|---|---|---|---|
| **Container & Codec Integrity** | M7 §4, §15.1 | `PASS` | H.264 MP4 container, decodable stream, zero corruption on SES03. |
| **Minimum Resolution** | M7 §4, §15.1 | `PASS` | $1280 \times 720$ (meets $\ge 720$p minimum specification). |
| **Minimum Frame Rate** | M7 §4, §15.1 | `PASS` | 30.0 fps (meets $\ge 30.0$ fps minimum specification). |
| **Dropped Frame Rate** | M7 §4, §15.1 | `PASS` | 0.0% dropped frames on SES03 (ceiling $\le 1.0\%$). |
| **Tracking Confidence Quality** | M7 §6, §15.1 | `PASS` | 100.0% of frames with hands have tracking conf $\ge 0.80$ on SES03 ($\ge 95\%$). |
| **Tier 1 Frame Accounting** | M6 §5.1, M7 §9 | `PASS` | 294 frames contiguous (0 to $N-1$) without gaps or overlaps. Parquet verified. |
| **Tier 2 Hold Interval Topology** | M6 §5.2, M7 §10 | `PASS` | Holds $\ge 500$ ms, non-overlapping, verified consensus bounds. |
| **Tier 3 Canonical Transitions** | M6 §5.3, M8-A/B | `PASS` | Exactly one canonical `TransitionType` enum member; composite slashes rejected. |
| **Repeated Sign Invariant** | M6 §5.5, M7 §10 | `PASS` | `CLIP002` captures two distinct sign events separated by `REPEATED_SIGN_PULSE`. |
| **Tier 4 Provenance Tracking** | M7 §12, M8-A | `PASS` | Full provenance schema, Git SHA, audit logs, revision histories verified. |
| **Decoupled Admission Safety** | M8-A, M8-B | `PASS` | `manifest_mutation_authorized = False` enforced by software invariant. |
| **Temporal Model Families** | M3, M4, M6 §8 | `PASS` | TemporalMLP, CausalTCN, CausalGRU implemented, unit tested, available. |
| **Benchmark Runner Safety Guard**| M8 Harness | `PASS` | Fail-closed guard halts if `manifest.qc_state != "ADMITTED"`. |
| **Signer D Sequestration** | M1, M6 §7.3, M7 §14| `PASS` | Deterministic domain-level Signer D sequestration invariant strictly preserved. |
| **Semantic Ground Truth** | M6 §4.1, M7 §9 | `FAIL` | 100% `[UNASSIGNED]`. Mandatory for production admission. |

---

## 9. Admission Safety Verification

The admission safety architecture was audited to ensure zero risk of accidental manifest mutation:

1. **Software Invariant:** In `backend/src/asl_translator/application/services/dataset_c_qc.py`, `DatasetCQCCoordinator.evaluate_clip_admission()` explicitly hardcodes:
   ```python
   manifest_mutation_authorized = False
   ```
2. **Audit Tool Mode:** `backend/scripts/qc_dataset_c.py` operates strictly as a read-only audit tool. It accepts no `--admit`, `--mutate`, or `--write` arguments.
3. **Absence of Mutation Logic:** The repository contains zero functions or methods that modify manifest admission statuses from `pending` to `admitted`.
4. **Integrity Confirmation:** Manifest SHA-256 remains bit-by-bit identical (`606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0`).
5. **Future Tooling Requirement:** A controlled, auditable admission transition tool will be required as an **operational implementation deliverable in a future explicitly authorized admission milestone**, and its absence here is an intended safety property.

---

## 10. Admission Readiness Matrix

| Requirement Dimension | Governance Category | Status | Evaluation Evidence & Governance Context | Blocks Admission? | Blocks M9? |
|---|---|---|---|---|---|
| **Capture Video Format** | Frozen Specification | `PASS` | MP4, H.264, decodable stream, zero corruption on SES03. | NO | NO |
| **Capture Resolution** | Frozen Specification | `PASS` | 1280×720 (meets $\ge 720$p minimum requirement). | NO | NO |
| **Capture Frame Rate** | Frozen Specification | `PASS` | 30.0 fps (meets $\ge 30.0$ fps minimum requirement). | NO | NO |
| **Dropped Frame Rate** | Frozen Specification | `PASS` | 0.0% dropped frames across SES03 clips ($\le 1.0\%$). | NO | NO |
| **Tracking Quality** | Frozen Specification | `PASS` | 100.0% frames with hands have tracking conf $\ge 0.80$ on SES03 ($\ge 95\%$). | NO | NO |
| **Tier 1 Frame Accounting** | Frozen Specification | `PASS` | 294 frames contiguous, zero gaps, zero overlaps on SES03. | NO | NO |
| **Tier 2 Hold Interval QC** | Frozen Specification | `PASS` | Holds $\ge 500$ ms, verified consensus bounds on SES03. | NO | NO |
| **Tier 3 Canonical Transitions** | Frozen Specification | `PASS` | Single canonical `TransitionType` enum; composite slashes rejected. | NO | NO |
| **Repeated Sign Pulse** | Frozen Specification | `PASS` | `REPEATED_SIGN_PULSE` explicitly captured in `CLIP002`. | NO | NO |
| **Tier 4 Provenance Audit** | Frozen Specification | `PASS` | Complete provenance schema, Git SHA, audit logs, revision histories. | NO | NO |
| **Admission Safety Separation** | Frozen Invariant | `PASS` | `manifest_mutation_authorized = False`; zero accidental mutation pathways. | NO | NO |
| **Temporal Model Families** | Frozen Specification | `PASS` | TemporalMLP, CausalTCN, CausalGRU implemented and tested. | NO | NO |
| **Benchmark Runner Safety** | Frozen Invariant | `PASS` | Fail-closed guard halts if `qc_state != "ADMITTED"`. | NO | NO |
| **Signer D Sequestration** | Frozen Invariant | `PASS` | Deterministic domain-level Signer D sequestration invariant preserved. | NO | NO |
| **Lead-In/Out Rest Buffer** | Provisional Rule | `PROVISIONAL` | SES03 buffers range from 333ms to 766ms (below provisional 1000ms rule). | **YES** | **YES** |
| **Inter-Annotator tIoU Gate** | Provisional Rule | `PROVISIONAL` | Mean $\text{tIoU} = 0.9701$; meets reference 0.80, but remains under review. | **YES** | **YES** |
| **Inter-Annotator Kappa Gate** | Provisional Rule | `PROVISIONAL` | Mean $\kappa = 0.9795$; meets reference 0.90, but remains under review. | **YES** | **YES** |
| **Semantic Class Labels** | Frozen Specification | `FAIL` | 100% `[UNASSIGNED]`. No ASL alphabet letters assigned. | **YES** | **YES** |
| **Lexical Target Labels** | Frozen Specification | `FAIL` | 100% `[UNVERIFIED_PILOT_SEQUENCE]`. Ground truth targets absent. | **YES** | **YES** |
| **Signer Cohort Target** | Proposed Design Target | `PARTIAL` | 1 signer observed vs proposed $\ge 8$. Blocks planned cross-signer split. | NO (Proposed) | **YES (Design)** |
| **Multi-Session Target** | Proposed Design Target | `PARTIAL` | 1 valid session (`SES03`) vs proposed $\ge 3$. Blocks session variance. | NO (Proposed) | **YES (Design)** |
| **Repertoire Category Target** | Proposed Design Target | `PARTIAL` | 3 categories recorded vs proposed 11. Limited coverage. | NO (Proposed) | **YES (Design)** |
| **Cross-Signer Split Feasibility** | Planned Evaluation Design | `FAIL` | Cannot create Train / Val / Test partitions with 1 signer. | NO (Evaluation) | **YES (Design)** |
| **Hardware Monotonic Verification**| Proposed Protocol | `NOT YET VERIFIED` | Metadata verified; automated frame delta check script not yet executed. | **YES** | **YES** |

---

## 11. Admission Decision

In accordance with strict milestone governance rules and the demonstrable presence of unresolved admission blockers:

### Final Admission Verdict:
**`DATASET C ADMISSION NOT READY`**

Outcome B (`ADMISSION_PROPOSAL_READY_FOR_SENIOR_LEAD_AUTHORIZATION`) is strictly disallowed because mandatory admission prerequisites—including semantic ground truth, session dispositions, and provisional rule resolutions—remain unresolved.

---

## 12. M9 Status

Because Dataset C has not been admitted, the benchmark harness fails closed by design.

### Final M9 Verdict:
**`M9 NOT READY`**

---

## 13. Governance Confirmation

The implementation engineer explicitly verifies and certifies that:
* **Signer D:** **NOT ACCESSED / PERMANENTLY SEALED IN COLD STORAGE**.
* **Sealed Test Set:** **NOT ACCESSED**.
* **Model Training:** **NOT PERFORMED**.
* **Model Benchmarking:** **NOT PERFORMED**.
* **Model Evaluation:** **NOT PERFORMED**.
* **Unauthorized Manifest Mutation:** **ZERO MUTATIONS PERFORMED**.
* **Dataset C Manifest SHA-256:** `606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0` (unmodified).

---
*End of Stage 4 M8-D Dataset C Admission Closure & Governance Review Report.*

