# STAGE 4 M8-I — TARGET-LABELED DATASET C PILOT CLOSURE REPORT

---

## 1. Executive Summary

Milestone 8-I (Target-Labeled Dataset C Pilot) has completed execution and is formally closed as a **protocol-validation milestone**. 

Following the definitive finding that the historical 29 candidate events across Signers C-S001 through C-S008 lacked preserved pre-recording target intent, M8-I designed, implemented, and validated an authoritative **target-before-recording ledger workflow**.

Under this protocol, a new signer cohort (`C-S009`, Session `SES01`) performed a controlled 3-clip pilot targeting static ASL letters **A**, **B**, and **C** using physical Camera 1 (Integrated Webcam). The protocol validated pre-recording ledger assignment (`TARGET_ASSIGNED`), physical capture and cryptographic binding (`TARGET_PERFORMED`), rigorous technical tracking QC via MediaPipe, and an independent human semantic review gate (`TARGET_VERIFIED`). 

When an initial capture for target **C** (`TK003`) failed the continuous active-frame tracking gate (63.81% coverage), the protocol demonstrated strict fail-closed governance: `TK003` was preserved unverified, and a controlled replacement take (`TK004`) was executed, achieving 92/92 active frames (100.0% coverage), 100.0% high confidence ($\ge 0.80$), and mean confidence 0.9720 across 3.07 seconds.

All three approved takes (`TK001` → A, `TK002` → B, `TK004` → C) were independently inspected and confirmed by the human reviewer (`PROJECT_OWNER`), successfully transitioning to `TARGET_VERIFIED` in the ledger. In accordance with strict governance rules, **zero semantic annotations were synthesized**, **Dataset C remains unadmitted** (`PENDING_ADMISSION`), **Milestone 9 remains unstarted** (`NOT_STARTED`), the **Dataset C manifest SHA-256 remains bit-for-bit invariant**, and **Signer D remains sealed and sequestered**.

---

## 2. M8-I Objective

The primary objective of Milestone 8-I was **infrastructure and protocol validation**:
1. Prove end-to-end that intended semantic targets can be established authoritatively in an immutable ledger *prior* to physical video recording.
2. Cryptographically bind raw video files to ledger prompts via SHA-256 hashes immediately post-recording.
3. Validate technical tracking quality using MediaPipe hand landmarker extraction and frozen temporal thresholds.
4. Establish an independent human verification gate separating physical capture from semantic ground-truth derivation.
5. Prove fail-closed behavior: unverified or failed takes cannot generate semantic ground truth.
6. Validate the recovery and preservation protocol when an individual take fails technical QC.

---

## 3. Baseline and Governance Invariants

Throughout the design, execution, recovery, and closure of M8-I, all repository baseline and governance invariants were continuously verified and remained 100% intact:

* **Baseline Git HEAD:** `180118d428100787eb0158654d6959bae54ec2c9`
* **Baseline Git Tag:** `stage4-m8-f-cs008-annotation`
* **Dataset C Manifest Path:** `data/dataset_c/manifests/dataset_c_manifest.json`
* **Dataset C Manifest SHA-256:** `7BD8AC1EF2B1258A625F332340FE6FC118596B3D2BC5E1587EF06CD660514A4C` *(Bit-for-bit unchanged)*
* **Historical Candidate Events:** All 29 candidate events from C-S001 to C-S008 remain untouched and `UNVERIFIED`.
* **Signer D Sequestration:** Strictly enforced; Signer D remains sequestered and excluded from all Dataset C collections.
* **Production Code:** Zero modifications to production source code in `backend/src/`.
* **Test Suite Status:** 29/29 unit and integration tests passing (`test_prompt_ledger_models.py`, `test_prompt_ledger_service.py`, `test_prompt_semantic_integration.py`).
* **Git Commit Status:** Zero commits performed. All documentation files were created in the repository workspace and exist strictly within the uncommitted working tree.

---

## 4. Target-Ledger Workflow Validation

M8-I validated the full 4-stage lifecycle state machine specified in the M8-I Pilot Design:

```text
[Operator Assignment]
         ↓
  TARGET_ASSIGNED  (Prompt record created in ledger with unique Prompt ID)
         ↓
[Physical Capture & SHA-256 Hash]
         ↓
  TARGET_PERFORMED (Raw video bound; technical tracking QC evaluated)
         ↓
[Human Semantic Review Gate]
         ↓
  TARGET_VERIFIED  (Human reviewer independently confirms execution matches target)
```

Key workflow properties validated:
* **Pre-Recording Determinism:** Prompt IDs (`PRM-<signer>-<session>-<take>-<target>`) are generated deterministically and written to `data/dataset_c/ledger/dataset_c_prompt_ledger.json` *before* the camera is engaged.
* **Collision Prevention:** Duplicate prompt assignments and take collisions within a session are rejected by domain validation.
* **Cryptographic Linkage:** Raw video bytes are hashed with SHA-256 upon capture completion; the hash is immutably recorded in the ledger entry.
* **Fail-Closed Gate:** `SemanticAnnotationService.create_target_labeled_annotation()` was tested directly against a `TARGET_PERFORMED` record; it raised `MissingPromptLinkageError`, proving that unverified takes cannot synthesize semantic labels.

---

## 5. Pilot Capture Summary

Four physical takes were executed under M8-I using Signer `C-S009`, Session `SES01` on Camera 1 (`Integrated Webcam`, 1280×720 @ 30 FPS):

| Take ID | Prompt ID | Target Class | Clip ID | Raw File Size | Duration | Total Frames | Raw Video SHA-256 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **TK001** | `PRM-C-S009-SES01-TK001-A` | **A** | `C-S009-SES01-CLIP001` | 2,014,609 bytes | 3.47 s | 104 | `4025f18e89f83ccdfefe166859c7e4fb13a87ed41ba7e3cad9d7c08485423d93` |
| **TK002** | `PRM-C-S009-SES01-TK002-B` | **B** | `C-S009-SES01-CLIP002` | 1,835,235 bytes | 2.57 s | 77 | `ffcb1b98fd941fe9ff3d55dcde4199b6a64a7c380963d7cee3e2198410b6112c` |
| **TK003** | `PRM-C-S009-SES01-TK003-C` | **C** | `C-S009-SES01-CLIP003` | 1,994,325 bytes | 3.50 s | 105 | `83272986c8bc291c21c43dadbef3925b4731194bff9effc6ab806676bc59a8aa` |
| **TK004** | `PRM-C-S009-SES01-TK004-C` | **C** | `C-S009-SES01-CLIP004` | 1,725,630 bytes | 3.07 s | 92 | `d44d4c9cbefd7abb1e9dbcb8b194dceb6ee600b3f8bd49ae75df164f195f8d6a` |

All four raw video files are immutably stored in `data/dataset_c/raw/C-S009/SES01/`.

---

## 6. Technical QC Results

Each captured clip underwent automated technical tracking QC via `MediaPipeHandLandmarkerAdapter` evaluating active frame coverage, tracking confidence, and hold interval boundaries:

| Take ID | Target | Active Frames | Frame Coverage | Mean Confidence | $\ge 0.80$ Conf Pct | Hold Interval | Hold Duration | Technical QC Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TK001** | A | 104 / 104 | **100.0%** | 0.9978 | 100.0% | Frames 15..88 | 2466.7 ms | **`PASS`** |
| **TK002** | B | 77 / 77 | **100.0%** | 0.9913 | 100.0% | Frames 11..65 | 1833.3 ms | **`PASS`** |
| **TK003** | C | 67 / 105 | **63.81%** | 0.9860 | 100.0% | Frames 10..56 | 1566.7 ms | **`FAIL`** (Insufficient Coverage) |
| **TK004** | C | 92 / 92 | **100.0%** | 0.9720 | 100.0% | Frames 13..78 | 2200.0 ms | **`PASS`** |

---

## 7. Replacement C Recovery

In initial take `TK003` (Target C), the signer executed the C handshape but lowered their hand prior to the end of the 3.5s capture window (retraction starting at frame 57), resulting in only 63.81% active frame coverage. 

Under the frozen Dataset C tracking gate, mean confidence cannot substitute for missing temporal coverage. The protocol responded as designed:
1. `TK003` was marked **`FAIL`** for technical QC.
2. The capture was **not deleted or overwritten**; it was preserved as an immutable audit record in state `TARGET_PERFORMED`.
3. A controlled replacement take `TK004` was established with prompt `PRM-C-S009-SES01-TK004-C`.
4. Signer maintained continuous hold throughout the capture window.
5. `TK004` authoritative capture and QC metrics:
   * **Take:** `TK004`
   * **Clip:** `C-S009-SES01-CLIP004`
   * **Total frames:** 92
   * **Active frames:** 92/92
   * **Active-frame coverage:** 100.0%
   * **$\ge 0.80$ confidence:** 92/92 = 100.0%
   * **Mean confidence:** 0.9720
   * **Duration:** 3.07 seconds
   * **Hold interval:** frames 13..78
   * **Hold duration:** 2200.0 ms
   * **Technical QC:** `PASS`
   * **Ledger state:** `TARGET_PERFORMED` at capture time, subsequently `TARGET_VERIFIED` through human review
   * **Raw SHA-256:** `d44d4c9cbefd7abb1e9dbcb8b194dceb6ee600b3f8bd49ae75df164f195f8d6a`

---

## 8. Human Semantic Verification

Following technical QC acceptance, an independent human semantic review gate was executed for the three successful captures. The human reviewer (`PROJECT_OWNER`, Project Owner) visually inspected the raw MP4 video streams and midpoint hold-interval frame samples:

* **Take `TK001` (ASL A):**
  * Evidence: Frame 51 sample (`scratch/C-S009-SES01-CLIP001_hold_sample.jpg`) & raw MP4.
  * Verified: Hand in compact fist with thumb vertical and resting along the index finger.
  * Decision: **`TARGET_VERIFIED`** (Timestamp: `2026-09-25T08:35:42.240463+00:00`).
* **Take `TK002` (ASL B):**
  * Evidence: Frame 38 sample (`scratch/C-S009-SES01-CLIP002_hold_sample.jpg`) & raw MP4.
  * Verified: Four fingers extended vertically together with thumb folded across palm.
  * Decision: **`TARGET_VERIFIED`** (Timestamp: `2026-09-25T08:35:54.650284+00:00`).
* **Take `TK004` (Replacement ASL C):**
  * Evidence: Frame 45 sample (`scratch/C-S009-SES01-CLIP004_hold_sample.jpg`) & raw MP4.
  * Verified: Curved fingers and opposed curved thumb forming a distinct open 'C' profile.
  * Decision: **`TARGET_VERIFIED`** (Timestamp: `2026-09-25T08:36:06.561331+00:00`).

All three records were transitioned to `TARGET_VERIFIED` via `PromptLedgerService.verify_take_performance()`.

---

## 9. Failed TK003 Preservation

In strict accordance with auditability and anti-tampering rules:
* Prompt `PRM-C-S009-SES01-TK003-C` was **NOT verified** (`reviewer_id: null`).
* Its state remains permanently **`TARGET_PERFORMED`**.
* The raw capture `C-S009-SES01-CLIP003.mp4` (SHA-256: `83272986c8bc...`) is preserved in `data/dataset_c/raw/C-S009/SES01/`.
* The prompt ledger records the complete history of both the sub-threshold take and its replacement.

---

## 10. Semantic Annotation Status

* **Directory:** `data/dataset_c/annotations/C-S009/`
* **Artifact Count:** **`0`** (Directory does not exist).
* **Governance Principle:** Human verification of the Target Ledger is an independent gate. Deriving Tier 2 sign events, Tier 3 transitions, frame-level JSON sequences, and Tier 1 Parquet landmarks is a downstream operation that requires separate authorization.
* **Fail-Closed Compliance:** No semantic annotation artifacts were synthesized or staged.

---

## 11. Dataset C Admission Status

* **Status:** **`PENDING_ADMISSION`** (Strictly Unadmitted).
* **Manifest Status:** `data/dataset_c/manifests/dataset_c_manifest.json` contains zero references to Signer `C-S009` or clips `CLIP001`–`CLIP004`.
* **Manifest SHA-256:** `7BD8AC1EF2B1258A625F332340FE6FC118596B3D2BC5E1587EF06CD660514A4C` *(Unchanged)*.
* **Admission Threshold:** 3 clips covering 3 static letters do not constitute an admissible dataset cohort.

---

## 12. Leakage & Signer-D Sequestration Status

* **Signer D Sequestration:** Verified 100% intact. Stage 3 sealed test participant Signer D was barred at the domain model level (`test_signer_d_sequestration_rejection`) and was not involved in any M8-I collection.
* **Signer Independence:** Signer `C-S009` is a completely new participant disjoint from Dataset A (`Signers A..E`) and Dataset C historical signers (`C-S001..C-S008`).
* **Partitioning:** No train/val/test split assignment was performed.

---

## 13. What M8-I Validated

M8-I successfully and authoritatively established:
1. **Target-Before-Recording Linkage:** Intended ASL letter targets can be deterministically established in machine-readable storage before cameras are energized.
2. **State Machine Transitions:** Ledger transitions (`TARGET_ASSIGNED` → `TARGET_PERFORMED` → `TARGET_VERIFIED`) execute correctly with validation guards.
3. **Cryptographic Binding:** Raw video files are immutably tied to prompt IDs via SHA-256 hashes.
4. **Automated Tracking QC:** Real-time extraction of MediaPipe landmarks, active frame coverage, and hold interval boundaries operates reliably on live hardware.
5. **Fail-Closed Annotation Behavior:** Unverified prompts cannot synthesize Tier 2 sign events or Tier 1 Parquet annotations.
6. **Recovery Protocol:** Sub-threshold takes are safely preserved while replacement takes are recorded and bound without ledger corruption.
7. **Human Semantic Verification Gate:** Explicit visual inspection by the Project Owner successfully validates performance correspondence.

---

## 14. What M8-I Did NOT Validate

M8-I explicitly **did not** validate or establish:
1. **Dataset C Admission:** Dataset C is not admitted to the project training pool.
2. **Repertoire Coverage:** Only 3 static letters (A, B, C) were tested; 21 static classes and all continuous multi-sign transition categories remain uncollected under the ledger workflow.
3. **Multi-Sign Sequences:** Coarticulation, variable-speed transitions, and continuous phrases were not tested.
4. **Signer Diversity:** Only a single signer (`C-S009`) in a single session (`SES01`) was recorded.
5. **Model Training or Benchmarks:** Zero models were trained, evaluated, or benchmarked.
6. **Milestone 9 Readiness:** M9 continuous temporal modeling cannot proceed until an admissible Dataset C cohort exists.

---

## 15. Known Limitations

1. **Vocabulary Scope:** 3 of 24 static classes tested (12.5% vocabulary coverage).
2. **Session Scope:** Single session (`SES01`) with constant camera framing and background.
3. **Automated Prompting UI:** Prompts were presented via terminal CLI countdown rather than a dedicated graphical signer prompter display.
4. **Annotation Serialization:** While `FileSystemAnnotationRepository` is implemented and unit-tested, live persistence of target-labeled pilot annotations to disk was intentionally withheld at this gate.

---

## 16. M8-I Exit Criteria Evaluation

| Exit Criterion | Required Condition | Actual Result | Status |
| :--- | :--- | :--- | :---: |
| **EC-1** | Target ledger schema implemented & tested | Unit & integration tests passing (29/29) | **`MET`** |
| **EC-2** | Target assigned prior to recording | Verified in ledger timestamps & CLI logs | **`MET`** |
| **EC-3** | Video capture cryptographically bound | SHA-256 computed & recorded for all 4 takes | **`MET`** |
| **EC-4** | Technical QC applied & enforced | TK003 failed & preserved; TK004 passed | **`MET`** |
| **EC-5** | Human verification gate executed | Explicit review by `PROJECT_OWNER` recorded | **`MET`** |
| **EC-6** | Fail-closed annotation behavior verified | Tested via exception & 0 annotations created | **`MET`** |
| **EC-7** | Dataset C manifest invariance | Manifest SHA-256 unchanged | **`MET`** |
| **EC-8** | Signer D sequestration | 100% isolated and sealed | **`MET`** |

---

## 17. Milestone 9 Preconditions & Readiness Status

Milestone 9 (Continuous Sign Language Translation Architecture & Modeling) has strict entry prerequisites:
1. An admitted continuous dataset with multi-signer diversity.
2. Verified multi-sign sequences with natural coarticulation and transition annotations.
3. Strict signer-independent train/validation/test splits.

**Current M9 Readiness:** **`NOT READY`**
* M8-I was a protocol-validation pilot for the Target Ledger, not a full collection campaign.
* Before M9 can begin, the approved Target Ledger workflow must be scaled across the full 24-class vocabulary and multi-sign continuous repertoires across multiple independent signers.

---

## 18. Final Decision

**MILESTONE 8-I IS FORMALLY CLOSED AS SUCCESSFUL.**

The Target Ledger workflow is proven, robust, and ready for full-scale collection planning. 

```text
================================================================================
M8-I TARGET-LABELED DATASET C PILOT: FORMALLY CLOSED

- Target Ledger Protocol: VALIDATED
- Pilot Captures (A, B, C): VERIFIED
- Sub-Threshold Recovery (TK003 -> TK004): DEMONSTRATED & PRESERVED
- Human Verification Gate: EXECUTED (PROJECT_OWNER)
- Fail-Closed Safety: VERIFIED (0 annotations synthesized)
- Dataset C Manifest: UNCHANGED (7BD8AC1E...)
- Dataset C Status: PENDING_ADMISSION
- Milestone 9: NOT STARTED
- Git Baseline: PRESERVED (HEAD: 180118d...)

HARD STOP ENFORCED.
Awaiting Senior Architecture / QA / Governance Lead review.
================================================================================
```

---

## 19. Documentation Artifacts Status

The documentation artifacts for Milestone 8-I were **created in the repository workspace** (present in the working tree; NOT committed to Git):
1. **Pilot Closure Report:** `docs/STAGE_04_M8I_TARGET_LABELED_DATASET_C_PILOT_CLOSURE_REPORT.md`
2. **Project Master Changelog:** `docs/PROJECT_MASTER.md` (updated under Section 19 with isolated M8-I changelog entry)
