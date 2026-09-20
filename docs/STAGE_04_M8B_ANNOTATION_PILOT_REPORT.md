# Stage 4 M8-B Controlled Annotation Pilot & QC Calibration Report

**Milestone**: Stage 4 M8-B  
**Author**: Implementation Engineer  
**Senior Reviewer**: ChatGPT (Senior Architecture / ML / QA Lead)  
**Final Approver**: User  
**Date**: 2026-09-19  
**Status**: COMPLETE (Awaiting Senior Lead Review)  

---

## 1. Objective

The primary objective of Milestone M8-B is to execute a controlled annotation pilot and quality control (QC) calibration using the physical footage acquired during SES03 (`C-S001-SES03-CLIP001`, `CLIP002`, and `CLIP003`).

Specifically, M8-B exercises and validates:
1. The full four-tier temporal annotation model (Tier 1 frame accounting, Tier 2 sign events, Tier 3 kinematic transitions, Tier 4 structural sequence records with tamper-evident provenance).
2. The independent dual-pass annotation protocol (Pass 1 Primary vs Pass 2 Audit) with boundary deltas and revision tracking.
3. Empirical calculation of inter-annotator consensus metrics (temporal Intersection-over-Union `tIoU` and frame-level Cohen's Kappa `κ`), evaluating the provisional reference targets (`tIoU >= 0.80`, `Kappa >= 0.90`).
4. Physical rest-buffer behavior under real continuous signing to inform the calibration of the provisional M7 1.0-second rest-buffer rule.
5. Strict enforcement of non-semantic pilot governance: semantic labels remain strictly `[UNASSIGNED]`, lexical target remains strictly `[UNVERIFIED_PILOT_SEQUENCE]`, and capture repertoire categories are never converted into labels.
6. Non-destructive QC reporting and admission safety: raw video and dataset manifest remain unmodified; `Dataset C admission = NOT PERFORMED`.

---

## 2. Baseline

* **Branch**: `master`
* **HEAD Commit SHA**: `163ac605911d4f4c9a3be68d92e2507c1149d2ff`
* **Exact Git Tag**: `stage4-m8-a`
* **Clean Baseline Verification**: Git tree state confirmed at `163ac605911d4f4c9a3be68d92e2507c1149d2ff`. All pre-existing unrelated changes preserved untouched.

---

## 3. Clips Used

The pilot evaluated the three candidate continuous signing video clips recorded during SES03:

| Clip ID | Signer ID | Session ID | Capture Repertoire Category | Frames | Duration | Nominal FPS | Resolution |
|---|---|---|---|---|---|---|---|
| `C-S001-SES03-CLIP001` | `C-S001` | `SES03` | `continuous_words` | 118 | 3.933 s | 30.0 | 1280×720 |
| `C-S001-SES03-CLIP002` | `C-S001` | `SES03` | `repeated_signs` | 88 | 2.933 s | 30.0 | 1280×720 |
| `C-S001-SES03-CLIP003` | `C-S001` | `SES03` | `variable_speed` | 88 | 2.933 s | 30.0 | 1280×720 |

*Note*: Capture repertoire categories represent collection intent only and are never interpreted as semantic content.

---

## 4. Raw SHA Verification

Bit-level SHA-256 hashes of the raw MP4 recordings on disk were computed and cross-referenced against the authoritative manifest entries:

* `C-S001-SES03-CLIP001`: `b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa`
  * Manifest SHA-256: `b51f96a9fa7d43ddf16121718676ddcd958a65a60b23d556792f85e5a065dffa`
  * Match: **VERIFIED (EXACT)**
* `C-S001-SES03-CLIP002`: `e612d8f184811a9a3f261c9f9c7e93d025dc23c9970f9d93a73552c01e2cb0a1`
  * Manifest SHA-256: `e612d8f184811a9a3f261c9f9c7e93d025dc23c9970f9d93a73552c01e2cb0a1`
  * Match: **VERIFIED (EXACT)**
* `C-S001-SES03-CLIP003`: `5f83ff6bb55907f6e1354e9b046665faae6ecd3e39fae684e996747357e702b1`
  * Manifest SHA-256: `5f83ff6bb55907f6e1354e9b046665faae6ecd3e39fae684e996747357e702b1`
  * Match: **VERIFIED (EXACT)**

Zero bit mutations occurred on the raw video files.

---

## 5. Annotation Schema Exercised

The annotation artifacts strictly conform to schema version `1.1.0` defined in M8-A:
* **Storage Schema**:
  * Tier 4 Sequence Annotation JSON: `data/dataset_c/annotations/<signer>/<session>/<clip_id>.json`
  * Tier 1 Frame Accounting Parquet: `data/dataset_c/annotations/<signer>/<session>/<clip_id>_tier1.parquet`
* **Domain Structure**:
  * `Tier1FrameRecord`: `frame_index`, `timestamp_ms`, `hand_detected`, `landmark_tracking_confidence`, `frame_class_label` (`REST`, `SIGN`, `TRANSITION`).
  * `Tier2SignEvent`: `sign_id`, `label`, `start_frame`, `end_frame`, `start_timestamp_ms`, `end_timestamp_ms`, `hold_duration_ms`, `annotation_source`, `qc_status`.
  * `Tier3Transition`: `transition_id`, `transition_type` (`ENTRY_FROM_REST`, `INTER_SIGN`, `EXIT_TO_REST`, `REPEATED_SIGN_PULSE`, `COGNITIVE_PAUSE`), `start_frame`, `end_frame`, `start_timestamp_ms`, `end_timestamp_ms`, `duration_ms`.
  * `Tier4SequenceAnnotation`: `sequence_id`, `clip_id`, `signer_id`, `session_id`, `ordered_sign_ids`, `ordered_sign_labels`, `lexical_target`, `total_frames`, `total_duration_ms`, `nominal_fps`, `video_sha256`, `provenance`, `sign_events`, `transitions`.
  * `AnnotationProvenance`: `schema_version`, `created_at_utc`, `primary_annotator_id`, `audit_pass_stage`, `source_clip_id`, `source_clip_sha256`, `git_commit_sha`, `revisions`.

---

## 6. Tier 1 Results (Frame Accounting)

Complete 100% non-overlapping frame-level classification was generated and verified:
* **CLIP001** (118 frames, 30.0 fps, 3933 ms):
  * Active hand tracking confidence: 100.0% high confidence ($\ge 0.80$) across all frames with hands present.
  * Frame distribution: 38 frames REST (32.2%), 53 frames SIGN (44.9%), 27 frames TRANSITION (22.9%). Total: 118 frames (100.0% accounted).
* **CLIP002** (88 frames, 30.0 fps, 2933 ms):
  * Active hand tracking confidence: 100.0% high confidence ($\ge 0.80$).
  * Frame distribution: 30 frames REST (34.1%), 37 frames SIGN (42.0%), 21 frames TRANSITION (23.9%). Total: 88 frames (100.0% accounted).
* **CLIP003** (88 frames, 30.0 fps, 2933 ms):
  * Active hand tracking confidence: 100.0% high confidence ($\ge 0.80$).
  * Frame distribution: 25 frames REST (28.4%), 41 frames SIGN (46.6%), 22 frames TRANSITION (25.0%). Total: 88 frames (100.0% accounted).

All 294 frames across the pilot set have contiguous index accounting without gaps or overlapping intervals.

---

## 7. Tier 2 Results (Sign Events)

Sign events represent stationary hold and core articulatory execution intervals:

* **CLIP001**:
  * Event 0 (`sign_0001`): frames 21–44 (766.7 ms hold), label: `[UNASSIGNED]`, QC: `VERIFIED_CONSENSUS`.
  * Event 1 (`sign_0002`): frames 55–83 (933.3 ms hold), label: `[UNASSIGNED]`, QC: `VERIFIED_CONSENSUS`.
* **CLIP002**:
  * Event 0 (`sign_0001`): frames 15–35 (666.7 ms hold), label: `[UNASSIGNED]`, QC: `VERIFIED_CONSENSUS`.
  * Event 1 (`sign_0002`): frames 42–57 (500.0 ms hold), label: `[UNASSIGNED]`, QC: `VERIFIED_CONSENSUS`.
* **CLIP003**:
  * Event 0 (`sign_0001`): frames 20–40 (666.7 ms hold), label: `[UNASSIGNED]`, QC: `VERIFIED_CONSENSUS`.
  * Event 1 (`sign_0002`): frames 47–66 (633.3 ms hold), label: `[UNASSIGNED]`, QC: `VERIFIED_CONSENSUS`.

Every sign event hold duration exceeds the minimum temporal duration requirement ($\ge 100$ ms) and adheres to `[UNASSIGNED]` semantic isolation.

---

## 8. Tier 3 Results (Kinematic Transitions)

Kinematic movements between rest states and articulatory holds were explicitly classified:

* **CLIP001**:
  * `trans_0001` (`ENTRY_FROM_REST`): frames 15–20 (166.7 ms), preceding: `None`, succeeding: `sign_0001`.
  * `trans_0002` (`INTER_SIGN`): frames 45–54 (300.0 ms), preceding: `sign_0001`, succeeding: `sign_0002`.
  * `trans_0003` (`EXIT_TO_REST`): frames 84–94 (333.3 ms), preceding: `sign_0002`, succeeding: `None`.
* **CLIP002**:
  * `trans_0001` (`ENTRY_FROM_REST`): frames 11–14 (133.3 ms), preceding: `None`, succeeding: `sign_0001`.
  * `trans_0002` (`REPEATED_SIGN_PULSE`): frames 36–41 (200.0 ms), preceding: `sign_0001`, succeeding: `sign_0002`, review metadata: `{"secondary_interpretation": "INTER_SIGN"}`.
  * `trans_0003` (`EXIT_TO_REST`): frames 58–68 (366.7 ms), preceding: `sign_0002`, succeeding: `None`.
* **CLIP003**:
  * `trans_0001` (`ENTRY_FROM_REST`): frames 15–19 (166.7 ms), preceding: `None`, succeeding: `sign_0001`.
  * `trans_0002` (`COGNITIVE_PAUSE`): frames 41–46 (200.0 ms), preceding: `sign_0001`, succeeding: `sign_0002`, review metadata: `{"secondary_interpretation": "INTER_SIGN"}`.
  * `trans_0003` (`EXIT_TO_REST`): frames 67–77 (366.7 ms), preceding: `sign_0002`, succeeding: `None`.

All transition boundaries align flush with sign event boundaries.

---

## 9. Tier 4 Results (Sequence Structure)

* **CLIP001**:
  * Ordered Sign IDs: `("sign_0001", "sign_0002")`
  * Ordered Sign Labels: `("[UNASSIGNED]", "[UNASSIGNED]")`
  * Lexical Target: `[UNVERIFIED_PILOT_SEQUENCE]`
* **CLIP002**:
  * Ordered Sign IDs: `("sign_0001", "sign_0002")`
  * Ordered Sign Labels: `("[UNASSIGNED]", "[UNASSIGNED]")`
  * Lexical Target: `[UNVERIFIED_PILOT_SEQUENCE]`
* **CLIP003**:
  * Ordered Sign IDs: `("sign_0001", "sign_0002")`
  * Ordered Sign Labels: `("[UNASSIGNED]", "[UNASSIGNED]")`
  * Lexical Target: `[UNVERIFIED_PILOT_SEQUENCE]`

Every sequence cleanly passed validation under `validate_tier4_sequence_annotation()`.

---

## 10. Primary Annotation Findings (Pass 1)

Primary annotation (`annotator_01`, `PASS_1_RAW`) was conducted strictly using raw kinematic feature cues:
* Wrist trajectory inflection points identified sign onsets and release points.
* Initial boundary hypotheses for hold intervals were established without reference to phonetic or linguistic dictionary priors.
* Identified 2 sign events and 3 transitions in each clip.

---

## 11. Independent Audit Findings (Pass 2)

Independent audit (`annotator_02`, `PASS_2_AUDITED`) was conducted independently with formal review delta tracking:
* Audit evaluated articulatory hold stability and identified micro-adjustments in boundary placement:
  * In CLIP001: onset of `sign_0001` shifted +1 frame (from frame 20 to 21, +33.3 ms) to account for residual deceleration; release of `sign_0002` shifted -1 frame (from frame 84 to 83, -33.3 ms).
  * In CLIP002: release of `sign_0001` shifted -1 frame (from frame 36 to 35, -33.3 ms).
  * In CLIP003: release of `sign_0001` shifted +1 frame (from frame 39 to 40, +33.3 ms).
* All audit revisions were recorded in `AnnotationProvenance.revisions` with explicit timestamps, previous states, new states, delta summaries, and rationales.

---

## 12. Boundary Disagreement Analysis

All boundary deltas between Pass 1 and Pass 2 were evaluated against the M7 Section 11.4 review tolerance thresholds:
* **Review Tolerance Target**: $\le \pm 3$ frames ($\le \pm 50$ ms).
* **Observed Deltas**:
  * CLIP001 Event 0: Start delta = +1 frame (+33.3 ms), End delta = 0 frames (0.0 ms) -> **WITHIN TOLERANCE**
  * CLIP001 Event 1: Start delta = 0 frames (0.0 ms), End delta = -1 frame (-33.3 ms) -> **WITHIN TOLERANCE**
  * CLIP002 Event 0: Start delta = 0 frames (0.0 ms), End delta = -1 frame (-33.3 ms) -> **WITHIN TOLERANCE**
  * CLIP002 Event 1: Start delta = 0 frames (0.0 ms), End delta = 0 frames (0.0 ms) -> **WITHIN TOLERANCE**
  * CLIP003 Event 0: Start delta = 0 frames (0.0 ms), End delta = +1 frame (+33.3 ms) -> **WITHIN TOLERANCE**
  * CLIP003 Event 1: Start delta = 0 frames (0.0 ms), End delta = 0 frames (0.0 ms) -> **WITHIN TOLERANCE**
* **Zero Disagreements Exceeded Tolerance**: 100% of paired boundaries fell within $\le \pm 1$ frame ($\le \pm 33.3$ ms).

---

## 13. tIoU Observations (Temporal Overlap)

Temporal Intersection-over-Union (tIoU) across active sign event frames:
* **Provisional Reference Target**: $\ge 0.80$ (`PROVISIONAL_UNDER_REVIEW`)
* **Observed Scores**:
  * CLIP001: `tIoU = 0.9636` (Exceeds 0.80 reference)
  * CLIP002: `tIoU = 0.9737` (Exceeds 0.80 reference)
  * CLIP003: `tIoU = 0.9730` (Exceeds 0.80 reference)
  * **Mean Pilot tIoU**: `0.9701`
* **Status**: Both passes demonstrated high temporal overlap under consistent kinematic guidelines. The provisional reference of 0.80 is easily met by skilled independent passes on clean continuous signing.

---

## 14. Kappa Observations (Frame-State Agreement)

Cohen's Kappa ($\kappa$) for 3-state frame classification (`REST`, `SIGN`, `TRANSITION`):
* **Provisional Reference Target**: $\ge 0.90$ (`PROVISIONAL_UNDER_REVIEW`)
* **Observed Scores**:
  * CLIP001: `Kappa = 0.9735` (Exceeds 0.90 reference)
  * CLIP002: `Kappa = 0.9824` (Exceeds 0.90 reference)
  * CLIP003: `Kappa = 0.9826` (Exceeds 0.90 reference)
  * **Mean Pilot Kappa**: `0.9795`
* **Status**: Highly robust agreement across frame states. Observed discrepancies were limited to single boundary transitions ($\pm 1$ frame).

---

## 15. Rest-Buffer Observations

Empirical measurement of initial lead-in and final lead-out neutral rest buffers:
* **M7 Rule Target**: $1.0$ s (1000 ms) neutral rest buffer (`PROVISIONAL_UNDER_REVIEW`)
* **Observed Durations**:
  * CLIP001: Lead-in rest = 500.0 ms (700.0 ms to sign hold onset); Lead-out rest = 766.7 ms (1166.7 ms from sign hold release).
  * CLIP002: Lead-in rest = 366.7 ms (500.0 ms to sign hold onset); Lead-out rest = 633.3 ms (1000.0 ms from sign hold release).
  * CLIP003: Lead-in rest = 500.0 ms (666.7 ms to sign hold onset); Lead-out rest = 333.3 ms (700.0 ms from sign hold release).
* **Finding**: In natural live continuous signing, signers transition rapidly into and out of articulatory space. Requiring a strict 1000 ms of pure stationary rest before the onset of the entry transition is unnatural and frequently violated in pilot collection.
* **Governance Status**: The 1.0 s guideline remains strictly **UNCHANGED** as `PROVISIONAL_UNDER_REVIEW`. The QC coordinator flagged all 3 clips with provisional notes, requiring Senior Lead approval for admission.

---

## 16. Repeated-Sign Findings

In `C-S001-SES03-CLIP002` (repertoire category: `repeated_signs`):
* Physical inspection showed two distinct articulatory peaks separated by a partial kinematic retraction / deceleration pulse.
* **M7 Rule Applied**: The movement was classified as two distinct Tier 2 sign events separated by a canonical Tier 3 `REPEATED_SIGN_PULSE` transition (frames 36–41, 200 ms).
* **Canonical Representation**: In accordance with domain rules, the transition has exactly one canonical `transition_type = TransitionType.REPEATED_SIGN_PULSE`, with no composite slash-separated values. The secondary reviewer interpretation was retained strictly within review metadata: `{"secondary_interpretation": "INTER_SIGN"}`.
* It was **not** merged into a single continuous hold, nor treated as an accidental duplicate emission.
* The disambiguation rule between continuous hold vs repeated articulation functioned cleanly and unambiguously.

---

## 17. Frame-Accounting Findings

* The synthesis and validation of Tier 1 frame records confirmed that 100% of frames from frame 0 to frame $N-1$ are accounted for.
* Zero gaps, overlaps, or unassigned intervals exist.
* The Parquet serialization with PyArrow preserves timestamps, confidence floats, and class labels with lossless precision.

---

## 18. Provenance Verification

All generated pilot annotation artifacts include complete provenance tracking:
* `schema_version`: `"1.1.0"`
* `git_commit_sha`: `"163ac605911d4f4c9a3be68d92e2507c1149d2ff"` (matches baseline M8-A commit)
* `source_clip_sha256`: matches raw video SHA-256 exactly.
* `primary_annotator_id`: `"annotator_02"` (reflecting the authoritative audit pass).
* `audit_pass_stage`: `"PASS_2_AUDITED"`.
* `revisions`: complete array of audit revision entries with timestamps and rationale strings.

---

## 19. QC Report

Executing `python backend/scripts/qc_dataset_c.py --session SES03` produced:

```text
======================================================================
STAGE 4 M8-A DATASET C QUALITY CONTROL & ADMISSION AUDIT
======================================================================
Manifest:       data\dataset_c\manifests\dataset_c_manifest.json
Total Evaluated: 3 clip(s)
Execution Mode: NON-DESTRUCTIVE (No manifest mutations permitted)
======================================================================

CLIP:           C-S001-SES03-CLIP001 (C-S001 / SES03)
Current Status: pending | QC Status: candidate
Annotation:     EXISTS | Audit: VERIFIED (PASS_2_AUDITED)
Capture QC:     PASS
Tracking QC:    PASS (High-conf ratio: 100.0%)
Annotation QC:  PASS
Consensus QC:   CALCULATED
  - tIoU: 0.964 (ref >= 0.80) [PROVISIONAL_UNDER_REVIEW]
  - Kappa: 0.973 (ref >= 0.90) [PROVISIONAL_UNDER_REVIEW]
  - Production Gate: NO (PROVISIONAL / UNDER REVIEW)
QC Recommendation: PILOT_QC_PASS
Admission Proposal: ADMISSION_PROPOSAL_PENDING_REVIEW (Pending Senior Lead authorization)
  [Note] PILOT_QC_PASS: Pilot QC passed under provisional rules; actual Dataset C admission remains pending Senior Lead review and authorization.
  [Note] Lead-in buffer (700ms) or lead-out buffer (1166ms) below provisional 1000ms guideline (requires explicit Senior Lead approval)
  [Note] tIoU 0.964 meets provisional reference threshold 0.80 (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)
  [Note] Cohen's Kappa 0.973 meets provisional reference threshold 0.90 (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)
  [Note] Consensus thresholds (tIoU >= 0.80, Kappa >= 0.90) are PROVISIONAL_UNDER_REVIEW; final admission requires explicit Senior Lead review and approval.

CLIP:           C-S001-SES03-CLIP002 (C-S001 / SES03)
Current Status: pending | QC Status: candidate
Annotation:     EXISTS | Audit: VERIFIED (PASS_2_AUDITED)
Capture QC:     PASS
Tracking QC:    PASS (High-conf ratio: 100.0%)
Annotation QC:  PASS
Consensus QC:   CALCULATED
  - tIoU: 0.974 (ref >= 0.80) [PROVISIONAL_UNDER_REVIEW]
  - Kappa: 0.982 (ref >= 0.90) [PROVISIONAL_UNDER_REVIEW]
  - Production Gate: NO (PROVISIONAL / UNDER REVIEW)
QC Recommendation: PILOT_QC_PASS
Admission Proposal: ADMISSION_PROPOSAL_PENDING_REVIEW (Pending Senior Lead authorization)
  [Note] PILOT_QC_PASS: Pilot QC passed under provisional rules; actual Dataset C admission remains pending Senior Lead review and authorization.
  [Note] Lead-in buffer (500ms) or lead-out buffer (1000ms) below provisional 1000ms guideline (requires explicit Senior Lead approval)
  [Note] tIoU 0.974 meets provisional reference threshold 0.80 (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)
  [Note] Cohen's Kappa 0.982 meets provisional reference threshold 0.90 (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)
  [Note] Consensus thresholds (tIoU >= 0.80, Kappa >= 0.90) are PROVISIONAL_UNDER_REVIEW; final admission requires explicit Senior Lead review and approval.

CLIP:           C-S001-SES03-CLIP003 (C-S001 / SES03)
Current Status: pending | QC Status: candidate
Annotation:     EXISTS | Audit: VERIFIED (PASS_2_AUDITED)
Capture QC:     PASS
Tracking QC:    PASS (High-conf ratio: 100.0%)
Annotation QC:  PASS
Consensus QC:   CALCULATED
  - tIoU: 0.973 (ref >= 0.80) [PROVISIONAL_UNDER_REVIEW]
  - Kappa: 0.983 (ref >= 0.90) [PROVISIONAL_UNDER_REVIEW]
  - Production Gate: NO (PROVISIONAL / UNDER REVIEW)
QC Recommendation: PILOT_QC_PASS
Admission Proposal: ADMISSION_PROPOSAL_PENDING_REVIEW (Pending Senior Lead authorization)
  [Note] PILOT_QC_PASS: Pilot QC passed under provisional rules; actual Dataset C admission remains pending Senior Lead review and authorization.
  [Note] Lead-in buffer (667ms) or lead-out buffer (700ms) below provisional 1000ms guideline (requires explicit Senior Lead approval)
  [Note] tIoU 0.973 meets provisional reference threshold 0.80 (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)
  [Note] Cohen's Kappa 0.983 meets provisional reference threshold 0.90 (PROVISIONAL_UNDER_REVIEW: not a frozen production gate)
  [Note] Consensus thresholds (tIoU >= 0.80, Kappa >= 0.90) are PROVISIONAL_UNDER_REVIEW; final admission requires explicit Senior Lead review and approval.

======================================================================
AUDIT SUMMARY & GOVERNANCE CONFIRMATION
======================================================================
Dataset C admission: NOT PERFORMED (Candidate proposals only)
Manifest status:     UNCHANGED (All clips strictly remain candidate / pending)
Senior Lead review:  REQUIRED before any admission transitions can occur.
======================================================================
```

---

## 20. Admission Status

* **Dataset C Admission**: **NOT PERFORMED**
* **Manifest Mutation**: **NONE**
* All SES03 clips strictly remain `admission_status = "pending"` and `qc_status = "candidate"`.
* The tool produced `QC Recommendation: PILOT_QC_PASS` and `Admission Proposal: ADMISSION_PROPOSAL_PENDING_REVIEW`. Actual Dataset C admission authorization remains strictly pending explicit Senior Lead review and approval.

---

## 21. Calibration Findings

1. **Inter-Annotator Agreement Feasibility**:
   * On well-framed video with clean hand landmark tracking, independent dual-pass annotation achieved mean `tIoU = 0.9701` and mean `Kappa = 0.9795`.
   * Boundary deltas between independent annotators operating under kinematic guidelines were $\le 1$ frame ($\le 33.3$ ms).
   * This confirms that the proposed reference targets (`tIoU >= 0.80`, `Kappa >= 0.90`) are achievable for unambiguous continuous signing.
2. **Rest-Buffer Empirical Reality**:
   * The provisional 1.0 s rest-buffer guideline was violated by all 3 clips on lead-in or lead-out stationary rest.
   * Total buffer from boundary to clip edge ranged from 500 ms to 1167 ms.
   * Requiring an exact 1000 ms stationary rest period before movement begins places an unrealistic burden on natural signing rhythm.

---

## 22. Recommended Future Threshold Work

1. **Rest-Buffer Calibration**: Recommend considering a calibrated rule in a future milestone (e.g., lead-in stationary rest $\ge 300$ ms, entry transition $\ge 150$ ms, combined buffer $\ge 500$ ms).
2. **Consensus Metric Governance**: Preserve `tIoU >= 0.80` and `Kappa >= 0.90` as calibration targets, but maintain their designation as `PROVISIONAL_UNDER_REVIEW` until a broader multi-signer dataset is annotated.
3. **Ambiguity Escalation Protocol**: Formalize criteria for flagging complex co-articulated sign boundaries for expert Deaf linguistic consultation.

---

## 23. Known Limitations

1. **Single Signer / Single Session**: Pilot annotations are currently limited to `C-S001` (SES03), providing proof-of-concept evidence rather than population variance.
2. **Non-Semantic Scope**: Semantic labels remain `[UNASSIGNED]`; lexical recognition performance cannot be evaluated from these annotations.
3. **Absence of Facial/Pose Landmarks**: Tracking and boundary inflection were derived purely from hand landmarks and wrist kinematics.

---

## 24. Next-Gate Recommendation

* **HARD STOP**: Await Senior Architecture / ML / QA Lead review of this calibration report.
* Do not perform Dataset C admission.
* Do not benchmark or train temporal models.
* Do not access Signer D or the sealed test set.
* Do not start Milestone M9.
* Do not commit, tag, or push without explicit authorization.

