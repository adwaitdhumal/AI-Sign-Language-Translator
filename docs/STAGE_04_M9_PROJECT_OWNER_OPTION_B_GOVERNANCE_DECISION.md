# STAGE 4 — M9 PROJECT OWNER OPTION B GOVERNANCE DECISION RECORD

**Document Version:** 1.0.0  
**Milestone:** Stage 4 — Milestone 9 Signer Split Governance Resolution  
**Project Owner:** Adwait Dhumal (Project Owner / Final Authority)  
**Governance Lead:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Engineer:** Antigravity (Implementation / Data / Experimentation Engineer)  
**Date:** 2026-09-29  
**Decision Timestamp:** 2026-09-29T07:56:29Z  
**Authorization Reference:** `M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION`  
**Dataset C Admission State:** `PENDING_ADMISSION` (Strictly Unadmitted)  
**Milestone 9 State:** `NOT_STARTED` (`NOT READY FOR M9`)  

---

## 1. Decision Summary

The Project Owner, serving as Final Authority, formally resolves the Milestone 9 (M9) signer-split issue identified during the Stage 4 dataset admission gap and semantic audits:

1. **Option B Selected:** The previously planned 8-signer / 5-Train-1-Val-2-Test (5/1/2) partition allocation for the Stage 4 baseline benchmark is formally **superseded and replaced by a minimal 2-signer cross-signer benchmark**.
2. **Supervised Cohort Allocation:**
   - **Training Signer:** `C-S009`
   - **Held-Out Test Signer:** `C-S010`
   - **Validation Signer Set:** Empty (`frozenset()`)
   - **Sealed Signer:** `Signer D` (Permanently Sequestered)
3. **Validation Strategy:** In lieu of an independent validation signer, hyperparameter and threshold validation (e.g. hysteresis enter/exit thresholds, sliding window parameters) will utilize **within-train cross-session validation** across `C-S009`'s independent longitudinal sessions (`SES01` vs. `SES03`).
4. **Generalization Scope:** This evaluation measures true cross-signer generalization between two distinct, independently recorded human signers (`C-S009` and `C-S010`). It is formally recognized that this minimal 2-signer baseline does **not** provide the multi-fluency and demographic breadth of the originally conceived 8-signer study, which is deferred beyond Stage 4.

---

## 2. Prior M8-H 5/1/2 Design

Milestone M8-H formally established the following governance determinations:
- **Item U-02 (8-Signer Cohort Target):** Adopted an 8-signer cohort target (`C-S001..C-S008`, excluding Signer D) as the expansion target for the planned M9 continuous temporal evaluation study. M8-H explicitly clarified that this was an overall expansion target rather than a per-clip admission gate.
- **Section 9 of M8-E / M8-H §5.2 (5/1/2 Partition Ratio):** Proposed allocating the 8 signers into:
  - 5 Training Signers (`{C-S001, C-S002, C-S003, C-S004, C-S005}`)
  - 1 Validation Signer (`{C-S006}`)
  - 2 Held-Out Test Signers (`{C-S007, C-S008}`)
- **Item U-03 (Longitudinal Protocol):** Adopted $\ge 3$ independent recording sessions per signer, separated by $>24$ hours with optical/lighting reframing and clothing variation.
- **M8-J Directive Step 12194:** Authorized expansion collection exclusively for `C-S009` (SES01–03) and `C-S010` (SES01–03).

---

## 3. Effect of Historical Semantic Option B

A comprehensive audit of the 29 candidate sign events across the six historical signers (`C-S001, C-S002, C-S003, C-S006, C-S007, C-S008`) established that these events were recorded prior to the prompt-ledger workflow and possess zero contemporaneous prompt cards, worksheets, or verified target records.

Under the Project Owner's formal **Option B Historical Semantic Decision** (`M8-J-HISTORICAL-SEMANTIC-GOVERNANCE-DECISION-OPTION-B`):
- The Project Owner confirmed no authoritative knowledge of the historical intended targets;
- Visual guessing, handshape resemblance, and model prediction inference were strictly rejected under frozen project governance;
- All 29 historical sign events were preserved as `UNVERIFIED` / `[UNASSIGNED]`;
- Under frozen rules (M8-H §3, M8-E §10.1), unverified events strictly fail closed and **cannot enter supervised training, validation, or test partitions**;
- Consequently, all six historical signers contribute **zero supervised ground-truth data** to M9.

---

## 4. Mathematical Feasibility

With historical signers disqualified from supervised partitions, the pool of available verified signers collapses from an assumed 8 signers to the active expansion signers:
1. `C-S009` (transition signer, in progress);
2. `C-S010` (new expansion signer, authorized).

Under this physical reality:
- Allocating 2 available signers across an 8-signer partition (5/1/2) is **mathematically impossible** ($2 < 8$).
- Allocating 2 signers across 3 non-empty disjoint sets (Train, Val, Test) is **mathematically impossible** ($2 < 3$).
- Retaining 5/1/2 would require recruiting 6 additional new human signers across 18 additional sessions (22 sessions total), representing weeks of delay and contradicting the fast-track Stage 4 mandate.
- Conversely, a 2-signer split (`Train = {C-S009}`, `Test = {C-S010}`, `Val = ∅`) is **mathematically valid**, strictly disjoint, fully supported by the existing codebase, and provides genuine cross-signer evaluation.

---

## 5. Project Owner Decision

The Project Owner explicitly exercises final authority to:
1. **Approve Option B:** Formally replace the 8-signer / 5/1/2 design with the minimal 2-signer cross-signer benchmark for Stage 4 baseline closure.
2. **Authorize Within-Train Validation:** Authorize using cross-session validation across `C-S009`'s independent longitudinal sessions (`SES01` vs `SES03`) in place of a separate human validation signer.
3. **Defer 8-Signer Cohort Target:** Formally defer recruitment of an 8-signer multi-fluency cohort to post-Stage 4 continuous production expansion.

---

## 6. New M9 Split Definition

The formal signer partition definition for Stage 4 Milestone 9 is established as:

```python
SignerSplitDefinition(
    train_signers=frozenset({"C-S009"}),
    val_signers=frozenset(),
    test_signers=frozenset({"C-S010"}),
    sealed_signers=frozenset({"D"}),
)
```

### Partition Properties:
- **Strict Disjointness:** $\text{Train} \cap \text{Val} \cap \text{Test} = \emptyset$. Zero sequence or window overlap.
- **Cross-Signer Invariance:** The Held-Out Test partition contains strictly unseen hand morphology, kinematics, and signing style from `C-S010`.
- **Within-Train Validation:** Hyperparameter tuning, hysteresis threshold selection, and feature normalization scaling are fit exclusively on `C-S009`. Cross-validation folds split strictly on session boundaries (`SES01` vs `SES03`).

---

## 7. C-S009 Requirements

To complete `C-S009`'s longitudinal protocol:
1. **Session Gate:** Await expiration of the mandatory $>24$-hour longitudinal window (opens `2026-09-30T06:02:29Z`).
2. **Execution Scope:** Record exactly **one** static calibration take (`PRM-C-S009-SES03-TK001-E`, Target: `E`, Category: `C1`).
3. **Quality & Verification Gates:**
   - Pass frozen technical QC (1280x720, 30 fps, $\ge 95\%$ active coverage, $\ge 0.80$ tracking confidence on $\ge 95\%$ active frames, contiguous Tier 1, 0% dropped frames).
   - Obtain Project Owner human semantic confirmation (`TARGET_VERIFIED`).
4. **Formal Closure:** Following verification of `TK001-E`, `C-S009`'s 3-session longitudinal protocol is formally **`CLOSED`**. Zero additional takes or retries authorized.

---

## 8. C-S010 Requirements

To onboard and complete `C-S010` as the held-out test signer:
1. **Onboarding:** Assign anonymized identifier `C-S010`, conduct standardized collection briefing, and verify optical framing preflight.
2. **Session Structure:** Execute exactly **3 longitudinal sessions** (`SES01`, `SES02`, `SES03`), each separated by $>24$ hours with optical/lighting reframing and clothing variation.
3. **Minimum Planned Evidence:** Exactly **one** technically passing, target-verified static calibration take per session (e.g. `SES01-TK001-F`, `SES02-TK001-G`, `SES03-TK001-H`).
4. **Prohibitions:**
   - No 6-clip/session quota;
   - No 11-category completeness requirement;
   - No multi-letter word or repeated-sign retries (C1 static signs provide stable tracking and unambiguous ground truth).

---

## 9. Dataset C Admission Preconditions

This governance decision establishes the evaluation architecture but does **NOT** admit Dataset C. Formal admission requires:
1. Technical QC pass on all candidate takes (`C-S009` and `C-S010`);
2. Pre-recording prompt ledger binding for all takes;
3. Human semantic verification (`TARGET_VERIFIED`) recorded in `dataset_c_prompt_ledger.json`;
4. Tier 1 frame accounting Parquet tables and Tier 2 sign-event JSON records generated on disk;
5. Cryptographic SHA-256 provenance verification;
6. Verification that Signer D remains completely sealed;
7. Formal Dataset C Admission Review by Project Owner and Senior Lead, mutating `dataset_c_manifest.json` `qc_state` to `"ADMITTED"`.

---

## 10. M9 Execution Preconditions

Milestone 9 continuous temporal model benchmarking will execute only after:
1. Dataset C manifest transitions to `qc_state = "ADMITTED"`;
2. The 2-signer split definition (`C-S009` Train / `C-S010` Test) is frozen;
3. 111-dimensional geometric feature tables (schema 4.0.0) are generated;
4. The continuous benchmark runner (`backend/scripts/run_m8_continuous_benchmark.py`) is executed across candidate architectures (`TemporalMLP`, `CausalTCN`, `CausalGRU`) across pre-registered seeds (`42, 1337, 2026`);
5. Temporal recognition metrics are compared directly against the Stage 3 static baseline;
6. Speculative model architecture redesigns and extraneous hyperparameter tuning loops remain strictly prohibited.

---

## 11. Scope Reduction & Deferred 8-Signer Expansion

The Project Owner and Senior Lead explicitly document:
- This decision constitutes a **deliberate scope reduction** to establish a minimum viable, scientifically valid cross-signer baseline for Stage 4 closure.
- Evaluating cross-signer generalization across 2 signers (`C-S009` vs. `C-S010`) proves whether temporal models generalize to unseen human hands, addressing the core Stage 4 milestone goal.
- It is NOT claimed that 2 signers provide the demographic or fluency breadth of an 8-signer cohort. The full 8-signer continuous expansion campaign remains an architectural target for post-Stage 4 production scaling.

---

## 12. Signer D Sequestration Invariant

The **deterministic domain-level Signer D sequestration invariant** remains permanently sealed and enforced:
- Zero data files from Signer D exist or are accessed in the working directory;
- Signer D is hardcoded as `sealed_signers = frozenset({"D"})` in `SignerSplitDefinition`;
- Any attempt to load, split, train, or benchmark on Signer D raises `SignerSequestrationError` and aborts immediately.

---

## 13. Governance Invariants

The following project standards remain 100% frozen:
1. **Container & Codec:** H.264 MP4, $\ge 720$p, $\ge 30$ fps nominal.
2. **Tracking Floor:** Landmark confidence $\ge 0.80$ on $\ge 95\%$ active frames; dropped frames $\le 1.0\%$.
3. **Contiguous Frame Accounting:** Tier 1 frames 0..$N-1$ accounted for with zero gaps or overlaps.
4. **Prompt-Before-Recording:** All semantic targets assigned in ledger prior to capture.
5. **Decoupled Admission Safety:** `manifest_mutation_authorized = False` invariant preserved.
6. **Historical Data:** Historical 29 events remain `UNVERIFIED` and excluded from supervised partitions.

---

## 14. Remaining Stage 4 Gates

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             REMAINING STAGE 4 GATES                              │
├──────┬──────────────────────────────────┬──────────────┬─────────────────────────┤
│ Gate │ Task Description                 │ Status       │ Prerequisite / Window   │
├──────┼──────────────────────────────────┼──────────────┼─────────────────────────┤
│ G1   │ Longitudinal Separation Gate     │ BLOCKED      │ 2026-09-30T06:02:29Z    │
│ G2   │ C-S009 SES03 Collection (1 take) │ PENDING G1   │ Post-G1 Window Opening  │
│ G3   │ C-S009 Formal Closure            │ PENDING G2   │ Post-G2 Verification    │
│ G4   │ C-S010 Onboarding & Collection   │ PENDING G3   │ 3 sessions (>24h apart) │
│ G5   │ Dataset C Formal Admission       │ PENDING G4   │ Post-G4 Review          │
│ G6   │ M9 Continuous Benchmark          │ PENDING G5   │ Post-G5 Admission       │
│ G7   │ Stage 4 Formal Closure           │ PENDING G6   │ Post-G6 Baseline Comp   │
└──────┴──────────────────────────────────┴──────────────┴─────────────────────────┘
```

---

## 15. Decision Record & Authorization Reference

```text
================================================================================
PROJECT OWNER GOVERNANCE DECISION RECORD
================================================================================
Decision Title:           Stage 4 M9 Minimal 2-Signer Cross-Signer Benchmark
Project Owner:            Adwait Dhumal (Project Owner / Final Authority)
Authorization Reference:  M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION
Decision Date:            2026-09-29T07:56:29Z
Selected Strategy:        OPTION B — Minimal 2-Signer Cross-Signer Split
Supervised Cohort:        Train = C-S009, Validation = None (Cross-Session), Test = C-S010
Sequestration Status:     Signer D Permanently Sealed
Dataset C Status:         PENDING_ADMISSION (Strictly Unadmitted)
Milestone 9 Status:       NOT_STARTED (Strictly Blocked until Admission)
Collection Authorized:    NOT YET (SES03 blocked by 24h gate; C-S010 pending)
================================================================================
```

---

### HARD STOP ENFORCED

In strict adherence to project boundaries:
- **Zero data collection has been performed.**
- `C-S009 SES03` remains blocked by the $>24$-hour longitudinal window (opens `2026-09-30T06:02:29Z`).
- `C-S010` onboarding and collection remain pending.
- `Dataset C` remains strictly **`PENDING_ADMISSION`**.
- `Milestone 9` remains strictly **`NOT_STARTED`**.
- **Zero code modifications, test changes, manifest mutations, ledger mutations, commits, tags, or pushes have been performed.**
