# STAGE 4 — M9 GOVERNANCE AMENDMENT RECORD: SESSION SEPARATION PROTOCOL

**Amendment Identifier:** `M9-GOVERNANCE-AMENDMENT-SESSION-SEPARATION-01`  
**Supersedes Specifically:** Fixed >24-hour elapsed-time requirement between Dataset C sessions  
**Parent Governance Record:** `M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION` (Preserved in full)  
**Historical Precedent:** `STAGE_04_M8H_DATASET_C_GOVERNANCE_DECISION_RECORD` (Item U-03)  
**Date:** 2026-10-01  
**Timestamp:** 2026-10-01T00:25:00+05:30 (UTC: 2026-09-30T18:55:00Z)  
**Final Authority:** Adwait Dhumal (Project Owner / Final Authority)  
**Governance Lead:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Engineer:** Antigravity (Implementation / Data-Governance Engineer)  
**Status:** FORMALLY AUTHORIZED  

---

## 1. Executive Summary & Objective

This formal Governance Amendment Record formally amends the Stage 4 / Milestone 9 Dataset C collection protocol to **remove exclusively the fixed >24-hour elapsed-time temporal separation requirement** between recording sessions for the remaining Dataset C expansion signers (`C-S009` and `C-S010`).

The amendment allows consecutive recording sessions to be collected on the same calendar day while preserving:
1. Strict session independence through deliberate **setup and environmental variation** (optical reframing, camera angle, lighting variations, clothing changes, fresh session re-initialization).
2. All frozen technical tracking quality gates (1280x720, 30 fps, $\ge 95\%$ active coverage, MediaPipe confidence $\ge 0.80$ on $\ge 95\%$ of active frames, $\le 1.0\%$ dropped frames).
3. All pre-recording prompt ledger binding and independent human semantic verification gates (`TARGET_VERIFIED`).
4. Strict fail-closed preservation of unverified or rejected takes.
5. The authorized Option B 2-signer cohort architecture (`C-S009` Train / within-train validation, `C-S010` Held-Out Test, `Signer D` sealed).

---

## 2. Historical Governance Context & Chain of Custody

1. **Prior Baseline (M8-H Item U-03):** Milestone M8-H adopted as collection protocol:
   `>= 3 independent sessions per signer, >24 hours apart, with optical/lighting reframing and clothing variation`.
2. **Option B Adoption (M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION):** Adopted minimal 2-signer split (`C-S009` Train, `C-S010` Test, `Signer D` sealed), retaining within-train cross-session validation on `C-S009` across sessions and held-out test evaluation on `C-S010` across 3 sessions, each previously constrained by >24h gates.
3. **Current State & Impasse:**
   - `C-S009`: `SES01` is verified; `SES02` and `SES03` were semantically rejected fail-closed. A second verified session (`SES04`) is required to enable within-train validation. Under the former >24h rule, `SES04` was artificially locked until `2026-10-01T13:18:18Z`.
   - `C-S010`: `SES01` (`TK001-F`) completed technical QC PASS and obtained Project Owner `TARGET_VERIFIED`. Under the former >24h rule, `SES02` and `SES03` would each require a 24-hour hold, delaying Stage 4 closure by multiple days despite participant presence and environmental readiness.
4. **Authority Invocation:** The Project Owner formally exercises final governance authority to lift the artificial 24-hour clock barrier while enforcing rigorous physical setup variation. Historical governance decision records remain completely preserved and unedited.

---

## 3. Exact Clause Superseded

This amendment supersedes **ONLY** the following clause in project governance:

```text
================================================================================
SUPERSEDED CLAUSE:
================================================================================
The requirement that consecutive recording sessions for an individual signer 
must be separated by a fixed elapsed time strictly exceeding 24 hours (>24h).
================================================================================
```

Specifically:
- Item U-03 in `STAGE_04_M8H_DATASET_C_GOVERNANCE_DECISION_RECORD.md` is amended to remove `>24 hours apart`.
- Section 7 (§7.1) and Section 8 (§8.2) in `M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION` are amended to eliminate the mandatory 24-hour temporal hold window.

---

## 4. Invariants & Preserved Clauses

All other project governance, scientific standards, and quality gates remain **100% frozen, active, and unchanged**:

1. **Signer Roles & Partitions:**
   - `C-S009`: Dedicated Training Signer.
   - Within-train validation on `C-S009`: Must split strictly across independent sessions (e.g. `SES01` vs. `SES04`).
   - `C-S010`: Dedicated Held-Out Test Signer.
   - `Signer D`: Deterministically sealed and sequestered (`SignerSequestrationError`).
2. **Evidence Quality Standards:**
   - 1280x720 H.264 MP4 @ 30.0 nominal fps.
   - Active frame tracking coverage $\ge 95.0\%$.
   - MediaPipe tracking confidence $\ge 0.80$ on $\ge 95.0\%$ of active frames.
   - Dropped frames $\le 1.0\%$ (target 0%).
   - Ambient illumination $\ge 50.0$ lux.
   - Immediate cryptographic SHA-256 raw video binding in prompt ledger.
3. **Semantic Verification Protocol:**
   - Pre-recording ledger registration in state `TARGET_ASSIGNED`.
   - Independent human semantic inspection by `PROJECT_OWNER` confirming physical handshape strictly matches assigned static letter $\to$ `TARGET_VERIFIED`.
   - Zero label inference from video, MediaPipe tracking telemetry, or models.
   - Any physical mismatch results in `UNVERIFIED / REJECTED` and remains preserved fail-closed in `TARGET_PERFORMED`.
4. **Historical Data:** Historical 29 candidate events across C-S001..C-S008 remain `UNVERIFIED` and permanently excluded from supervised partitions.
5. **Decoupled Admission Safety:** Dataset C remains strictly `PENDING_ADMISSION` until all required evidence is collected, verified, and audited.

---

## 5. Mandatory Setup & Environmental Variation Protocol

The removal of the 24-hour elapsed-time requirement does **NOT** permit recording consecutive sessions in a static, unchanged environment.

To eliminate spurious background, camera angle, and lighting correlations without a 24-hour clock, every distinct session (`SES01`, `SES02`, `SES03`, `SES04`) must enforce **deliberate physical setup variation**:

```text
┌────────────────────────────────────────────────────────────────────────┐
│               MANDATORY SESSION SETUP VARIATION PROTOCOL               │
├───────────────────────┬────────────────────────────────────────────────┤
│ Variation Axis        │ Required Physical Transformation               │
├───────────────────────┼────────────────────────────────────────────────┤
│ 1. Optical Reframing  │ Camera angle, tilt, height, or distance must   │
│                       │ be physically shifted between sessions.        │
├───────────────────────┼────────────────────────────────────────────────┤
│ 2. Lighting Variation │ Ambient light level or dominant angle must be  │
│                       │ modified (while remaining ≥50.0 lux).          │
├───────────────────────┼────────────────────────────────────────────────┤
│ 3. Clothing Variation │ Participant must alter upper-body attire       │
│                       │ (e.g. different color/style shirt/outerwear).  │
├───────────────────────┼────────────────────────────────────────────────┤
│ 4. Session Re-init    │ Camera buffer flushed, fresh session ID and    │
│                       │ take ID assigned in ledger before capture.     │
└───────────────────────┴────────────────────────────────────────────────┘
```

---

## 6. Revised Scientific Claim Boundaries

Because the fixed >24-hour temporal separation clause is removed, the scientific claims supported by Milestone 9 are precisely redefined:

### Permissible Scientific Claims for M9:
- **Cross-Signer Generalization:** Proves whether temporal models trained on one human hand (`C-S009`) generalize to unseen hand morphology, scale, and signing style (`C-S010`).
- **Cross-Session Robustness:** Proves robustness across distinct collection sessions featuring controlled optical, environmental, lighting, and clothing setup variations.
- **Signer/Session Separation:** Validates clean sequence windowing and feature scaling without train/test or train/validation leakage.

### Strictly Prohibited Scientific Claims for M9:
- **NO Longitudinal Drift Claims:** M9 **MUST NOT** claim proof of multi-day temporal stability or longitudinal drift invariance.
- **NO Long-Term Deployment Claims:** M9 **MUST NOT** claim long-term production invariance across multi-week/multi-month time spans.
- Any longitudinal or multi-day stability claims are deferred to post-Stage 4 longitudinal studies where calendar-day separation is recorded.

---

## 7. Remaining Authorized Collection Targets

Following this amendment, the remaining collection targets required to unblock Dataset C admission are:

```text
================================================================================
REMAINING DATASET C ADMISSION EVIDENCE TARGETS
================================================================================
1. Signer C-S009:
   - SES01: VERIFIED (TK007-D; plus pilot static takes)
   - SES04: REQUIRED — Exactly ONE take (Category C1 static ASL letter)
            Must enforce optical/lighting/clothing variation from SES03.
            Must achieve Technical QC PASS and human semantic TARGET_VERIFIED.

2. Signer C-S010:
   - SES01: VERIFIED (TK001-F, 111 frames, QC PASS, TARGET_VERIFIED)
   - SES02: REQUIRED — Exactly ONE take (Category C1 static ASL letter)
            Must enforce setup variation (camera angle, lighting, clothing).
            Must achieve Technical QC PASS and human semantic TARGET_VERIFIED.
   - SES03: REQUIRED — Exactly ONE take (Category C1 static ASL letter)
            Must enforce setup variation from SES01 and SES02.
            Must achieve Technical QC PASS and human semantic TARGET_VERIFIED.
================================================================================
```

Total remaining takes to record: **Exactly 3 static calibration takes** (`C-S009 SES04 TK001`, `C-S010 SES02 TK001`, `C-S010 SES03 TK001`).

---

## 8. Code & Tooling Impact

1. **Repository Code Inspection:** A systematic audit of `backend/src/` and `backend/scripts/` confirmed that **zero Python code files contain hardcoded elapsed-time or 24-hour checks**.
2. **Code Modifications:** **NONE (Code changed: NO)**.
3. **Tooling Readiness:** Existing prompt ledger CLI (`manage_prompt_ledger.py`), `PromptLedgerService`, and `MediaPipeHandLandmarkerAdapter` fully support immediate multi-session assignment and recording without code modification.

---

## 9. Governance Safety Audit Checklist

```text
[X] Signer roles strictly preserved (C-S009 Train / C-S010 Test / D Sealed)
[X] No train/test leakage rules weakened
[X] No semantic verification requirements weakened (Project Owner review mandatory)
[X] No technical QC thresholds lowered (1280x720, 30fps, ≥95% coverage, ≥0.80 conf, ≥50 lux)
[X] No historical unverified candidate events promoted
[X] Signer D remains 100% sealed and sequestered
[X] No model architecture or benchmark logic modified
[X] Unsupported longitudinal claims explicitly disclaimed
[X] Fixed 24h clock removed exclusively; setup variation enforced
[X] Repository remains 100% technically and architecturally coherent
```

---

## 10. Authorization & Decision Reference

```text
================================================================================
PROJECT OWNER GOVERNANCE AMENDMENT APPROVAL
================================================================================
Amendment Identifier:  M9-GOVERNANCE-AMENDMENT-SESSION-SEPARATION-01
Decision Title:        Removal of Fixed 24-Hour Elapsed-Time Restriction
Project Owner:         Adwait Dhumal (Project Owner / Final Authority)
Date / Timestamp:      2026-10-01T00:25:00+05:30 (UTC: 2026-09-30T18:55:00Z)
Status:                APPROVED & AUTHORIZED
Operational Impact:    C-S009 SES04 and C-S010 SES02/SES03 collection may proceed
                       upon setup variation completion without elapsed-time hold.
Dataset C Status:      PENDING_ADMISSION (Strictly Unadmitted until collection complete)
Milestone 9 Status:    NOT_STARTED (Strictly Blocked until formal admission)
================================================================================
```
