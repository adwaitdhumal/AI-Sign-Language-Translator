# STAGE 4 — M9 DATASET C COLLECTION READINESS PACKAGE

**Milestone:** Stage 4 / M9 Collection Phase Readiness  
**Governance Authority:** `M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION` + `M9-GOVERNANCE-AMENDMENT-SESSION-SEPARATION-01`  
**Date:** 2026-10-01  
**Dataset C Admission State:** `PENDING_ADMISSION` (Strictly Unadmitted)  
**Milestone 9 State:** `NOT_STARTED`  

---

## 1. Executive Status & Current Evidence Baseline

Following the formal approval of Governance Amendment `M9-GOVERNANCE-AMENDMENT-SESSION-SEPARATION-01`, the fixed >24-hour elapsed-time restriction between recording sessions has been formally removed. The operational gate is now governed strictly by **deliberate setup variation** (optical reframing, lighting variation, clothing changes, fresh session re-initialization) and frozen quality control thresholds.

### Current Evidence Summary:

```text
================================================================================
DATASET C CURRENT EVIDENCE BASELINE
================================================================================
Signer C-S009 (Training & Within-Train Validation):
- SES01: VERIFIED
  * TK007-D: TARGET_VERIFIED (Static letter 'D', sign_0001, Project Owner verified)
  * TK001-A, TK002-B, TK004-C: TARGET_VERIFIED (M8-I static pilot takes)
- SES02: UNVERIFIED / REJECTED (TK003-LL failed semantic review; open-palm "5")
- SES03: UNVERIFIED / REJECTED (TK001-E, TK002-E failed semantic review)
- SES04: PENDING COLLECTION (Required second verified session for within-train val)

Signer C-S010 (Held-Out Test Signer):
- SES01: VERIFIED
  * TK001-F: TARGET_VERIFIED (Static letter 'F', 111 frames, QC PASS, Project Owner verified)
- SES02: PENDING COLLECTION (Required longitudinal point 2)
- SES03: PENDING COLLECTION (Required longitudinal point 3)

Dataset C Status: PENDING_ADMISSION (Strictly Unadmitted)
Milestone 9:      NOT_STARTED (Strictly Blocked until admission review)
================================================================================
```

---

## 2. Updated Session Gate Policy (Setup Variation Replaces 24h Clock)

The former >24-hour temporal hold window is **inactive and superseded**. Consecutive sessions may proceed on the same calendar day upon completing physical setup re-initialization:

| Session | Prerequisite | Elapsed Time Hold | Required Setup Variation |
| :--- | :--- | :---: | :--- |
| **C-S009 SES04** | Formal Authorization | **NONE (0h)** | Camera reframing from SES03, lighting shift ($\ge 50$ lux), clothing change. |
| **C-S010 SES02** | SES01 Complete | **NONE (0h)** | Optical angle/height adjustment, lighting shift ($\ge 50$ lux), clothing change. |
| **C-S010 SES03** | SES02 Complete | **NONE (0h)** | Optical distance/angle reframing, lighting shift ($\ge 50$ lux), clothing change. |

---

## 3. Remaining Collection Execution Checklist

To reach complete admission readiness, exactly **three static calibration takes** must be collected, pass technical QC, and obtain Project Owner semantic verification:

```text
┌───────┬─────────┬────────┬───────────┬─────────────────────────────────────────────────────────┐
│ Take  │ Signer  │ Session│ Target    │ Quality & Verification Standard                         │
├───────┼─────────┼────────┼───────────┼─────────────────────────────────────────────────────────┤
│ TK001 │ C-S009  │ SES04  │ Static ASL│ 1280x720 @ 30fps, ≥95% active, ≥0.80 conf, ≥50 lux.    │
│       │         │        │ Letter (E)│ Prompt assigned before record; PO TARGET_VERIFIED.      │
├───────┼─────────┼────────┼───────────┼─────────────────────────────────────────────────────────┤
│ TK001 │ C-S010  │ SES02  │ Static ASL│ 1280x720 @ 30fps, ≥95% active, ≥0.80 conf, ≥50 lux.    │
│       │         │        │ Letter (G)│ Optical/clothing change; PO TARGET_VERIFIED.            │
├───────┼─────────┼────────┼───────────┼─────────────────────────────────────────────────────────┤
│ TK001 │ C-S010  │ SES03  │ Static ASL│ 1280x720 @ 30fps, ≥95% active, ≥0.80 conf, ≥50 lux.    │
│       │         │        │ Letter (H)│ Optical/clothing change; PO TARGET_VERIFIED.            │
└───────┴─────────┴────────┴───────────┴─────────────────────────────────────────────────────────┘
```

---

## 4. Scientific Boundaries & Prohibitions

1. **Permissible Benchmark Scope:** Milestone 9 models will evaluate cross-signer generalization (C-S009 $\to$ C-S010) and cross-session robustness under controlled setup variations.
2. **Prohibited Claims:** M9 documentation and engineering reports must **NOT** claim proof of multi-day temporal stability or longitudinal drift invariance.
3. **Fail-Closed Gate:** Zero takes will be promoted to `TARGET_VERIFIED` without direct visual inspection and confirmation by the Project Owner.
4. **Admission Barrier:** `dataset_c_manifest.json` remains strictly `PENDING_ADMISSION` until all three remaining takes are recorded, verified, and audited.

---

## 5. Document Status & Authorization

**Governance Status:** ACTIVE  
**Collection Status:** PENDING PROJECT OWNER AUTHORIZATION (Zero collection executed during this amendment task)  
