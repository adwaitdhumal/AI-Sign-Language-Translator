# STAGE 4 — DATASET C ADMISSION READINESS AUDIT

**Milestone:** Stage 4 / Post-M8-I Audit  
**Author:** Antigravity (Implementation / Data-Engineering Engineer)  
**Governance Counterparts:** ChatGPT (Senior Architecture / QA / Governance Lead), Project Owner (Final Approver)  
**Current Milestone State:** Post-M8-I Closed (stage4-m8-i-closure-correction)  
**Dataset C Admission State:** PENDING_ADMISSION (Strictly Unadmitted)  
**Milestone 9 State:** NOT_STARTED  

---

## 1. Executive Summary

Following the formal closure of Milestone 8-I (Target-Labeled Dataset C Pilot), this readiness-only audit establishes the exact factual, technical, and governance status of Dataset C. The audit evaluates whether Dataset C is ready to enter a formal **Admission Review** and whether the prerequisites for initiating **Milestone 9 (Continuous Temporal Model Benchmarking & Architecture)** have been satisfied.

### Authoritative Conclusions Maintained:
* **Milestone 8-I is CLOSED:** The target-before-recording ledger protocol has been proven on physical hardware for static alphabet letters; it did not admit Dataset C.
* **Dataset C is NOT Admitted:** Dataset C remains strictly in **PENDING_ADMISSION**.
* **Milestone 9 is NOT READY:** Milestone 9 remains strictly in **NOT_STARTED**.
* **Historical Semantic Data:** Historical events must **never be labeled by inference**.
* **Signer D Sequestration:** Signer D remains **sealed and excluded**.
* **Collection Authorization:** **Zero collection is authorized** by this planning audit.

### Definitive Audit Findings:
1. **Admission Status:** Dataset C is **NOT READY FOR ADMISSION REVIEW**.
2. **Milestone 9 Readiness:** The project is **NOT READY FOR M9**. M9 requires an admitted multi-signer continuous dataset with verified semantic ground truth and an adequate signer-held-out evaluation basis; none of these conditions currently exist.
3. **Semantic Ground-Truth Blocker (Critical):** Exactly **0 of 29** historical candidate sign events (.0\%$) possess verified semantic labels. All 29 candidate events across Signers C-S001 through C-S008 remain [UNASSIGNED] and UNVERIFIED because no pre-recording target intent was preserved. While Milestone 8-I validated the **target-before-recording ledger infrastructure** across 3 pilot clips (TK001 → A, TK002 → B, TK004 → C for C-S009), this was a protocol-validation pilot, not a dataset admission.
4. **Session Independence Blocker (Critical):** Among the 8 registered manifest signers (C-S001..C-S008), **0 of 8 signers** satisfy the adopted collection protocol requirement of $\\ge 3$ independent sessions separated by $>24$ hours with optical/environmental variation. C-S001 has only 2 candidate sessions (SES03, SES04); C-S002, C-S003, C-S006, C-S007, and C-S008 have exactly 1 session (SES01); C-S004 and C-S005 have 0 usable sessions (quarantined). Pilot signer C-S009 has 1 unadmitted pilot session.
5. **Cohort & Repertoire Blocker:** Only 6 signers possess usable candidate data (C-S001, C-S002, C-S003, C-S006, C-S007, C-S008). Signer C-S004 is quarantined due to tracking confidence dropout (81.6% $< 95.0\%$), and C-S005 is quarantined due to complete preflight tracking failure. Furthermore, only 5 continuous categories have candidate representation; 6 categories have zero candidate data, and total candidate volume (11 clips, 29 unverified events) represents $< 0.7\%$ of the planned expansion roadmap.

---

## 2. Authoritative Baseline

Prior to conducting this audit, the repository baseline was verified against immutable project references:

`	ext
================================================================================
REPOSITORY BASELINE VERIFICATION
================================================================================
Current Branch:              master
Current HEAD Commit:         1cd808a7420529e4c0d238523f01d007041dca6a
Current Git Tag:             stage4-m8-i-closure-correction
Dataset C Manifest Path:     data/dataset_c/manifests/dataset_c_manifest.json
Dataset C Manifest SHA-256:  7BD8AC1EF2B1258A625F332340FE6FC118596B3D2BC5E1587EF06CD660514A4C
Target Ledger Path:          data/dataset_c/ledger/dataset_c_prompt_ledger.json
Target Ledger SHA-256:       e785adee1d9f848fde7cb77cad03745e96c2cae9ed8535b2bfeee91926037cc4
Dataset C Status:            PENDING_ADMISSION
Milestone 9 Status:          NOT_STARTED
================================================================================
`

All baseline checks match bit-for-bit with authoritative project governance records.

---

## 3. Reconciled Dataset C Signer Inventory

To eliminate ambiguity between the manifest registry, candidate data, quarantined files, and unadmitted pilot experiments, the Dataset C signer population is explicitly partitioned into four distinct governance categories:

### 3.1 Signer Categorization

1. **Registered Dataset C Signers (Manifest Cohort):**
   Exactly **8 signers** are registered in data/dataset_c/manifests/dataset_c_manifest.json:
   C-S001, C-S002, C-S003, C-S004, C-S005, C-S006, C-S007, C-S008.
2. **Usable Candidate-Data Signers:**
   Exactly **6 signers** possess clips that passed technical tracking QC and exist in state CANDIDATE:
   C-S001 (SES03, SES04), C-S002 (SES01), C-S003 (SES01), C-S006 (SES01), C-S007 (SES01), C-S008 (SES01).
   *(Total: 11 candidate clips, 29 Tier 2 candidate sign events).*
3. **Quarantined / Rejected Signers:**
   Exactly **2 signers** in the manifest cohort have zero usable candidate data:
   * **C-S004 (Quarantined):** Clip C-S004-SES01-CLIP001 failed the frozen tracking floor (active-frame confidence $\\ge 0.80$ ratio was /114 = 81.6\%$, below the mandatory .0\%$ floor). Its 2 sign events in JSON are quarantined and excluded from candidate events.
   * **C-S005 (Quarantined):** Clip C-S005-SES01-CLIP001 suffered complete preflight tracking failure (0 hand landmarks detected). No annotations were synthesized.
   * *(Note on C-S001 historical sessions):* C-S001-SES01 (3 clips) is quarantined due to lead-out truncation; C-S001-SES02 (3 clips) is rejected due to preflight tracking failure (0/5 landmarks).
4. **M8-I Pilot Signer (Unadmitted):**
   * **C-S009:** Tracked exclusively in data/dataset_c/ledger/dataset_c_prompt_ledger.json (4 takes: 3 verified TK001–A, TK002–B, TK004–C; 1 failed QC take TK003–C).
   * **Critical Governance Rule:** C-S009\'s M8-I pilot is **unadmitted** and must **NOT** silently be counted as an admitted Dataset C signer. It validated target-ledger mechanics for static letters only, with zero Tier 2 sign events or Tier 1 Parquet annotations synthesized.

### 3.2 Master Signer Accounting Table

| Signer ID | Formal Governance Role | Manifest Registered? | Usable Candidate Clips | Quarantined Clips | Rejected Clips | Candidate Events | Usable Candidate Signer? | Status Summary |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **C-S001** | Initial Pilot Signer | **YES** | 6 | 3 | 3 | 14 | **YES** | SES01 quarantined, SES02 rejected, SES03 & SES04 candidate. |
| **C-S002** | Expansion Signer | **YES** | 1 | 0 | 0 | 2 | **YES** | SES01-CLIP001 candidate. |
| **C-S003** | Expansion Signer | **YES** | 1 | 0 | 0 | 1 | **YES** | SES01-CLIP001 candidate. |
| **C-S004** | Expansion Signer | **YES** | 0 | 1 | 0 | 0 (2 quar.) | **NO** | Tracking QC failed (.6\%$ conf ratio); quarantined. |
| **C-S005** | Expansion Signer | **YES** | 0 | 1 | 0 | 0 | **NO** | Preflight failed (0 landmarks); quarantined. |
| **C-S006** | Expansion Signer | **YES** | 1 | 0 | 0 | 5 | **YES** | SES01-CLIP001 candidate. |
| **C-S007** | Expansion Signer | **YES** | 1 | 0 | 0 | 2 | **YES** | SES01-CLIP001 candidate. |
| **C-S008** | Expansion Signer | **YES** | 1 | 0 | 0 | 5 | **YES** | SES01-CLIP001 candidate. |
| **C-S009** | M8-I Pilot Signer | **NO** | 0 | 0 (1 fail QC)| 0 | 0 | **NO** | 3 takes verified in ledger only. Unadmitted pilot. |
| **TOTALS** | — | **8 in Manifest** | **11** | **5** | **3** | **29** | **6 Signers** | **6 usable candidate signers available.** |

---

## 4. Reconciled Session Requirement & Mathematical Session-Gap Matrix

The adopted collection protocol (M8-H Decision Item U-03) establishes a mandatory requirement for longitudinal, leak-free evaluation:
* **$\\ge 3$ independent sessions per signer.**
* **$>24$ hours elapsed separation between sessions.**
* **Reframing variation:** Camera distance/angle, room lighting, background, and signer attire must vary across sessions to prevent models from learning session-specific background artifacts.

### 4.1 Signer Session Gap Accounting

To determine the exact collection delta required to satisfy this protocol for an eventual admission cohort, the session deficit is calculated mathematically for every signer:

| Signer ID | Cohort Role | Existing Usable Candidate Sessions | Additional Sessions Needed to Reach $\\ge 3$ | Operational Status & Path to Compliance |
| :--- | :--- | :---: | :---: | :--- |
| **C-S001** | Candidate Signer | **2** (SES03, SES04) | **1** | Requires 1 additional compliant session to reach $\\ge 3$. (SES01 quarantined, SES02 rejected). |
| **C-S002** | Candidate Signer | **1** (SES01) | **2** | Requires 2 additional compliant sessions $>24 apart. |
| **C-S003** | Candidate Signer | **1** (SES01) | **2** | Requires 2 additional compliant sessions $>24 apart. |
| **C-S004** | Quarantined Signer | **0** | **3** | Existing SES01 quarantined. Requires 3 new/replacement sessions if retained in cohort. |
| **C-S005** | Quarantined Signer | **0** | **3** | Existing SES01 quarantined. Requires 3 new/replacement sessions if retained in cohort. |
| **C-S006** | Candidate Signer | **1** (SES01) | **2** | Requires 2 additional compliant sessions $>24 apart. |
| **C-S007** | Candidate Signer | **1** (SES01) | **2** | Requires 2 additional compliant sessions $>24 apart. |
| **C-S008** | Candidate Signer | **1** (SES01) | **2** | Requires 2 additional compliant sessions $>24 apart. |
| **C-S009** | Unadmitted Pilot | **0** (Continuous) | **3** (Continuous) | Has 1 static letter pilot session; does NOT count toward continuous Dataset C. Needs 3 continuous sessions. |
| **C-S010+** | Future Expansion | **0** | **3** | Any new expansion signer requires 3 independent sessions. |

### 4.2 Mathematical Session Delta Analysis

* **Subtotal for Existing 6 Usable Candidate Signers (C-S001, C-S002, C-S003, C-S006, C-S007, C-S008):**
  1 + 2 + 2 + 2 + 2 + 2 = \mathbf{11\text{ additional sessions required}}
* **Deficit to Form an 8-Signer Cohort:**
  Because 8 signers are required for the planned M9 signer-held-out evaluation, 2 additional compliant signers must be established:
  * **Option A (Recover Quarantined Signers):** Re-record C-S004 (3 sessions) and C-S005 (3 sessions) = **6 additional sessions**. Total cohort delta =  + 6 = \mathbf{17\text{ sessions}}$.
  * **Option B (Onboard Pilot Signer & Expansion):** Onboard C-S009 into continuous collection (3 sessions) + 1 new expansion signer C-S010 (3 sessions) = **6 additional sessions**. Total cohort delta =  + 6 = \mathbf{17\text{ sessions}}$.
  * **Option C (Onboard 2 New Expansion Signers):** Onboard C-S010 (3 sessions) and C-S011 (3 sessions) = **6 additional sessions**. Total cohort delta =  + 6 = \mathbf{17\text{ sessions}}$.

**Definitive Protocol Finding:**
Among the 8 registered manifest signers (C-S001..C-S008), **0 of 8 signers** (.0\%$) satisfy the adopted $\\ge 3$-session collection protocol. Reaching full cohort compliance requires exactly **17 additional compliant sessions**.

---

## 5. Reconciled $\\ge 8$-Signer Cohort Analysis

The approved governance target of $\\ge 8$ signers (M8-H Decision Item U-02) is classified as:
* **Governance Status:** ADOPTED AS DATASET C EXPANSION TARGET.
* **Purpose:** Enables the planned signer-independent continuous evaluation benchmark for Milestone 9 (5 train / 1 validation / 2 test).
* **Admission Decoupling:** It is an **expansion cohort design requirement**, NOT a blocking gate for the technical intake of individual compliant clips.

### Cohort Reconciliation Summary:
* **Registered in Manifest:** 8 signers (C-S001..C-S008).
* **Usable Candidate Signers:** 6 signers (C-S001, C-S002, C-S003, C-S006, C-S007, C-S008).
* **Quarantined Signers:** 2 signers (C-S004, C-S005).
* **Unadmitted Pilot Signer:** 1 signer (C-S009).
* **Minimum Signer Gap:** Exactly **2 usable signers** are needed to bring the usable candidate pool from 6 to the target of 8.

---

## 6. Reconciled 11-Category Roadmap & Coverage Matrix

The 11 continuous repertoire categories defined in M8-E (§6.3) and M8-G (§6) represent the project\'s official collection roadmap (M8-H Item U-04). 

The table below reconciles the current repository state against these 11 categories:

| Category Index | Category Name | Linguistic & Dynamic Objective | Existing Candidate Representation | Existing Candidate Clips | Governance Status in Candidate Pool | Additional Collection Need |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **C1** | **Isolated Static Calibration** | Single letters held 2–3s; baseline hand geometry reference. | 0 in manifest (3 verified in M8-I pilot: A, B, C) | 0 clips (3 pilot takes) | **B. Represented in Pilot; Insufficiently Sampled** | 21 static alphabet letters missing; full cohort scaling needed. |
| **C2** | **Continuous Multi-Letter Words** | Standard words (2–6+ letters) signed fluidly. | Represented by C-S001 (SES03, SES04) and C-S002 (SES01) | 3 candidate clips | **B. Represented but Insufficiently Sampled** | Only 2 signers, 6 unverified events. Needs multi-signer pre-assigned collection. |
| **C3** | **Repeated Sign Sequences** | Adjacent identical letters (LL, EE, PP). Pulse validation. | Represented by C-S001 (SES03, SES04); C-S004 quarantined | 2 candidate clips | **B. Represented but Insufficiently Sampled** | Only 1 candidate signer, 5 unverified events. Needs multi-signer representation. |
| **C4** | **Contrasting Inter-Sign Transitions** | Targeted contrasting pairs (fist-to-open, compact, rotations). | None | 0 candidate clips | **A. Completely Absent** | Full category collection required. |
| **C5** | **Variable Speed Tiers** | Slow (\text{--}2\text{ s/s}$), Normal (\text{--}4\text{ s/s}$), Fast ($>4\text{ s/s}$). | Represented by C-S001 (SES03, SES04) | 2 candidate clips | **B. Represented but Insufficiently Sampled** | Only 1 candidate signer, 5 unverified events. Needs multi-signer representation across speed tiers. |
| **C6** | **Variable Pause Durations** | Micro-pauses (\text{--}150\text{ ms}$), lexical pauses (\text{--}800\text{ ms}$). | None | 0 candidate clips | **A. Completely Absent** | Full category collection required. |
| **C7** | **Resting Posture Ingress/Egress** | Hands in lap $\\to$ neutral space $\\to$ lap. Idle/false activation tests. | Represented by C-S003 (SES01) | 1 candidate clip | **B. Represented but Insufficiently Sampled** | Only 1 candidate signer/clip, 1 unverified event. Needs multi-signer representation. |
| **C8** | **Hand Loss & Occlusion** | Intentional frame drops, face occlusions, hand rotations. | None | 0 candidate clips | **A. Completely Absent** | Full category collection required. |
| **C9** | **Visually Confusable Subsets** | High-confusion sets ({A,E,S,M,N,T}, {K,V,U,R}, {G,H}). | Represented by C-S006, C-S007, C-S008 (SES01 each) | 3 candidate clips | **B. Represented but Insufficiently Sampled** | 3 candidate signers, 12 unverified events, single session each. Needs pre-assigned pairs. |
| **C10** | **Alphanumeric Sequences** | Numbers 1–10 and mixed alphanumeric strings. | None | 0 candidate clips | **A. Completely Absent** | Full category collection required. |
| **C11** | **Conversational Sign Phrases** | Common fingerspelled phrases (HOW ARE YOU, THANK YOU). | None | 0 candidate clips | **A. Completely Absent** | Full category collection required. |

*(Note on Coarticulation: Coarticulation was attempted in C-S005-SES01-CLIP001, but failed preflight and was quarantined. As candidate data, it has 0 clips).*

### Reconciled Category Summary:
* **Category Status A (Completely Absent from Candidate Pool):** Exactly **5 categories** have zero candidate data (C4, C6, C8, C10, C11).
* **Category Status B (Represented but Insufficiently Sampled):** Exactly **5 categories** are represented in candidate data (C2, C3, C5, C7, C9) and **1 category** is represented in unadmitted pilot data (C1). All 6 are insufficiently sampled and semantically unverified.
* **Category Status C (Represented Adequately for Final Planning):** **0 categories** are adequately sampled.
* **Correction Note:** Prior statements claiming \'7 of 11 categories remain uncollected\' conflated candidate clips with pilot data; the empirical reality is that 5 categories are represented in candidate clips, 1 in pilot ledger, and 5 are completely absent.

---

## 7. Reconciled Collection Volume Calculation

To avoid arbitrary numbers, the required collection volume is derived mathematically from the verified signer, session, and category deltas:

### 7.1 Mathematical Derivation
\text{Planned Collection Volume} = \text{Sessions Required} \times \text{Clips Required Per Session}

1. **Sessions Required:**
   To establish 8 fully compliant signers with $\\ge 3$ independent sessions:
   * 6 existing candidate signers require **11 additional sessions**.
   * 2 additional/replacement signers require **6 additional sessions**.
   * **Total Sessions Required = 17 sessions.**
2. **Clips Required Per Session (PLANNING ASSUMPTION — NOT ADMISSION GATE):**
   * There is **no mandatory admission gate** specifying clips per session.
   * To achieve a balanced, linguistically diverse sample without operator fatigue, a standard planning throughput of **6 clips per session** is assumed.
   * A 6-clip session allows sampling: 1 static calibration, 1 continuous words, 1 repeated signs, 1 variable speed, 1 ingress/egress, and 1 confusable sequence take.
3. **Derived Full Expansion Planning Volume:**
   17\text{ sessions} \times 6\text{ clips/session} = \mathbf{102\text{ clips}}
4. **Phased Core Cohort Option (PLANNING ASSUMPTION):**
   If the Project Owner prioritizes an initial 4-signer core cohort for early admission review:
   4\text{ signers} \times 3\text{ sessions} = 12\text{ sessions} \times 6\text{ clips/session} = \mathbf{72\text{ clips}}

---

## 8. Reconciled Signer-Held-Out M9 Split Feasibility

Milestone 9 architectural modeling mandates a leak-free signer-independent partition:
* **5 Training Signers** ($\\approx 62.5\%$)
* **1 Validation Signer** ($\\approx 12.5\%$)
* **2 Test Signers** ($\\approx 25.0\%$)
* **Total Required:** **8 independent signers**.

### Feasibility Assessment:
* **Current Feasibility:** **NOT FEASIBLE**.
* The current repository possesses only 6 usable candidate signers (C-S001, C-S002, C-S003, C-S006, C-S007, C-S008). Six signers cannot mathematically populate an 8-signer partition.
* Furthermore, assigning single-session signers to validation or test splits induces catastrophic session-to-session distribution shift.
* **Formal Status:** **PARTITION NOT YET ASSIGNED**.
  Signer partition assignments will remain unassigned until the minimum 8-signer multi-session cohort is admitted.

---

## 9. Semantic Ground Truth

### Authoritative Finding Preserved:
\mathbf{29\text{ historical candidate sign events: } 0\text{ verified semantic targets (100\% [UNASSIGNED])}}

* **Strict Fail-Closed Rule:** Zero labels may be inferred or guessed from video footage, MediaPipe tracking, or model predictions.
* **No Speculative Recovery:** The project will not assume historical labels are recoverable unless signed, authoritative ground-truth records are produced.
* **Target-Before-Recording Mandate:** For all future collection, ground truth must be guaranteed by the workflow validated in M8-I:
  \text{Target Selected} \to \text{Prompt Ledger Record} \to \text{Capture} \to \text{SHA-256 Binding} \to \text{Technical QC} \to \text{Human Verification}

---

## 10. Corrected Minimum Collection Plan

This section provides the corrected minimum collection plan required to close all admission blockers:

### 10.1 Plan Specifications by Governance Classification

* **Signer Requirement (ADOPTED EXPANSION TARGET):** 8 usable signers total (6 existing candidate signers + 2 recovered/expansion signers).
* **Session Requirement (ADOPTED COLLECTION PROTOCOL):** 17 additional sessions $>24 apart with verified reframing.
* **Category Requirement (ADOPTED COLLECTION ROADMAP):** Target collection of missing categories (C4, C6, C8, C10, C11) and expansion of sampled categories (C1, C2, C3, C5, C7, C9).
* **Collection Volume (PLANNING ASSUMPTION — NOT ADMISSION GATE):** 102 clips total (17 sessions $\\times$ 6 clips/session).
* **Rest Buffer Margin (WORKING COLLECTION POLICY):** Tiered kinematic margin ($\\ge 300$ ms stationary + $\\ge 150$ ms transition = $\\ge 450$ ms total).
* **Tracking & Frame Accounting (FROZEN REQUIREMENT):** MediaPipe confidence $\\ge 0.80$ on $\\ge 95\%$ active frames; 100% frames accounted for in Tier 1.

### 10.2 Governance Authorization Model & Admission Gate Dependencies

#### Governance Model
**Project Owner authorization through the controlled milestone workflow is the required authorization for any future Dataset C collection, disposition mutation, or admission action. No separate external governance authorization is required.**

The project enforces strict separation of concerns across lifecycle phases:
\\text{Planning} \\neq \\text{Authorization} \\neq \\text{Execution} \\neq \\text{Admission}
* **Planning (This Audit):** Establishes technical, empirical, and mathematical readiness criteria only. **Zero collection is authorized by this audit.** Technical readiness does not imply or grant authorization.
* **Authorization:** Requires explicit Project Owner authorization through a dedicated milestone directive before any hardware, collection, or state mutation commences.
* **Execution:** Physical execution under strict technical QC and prompt-ledger fail-closed invariants.
* **Admission:** Formal Dataset C Admission Review prior to model training pool ingestion.

| Milestone Gate | Prerequisite Conditions (Must Be True Before Gate Execution) |
| :--- | :--- |
| **Before Dataset C Admission Review** | 1. Project Owner authorization through the controlled milestone workflow for session dispositions (SES01, SES02, SES03) and admission scope.<br>2. Resolution of semantic ground truth for candidate data.<br>3. Successful technical QC on all candidate clips.<br>4. Multi-pass annotation consensus ($\\text{tIoU} \\ge 0.80$, $\\kappa \\ge 0.90$). |
| **Before Milestone 9 Initiation** | 1. Formal admission of Dataset C into project training pool.<br>2. Compliance with $\\ge 8$-signer expansion cohort.<br>3. Compliance with $\\ge 3$-session collection protocol.<br>4. 100% verified semantic ground truth across all training/evaluation events.<br>5. Formal assignment of leak-free 5/1/2 signer partition. |

---

## 11. Complete Bit-Level Clip Inventory

Every clip in Dataset C (19 registered in manifest + 4 pilot takes in ledger) is accounted for below without omission:

| Clip ID | Signer | Session | Category | Duration | Frames | Technical QC Status | Tracking Status | Annotation Status | Semantic Status | Disposition | Current Admission State |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| C-S001-SES01-CLIP001 | C-S001 | SES01 | continuous_words | 4.90 s | 147 | FAIL (Truncated) | NOT_RECORDED | ABSENT | NOT_RECORDED | QUARANTINED | quarantined |
| C-S001-SES01-CLIP002 | C-S001 | SES01 | repeated_signs | 4.93 s | 148 | FAIL (Truncated) | NOT_RECORDED | ABSENT | NOT_RECORDED | QUARANTINED | quarantined |
| C-S001-SES01-CLIP003 | C-S001 | SES01 | variable_speed | 4.93 s | 148 | FAIL (Truncated) | NOT_RECORDED | ABSENT | NOT_RECORDED | QUARANTINED | quarantined |
| C-S001-SES02-CLIP001 | C-S001 | SES02 | continuous_words | 3.93 s | 118 | FAIL (Preflight 0/5) | NOT_RECORDED | ABSENT | NOT_RECORDED | REJECTED | rejected |
| C-S001-SES02-CLIP002 | C-S001 | SES02 | repeated_signs | 3.77 s | 113 | FAIL (Preflight 0/5) | NOT_RECORDED | ABSENT | NOT_RECORDED | REJECTED | rejected |
| C-S001-SES02-CLIP003 | C-S001 | SES02 | variable_speed | 3.93 s | 118 | FAIL (Preflight 0/5) | NOT_RECORDED | ABSENT | NOT_RECORDED | REJECTED | rejected |
| C-S001-SES03-CLIP001 | C-S001 | SES03 | continuous_words | 3.93 s | 118 | PASS | 67.8% cov / 100% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S001-SES03-CLIP002 | C-S001 | SES03 | repeated_signs | 2.93 s | 88 | PASS | 64.8% cov / 100% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S001-SES03-CLIP003 | C-S001 | SES03 | variable_speed | 2.93 s | 88 | PASS | 67.0% cov / 100% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S001-SES04-CLIP001 | C-S001 | SES04 | continuous_words | 4.07 s | 122 | PASS | 90.2% cov / 100% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S001-SES04-CLIP002 | C-S001 | SES04 | repeated_signs | 4.07 s | 122 | PASS | 95.1% cov / 100% $\\ge 0.80$ | AUDITED (3 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S001-SES04-CLIP003 | C-S001 | SES04 | variable_speed | 3.93 s | 118 | PASS | 94.9% cov / 100% $\\ge 0.80$ | AUDITED (3 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S002-SES01-CLIP001 | C-S002 | SES01 | continuous_words | 4.07 s | 122 | PASS | 86.1% cov / 97.1% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S003-SES01-CLIP001 | C-S003 | SES01 | ingress_egress | 4.00 s | 120 | PASS | 80.8% cov / 99.0% $\\ge 0.80$ | AUDITED (1 event) | [UNASSIGNED] | CANDIDATE | pending |
| C-S004-SES01-CLIP001 | C-S004 | SES01 | repeated_signs | 4.03 s | 121 | FAIL (Tracking) | 94.2% cov / 81.6% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | QUARANTINED | quarantined |
| C-S005-SES01-CLIP001 | C-S005 | SES01 | coarticulation | 4.07 s | 122 | FAIL (Preflight 0) | NOT_RECORDED | ABSENT | NOT_RECORDED | QUARANTINED | quarantined |
| C-S006-SES01-CLIP001 | C-S006 | SES01 | confusable_sequences | 4.07 s | 122 | PASS | 98.4% cov / 100% $\\ge 0.80$ | AUDITED (5 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S007-SES01-CLIP001 | C-S007 | SES01 | confusable_sequences | 4.07 s | 122 | PASS | 98.4% cov / 99.2% $\\ge 0.80$ | AUDITED (2 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S008-SES01-CLIP001 | C-S008 | SES01 | confusable_sequences | 4.03 s | 121 | PASS | 72.7% cov / 100% $\\ge 0.80$ | AUDITED (5 events) | [UNASSIGNED] | CANDIDATE | pending |
| C-S009-SES01-CLIP001 | C-S009 | SES01 | static_letter_pilot | 3.47 s | 104 | PASS | 100.0% cov / 100% $\\ge 0.80$ | NOT_SYNTHESIZED | TARGET_VERIFIED (A)| PILOT_VERIFIED| unadmitted |
| C-S009-SES01-CLIP002 | C-S009 | SES01 | static_letter_pilot | 2.57 s | 77 | PASS | 100.0% cov / 100% $\\ge 0.80$ | NOT_SYNTHESIZED | TARGET_VERIFIED (B)| PILOT_VERIFIED| unadmitted |
| C-S009-SES01-CLIP003 | C-S009 | SES01 | static_letter_pilot | 3.50 s | 105 | FAIL (Coverage) | 63.81% cov / 100% $\\ge 0.80$ | NOT_SYNTHESIZED | TARGET_PERFORMED (C)|PILOT_FAILED_QC| unadmitted |
| C-S009-SES01-CLIP004 | C-S009 | SES01 | static_letter_pilot | 3.07 s | 92 | PASS | 100.0% cov / 100% $\\ge 0.80$ | NOT_SYNTHESIZED | TARGET_VERIFIED (C)| PILOT_VERIFIED| unadmitted |

---

## 12. Conclusion & Recommended Next Milestones

Dataset C remains strictly **PENDING_ADMISSION** and Milestone 9 remains **NOT_STARTED**.

The Target Ledger protocol validated in M8-I provides the required technical and architectural solution to guarantee semantic ground truth before video capture. Executing the 17-session collection plan will systematically satisfy all session-independence, cohort-scale, and semantic requirements.

### Recommended Next Milestone Sequence:
1. **Milestone 8-J:** Obtain Project Owner authorization for session dispositions (SES01, SES02, SES03).
2. **Milestone 8-K:** Authorize and execute controlled 17-session Target Ledger continuous collection campaign.
3. **Milestone 8-L:** Multi-pass dual annotation, Tier 1/2 serialization, and consensus verification.
4. **Milestone 8-M:** Formal Dataset C Admission Review.
5. **Milestone 9:** Continuous Temporal Model Benchmarking.

---
*End of Stage 4 Dataset C Admission Readiness Audit (Corrected).*
