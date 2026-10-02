# Stage 4 M8-H: Dataset C Phase B External Governance Authorization Request Package

```text
STATUS: GOVERNANCE AUTHORIZATION REQUEST — NOT AN AUTHORIZATION
```

**Document Version:** 1.0.0  
**Milestone:** Stage 4 M8-H — Governance Decision & Controlled Dataset C Expansion (Phase B Request)  
**Author:** Antigravity (Implementation Engineer)  
**Governance Reviewer:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Final Approver:** User (External Governance Authority)  
**Date:** 2026-09-20  
**Target Action:** Controlled Dataset C Phase B Collection Authorization  

---

> [!IMPORTANT]
> **GOVERNANCE NOTICE: THIS DOCUMENT IS A REQUEST ONLY**  
> This package constitutes a formal **external governance authorization request**. It does **NOT** constitute an authorization, token issuance, dataset admission, or execution waiver. In accordance with architectural principles:
> 
> $$\mathbf{Software\ Token} \neq \mathbf{Governance\ Approval}$$
> 
> Neither the generation of this document, nor any software flag, local test fixture, or prior Senior Lead review constitutes authority to collect physical video data, mutate manifests, or advance towards Milestone M9. Controlled Phase B collection remains strictly **NOT AUTHORIZED** until an authorized external governing body formally executes and issues the signed authorization block herein, followed by explicit Senior Lead operational instruction.

---

## 1. Purpose

This document formally packages and submits the technical and operational specifications for **Dataset C Phase B (Controlled Collection & Expansion)** for external governance review and determination.

### Operational Context:
1. **Milestone M8-H Phase A Resolution:** All outstanding provisional policies, proposed targets, and initial session disposition proposals were formally adjudicated by the Senior Architecture / QA / Governance Lead in `docs/STAGE_04_M8H_DATASET_C_GOVERNANCE_DECISION_RECORD.md` and committed under tag `stage4-m8-h`.
2. **Phase B Boundary:** While governance policies are determined, **Phase B physical collection remains unauthorized**. In strict adherence to separation of concerns:
   
   $$\mathbf{Engineering\ Recommendation} \neq \mathbf{Governance\ Decision} \neq \mathbf{External\ Authorization} \neq \mathbf{Dataset\ Admission}$$

   The project requires an explicit, multi-party signed authorization record from the external governance authority before any protected physical collection, annotation, or manifest mutation may be executed.

---

## 2. Current Baseline Verification

The authoritative repository baseline prior to Phase B authorization intake is verified as follows:

```text
Git Branch:                  master
Current Commit SHA:          3c77d48220b160a4fca76cfff82cb8b5070818e0
Authoritative Tag:           stage4-m8-h
Baseline Integrity:          VERIFIED (HEAD == stage4-m8-h)
Dataset C Manifest Path:     data/dataset_c/manifests/dataset_c_manifest.json
Dataset C Manifest SHA-256:  606A1348A018F875F4B603735E67CF08F42FC3A964836EAFF3A0C2B89155D8E0
Dataset C Admission Status:  NOT ADMITTED (admission_status = "PENDING_ADMISSION")
Phase B Collection Status:   NOT AUTHORIZED
Milestone M9 Status:         NOT AUTHORIZED (Benchmarking & training strictly prohibited)
```

---

## 3. Governance Decisions Already Approved (M8-H Phase A)

The Senior Architecture / QA / Governance Lead rendered authoritative rulings across Category 2 (provisional policies), Category 3 (proposed targets), and Category 4 (disposition proposals). These rulings form the operational framework under which Phase B collection is requested:

### 3.1 Category 2: Provisional Operational Policies

| Item ID | Policy Name | Prior State | Authoritative Determination | Governance Impact & Scope |
| :--- | :--- | :--- | :--- | :--- |
| **P-01** | 1.0s Stationary Rest Buffer | PROVISIONAL — UNDER REVIEW | **REJECT** | Formally rejected as production requirement. Avoids artificial pause distortion. *Rejection does NOT claim statistical validity.* |
| **P-02** | Boundary Agreement ($\text{tIoU} \ge 0.80$) | PROVISIONAL — UNDER REVIEW | **ADOPT** | Adopted as mandatory multi-pass annotation QC threshold for continuous video segmentation. *Annotation QC rule; NOT dataset admission.* |
| **P-03** | Frame Accounting Floor ($\kappa \ge 0.90$) | PROVISIONAL — UNDER REVIEW | **ADOPT** | Adopted as mandatory Tier-1 frame-accounting QC threshold across REST/SIGN/TRANSITION states. *QC rule; NOT dataset admission.* |

### 3.2 Category 3: Proposed / Unvalidated Targets

| Item ID | Planning Target | Prior State | Authoritative Determination | Governance Impact & Scope |
| :--- | :--- | :--- | :--- | :--- |
| **U-01** | 1080p @ 60fps Target Capture | PROPOSED / UNVALIDATED | **RETAIN AS PROPOSED** | Remains advisory capture target. **Not an admission gate.** 720p @ 30fps remains baseline floor. |
| **U-02** | $\ge 8$ Signer Cohort Target | PROPOSED / UNVALIDATED | **ADOPT AS DATASET C EXPANSION TARGET** | Adopted as overall cohort recruitment design target for M9 signer-held-out evaluation. *Not a per-clip admission gate.* |
| **U-03** | $\ge 3$ Sessions per Signer (>24h apart) | PROPOSED / UNVALIDATED | **ADOPT AS COLLECTION PROTOCOL** | Adopted as formal collection protocol to prevent session-level background leakage. *Protocol rule; does NOT admit existing data.* |
| **U-04** | 11-Category Continuous Repertoire Matrix | PROPOSED / UNVALIDATED | **ADOPT AS COLLECTION ROADMAP** | Adopted as official collection roadmap (C1–C11; 483 clips/signer; 3,381 clips total). *Roadmap != per-clip gate.* |
| **U-05** | Candidate Tiered Kinematic Rest Buffer | PROPOSED / UNVALIDATED | **ADOPT AS WORKING COLLECTION POLICY** | Adopted as working collection policy ($\ge 300\text{ ms}$ stationary rest + $\ge 150\text{ ms}$ transition $\ge 450\text{ ms}$ total). *Working policy; NOT statistical validation.* |
| **U-06** | Multi-Class Semantic Agreement Floor ($\kappa_{\text{semantic}} \ge 0.85$) | PROPOSED / UNVALIDATED | **RETAIN AS PROPOSED** | Remains advisory reference target across $K=24$ alphabet classes. *Not a production admission gate.* |

### 3.3 Governance Distinctions Preserved
* **Adopted Policies:** Bound as operational preflight and QC code rules for collection and annotation workflows (P-02, P-03, U-03, U-04, U-05).
* **Proposed / Unvalidated Policies:** Advisory targets that guide technical monitoring but do NOT block ingestion or gate admission (U-01, U-06).
* **Operational Proposals:** Recommendations awaiting separate authorization (D-01, D-02, D-03).
* **Dataset Admission:** Formal promotion to production status. **No decision in Phase A admitted Dataset C.**

---

## 4. Requested Phase B Scope

If approved by the external governance authority, Phase B authorizes the controlled physical intake of new continuous sign language video data within the following strictly bounded operational scope:

1. **Target Cohort Recruitment:** Expansion from initial single-signer pilot towards $\ge 8$ unique signers (`C-S001` through `C-S008`), strictly excluding sequestered Signer D.
2. **Multi-Session Protocol:** Each recruited signer must participate in $\ge 3$ independent recording sessions separated by $>24$ hours, incorporating clothing changes and visual reframing to eliminate environmental background confounding.
3. **Repertoire Matrix Coverage:** Phased recording across the approved 11-category continuous ASL matrix:
   * **C1–C3:** Core lexical fingerspelling (2-letter, 3-letter, 4-letter standard orthographic tokens).
   * **C4–C6:** Numeric and alphanumeric sequences (continuous numerical combinations).
   * **C7–C9:** Pangrams, common lexical sign bigrams, and fingerspelled loan words.
   * **C10–C11:** Coarticulated phrase stems and conversational transition sequences.
   * *Target Volume:* Up to 483 planned takes per signer.
4. **Capture Hardware & Resolution:**
   * *Target (Advisory):* 1080p @ 60fps (`RETAIN AS PROPOSED`).
   * *Baseline Operational Floor:* $\ge 720\text{p}$ ($1280 \times 720$) @ $\ge 30.0\text{ fps}$ nominal decodable video stream.
5. **Kinematic Buffer Working Policy:**
   * Application of the adopted working rest buffer: $\ge 300\text{ ms}$ stationary lead-in/lead-out rest + $\ge 150\text{ ms}$ transition motion ($\ge 450\text{ ms}$ total margin to boundary).
   * *Note on Governance Rigor:* This working rest buffer is adopted as an operational collection heuristic to avoid kinematic hesitation; it is **NOT** represented as a statistically validated invariant.

---

## 5. Collection Governance Controls & Architecture

All Phase B data capture, processing, and intake operations must strictly conform to the validated architectural invariants established across Milestones M1–M8:

```text
+-------------------------------------------------------------------------------+
|                       FROZEN ARCHITECTURAL CONTROLS                            |
+-------------------------------------------------------------------------------+
| 1. Video Container & Codec     | H.264 MP4 decodable stream mandatory         |
| 2. Resolution Baseline Floor   | >= 1280 x 720 (720p HD)                      |
| 3. Frame Rate Baseline Floor   | >= 30.0 fps nominal (minimum 24.0 fps)       |
| 4. Dropped Frame Tolerance     | <= 1.0% dropped frames; 0 instances of >2 drops|
| 5. Landmark Tracking Floor     | MediaPipe confidence >= 0.80 on >= 95% frames|
| 6. Tier-1 Frame Accounting     | 100% frames (0..N-1) accounted for (kappa>=0.9)|
| 7. Annotation Topology Floor   | Contiguous, non-overlapping (tIoU >= 0.80)   |
| 8. Canonical Transition Typing | Single TransitionType enum; no composites    |
| 9. Repeated-Sign Invariant     | Hold != re-articulation; dip required        |
| 10. Signer D Sequestration     | Permanent cold storage; domain exclusion     |
| 11. Manifest Mutation Gate     | manifest_mutation_authorized=False default   |
| 12. Semantic Alphabet Ground   | K=24 static ASL alphabet; fail-closed         |
+-------------------------------------------------------------------------------+
```

### Classification of Operational Controls:
* **Frozen Controls:** Items 1–12 above are hardcoded architectural invariants. No operational waiver may override them.
* **Adopted Collection Policies:** Working buffer ($\ge 450\text{ ms}$ combined), multi-session protocol ($>24\text{h}$ spacing), and 11-category roadmap.
* **Provisional QC Thresholds:** Multi-pass $\text{tIoU} \ge 0.80$ and Tier-1 $\kappa \ge 0.90$.
* **Proposed / Unvalidated Targets:** 1080p60 capture and semantic $\kappa_{\text{semantic}} \ge 0.85$.

---

## 6. Dataset C Current Dispositions & Operational State

The existing pilot sessions recorded in earlier exploratory milestones remain in non-authoritative provisional states. **No dispositions will be applied to disk or manifest without external governance authorization:**

```text
+----------+------------------------+------------------+----------------------------------------------------+
| Session  | Current Manifest State | Lead Decision    | Operational Status                                 |
+----------+------------------------+------------------+----------------------------------------------------+
| SES01    | pending                | QUARANTINE       | QUARANTINE — PROPOSAL / PENDING AUTHORIZATION      |
| SES02    | pending                | REJECT           | REJECT — PROPOSAL / PENDING AUTHORIZATION          |
| SES03    | pending                | RETAIN CANDIDATE | CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW     |
+----------+------------------------+------------------+----------------------------------------------------+
```

* **SES01:** Flagged for lighting/contrast variation; held in quarantine proposal.
* **SES02:** High dropped-frame rate and tracking degradation; designated for rejection proposal.
* **SES03:** Meets baseline engineering criteria; retained as candidate clip set for eventual formal admission evaluation. Not admitted.

---

## 7. Protected Data, Sequestration & Evaluation Boundaries

To safeguard scientific validity and benchmark independence, the following boundaries are strictly enforced:

1. **Signer D Cold Storage Sequestration:** Signer D is strictly sequestered as held-out evaluation data. Under no circumstances will Signer D recordings be accessed, ingested into Dataset C, or used in Phase B collection activities.
2. **Sealed Test Set Inaccessibility:** Sealed evaluation splits from Stage 3 and Stage 4 remain cryptographically isolated and physically inaccessible to collection and training workflows.
3. **Prohibition on Model Training / Benchmarking:** Phase B authorization requests **data collection and annotation only**. It does **NOT** authorize model training, benchmarking, representation fine-tuning, or inference evaluation.
4. **Milestone M9 Boundary:** Milestone M9 (Continuous Sign Language Recognition Modeling) remains strictly **NOT AUTHORIZED**.

---

## 8. Execution Gate & Governing Principles

The relationship between external governance authorization and system execution is governed by two immutable principles:

> [!IMPORTANT]
> **GOVERNING EXECUTION PRINCIPLES:**
> 1. **Prerequisite Principle:** External governance authorization is a prerequisite to Phase B execution but is not itself sufficient to mutate the Dataset C manifest or begin collection without the subsequent Senior Lead execution authorization.
> 2. **Verification Principle:** Finding or recording an external authorization does not automatically authorize collection.

Operational implementation cannot proceed immediately upon document execution; an explicit follow-up review and technical dispatch instruction from the Senior Architecture / QA / Governance Lead is required to initiate recording tooling safely.

---

## 9. Requested Governance Decision

The external governance authority is requested to review the specifications above and record an authoritative determination:

```text
REQUESTED DECISION

Please authorize or decline Dataset C Phase B collection under the documented M8-H governance framework.

Select one of the following determinations:

[ ] APPROVE
[ ] APPROVE WITH CONDITIONS
[ ] REJECT
[ ] REQUEST MODIFICATIONS
```

---

## 10. External Authorization Record (Required Fields)

The external authority must complete the following formal authorization block. All fields must be explicitly completed by the external authority; no placeholder values may be manufactured:

```text
+---------------------------------------------------------------------------------------------------+
|                        EXTERNAL GOVERNANCE AUTHORIZATION RECORD                                    |
+---------------------------------------------------------------------------------------------------+
Approver Identity:        PENDING EXTERNAL AUTHORITY
Organization / Authority: PENDING EXTERNAL AUTHORITY
Approval Reference:       PENDING EXTERNAL AUTHORITY
Decision:                 PENDING EXTERNAL AUTHORITY
Authorized Scope:         PENDING EXTERNAL AUTHORITY
Conditions / Limitations: PENDING EXTERNAL AUTHORITY
Issued Timestamp (UTC):   PENDING EXTERNAL AUTHORITY
Effective Date:           PENDING EXTERNAL AUTHORITY
Expiration Date:          PENDING EXTERNAL AUTHORITY
Signature / Verification: PENDING EXTERNAL AUTHORITY
+---------------------------------------------------------------------------------------------------+
```

*(Note: In accordance with governance constraints, Antigravity has not instantiated an `ExternalGovernanceAuthorization` domain object, generated a token, or fabricated metadata for any of the above fields.)*

---

## 11. Conclusion & Hard Stop

Upon completion of this request package, the implementation workspace remains completely stationary:
* **No files staged or committed.**
* **No manifest mutations executed.**
* **No physical collection initiated.**
* **Awaiting formal external governance execution and subsequent Senior Lead direction.**

