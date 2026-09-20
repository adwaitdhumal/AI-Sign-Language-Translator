# Stage 4 M8-E: Dataset C Governance Resolution & Expansion Plan

**Document Version:** 1.1.0  
**Milestone:** Stage 4 M8-E — Dataset C Governance Resolution & Expansion Plan (Corrected)  
**Author:** Antigravity (Implementation Engineer)  
**Senior Reviewer:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Final Approver:** User  
**Date:** 2026-09-20  
**Status:** PLANNING ONLY — AWAITING SENIOR LEAD REVIEW (ZERO EXECUTION AUTHORIZED)  

---

## 1. Executive Summary

Milestone M8-E executes an authoritative, controlled governance resolution and technical expansion plan for continuous signing data (Dataset C). Following the completion and approval of Milestones M8-A through M8-D, the project has definitively established that:
- **Dataset C Admission Status:** `DATASET C ADMISSION NOT READY`
- **Milestone M9 Status:** `M9 NOT READY`

The objective of Milestone M8-E is **strictly planning and governance**. It answers four fundamental architectural questions required to transition Dataset C from its current pilot state toward production admission readiness:
1. **What policies must be frozen before production Dataset C collection and annotation?**
2. **What exact data must be collected to support the planned M9 continuous temporal evaluation design?**
3. **What exact annotation and QC workflows must be completed to replace pilot placeholders with validated semantic ground truth?**
4. **What objective conditions must be satisfied before Dataset C can eventually be admitted into production status?**

This milestone executes **zero data collection**, **zero annotation**, **zero manifest mutations**, **zero dataset admissions**, and **zero model training or benchmarking**. It establishes the formal roadmap and handoff boundaries for future controlled execution milestones.

---

## 2. Baseline

The authoritative Git baseline was verified prior to executing Milestone M8-E:

* **HEAD Commit SHA:** `268a9039f9afaa35ccde5e9564101a18fbe99801`
* **Exact Git Tag:** `stage4-m8-b`
* **Active Branch:** `master`
* **Working Tree State:** Clean with respect to M8 deliverables. Unrelated pre-existing Stage 3 and M5 working-tree files remain untouched and unstaged.
* **Staged Changes:** Exactly 0 files staged (`git diff --cached --name-status` is empty).

---

## 3. Current Dataset C State

Physical inspection of `data/dataset_c/` and the authoritative dataset manifest (`data/dataset_c/manifests/dataset_c_manifest.json`, SHA-256: `606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0`) confirms the exact current state:

### 3.1 Registry & Status
* **Total Registered Signers:** 1 (`C-S001`).
* **Total Registered Sessions:** 3 (`C-S001-SES01`, `C-S001-SES02`, `C-S001-SES03`).
* **Total Video Clips in Manifest:** 9 clips (3 clips per session).
* **Total Admitted Clips:** **0 clips** (100% remain `admission_status = "pending"` and `qc_status = "candidate"`).
* **Manifest Admission Status:** `PENDING_ADMISSION`.
* **Manifest QC State:** `PENDING_AUDIT`.
* **Manifest Collection Status:** `COLLECTION IN PROGRESS`.
* **Manifest Dataset Version:** `1.0.0-candidate`.
* **Capture Resolution:** $1280 \times 720$ (720p).
* **Nominal Frame Rate:** 30.0 fps.

### 3.2 Physical Storage & Artifact Audit
* **Raw Video Directory (`data/dataset_c/raw/C-S001/`):**
  - `SES01/`: 3 MP4 files (`CLIP001.mp4`, `CLIP002.mp4`, `CLIP003.mp4`), ~227 KB each (severely truncated capture; `CLIP002` and `CLIP003` have identical SHA-256 hashes).
  - `SES02/`: 3 MP4 files (`CLIP001.mp4`, `CLIP002.mp4`, `CLIP003.mp4`), 3.2 MB – 4.2 MB each (failed framing preflight; hand detection 0/5).
  - `SES03/`: 3 MP4 files (`CLIP001.mp4`, `CLIP002.mp4`, `CLIP003.mp4`), 1.9 MB – 2.4 MB each (valid continuous signing footage, 294 frames, ~9.8s duration).
* **Annotation Directory (`data/dataset_c/annotations/C-S001/`):**
  - `SES01/`: Directory absent (zero annotations).
  - `SES02/`: Directory absent (zero annotations).
  - `SES03/`: 6 verified files (3 Tier 4 sequence JSON records, 3 Tier 1 Parquet tables).
* **Semantic Status:** 100% of sign events in SES03 are labeled `[UNASSIGNED]`; all sequence targets are `[UNVERIFIED_PILOT_SEQUENCE]`.

---

## 4. Governance Classification

To eliminate ambiguity between immutable engineering standards, calibrating operational rules, and sampling guidelines, all system and dataset requirements are categorized below:

| Item | Current Classification | Evidence | Decision Needed | Proposed Resolution | Authority |
|---|---|---|---|---|---|
| **Video Container & Codec** | `FROZEN` | H.264 MP4 stream decodability verified across SES03 (M7 §4). | None. Standards fully validated. | Retain H.264 MP4 decodability requirement as mandatory gate. | Senior Lead / Approver |
| **Minimum Resolution** | `FROZEN` | $1280 \times 720$ (720p) verified across SES03 clips (M7 §4). | None. Minimum 720p is immutable baseline. | Retain $\ge 720$p minimum requirement. | Senior Lead / Approver |
| **Minimum Frame Rate** | `FROZEN` | 30.0 fps nominal verified on SES03 (M7 §4). | None. Minimum 30.0 fps is immutable baseline. | Retain $\ge 30.0$ fps minimum requirement. | Senior Lead / Approver |
| **Dropped Frame Rate Ceiling** | `FROZEN` | 0.0% dropped frames on SES03; $\le 1.0\%$ ceiling (M7 §4, §15.1). | None. Strict ceiling prevents velocity distortion. | Retain $\le 1.0\%$ dropped frames and 0 occurrences of $>2$ consecutive drops. | Senior Lead / Approver |
| **Tracking Quality Threshold** | `FROZEN` | 100.0% high confidence ($\ge 0.80$) on SES03 active frames (M7 §6). | None. Quality ceiling verified. | Retain MediaPipe tracking confidence $\ge 0.80$ on $\ge 95\%$ of active frames. | Senior Lead / Approver |
| **Frame Accounting Integrity** | `FROZEN` | 294 contiguous frames verified on SES03 (M6 §5.1, M7 §9). | None. Complete accounting verified. | Retain 100% contiguous frame accounting from frame 0 to $N-1$ without gaps/overlaps. | Senior Lead / Approver |
| **Structural Annotation Topology** | `FROZEN` | Verified non-overlapping holds and flush transitions (M8-A, M8-B). | None. Structural schema validated. | Retain Tier 1–4 relational topology and validation contracts (no unvalidated duration thresholds). | Senior Lead / Approver |
| **Canonical Transition Typing** | `FROZEN` | Tested in M8-B; single canonical enum member enforced (M6 §5.3). | None. Composite slashes rejected by invariant. | Retain single canonical `TransitionType` enum; composite strings prohibited. | Senior Lead / Approver |
| **Repeated Sign Invariant** | `FROZEN` | Tested on `CLIP002`; distinct events separated by pulse (M6 §5.5). | None. Architectural invariant verified. | Retain: repeated physical sign $\to$ distinct sign events separated by `REPEATED_SIGN_PULSE`. | Senior Lead / Approver |
| **Signer D Sequestration** | `FROZEN` | Sealed in cold storage across M1–M8 (M1, M6 §7.3, M7 §14). | None. Architectural invariant verified. | Retain permanent deterministic domain-level Signer D sequestration invariant. | Senior Lead / Approver |
| **Admission Safety Separation** | `FROZEN` | Hardcoded `manifest_mutation_authorized = False` (M8-A, M8-B). | Operational tooling design for future authorized milestone. | Retain invariant in QC evaluator; develop isolated admission tool when authorized. | Senior Lead / Approver |
| **Semantic Ground-Truth Gate** | `FROZEN` | Required by M6 §4.1, M7 §9; currently 100% `[UNASSIGNED]`. | Annotation protocol to replace placeholders with validated letters/words. | Mandatory admission requirement: $K=24$ alphabet letter labels and verified words. | Senior Lead / Approver |
| **Lead-In/Lead-Out Rest Buffer** | `PROVISIONAL — POLICY DECISION REQUIRED` | Natural signing yields 333–766 ms buffers; violates 1.0s rule (M8-B §15). | Formal policy decision: whether to relax 1.0s rule or enforce studio pauses. | Candidate policy options under review (e.g., tiered kinematic buffer); current provisional 1.0s rule remains unresolved pending Senior Lead authorization. | Senior Lead / Approver |
| **Inter-Annotator tIoU Reference** | `PROVISIONAL — POLICY DECISION REQUIRED` | Mean $\text{tIoU} = 0.9701$ on SES03 vs 0.80 reference (M8-B §13). | Formal policy decision: whether to freeze $\text{tIoU} \ge 0.80$ as production gate. | Retain $\text{tIoU} \ge 0.80$ as candidate production gate; freeze after multi-signer pilot. | Senior Lead / Approver |
| **Inter-Annotator Kappa Reference**| `PROVISIONAL — POLICY DECISION REQUIRED` | Mean $\kappa = 0.9795$ on SES03 vs 0.90 reference (M8-B §14). | Formal policy decision: whether to freeze $\kappa \ge 0.90$ as production gate. | Retain structural 3-state $\kappa \ge 0.90$ as candidate gate; multi-class semantic Kappa is PROPOSED / UNVALIDATED. | Senior Lead / Approver |
| **1080p @ 60fps Target** | `PROPOSED / UNVALIDATED` | Current dataset is 720p @ 30fps (M6 §3.1, M7 §4). | Planning target; hardware feasibility and tracking stability at 60fps. | Retain as target specification; 720p @ 30fps remains acceptable minimum. | Senior Lead / Approver |
| **8-Signer Cohort Target** | `PROPOSED / UNVALIDATED` | Current dataset has 1 signer (`C-S001`) (M6 §3.2, M7 §5.1). | Planning target for M9 cross-signer evaluation design. | Retain $\ge 8$ signers as M9 evaluation design target; not a frozen admission gate for single clips. | Senior Lead / Approver |
| **3 Independent Sessions Target**| `PROPOSED / UNVALIDATED` | Current dataset has 1 valid session (`SES03`) (M6 §3.2, M7 §6.1). | Planning target for session variance. | Retain $\ge 3$ sessions (>24h separation, camera remounted) as M9 planning target. | Senior Lead / Approver |
| **11-Category Repertoire Target** | `PROPOSED / UNVALIDATED` | Current dataset covers 3 categories (M6 §4.1, M7 §7.1). | Planning roadmap for linguistic diversity. | Retain 11 structured categories as collection planning target. | Senior Lead / Approver |
| **Kinematic Boundary Snapping** | `PROPOSED / UNVALIDATED` | Velocity overlay proposed in M7 §11.1; manual kinematic inspection in M8-B. | Tooling support for automated velocity peak detection. | Retain as optional annotation assistant; human audit remains ground truth authority. | Senior Lead / Approver |

---

## 5. Provisional Policy Resolution Analysis

The empirical observations gathered during the Milestone M8-B pilot provide the foundation for evaluating policy options. **No policy is adopted or enacted in this milestone; all provisional rules remain unresolved pending explicit Senior Lead authorization.**

### 5.1 Lead-In / Lead-Out Rest Buffer Policy

#### Current Provisional Rule
Minimum $1.0\text{ second}$ ($1000\text{ ms}$) of stationary resting posture in lap or neutral space prior to active signing movement onset, and $1.0\text{ second}$ after active signing release (M7 §8.2, §15.1).

#### Observed Pilot Range (M8-B Calibration)
Measurements across the three SES03 continuous signing clips showed:
* **CLIP001:** Lead-in rest = $500.0\text{ ms}$ ($700.0\text{ ms}$ to sign hold onset); Lead-out rest = $766.7\text{ ms}$ ($1166.7\text{ ms}$ from sign hold release).
* **CLIP002:** Lead-in rest = $366.7\text{ ms}$ ($500.0\text{ ms}$ to sign hold onset); Lead-out rest = $633.3\text{ ms}$ ($1000.0\text{ ms}$ from sign hold release).
* **CLIP003:** Lead-in rest = $500.0\text{ ms}$ ($666.7\text{ ms}$ to sign hold onset); Lead-out rest = $333.3\text{ ms}$ ($700.0\text{ ms}$ from sign hold release).

#### Operational Implication
In natural continuous signing, fluent signers transition fluidly from rest into neutral signing space. Requiring a full $1.0\text{ second}$ of strictly stationary rest before the start of the entry transition causes $100\%$ of natural takes to fail admission or forces signers into artificial, robotic hesitations that alter articulatory rhythms and coarticulation dynamics. Conversely, clips with zero rest buffer risk edge clipping where the initial sign onset is truncated by recording activation.

#### Candidate Policy Options (Decision Pending)
* **Option A (Strict Studio Rest):** Enforce strict $1000\text{ ms}$ stationary rest. Operators must enforce a physical countdown before and after signing.
  - *Advantage:* Maximum temporal isolation from camera start/stop artifacts.
  - *Disadvantage:* Highly unnatural signing cadence; high clip discard rate during collection.
* **Option B (Tiered Kinematic Rest Buffer — Candidate Policy Option / Decision Pending):** Calibrate the requirement based on total non-signing articulatory margin:
  - Lead-in buffer: Minimum $300\text{ ms}$ stationary rest + minimum $150\text{ ms}$ `ENTRY_FROM_REST` transition (total margin $\ge 450\text{ ms}$ to initial sign hold onset).
  - Lead-out buffer: Minimum $150\text{ ms}$ `EXIT_TO_REST` transition + minimum $300\text{ ms}$ stationary rest (total margin $\ge 450\text{ ms}$ from final sign hold release).
  - *Classification:* **`PROPOSED / UNVALIDATED (CANDIDATE OPTION — DECISION PENDING)`**. These values are candidate planning parameters only; they are NOT adopted project policy.
* **Option C (Frame-Count Based Threshold — Candidate Policy Option / Decision Pending):** Minimum 15 frames at 30 fps / 30 frames at 60 fps ($500\text{ ms}$ nominal) of combined rest and transition.

#### Evidence Required to Select Policy
Evaluation of sliding-window initialization artifacts on the initial 12 frames of continuous video across expanded pilot data.

#### Governance Status
**`PROVISIONAL — POLICY DECISION REQUIRED (DECISION PENDING)`**. The current provisional 1.0-second rule remains unresolved pending Senior Lead authorization; no policy has been adopted.

---

### 5.2 Inter-Annotator Boundary Agreement (tIoU)

#### Observed Pilot Result
Dual-pass independent audit across SES03 sign events achieved:
* CLIP001: $\text{tIoU} = 0.9636$
* CLIP002: $\text{tIoU} = 0.9737$
* CLIP003: $\text{tIoU} = 0.9730$
* **Mean Pilot tIoU:** $0.9701$

#### Current Reference Threshold
$\text{tIoU} \ge 0.80$ (`PROVISIONAL_UNDER_REVIEW`).

#### Operational Usability
The reference threshold of $0.80$ is operationally usable as an empirical reference comparison. It accommodates realistic human annotator boundary variation ($\pm 1$ to $\pm 2$ frames) while catching gross segmentation errors or missed signs. Skilled annotators adhering to kinematic inflection guidelines comfortably exceed this threshold on clean video.

#### Additional Evidence Required
Measurement across a broader multi-signer dataset containing varied signing speeds and shorter hold durations, where single-frame boundary shifts have a larger proportional impact on IoU.

#### Governance Status
**`PROVISIONAL — POLICY DECISION REQUIRED (DECISION PENDING)`**. Retained as an empirical reference comparison; Senior Lead has not formally adopted it as a frozen production gate.

---

### 5.3 Inter-Annotator Frame-State Agreement (Cohen's Kappa $\kappa$)

#### Observed Pilot Result
Dual-pass independent audit across SES03 3-state frame accounting (`REST`, `SIGN`, `TRANSITION`) achieved:
* CLIP001: $\kappa = 0.9735$
* CLIP002: $\kappa = 0.9824$
* CLIP003: $\kappa = 0.9826$
* **Mean Pilot Kappa:** $0.9795$

#### Current Reference Threshold
$\kappa \ge 0.90$ (`PROVISIONAL_UNDER_REVIEW`).

#### Operational Usability
For structural 3-state frame accounting, $\kappa \ge 0.90$ is completely attainable on clean video footage with clear kinematic trajectories.

#### Additional Evidence Required & Semantic Planning Metric
1. **Structural Kappa ($\kappa \ge 0.90$):** Retained as `PROVISIONAL_UNDER_REVIEW` pending formal Senior Lead decision.
2. **Multi-Class Semantic Kappa ($\kappa_{\text{semantic}} \ge 0.85$ candidate):** Explicitly classified as **`PROPOSED / UNVALIDATED`**. This is a candidate planning reference value only, NOT a frozen requirement and NOT a production admission gate. Semantic confusion across $K=24$ alphabet classes must be calibrated empirically during future semantic annotation pilots, and Senior Lead authorization is mandatory before any such threshold is considered for adoption.

#### Governance Status
**`PROVISIONAL — POLICY DECISION REQUIRED (DECISION PENDING)`**.

---

## 6. Dataset Expansion Plan

This expansion plan defines the physical data collection requirements based on M6 and M7 planning specifications. **No data is collected during Milestone M8-E.**

> [!IMPORTANT]
> **Governance Notice:** All collection targets in this plan—including the $\ge 8$ signer cohort, $\ge 3$ sessions per signer, 11 repertoire categories, 1080p @ 60fps, specific clip counts, speed bands, and pause durations—are **planning targets** originating from M6/M7 design documents. They are explicitly classified as **`PROPOSED / UNVALIDATED`** and are **NOT automatically frozen admission requirements**.

### 6.1 Signer Cohort Planning Target (Proposed M9 Design Target)
* **Current Physical Signers:** 1 (`C-S001`).
* **Proposed Target Cohort:** Minimum 8 distinct human signers (`C-S001` through `C-S008`), excluding Signer D.
* **Fluency Distribution (Planning Target):**
  - Native / Deaf Fluent Signers: Minimum 3 signers (high tempo, fluid coarticulation, natural kinematic pulses).
  - Fluent L2 Signers (Interpreters / Instructors): Minimum 3 signers (standardized articulatory trajectories).
  - L2 Beginners / Learners: Minimum 2 signers (deliberate signing, extended holds, micro-pauses).
* **Handedness Representation (Planning Target):** Minimum 2 left-hand dominant signers; 6 right-hand dominant signers.
* **Demographic Diversity:** Varied hand morphology, finger-to-palm aspect ratios, skin tones, and minor visual attributes (rings, wristbands).
* **Governance Status:** **`PROPOSED / UNVALIDATED M9 DESIGN TARGET`**. This target is required to support the planned signer-held-out evaluation design; it is not an existing frozen admission gate for individual clips.

### 6.2 Session Structure & Independence Planning Target
* **Sessions per Signer (Planning Target):** Minimum 3 distinct recording sessions (`SES01`, `SES02`, `SES03`) per signer.
* **Temporal Separation (Planning Target):** Sessions separated by $>24\text{ hours}$.
* **Physical Independence (Planning Target):** Between sessions, optical re-setup (camera remounted/repositioned, lighting recalibrated, distinct clothing).
* **Governance Status:** **`PROPOSED / UNVALIDATED PROTOCOL`**.

### 6.3 Content Repertoire Matrix (Planning Targets)
The 11 structured recording categories defined in M7 §7.1 represent the collection planning roadmap:

| Category Index | Category Name | Description & Objectives | Target Count per Signer (Planning Target) | Current Coverage (C-S001) | Additional Collection Needed (C-S001) | Additional Needed (7 New Signers) |
|---|---|---|---|---|---|---|
| **C1** | **Isolated Static Calibration** | Single letters held 2–3s; baseline hand geometry reference. | 24 letters $\times$ 2 takes = 48 clips | 0 clips | 48 clips | $7 \times 48 = 336$ clips |
| **C2** | **Continuous Multi-Letter Words** | Standard words (2–6+ letters) signed fluidly (e.g., `CAT`, `WATER`). | 50 words $\times$ 2 takes = 100 clips | 1 clip (`SES03-CLIP001`) | 99 clips | $7 \times 100 = 700$ clips |
| **C3** | **Repeated Sign Sequences** | Adjacent identical letters (`LL`, `EE`, `PP`, `SS`, `OO`). Pulse validation. | 15 words $\times$ 3 takes = 45 clips | 1 clip (`SES03-CLIP002`) | 44 clips | $7 \times 45 = 315$ clips |
| **C4** | **Contrasting Inter-Sign Transitions**| Targeted contrasting pairs (fist-to-open, compact, rotations). | 20 pairs $\times$ 2 takes = 40 clips | 0 clips | 40 clips | $7 \times 40 = 280$ clips |
| **C5** | **Variable Speed Tiers** | Slow ($1\text{--}2\text{ s/s}$), Normal ($2\text{--}4\text{ s/s}$), Fast ($>4\text{ s/s}$). | 10 words $\times$ 3 speeds $\times$ 2 = 60 clips | 1 clip (`SES03-CLIP003`) | 59 clips | $7 \times 60 = 420$ clips |
| **C6** | **Variable Pause Durations** | Micro-pauses ($50\text{--}150\text{ ms}$), lexical pauses ($300\text{--}800\text{ ms}$). | 15 sequences $\times$ 2 takes = 30 clips | 0 clips | 30 clips | $7 \times 30 = 210$ clips |
| **C7** | **Resting Posture Ingress/Egress** | Hands in lap $\to$ neutral space $\to$ lap. Idle/false activation tests. | 20 sequences $\times$ 2 takes = 40 clips | 0 clips | 40 clips | $7 \times 40 = 280$ clips |
| **C8** | **Hand Loss & Occlusion** | Intentional frame drops, face occlusions, hand rotations. | 15 sequences $\times$ 2 takes = 30 clips | 0 clips | 30 clips | $7 \times 30 = 210$ clips |
| **C9** | **Visually Confusable Subsets** | High-confusion sets (`{A,E,S,M,N,T}`, `{K,V,U,R}`, `{G,H}`, `{D,1}`). | 20 sequences $\times$ 2 takes = 40 clips | 0 clips | 40 clips | $7 \times 40 = 280$ clips |
| **C10** | **Alphanumeric Sequences** | Numbers 1–10 and mixed alphanumeric strings. | 15 sequences $\times$ 2 takes = 30 clips | 0 clips | 30 clips | $7 \times 30 = 210$ clips |
| **C11** | **Conversational Sign Phrases** | Common fingerspelled phrases (`HOW ARE YOU`, `THANK YOU`). | 10 phrases $\times$ 2 takes = 20 clips | 0 clips | 20 clips | $7 \times 20 = 140$ clips |
| **TOTALS** | **11 Categories** | **Comprehensive articulatory coverage** | **483 clips per signer** | **3 clips** | **480 clips** | **3,381 clips** |

*Note: The target of 483 clips per signer represents the complete theoretical M7 planning specification. All clip counts, speed tiers, and pause durations above are PROPOSED / UNVALIDATED planning targets subject to recruitment and collection feasibility.*

### 6.4 Repeated-Sign Capture & Annotation Protocol
In strict compliance with M7 §10:
1. **Physical Reality vs System Artifact:**
   $$\text{One continuous physical hold} \neq \text{Genuine repeated articulation}$$
2. **Kinematic Pulse Requirement:** When a signer articulates identical adjacent letters (e.g. `'L'` $\to$ `'L'` in `'HELLO'`), the signer executes a physical bounce, lateral shift, or momentary velocity dip.
3. **Multi-Entity Representation:** Genuine repeated articulations must be annotated as two discrete Tier 2 sign events separated by a canonical Tier 3 `REPEATED_SIGN_PULSE` transition:
   $$[\text{Sign Event } L_1] \longrightarrow [\text{Transition: } \text{REPEATED\_SIGN\_PULSE}] \longrightarrow [\text{Sign Event } L_2]$$
4. **Segmenter State Machine Invariant:** A single continuous hold spanning multiple frames produces consecutive sliding-window predictions that are consolidated by the M5 `SignSegmenter` hysteresis into a single `DecodedSign`. It is never annotated or emitted as two signs.

### 6.5 Transition Trajectory Coverage
Dataset C collection must systematically sample five canonical transition types:
1. `ENTRY_FROM_REST`: Ingress from lap/neutral rest into articulatory space.
2. `INTER_SIGN`: Fluid coarticulated movement connecting two distinct letter handshapes.
3. `REPEATED_SIGN_PULSE`: Kinematic re-articulation dip/bounce connecting identical letters.
4. `EXIT_TO_REST`: Egress from final sign release returning to lap/neutral rest.
5. `COGNITIVE_PAUSE`: Stationary hand held in neutral signing space during thinking/hesitation.

### 6.6 Systematic Kinematic Variations (Planning Targets)
Recording scripts must incorporate controlled variations:
- **Speed Variation:** Deliberate slow ($1\text{--}2\text{ signs/s}$), conversational normal ($2\text{--}4\text{ signs/s}$), and rapid ($>4\text{ signs/s}$) takes of identical words (`PROPOSED / UNVALIDATED` speed tiers).
- **Micro-Pauses:** Intra-word pauses ($50\text{--}150\text{ ms}$) reflecting natural cognitive pacing (`PROPOSED / UNVALIDATED` timing ranges).
- **Occlusions:** Intentional hand-over-hand, hand-to-face, and out-of-frame boundary crossings.
- **Confusable Sets:** Systematically contrasting pairs (e.g. `M` vs `N`, `K` vs `V`, `E` vs `S`).

---

## 7. Semantic Annotation Plan

A primary blocker identified in M8-C and M8-D is that 100% of physical sign event annotations remain non-semantic (`label = "[UNASSIGNED]"`), and sequence targets remain unverified (`lexical_target = "[UNVERIFIED_PILOT_SEQUENCE]"`). 

This plan defines the workflow to replace placeholders with validated linguistic ground truth. **No annotations are created or modified during Milestone M8-E.**

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              Semantic Annotation Workflow                                   │
│                                                                                             │
│   Raw Continuous Video + Extracted MediaPipe Landmarks + Recording Prompt Card Metadata     │
│                                            │                                                │
│                                            ▼                                                │
│   [Pass 1: Primary Semantic Annotation]                                                     │
│   - Identify physical hold boundaries (onset, offset) from kinematic inflection points     │
│   - Map handshape to target ASL alphabet class (A-Y, K=24)                                  │
│   - Classify transition trajectories (ENTRY, INTER_SIGN, PULSE, EXIT, PAUSE)                │
│   - Assign Tier 4 lexical target matching prompt word                                       │
│                                            │                                                │
│                                            ▼                                                │
│   [Pass 2: Independent Linguistic Audit]                                                    │
│   - Independent reviewer verifies boundary precision (tolerance <= +-50ms / +-3 frames)     │
│   - Validates phonological correctness of sign label against ASL standards                  │
│   - Verifies repeated-sign pulse presence on double letters                                 │
│   - Computes inter-annotator agreement (tIoU and multi-class Kappa)                         │
│                                            │                                                │
│                                            ▼                                                │
│   [Consensus Review & Arbitration]                                                          │
│   - Delta <= tolerance -> automated boundary consensus averaging                            │
│   - Delta > tolerance or label disagreement -> joint arbitration                            │
│   - Unresolvable disagreement -> tag QUARANTINED_UNRESOLVED                                 │
│                                            │                                                │
│                                            ▼                                                │
│   [Tamper-Evident Provenance & Parquet Generation]                                          │
│   - Generate Tier 1 frame accounting table (Parquet)                                        │
│   - Record complete audit trail in AnnotationProvenance.revisions                           │
│   - Write Tier 4 sequence JSON with Git commit SHA and source video SHA-256                 │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 7.1 Tier 1 Frame Labels (Frame Accounting)
* **Frame States:** Every individual frame is classified into exactly one state:
  - `REST`: Hand in resting posture, lap, or stationary outside signing space.
  - `SIGN`: Hand actively executing a validated ASL letter hold (labeled with letter `A` through `Y`).
  - `TRANSITION`: Hand in dynamic kinematic transit between signs or rest states.
  - `NO_HAND`: Optical tracking lost or hand outside camera frame (`hand_detected = False`).
* **Frame Invariant:** 100% of frames ($0$ to $N-1$) must be accounted for with zero gaps or overlaps.

### 7.2 Tier 2 Sign-Event Labels (Discrete Articulatory Holds)
* **Alphabet Scope:** Validated ASL manual alphabet letters ($K=24$ static alphabet classes, excluding dynamic letters `'J'` and `'Z'` in accordance with Stage 3/M4 domain boundaries).
* **Entity Attributes:** `sign_id`, `label` (e.g. `"H"`), `start_frame`, `end_frame`, `start_timestamp_ms`, `end_timestamp_ms`, `hold_duration_ms`, `annotation_source = "DUAL_PASS_AUDITED"`, `qc_status = "VERIFIED_CONSENSUS"`.
* **Hold Interval Topology:** Physical sign events represent stable articulatory holds with non-overlapping boundaries, strictly increasing timestamps, and flush alignment with adjacent transitions (conforming to M8-B/M8-C validated schema). (Note: any proposed minimum hold duration parameter is PROPOSED / UNVALIDATED and not a frozen admission gate).

### 7.3 Tier 3 Transition Labels (Kinematic Trajectories)
* **Canonical Typing:** Exactly one `TransitionType` enum member (`ENTRY_FROM_REST`, `INTER_SIGN`, `REPEATED_SIGN_PULSE`, `EXIT_TO_REST`, `COGNITIVE_PAUSE`).
* **Relational Pointers:** Explicit `preceding_sign_id` / `preceding_label` and `succeeding_sign_id` / `succeeding_label` linking the surrounding Tier 2 sign events.
* **Boundary Alignment:** Transition start and end frames must align flush with preceding sign release and succeeding sign onset without gaps or overlapping frames.

### 7.4 Tier 4 Sequence Targets (Lexical Target Records)
* **Sequence Alignment:** `ordered_sign_ids` (tuple of sign IDs) and `ordered_sign_labels` (tuple of uppercase letter strings).
* **Lexical Ground Truth:** `lexical_target` matching the verified English word or fingerspelled sequence prompt (e.g. `"HELLO"`), replacing `"[UNVERIFIED_PILOT_SEQUENCE]"`.
* **Integrity Fields:** `total_frames`, `total_duration_ms`, `nominal_fps`, `video_sha256`, and full `AnnotationProvenance`.

### 7.5 Dual-Pass Review & Consensus Arbitration
1. **Pass 1 (Primary Labeling):** Primary annotator creates onset, offset, transition, and semantic letter labels using synchronized video, landmark trajectories, and prompt card metadata.
2. **Pass 2 (Independent Audit):** Independent senior linguistics reviewer inspects all boundaries, verifies sign labels against ASL fingerspelling standards, and checks boundary placement.
3. **Disagreement Tolerance:** Boundary delta tolerance is $\le \pm 3\text{ frames}$ ($\le \pm 50\text{ ms}$ at 60 fps, $\le \pm 100\text{ ms}$ at 30 fps).
4. **Arbitration Protocol:** Discrepancies exceeding tolerance or any sign label mismatch undergo joint arbitration. If consensus cannot be achieved, the clip is marked `QUARANTINED_UNRESOLVED` and excluded from model partitions.

### 7.6 Provenance and Revision Tracking
Every annotation artifact must include complete provenance tracking:
- `schema_version`: `"1.1.0"`
- `git_commit_sha`: Baseline commit SHA under which annotations were finalized.
- `source_clip_sha256`: Cryptographic SHA-256 of the raw video file.
- `primary_annotator_id` and `audit_pass_stage` (`PASS_2_AUDITED`).
- `revisions`: Immutable audit array capturing every boundary shift, label change, timestamp, and rationale string.

---

## 8. SES01 / SES02 Disposition Proposal (Proposal Only)

Sessions `SES01` and `SES02` cannot contribute valid data to production Dataset C. This section details the formal disposition proposal. **In accordance with M8-E rules, the dataset manifest remains unmutated; final manifest mutation requires explicit Senior Lead authorization.**

### 8.1 Session `SES01` Disposition Proposal
* **Physical Evidence:**
  - Raw video files under `data/dataset_c/raw/C-S001/SES01/` are severely truncated (~227 KB each, spanning ~147 frames of degraded stream).
  - `C-S001-SES01-CLIP002.mp4` and `CLIP003.mp4` share identical cryptographic SHA-256 hashes (`65eac3330feea5f5ade599015cdb834582321094e38b5579180a9f3656a86dc0`), confirming capture ingestion failure and duplicated files.
  - Zero annotations exist (`data/dataset_c/annotations/C-S001/SES01/` is absent).
* **Proposed Manifest Status:** Transition `admission_status` from `"pending"` to `"quarantined"` (or `"rejected"`).
* **Rationale:** Non-recoverable capture data corruption and duplicated raw video files.
* **Authorization Required:** Explicit authorization from Senior Architecture / QA / Governance Lead.
* **Effect on Dataset C Admission:** Formally removes SES01 from the active candidate pool, resolving a blocking ambiguity in the dataset manifest.

### 8.2 Session `SES02` Disposition Proposal
* **Physical Evidence:**
  - Video files exist (~3.2 MB – 4.2 MB), but optical framing diagnostic preflight failed hand detection (0/5 hands detected).
  - Capture safety guards correctly blocked the session; recording was aborted before valid continuous signing was captured.
  - Zero annotations exist (`data/dataset_c/annotations/C-S001/SES02/` is absent).
* **Proposed Manifest Status:** Transition `admission_status` from `"pending"` to `"rejected"` (or `"quarantined"`).
* **Rationale:** Aborted recording session resulting from failed optical framing preflight; contains no valid signing content.
* **Authorization Required:** Explicit authorization from Senior Architecture / QA / Governance Lead.
* **Effect on Dataset C Admission:** Formally removes SES02 from the active candidate pool, preventing invalid null-capture data from contaminating the admission registry.

### 8.3 Manifest Safety Invariant
The manifest currently retains `admission_status = "pending"` for all 9 clips. Mutation to `"quarantined"` or `"rejected"` will be performed strictly through an authorized, auditable script during a subsequent operational milestone following formal approval.

---

## 9. Leakage-Safe Evaluation Design

The continuous temporal evaluation architecture strictly enforces the hierarchical partitioning rule established in M6 §13 and M7 §13:

$$\mathbf{SIGNER} \longrightarrow \mathbf{SESSION} \longrightarrow \mathbf{CLIP} \longrightarrow \mathbf{WINDOW}$$

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Hierarchical Partitioning Policy                                │
│                                                                                             │
│      Signer Cohort (Proposed 8-Signer Allocation for M9 Evaluation Design)                  │
│      ├── Training Signers:     {C-S001, C-S002, C-S003, C-S004, C-S005}  (~62.5% cohort)     │
│      ├── Validation Signer:    {C-S006}                                  (~12.5% cohort)     │
│      ├── Held-Out Test Signers:{C-S007, C-S008}                          (~25.0% cohort)     │
│      └── PERMANENTLY SEALED:   {Signer D} (Deterministic Domain-Level Sequestration)        │
│                                                                                             │
│      Within Training Signers: Partitioned strictly by SESSION -> CLIP -> WINDOW             │
│      Zero overlapping sliding windows may EVER cross split boundaries                       │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 9.1 Partition Allocation Rules
1. **Signer-Held-Out Primary Gate:**
   $$\text{Signers}_{\text{Train}} \cap \text{Signers}_{\text{Val}} \cap \text{Signers}_{\text{Test}} = \emptyset$$
   Under no circumstances shall windows or clips from the same human signer appear in both training and test partitions.
2. **Session-Level Isolation (Within Signer):**
   Within the training partition, cross-validation folds must split on session boundaries to prevent ambient/session leakage.
3. **Clip-Level Windowing Isolation:**
   Sliding windows ($W=12$, stride $S=1$) share $W-1$ ($91.7\%$) identical frames with adjacent windows. Window extraction must occur strictly **after** clip-level partitioning. Random window or frame splitting is strictly prohibited.
4. **Scaler & Normalizer Isolation:**
   Spatial and geometric feature normalizers must be fit strictly on the Training partition. Applying normalizers fitted on the full dataset is strictly prohibited.
5. **Hyperparameter Isolation:**
   Hysteresis enter/exit thresholds and segmentation parameters must be tuned exclusively on the Validation partition. The Held-Out Test partition must be evaluated exactly once.

### 9.2 Statistical Feasibility & Cohort Limitation
* **Current Limitation:** The physical dataset contains only 1 human signer (`C-S001`). With $N_{\text{signer}} = 1$, the signer-held-out constraint cannot be satisfied. Training and testing on `C-S001` would violate the core scientific integrity of the project, measuring signer-memorization rather than ASL recognition.
* **Minimum Statistical Requirement:** To construct non-trivial Train, Validation, and Held-Out Test partitions, a minimum of 3 signers is mathematically required (1 Train, 1 Val, 1 Test). To achieve statistically meaningful evaluation across fluency tiers and hand morphologies, the proposed M9 design target of $\ge 8$ signers must be recruited and admitted.

### 9.3 Protected Data Sequestration
* **Signer D:** The **deterministic domain-level Signer D sequestration invariant** remains permanently enforced. Signer D is never loaded, inspected, partitioned, or used for model training or validation.
* **Sealed Test Set:** The sealed test set from Stage 3 remains permanently locked in cold storage.

---

## 10. Dataset Admission Checklist

Before Dataset C can transition from `PENDING_ADMISSION` to `ADMITTED`, every item on this checklist must be demonstrably verified:

### 10.1 Frozen Requirements Checklist
- [ ] **Container & Codec:** All raw video files are valid, decodable H.264 MP4 streams with zero container corruption.
- [ ] **Resolution Baseline:** All clips meet minimum $\ge 720$p ($1280 \times 720$) pixel dimensions.
- [ ] **Frame Rate Baseline:** All clips meet minimum $\ge 30.0$ fps nominal frame rate.
- [ ] **Dropped Frame Rate:** Total dropped frames $\le 1.0\%$; zero instances of $>2$ consecutive dropped frames.
- [ ] **Tracking Quality:** MediaPipe landmark tracking confidence $\ge 0.80$ on $\ge 95\%$ of active signing frames.
- [ ] **Tier 1 Frame Accounting:** 100% of video frames ($0$ to $N-1$) classified (`REST`, `SIGN`, `TRANSITION`, `NO_HAND`) with zero gaps or overlaps.
- [ ] **Tier 2 Hold Topology:** Sign hold intervals non-overlapping, strictly increasing timestamps, flush with transitions, with verified consensus bounds (conforming to M8-B/M8-C validated schema).
- [ ] **Tier 3 Canonical Transitions:** Exactly one canonical `TransitionType` enum member per transition; zero composite slashes.
- [ ] **Repeated Sign Invariant:** Adjacent identical signs represented as separate Tier 2 events separated by `REPEATED_SIGN_PULSE`.
- [ ] **Semantic Ground Truth:** 100% of Tier 2 sign events assigned valid ASL letter labels ($K=24$); 100% of Tier 4 sequence targets assigned verified lexical strings. Zero `[UNASSIGNED]` or `[UNVERIFIED_PILOT_SEQUENCE]` placeholders remaining.
- [ ] **Admission Safety:** Manifest mutation decoupled from QC coordinator; `manifest_mutation_authorized = False` invariant preserved.
- [ ] **Signer D Sequestration:** Deterministic domain-level Signer D sequestration invariant verified intact; zero access.

### 10.2 Provisional Policy Checklist (Senior Lead Resolution Required)
- [ ] **Rest Buffer Policy:** Formal Senior Lead policy decision enacted (candidate options under review; e.g. tiered kinematic rest buffer); all admitted clips comply with adopted rule.
- [ ] **tIoU Gate:** Formal Senior Lead decision enacted on boundary agreement threshold (e.g. frozen at $\text{tIoU} \ge 0.80$); all admitted clips verified.
- [ ] **Kappa Gate:** Formal Senior Lead decision enacted on frame-state agreement threshold (e.g. frozen at $\kappa \ge 0.90$); all admitted clips verified.

### 10.3 Session Disposition Checklist
- [ ] **SES01 Disposition:** Formal Senior Lead authorization to transition SES01 to `quarantined` or `rejected` in manifest.
- [ ] **SES02 Disposition:** Formal Senior Lead authorization to transition SES02 to `rejected` or `quarantined` in manifest.

### 10.4 Proposed M9 Design Prerequisites Checklist (Planning Targets — Proposed / Unvalidated)
*(These items are proposed planning targets for the M9 evaluation design, not frozen admission gates for individual clips).*
- [ ] **Signer Cohort Scale Target:** Physical recordings collected and verified from minimum 8 distinct human signers.
- [ ] **Session Independence Target:** Minimum 3 independent sessions per signer with $>24\text{ hours}$ separation and physical re-framing.
- [ ] **Repertoire Completeness Target:** Repertoire matrix populated across prioritized continuous signing categories.
- [ ] **Leakage-Safe Partitioning Target:** Train / Val / Test partitions populated conforming to $\mathbf{SIGNER} \to \mathbf{SESSION} \to \mathbf{CLIP} \to \mathbf{WINDOW}$.

### 10.5 Dataset Evidence & Audit Trail
- [ ] **Parquet Tables:** All Tier 1 frame tables generated and verified on disk.
- [ ] **Sequence JSON Records:** All Tier 4 sequence records generated and verified on disk.
- [ ] **Cryptographic Verification:** SHA-256 hashes of all raw video files, landmark tables, and annotation files match manifest entries exactly.
- [ ] **Non-Destructive Audit:** QC tool reports `RECOMMENDATION = ADMIT` across all admitted clips with zero warnings.

---

## 11. Milestone M9 Prerequisites

Milestone 9 (M9: Continuous Signing Temporal Model Benchmarking) remains **strictly blocked** until the following conditions are met:
1. **Dataset C Admitted:** Dataset C manifest transitions to `admission_status = "ADMITTED"` and `qc_state = "ADMITTED"`.
2. **Semantic Labels Validated:** Training, validation, and test partitions contain verified ASL alphabet classes ($K=24$) and valid lexical sequences.
3. **Signer Cohort Partitioned:** At least 3 signers (and ideally $\ge 8$ signers) partitioned into independent Train, Val, and Held-Out Test sets.
4. **Harness Guard Satisfied:** `backend/scripts/run_m8_continuous_benchmark.py` fails closed unless `qc_state == "ADMITTED"`; this guard must be satisfied legitimately through formal admission.

---

## 12. Proposed Next Milestone

At the conclusion of Milestone M8-E, the implementation engineer determines the recommended next controlled milestone:

### Recommended Next Milestone:
```text
Milestone M8-F — Dataset C Collection Protocol & Annotation Tooling
```

### Proposed Scope of M8-F:
1. **Senior Lead Policy Adoption:** Enact formal decisions on the three provisional policies (Rest Buffer, tIoU, Kappa).
2. **SES01/SES02 Manifest Disposition Tool:** Implement a controlled, auditable CLI tool to transition SES01 and SES02 to `quarantined`/`rejected` status with cryptographic audit logging.
3. **Semantic Annotation Tooling & Protocols:** Implement or configure the annotation workflow tooling required to support dual-pass semantic labeling ($K=24$) and automated agreement calculation.
4. **Controlled Multi-Signer Pilot Collection:** Execute an initial expanded recording session with human signers under the calibrated rest-buffer protocol.

**CRITICAL INVARIANT:** Milestone M8-F shall **NOT** be commenced during M8-E. M8-E terminates with this planning report.

---

## 13. Protected Operations Certification

The implementation engineer explicitly verifies and certifies that:
* **Signer D:** **NOT ACCESSED / PERMANENTLY SEALED IN COLD STORAGE**.
* **Sealed Test Set:** **NOT ACCESSED**.
* **Data Collection:** **NOT PERFORMED**.
* **Video Modification:** **NOT PERFORMED**.
* **Annotation Creation/Modification:** **NOT PERFORMED**.
* **Semantic Relabeling:** **NOT PERFORMED** (`[UNASSIGNED]` preserved).
* **Dataset Admission:** **NOT PERFORMED** (`admission_status = "pending"` preserved).
* **Manifest Mutation:** **ZERO MUTATIONS PERFORMED** (Manifest SHA-256 `606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0` unmodified).
* **SES01 / SES02 Mutation:** **NOT MUTATED** (remains pending).
* **Model Training:** **NOT PERFORMED**.
* **Model Benchmarking:** **NOT PERFORMED**.
* **Model Evaluation:** **NOT PERFORMED**.
* **Milestone M8-F:** **NOT STARTED**.
* **Milestone M9:** **NOT STARTED**.

---

## 14. Governance Invariants

The following invariants remain permanently active across all operations:
1. **Source of Truth:** Git is the absolute source of truth.
2. **Deterministic Domain-Level Signer D Sequestration Invariant:** Enforced at the architectural domain level; zero access under any circumstances.
3. **Decoupled Admission Invariant:** `manifest_mutation_authorized = False` hardcoded in QC evaluation services.
4. **Multi-Tier Relational Invariant:** Tier 1 frames, Tier 2 holds, Tier 3 transitions, and Tier 4 sequences maintain exact boundary and relational integrity.
5. **Non-Synthetic Continuous Data Invariant:** Synthetic data is strictly restricted to state machine unit testing; zero synthetic data permitted as empirical continuous validation evidence.

---

## 15. Final Status

* **Milestone M8-E Status:** **M8-E CORRECTED — AWAITING SENIOR LEAD REVIEW**.
* **Milestone M8-F Status:** **M8-F NOT STARTED**.
* **Milestone M9 Status:** **M9 NOT READY**.
* **Current Report File:** [`docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M8E_DATASET_C_GOVERNANCE_RESOLUTION_AND_EXPANSION_PLAN.md) (untracked and uncommitted, awaiting Senior Lead review).

---
*End of Stage 4 M8-E Dataset C Governance Resolution & Expansion Plan Report (Corrected).*
