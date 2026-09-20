# Stage 4 M8-G: Dataset C Expansion & Collection Readiness Plan

**Document Version:** 1.0.0  
**Milestone:** Stage 4 M8-G — Dataset C Expansion & Collection Readiness Planning  
**Author:** Antigravity (Implementation Engineer)  
**Senior Reviewer:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Final Approver:** User  
**Date:** 2026-09-20  
**Status:** PLANNING / READINESS ONLY — AWAITING SENIOR LEAD REVIEW (ZERO EXECUTION AUTHORIZED)  

---

## 1. Executive Summary

Milestone M8-G establishes an authoritative, comprehensive operational readiness plan for continuous American Sign Language (ASL) fingerspelling and sign sequence data (Dataset C). Following the formal approval, commit, and tagging of Milestone M8-F (`stage4-m8-f`, commit `1e7bcac`), the repository possesses validated domain models, application services, consensus arbitration algorithms, and preflight inspection tooling for multi-tier continuous sign collection and annotation.

The objective of Milestone M8-G is **strictly planning and readiness operationalization**. It converts the governance roadmap formulated in M8-E and the operational tooling created in M8-F into an auditable, step-by-step execution protocol for future authorized collection and annotation milestones.

### Key Governance Realities
* **Dataset C Admission Status:** `DATASET C IS NOT ADMITTED` (`admission_status = "PENDING_ADMISSION"`).
* **Dataset C Manifest Hash:** `606A1348A018F875F4B603735E67CF08F42FC3A964836EAFF3A0C2B89155D8E0` (bit-for-bit preserved, untouched).
* **Milestone M9 Status:** `M9 NOT AUTHORIZED — BENCHMARKING & MODEL TRAINING STRICTLY PROHIBITED`.
* **Zero Execution Invariant:** Zero data collection, zero annotation, zero semantic relabeling of pilot data, zero manifest mutations, zero disposition applications, and zero model training or evaluation are authorized by this milestone.

---

## 2. Authoritative Baseline

Prior to formulating this readiness plan, the repository state was rigorously inspected and verified against Git and filesystem sources of truth:

```text
HEAD Commit SHA:         1e7bcac3996440abb33763991c34e2e6af0cebc9
Current Tag:             stage4-m8-f
Active Branch:           master
Parent Commit SHA:       db2f721c55e3a9c405d065970cd80dafe82dfa90 (stage4-m8-e)
Preceding Tag:           stage4-m8-b (268a9039f9afaa35ccde5e9564101a18fbe99801)
Manifest Path:           data/dataset_c/manifests/dataset_c_manifest.json
Manifest SHA-256:        606a1348a018f875f4b603735e67cf08f42fc3a964836eaff3a0c2b89155d8e0
Working Tree Status:     Uncommitted Stage 3/M5 development files preserved; zero M8-G staged files
```

### Current Physical Inventory of Dataset C
* **Registered Signers:** 1 human signer (`C-S001`).
* **Registered Sessions:** 3 sessions (`SES01`, `SES02`, `SES03`).
* **Registered Video Clips:** 9 clips (3 clips per session).
* **Admitted Clips:** **0 clips** (100% remain `admission_status = "pending"`).
* **Physical Media Audit (`data/dataset_c/raw/C-S001/`):**
  - `SES01/`: 3 MP4 files (~227 KB each; truncated capture, `CLIP002` and `CLIP003` share identical SHA-256 `65eac333...`).
  - `SES02/`: 3 MP4 files (3.2–4.2 MB each; optical framing failure, 0/5 hands detected).
  - `SES03/`: 3 MP4 files (1.9–2.4 MB each; valid continuous signing video, 294 frames, ~9.8s duration at 30 fps).
* **Annotation Inventory (`data/dataset_c/annotations/C-S001/`):**
  - `SES01/`: Directory absent (zero annotations).
  - `SES02/`: Directory absent (zero annotations).
  - `SES03/`: 6 verified pilot artifacts (3 Tier 4 sequence JSON files, 3 Tier 1 Parquet tables).
  - *Semantic Label Status:* 100% of sign events retain `label = "[UNASSIGNED]"`; sequence lexical targets retain `"[UNVERIFIED_PILOT_SEQUENCE]"`.

---

## 3. Governance Classification

To maintain total scientific and regulatory rigor, every operational parameter, quality metric, and collection target is categorized into one of four distinct governance classes:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               GOVERNANCE TAXONOMY MATRIX                               │
├──────────────────────────┬─────────────────────────────────────────────────────────────┤
│ 1. FROZEN REQUIREMENTS   │ Mandatory engineering and architectural gates. Validated,   │
│                          │ immutable, and enforced by fail-closed software assertions. │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 2. PROVISIONAL POLICIES  │ Active operational rules currently under empirical review.  │
│                          │ Require explicit Senior Lead resolution before freezing.    │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 3. PROPOSED /            │ Exploratory targets and statistical design goals from M6/M7.│
│    UNVALIDATED TARGETS   │ Advisory only; strictly PROHIBITED from acting as gates.   │
├──────────────────────────┼─────────────────────────────────────────────────────────────┤
│ 4. EVIDENCE REQUIRED     │ Objective audit artifacts and proofs mandatory prior to any │
│    BEFORE ADMISSION      │ formal Dataset C admission proposal.                        │
└──────────────────────────┴─────────────────────────────────────────────────────────────┘
```

### Detailed Governance Classification Table

| System Item | Classification | Historical / Technical Grounding | Operational Rule & Impact | Authority |
| :--- | :--- | :--- | :--- | :--- |
| **Video Container / Codec** | `FROZEN` | H.264 MP4 decodability verified across SES03 (M7 §4). | Mandatory intake requirement. All non-H.264 MP4 captures fail closed. | Lead / Approver |
| **Minimum Resolution** | `FROZEN` | $1280 \times 720$ (720p) verified across SES03 (M7 §4). | Baseline HD decodable floor. Captures $<720$p fail preflight as fatal. | Lead / Approver |
| **Minimum Frame Rate** | `FROZEN` | 30.0 fps nominal verified on SES03 (M7 §4). | Baseline temporal sampling floor. Captures $<24.0$ fps fail preflight. | Lead / Approver |
| **Dropped Frame Ceiling** | `FROZEN` | $\le 1.0\%$ dropped frames; 0 instances of $>2$ drops (M7 §4). | Strict kinematic continuity gate. Violations fail preflight. | Lead / Approver |
| **Tracking Quality Floor**| `FROZEN` | MediaPipe tracking $\ge 0.80$ on $\ge 95\%$ active frames (M7 §6). | Baseline landmark reliability gate. Clips failing floor fail QC. | Lead / Approver |
| **Frame Accounting** | `FROZEN` | 100% frames ($0$ to $N-1$) accounted for (M6 §5.1, M7 §9). | Exact accounting across canonical states (`SIGN`, `TRANSITION`, `REST`, `NO_HAND`, `LOW_CONFIDENCE`, `DROPPED`). Zero gaps/overlaps. | Lead / Approver |
| **Canonical Transition Typing** | `FROZEN` | Single canonical `TransitionType` enum (M6 §5.3, M8-F). | Composite string types (e.g. `A/B`) strictly barred. | Lead / Approver |
| **Repeated Sign Invariant**| `FROZEN` | Physical bounce dip $\to$ separate events + `REPEATED_SIGN_PULSE`. | Continuous hold $\ne$ repeated articulation. Enforced by segmenter & QC. | Lead / Approver |
| **Signer D Sequestration**| `FROZEN` | Stage 3 sealed test set isolated in cold storage (M1, M6, M7). | Deterministic domain gate blocks `D`, `SignerD`, `Signer_D`, `C-SD`. | Lead / Approver |
| **Decoupled Admission Safety**| `FROZEN` | `manifest_mutation_authorized = False` hardcoded in QC (M8-A). | Software analysis cannot mutate admission status; requires external signed token. | Lead / Approver |
| **Semantic Ground Truth Gate**| `FROZEN` | $K=24$ static alphabet (`A..Y` excluding `J`/`Z`) (M6 §4.1). | Clips retaining `[UNASSIGNED]` fail closed under admission audit. | Lead / Approver |
| **GAP is Diagnostic Only**| `FROZEN` | M8-F governance resolution; excluded from frame states & alphabet. | `GAP` represents missing frame interval diagnostic, not a valid label. | Lead / Approver |
| **Rest Buffer Requirement**| `PROVISIONAL — UNDER REVIEW` | Natural signing yields 333–766 ms buffers; violates 1.0s rule (M8-B §15). | Provisional 1.0s rule remains under review; candidate tiered buffer proposed. | Senior Lead |
| **Boundary Agreement (tIoU)**| `PROVISIONAL — UNDER REVIEW` | Mean $\text{tIoU} = 0.9701$ on SES03 vs 0.80 reference (M8-B §13). | Reference threshold $\text{tIoU} \ge 0.80$ provisional pending multi-signer pilot. | Senior Lead |
| **Frame State Kappa ($\kappa$)**| `PROVISIONAL — UNDER REVIEW` | Mean $\kappa = 0.9795$ on SES03 vs 0.90 reference (M8-B §14). | Reference threshold $\kappa \ge 0.90$ provisional pending multi-signer pilot. | Senior Lead |
| **1080p @ 60fps Target** | `PROPOSED / UNVALIDATED` | Hardware target for fine temporal resolution (M6 §3.1, M7 §4). | Advisory collection target; 720p @ 30fps remains acceptable minimum. | Senior Lead |
| **$\ge 8$ Signer Cohort Target** | `PROPOSED / UNVALIDATED` | Target cohort to support M9 cross-signer split design (M6 §3.2). | Statistical planning target for M9; not a fatal gate for individual clips. | Senior Lead |
| **$\ge 3$ Sessions per Signer**| `PROPOSED / UNVALIDATED` | Target to ensure inter-session environmental variance (M7 §6.1). | Planning target (>24h separation, camera remount); non-blocking advisory. | Senior Lead |
| **11-Category Repertoire Target**| `PROPOSED / UNVALIDATED` | 483 clips per signer roadmap across C1–C11 (M7 §7.1). | Linguistic coverage roadmap; clip counts are non-blocking planning goals. | Senior Lead |
| **Semantic Kappa ($\kappa_{\text{semantic}}$)**| `PROPOSED / UNVALIDATED` | Multi-class agreement across $K=24$ classes (M8-E §5.3). | Candidate target $\ge 0.85$; non-blocking calibration metric. | Senior Lead |
| **Tiered Kinematic Rest Buffer**| `PROPOSED / UNVALIDATED` | Candidate: $\ge 300\text{ ms}$ rest + $\ge 150\text{ ms}$ transit ($\ge 450\text{ ms}$). | Candidate policy option; not adopted project policy. | Senior Lead |

> [!CAUTION]
> **Anti-Pattern Prevention Warning:**
> Under no circumstances may an item classified as `PROPOSED / UNVALIDATED` (such as 1080p@60fps, 8 signers, 483 clips, or $\kappa_{\text{semantic}} \ge 0.85$) be silently promoted into a mandatory admission gate or fatal preflight filter. Preflight tools must issue non-fatal advisory observations (`planning_target_observations`) while maintaining `is_ready = True` for compliant 720p@30fps captures.

---

## 4. Cohort Expansion Plan

### 4.1 Cohort Scale and Statistical Design
* **Current Cohort:** Exactly 1 physical signer (`C-S001`).
* **Proposed Target Cohort:** Minimum 8 distinct human signers (`C-S001` through `C-S008`).
* **Status:** `PROPOSED / UNVALIDATED M9 DESIGN TARGET`. This target is designed to satisfy the statistical demands of a 5-train / 1-val / 2-test signer-held-out evaluation. It is not an admission gate for individual clips or sessions.

### 4.2 Signer Onboarding & Fluency Stratification
To ensure that continuous signing models generalize across genuine linguistic and motor variations, recruitment must be stratified across three distinct fluency tiers:

1. **Tier 1: Native / Deaf Fluent Signers ($\ge 3$ Signers — Planned Target):**
   - *Characteristics:* High articulatory tempo ($>3.5\text{ signs/second}$), fluid inter-sign coarticulation, subtle kinematic pulses, highly efficient movement economy.
   - *Linguistic Role:* Establishes natural continuous fingerspelling baseline and coarticulation stress-testing.
2. **Tier 2: Fluent L2 Signers / Interpreters ($\ge 3$ Signers — Planned Target):**
   - *Characteristics:* Moderate-to-high tempo ($2.5\text{--}3.5\text{ signs/second}$), standardized handshape formations, clear articulatory trajectories, consistent signing volume.
   - *Linguistic Role:* Provides standardized phonological references and robust boundary transitions.
3. **Tier 3: L2 Beginners / Learners ($\ge 2$ Signers — Planned Target):**
   - *Characteristics:* Deliberate pacing ($1.0\text{--}2.0\text{ signs/second}$), prolonged sign hold intervals, hesitations, minor articulatory searches, micro-pauses.
   - *Linguistic Role:* Tests segmentation robustness against hesitations and prevents over-fitting to rapid coarticulation.

### 4.3 Handedness and Demographic Variation
* **Handedness Stratification (Target):** Minimum 2 left-hand dominant signers and 6 right-hand dominant signers.
* **Morphological Diversity:** Recruitment must span diverse finger-to-palm aspect ratios, hand spans, skin tones, and minor visual variations (rings, wristbands, nail polish).

### 4.4 Signer Identification and Provenance
* **Identifier Format:** Enforced by regular expression `^C-S\d{3}$` (e.g. `C-S001`, `C-S002`, ..., `C-S008`).
* **Demographic Registry:** Stored in a secured metadata record containing:
  - `signer_id`: Unique identifier string.
  - `fluency_tier`: `"NATIVE_DEAF"`, `"FLUENT_L2"`, or `"LEARNER_L2"`.
  - `dominant_hand`: `"RIGHT"` or `"LEFT"`.
  - `onboarding_date_utc`: ISO 8601 UTC timestamp.
  - `consent_record_hash`: SHA-256 hash of signed ethics/consent documentation.

### 4.5 Permanent Signer D Sequestration Invariant
* **Invariant:** Stage 3 sealed test Signer D is permanently excluded from all Dataset C activities.
* **Technical Enforcement:**
  - `CollectionWorkflowService.validate_signer_id` unconditionally raises `SignerSequestrationError` if the signer identifier is `"D"`, `"SIGNERD"`, `"SIGNER_D"`, `"SIGNER-D"`, or `"C-SD"`.
  - Physical sequestration: Signer D raw footage and landmarks remain encrypted in cold storage.

---

## 5. Session Design

### 5.1 Session Independence Planning Target
* **Target:** Minimum 3 independent recording sessions (`SES01`, `SES02`, `SES03`) per signer.
* **Status:** `PROPOSED / UNVALIDATED PROTOCOL TARGET`.

### 5.2 Environmental & Physical Independence Criteria
To eliminate spurious background, lighting, and clothing correlations, recording sessions for any given signer must satisfy:
1. **Temporal Separation:** Sessions must occur $>24\text{ hours}$ apart.
2. **Optical Re-Setup:** The camera tripod/mount must be completely disassembled and remounted between sessions, introducing slight optical variations:
   - Working distance: $1.2\text{--}1.8\text{ meters}$ (nominal variation $\pm 10\%$).
   - Camera angle: Eye-level $\pm 5^\circ$ pitch/yaw variation.
3. **Lighting Variation:** Ambient room lighting recalibrated between sessions (color temperature $3200\text{K}\text{--}5600\text{K}$, illuminance $400\text{--}800\text{ lux}$).
4. **Apparel Variation:** Signers must wear distinct clothing across sessions (avoiding high-frequency patterns or skin-matching tones).

### 5.3 Session Metadata Schema
Every collection session must be recorded with full operational context conforming to [`CollectionMetadata`](file:///g:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/domain/temporal/annotation_models.py#L131-L151):

```json
{
  "signer_id": "C-S002",
  "session_id": "SES01",
  "clip_id": "C-S002-SES01-CLIP001",
  "repertoire_category": "continuous_words",
  "camera_device_id": "CAM_SONY_A6400_01",
  "resolution": [1920, 1080],
  "nominal_fps": 60.0,
  "speed_tier": "normal",
  "pause_tier": "none",
  "is_repeated_sign_sample": false,
  "has_ingress_egress": true,
  "has_hand_loss_occlusion": false,
  "operator_id": "operator_lead_01",
  "captured_at_utc": "2026-09-25T14:30:00.000Z",
  "notes": "Optimal lighting, high landmark tracking stability."
}
```

### 5.4 Duplicate Content Prevention
* **Mechanism:** Cryptographic SHA-256 computation over every raw video file immediately upon acquisition.
* **Pre-Intake Audit:** [`CollectionWorkflowService.check_duplicate_sha256`](file:///g:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/application/services/collection_workflow_service.py#L104-L119) scans the dataset manifest. If an identical hash is found, intake is halted immediately with a fatal duplicate detection error.

### 5.5 Session Invalidation and Recovery Procedure
If any of the following fatal events occur, the session take is invalidated:
* Preflight optical framing failure (hand detected in $<5/5$ test probe frames).
* Stream truncation, container corruption, or audio-video desync.
* Landmark tracking loss $>5.0\%$ of active frames.
* Dropped frames $>1.0\%$ or $>2$ consecutive drops.

**Recovery Protocol:**
1. Abort take and log invalidation rationale in session operator log.
2. Adjust physical setup (lighting, signer posture, camera exposure).
3. Execute optical preflight check (`verify_clip_preflight`).
4. Re-record take under a new incremented clip index. Do not overwrite or re-use corrupted files.

---

## 6. Repertoire / Category Plan

The collection repertoire reproduces the 11 structured continuous signing categories defined in M7 §7.1 and M8-E §6.3. All category clip counts are **`PROPOSED / UNVALIDATED PLANNING TARGETS`**.

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          11-CATEGORY REPERTOIRE OVERVIEW                               │
├────┬─────────────────────────────┬─────────────────────────────────────────────────────┤
│ C1 │ Isolated Static Calibration │ Single letter baselines held 2-3s (A-Y, K=24)       │
│ C2 │ Continuous Multi-Letter     │ Fluid multi-letter words (2-6+ letters, e.g. CAT)   │
│ C3 │ Repeated Sign Sequences     │ Adjacent identical letters (LL, EE, PP, SS, OO)     │
│ C4 │ Contrasting Transitions     │ Maximum kinematic handshape shifts (fist vs open)   │
│ C5 │ Variable Speed Tiers        │ Controlled slow, normal, and fast signing tempos   │
│ C6 │ Variable Pause Durations    │ Natural micro-pauses (50-150ms) & lexical pauses   │
│ C7 │ Rest Ingress / Egress       │ Transition from lap/rest into neutral space & back  │
│ C8 │ Hand Loss & Occlusion       │ Intentional out-of-frame boundaries & rotations     │
│ C9 │ Visually Confusable Subsets │ High-confusion phonological pairs (M/N, E/S, K/V)   │
│ C10│ Alphanumeric Sequences      │ Mixed letters and numbers 1-10                      │
│ C11│ Conversational Sign Phrases │ Natural continuous phrases (HOW ARE YOU, THANK YOU) │
└────┴─────────────────────────────┴─────────────────────────────────────────────────────┘
```

### Repertoire Planning Target Matrix

| Category Index | Category Name | Description & Linguistic Objective | Proposed Target per Signer | Current Pilot Coverage (`C-S001`) | Additional Needed (`C-S001`) | Additional Needed (7 New Signers) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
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

*Note: The target of 483 clips per signer represents the complete theoretical M7 planning specification. All clip counts above are `PROPOSED / UNVALIDATED PLANNING TARGETS` subject to recruitment and collection feasibility.*

---

## 7. Capture Quality Plan

### 7.1 Capture Standards and Equipment Specifications
To ensure consistency across recording sessions, all hardware and software recording interfaces must meet the following specifications:

```text
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                             VIDEO CAPTURE SPECIFICATIONS                               │
├───────────────────────────────┬────────────────────────────────────────────────────────┤
│ Container & Codec             │ MP4 container, H.264 video codec (FROZEN REQUIREMENT)  │
│ Audio Stream                  │ Omitted or muted (visual landmarking only)             │
│ Baseline Resolution Floor     │ 1280 x 720 (720p HD) (FROZEN REQUIREMENT)              │
│ Target Planning Resolution    │ 1920 x 1080 (1080p FHD) (PROPOSED / UNVALIDATED TARGET)│
│ Baseline Nominal Frame Rate   │ 30.0 fps (FROZEN REQUIREMENT)                          │
│ Target Nominal Frame Rate     │ 60.0 fps (PROPOSED / UNVALIDATED TARGET)               │
│ Frame Rate Stability          │ Dropped frame rate <= 1.0% (FROZEN REQUIREMENT)        │
│ Consecutive Dropped Frames    │ 0 instances of > 2 consecutive drops (FROZEN)          │
│ Shutter Speed                 │ >= 1/120s (at 30fps) or >= 1/240s (at 60fps) to        │
│                               │ eliminate motion blur during rapid finger transitions  │
└───────────────────────────────┴────────────────────────────────────────────────────────┘
```

### 7.2 Defect Severity Partitioning
To prevent operators from discarding usable data or admitting corrupted data, issues discovered during collection preflight are strictly partitioned:

1. **Fatal Capture Failures (`is_ready = False` — Non-Admissible, Must Abort/Re-record):**
   - File missing, zero-byte file, or unreadable MP4 container header.
   - Codec not decodable via standard OpenCV / FFmpeg H.264 decoders.
   - Resolution below baseline floor ($<720$p, e.g. $640 \times 480$).
   - Frame rate below baseline floor ($<24.0$ fps).
   - Dropped frame rate $>1.0\%$ or $>2$ consecutive dropped frames.
   - Total decodable frames $<15$ frames ($<500\text{ ms}$).
   - Cryptographic duplicate SHA-256 matching an existing clip in the manifest.
   - Optical framing preflight failure ($<5/5$ test probe frames detect hand).
   - Signer D identifier detected.
2. **Recoverable Warnings (Admissible with Operator Review / Re-take Recommended):**
   - High hand-velocity blur near frame edges.
   - Lead-in or lead-out rest buffer between $300\text{ ms}$ and $1000\text{ ms}$ (compliant with candidate buffer, but deviates from 1.0s provisional policy).
   - Minor lighting asymmetry ($<10\%$ luminance gradient across neutral space).
3. **Planning Target Observations (`is_ready = True` — Informational Only):**
   - Resolution is 720p rather than proposed 1080p target.
   - Frame rate is 30 fps rather than proposed 60 fps target.
   - Signing speed tier deviates slightly from prompt target.

---

## 8. Preflight and QC

### 8.1 Automated Preflight Architecture
Intake verification is automated via [`CollectionWorkflowService.verify_clip_preflight`](file:///g:/asl-translator-stage2fixed/asl-translator/backend/src/asl_translator/application/services/collection_workflow_service.py#L173-L250):

```
 Raw Video File (.mp4)
         │
         ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 1. Identity & Sequestration Check                             │
 │    - Verify signer matches ^C-S\d{3}$                         │
 │    - Assert signer != Signer D (raises SignerSequestration)   │
 │    - Verify session matches ^SES\d{2}$                        │
 │    - Validate repertoire category (C1-C11)                    │
 └──────────────────────┬────────────────────────────────────────┘
                        │
                        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 2. Cryptographic Integrity Check                              │
 │    - Compute SHA-256 hash of raw video                        │
 │    - Scan manifest for duplicate raw_sha256                   │
 │    - Abort immediately if duplicate detected                  │
 └──────────────────────┬────────────────────────────────────────┘
                        │
                        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 3. Video Stream Decoding & Preflight Verification             │
 │    - Decode via cv2.VideoCapture                              │
 │    - Measure exact width, height, fps, total_frames           │
 │    - Fatal check: width >= 1280, height >= 720, fps >= 24.0   │
 │    - Advisory check: compare against 1080p @ 60fps target     │
 └──────────────────────┬────────────────────────────────────────┘
                        │
                        ▼
 ┌───────────────────────────────────────────────────────────────┐
 │ 4. Output Generation (PreflightCheckResult)                   │
 │    - is_ready = len(fatal_issues) == 0                        │
 │    - Record fatal_issues                                      │
 │    - Record planning_target_observations                      │
 └───────────────────────────────────────────────────────────────┘
```

### 8.2 Landmark Quality Assurance Floor
Clips passing preflight are processed through the MediaPipe Tasks Vision `HandLandmarker` pipeline:
* **Confidence Floor:** Tracking confidence score $\ge 0.80$ on $\ge 95.0\%$ of active signing frames.
* **Accounting Verification:** Extracted landmark table must contain exactly $N$ rows matching total decoded video frames.

---

## 9. Annotation Execution Plan

### 9.1 The Four-Tier Semantic Architecture
Annotation operationalizes the four-tier data model established in M7 §9 and validated in M8-B/M8-F:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              FOUR-TIER ANNOTATION MODEL                                │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Tier 4: Sequence Target Record                                                         │
│   lexical_target: "HELLO" (English word / fingerspelled string)                        │
│   ordered_sign_ids: ("sign_001", "sign_002", "sign_003", "sign_004", "sign_005")       │
│   ordered_sign_labels: ("H", "E", "L", "L", "O")                                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Tier 3: Transition Relational Entities                                                  │
│   ENTRY_FROM_REST    --> preceding: REST,       succeeding: sign_001 ("H")             │
│   INTER_SIGN         --> preceding: sign_001,   succeeding: sign_002 ("E")             │
│   INTER_SIGN         --> preceding: sign_002,   succeeding: sign_003 ("L")             │
│   REPEATED_SIGN_PULSE--> preceding: sign_003,   succeeding: sign_004 ("L")             │
│   INTER_SIGN         --> preceding: sign_004,   succeeding: sign_005 ("O")             │
│   EXIT_TO_REST       --> preceding: sign_005,   succeeding: REST                       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Tier 2: Discrete Sign Events (Physical Articulatory Holds)                             │
│   sign_001: label="H", frames=[21..45],   timestamps=[700ms..1500ms]                   │
│   sign_002: label="E", frames=[52..76],   timestamps=[1733ms..2533ms]                  │
│   sign_003: label="L", frames=[83..105],  timestamps=[2766ms..3500ms]                  │
│   sign_004: label="L", frames=[112..136], timestamps=[3733ms..4533ms]                  │
│   sign_005: label="O", frames=[144..168], timestamps=[4800ms..5600ms]                  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Tier 1: Frame Accounting (Parquet Table, 100% Contiguous Frames 0..N-1)                │
│   Frames 0..14:   REST                                                                 │
│   Frames 15..20:  TRANSITION (ENTRY_FROM_REST)                                         │
│   Frames 21..45:  SIGN (label="H")                                                     │
│   Frames 46..51:  TRANSITION (INTER_SIGN)                                              │
│   Frames 52..76:  SIGN (label="E")                                                     │
│   ...                                                                                  │
│   Frames 175..293:REST                                                                 │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 9.2 Static Alphabet Boundary ($K=24$)
* **Scope:** Static manual fingerspelling alphabet letters:
  $$\text{Alphabet} = \{A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y\}$$
* **Exclusions:** Letters `'J'` and `'Z'` require dynamic stroke trajectories and are formally excluded from the static alphabet vocabulary.

### 9.3 Multi-Pass Operational Workflow
1. **Pass 1 (Primary Labeling):**
   - Annotator inspects synchronized raw video, 21 landmark trajectories, and kinematic velocity graphs.
   - Identifies hold onsets and offsets based on velocity minima and landmark stability.
   - Assigns letter labels (`A`..`Y`) matching recording prompt.
   - Categorizes transitions into the 5 canonical enum members.
2. **Pass 2 (Independent Review):**
   - Second certified reviewer independently inspects all boundaries and labels without viewing Pass 1 annotations.
   - Validates phonological correctness and repeated-sign pulse presence.
3. **Consensus Arbitration:**
   - Tooling evaluates boundary delta: $\Delta = |t_{\text{Pass 1}} - t_{\text{Pass 2}}|$.
   - If $\Delta \le \pm 3\text{ frames}$ ($\le 50\text{ ms}$ at 60 fps, $\le 100\text{ ms}$ at 30 fps) and labels match: automatic boundary consensus averaging.
   - If $\Delta > \pm 3\text{ frames}$ or label mismatch: joint arbitration required.
   - If agreement cannot be reached: clip marked `QUARANTINED_UNRESOLVED` and barred from training/evaluation.

---

## 10. Repeated-Sign Protocol

### 10.1 The Repeated-Sign Invariant
In strict accordance with M6 §5.5, M7 §10, and M8-F:

$$\text{One continuous physical hold} \neq \text{Genuine repeated articulation}$$

* **Continuous Hold:** A signer maintaining a stationary handshape across multiple sliding windows produces a single `DecodedSign` consolidated by segmentation hysteresis. It is a fatal annotation error to split a single hold into two signs.
* **Genuine Repeated Articulation:** When articulating adjacent identical letters (e.g. `'L'` $\to$ `'L'` in `'HELLO'`), the signer executes a physical re-articulation.

### 10.2 Kinematic Pulse Characteristics
The re-articulation must manifest at least one of three physical phenomena:
1. **Vertical Bounce:** Hand dips downward and returns to neutral space ($>10\text{ mm}$ displacement).
2. **Lateral Shift:** Hand shifts laterally toward the dominant side ($>15\text{ mm}$ displacement).
3. **Velocity Deceleration Dip:** Hand speed drops into a pronounced local minimum between holds.

### 10.3 Structural Representation
```text
[Tier 2: Sign Event 1 (label="L")]
       │
       ▼
[Tier 3: Transition (type=REPEATED_SIGN_PULSE, preceding="L", succeeding="L")]
       │
       ▼
[Tier 2: Sign Event 2 (label="L")]
```

### 10.4 Operator Script Examples
Operators must coach signers on standard double-letter words:
* `HELLO`: `H` $\to$ `E` $\to$ `L` $\to$ `[PULSE]` $\to$ `L` $\to$ `O`.
* `APPLE`: `A` $\to$ `P` $\to$ `[PULSE]` $\to$ `P` $\to$ `L` $\to$ `E`.
* `CLASS`: `C` $\to$ `L` $\to$ `A` $\to$ `S` $\to$ `[PULSE]` $\to$ `S`.
* `BOOK`: `B` $\to$ `O` $\to$ `[PULSE]` $\to$ `O` $\to$ `K`.

---

## 11. Rest / Boundary Policy Status

### 11.1 Policy Comparison and Governance State

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              REST BUFFER POLICY COMPARISON                             │
├──────────────────────────┬─────────────────────────────┬───────────────────────────────┤
│ Metric                   │ Provisional 1.0s Policy     │ Candidate Tiered Buffer       │
├──────────────────────────┼─────────────────────────────┼───────────────────────────────┤
│ Governance Status        │ PROVISIONAL — UNDER REVIEW  │ PROPOSED / UNVALIDATED        │
│ Lead-In Stationary Rest  │ >= 1000 ms                  │ >= 300 ms                     │
│ Lead-In Ingress Transit  │ Variable                    │ >= 150 ms (ENTRY_FROM_REST)   │
│ Total Lead-In Margin     │ >= 1000 ms                  │ >= 450 ms to sign hold onset  │
│ Lead-Out Egress Transit  │ Variable                    │ >= 150 ms (EXIT_TO_REST)      │
│ Lead-Out Stationary Rest │ >= 1000 ms                  │ >= 300 ms                     │
│ Total Lead-Out Margin    │ >= 1000 ms                  │ >= 450 ms from hold release   │
│ Observed Compliance      │ 0 / 3 SES03 clips (0.0%)    │ 3 / 3 SES03 clips (100.0%)    │
│ Linguistic Naturalness   │ Low (robotic hesitation)    │ High (natural fluid ingress)  │
└──────────────────────────┴─────────────────────────────┴───────────────────────────────┘
```

### 11.2 Decision Pending Statement
Neither the provisional 1.0-second policy nor the candidate tiered kinematic buffer is adopted as a frozen admission gate in M8-G. Both policies remain subject to formal Senior Lead resolution.

---

## 12. Consensus and Review

### 12.1 Agreement Metrics Status
* **Temporal IoU ($\text{tIoU} \ge 0.80$):** `PROVISIONAL — POLICY DECISION REQUIRED`.
  - *Observed Pilot Evidence:* Mean $\text{tIoU} = 0.9701$ on clean SES03 footage.
  - *Status:* Retained as an empirical evaluation reference; not a frozen production gate.
* **Frame Accounting Kappa ($\kappa \ge 0.90$):** `PROVISIONAL — POLICY DECISION REQUIRED`.
  - *Observed Pilot Evidence:* Mean $\kappa = 0.9795$ for 3-state frame accounting (`REST`, `SIGN`, `TRANSITION`).
  - *Status:* Attainable on clean footage; pending multi-signer verification before freezing.
* **Semantic Multi-Class Kappa ($\kappa_{\text{semantic}} \ge 0.85$):** `PROPOSED / UNVALIDATED TARGET`.
  - *Status:* Informational planning target across $K=24$ classes. Cannot be used as an admission gate until empirical multi-class confusions are measured.

---

## 13. Disposition Workflow

### 13.1 M8-F Approved Proposals Status
In accordance with M8-F:
* `SES01`: `QUARANTINE — PROPOSAL / PENDING AUTHORIZATION` (`is_authoritative = False`)
* `SES02`: `REJECT — PROPOSAL / PENDING AUTHORIZATION` (`is_authoritative = False`)
* `SES03`: `CANDIDATE — PROPOSAL / PENDING ADMISSION REVIEW` (`is_authoritative = False`)

### 13.2 Manifest Safety Lock Invariant
* **Rule:** Software Token $\ne$ Governance Approval.
* **Invariant:** Tooling cannot self-manufacture governance approval. Manifest mutation requires a valid `ExternalGovernanceAuthorization` record containing:
  - `authorization_token`: External cryptographically signed token.
  - `approver_id`: Identifier of Senior Architecture / QA Lead.
  - `approval_reference`: Formal governance ticket / decision record.
  - `evidence_document`: Path to authoritative audit report.

```python
# Governance authorization model enforced in backend/src/asl_translator/domain/temporal/annotation_models.py
@dataclass(frozen=True, slots=True)
class ExternalGovernanceAuthorization:
    authorization_token: str
    approver_id: str
    approval_reference: str
    evidence_document: str
    issued_at_utc: str
```

---

## 14. Leakage-Safe Evaluation Design

### 14.1 Hierarchical Partitioning Policy
To guarantee zero data leakage, continuous temporal modeling strictly adheres to the four-level hierarchy:

$$\mathbf{SIGNER} \longrightarrow \mathbf{SESSION} \longrightarrow \mathbf{CLIP} \longrightarrow \mathbf{WINDOW}$$

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        HIERARCHICAL PARTITIONING ARCHITECTURE                          │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Level 1: SIGNER PARTITION (Primary Disjointness Gate)                                  │
│   Train Signers:      {C-S001, C-S002, C-S003, C-S004, C-S005}  (5 signers, 62.5%)     │
│   Validation Signer:  {C-S006}                                  (1 signer,  12.5%)     │
│   Held-Out Test:      {C-S007, C-S008}                          (2 signers, 25.0%)     │
│   SEALED COLD STORAGE:{Signer D}                                (Permanently Barred)   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Level 2: SESSION ISOLATION (Within Signer)                                             │
│   Folds within Train are split along SES boundaries; zero session mixing across folds  │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Level 3: CLIP LEVEL ISOLATION                                                          │
│   Clips are atomic units; window extraction occurs strictly AFTER clip assignment       │
├────────────────────────────────────────────────────────────────────────────────────────┤
│ Level 4: SLIDING WINDOW EXTRACTION                                                     │
│   Windows (W=12, S=1) share 11/12 frames; zero windows may ever span split boundaries   │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

### 14.2 Normalization and Hyperparameter Isolation
* **Normalizers:** Spatial hand normalizers must be fit exclusively on Training partition frames.
* **Hyperparameters:** Sliding window thresholds, hysteresis parameters, and blank token weights must be tuned exclusively on the Validation partition.
* **Held-Out Test Set:** Evaluated exactly once at final verification.

---

## 15. Admission Readiness Checklist

Before Dataset C can be proposed for admission, every item across all four tiers must be demonstrably satisfied:

### 15.1 Frozen Requirements Checklist (Mandatory Gates)
- [ ] **Container & Codec:** All raw video files verified valid, decodable H.264 MP4 streams.
- [ ] **Resolution Floor:** All clips meet minimum $\ge 720$p ($1280 \times 720$) pixel dimensions.
- [ ] **Frame Rate Floor:** All clips meet minimum $\ge 30.0$ fps nominal frame rate.
- [ ] **Dropped Frame Ceiling:** Total dropped frames $\le 1.0\%$; 0 instances of $>2$ consecutive drops.
- [ ] **Tracking Quality Floor:** MediaPipe landmark tracking confidence $\ge 0.80$ on $\ge 95.0\%$ of active frames.
- [ ] **Tier 1 Frame Accounting:** 100% of video frames ($0$ to $N-1$) accounted for with zero gaps or overlaps.
- [ ] **Tier 2 Hold Topology:** Sign events non-overlapping, strictly increasing timestamps, flush with transitions.
- [ ] **Tier 3 Canonical Transitions:** Exactly one canonical `TransitionType` enum member per transition.
- [ ] **Repeated Sign Invariant:** Adjacent identical signs separated by `REPEATED_SIGN_PULSE`.
- [ ] **Semantic Ground Truth:** 100% of sign events assigned valid $K=24$ alphabet letter labels; 100% of sequences assigned verified lexical strings. Zero `[UNASSIGNED]` or `[UNVERIFIED_PILOT_SEQUENCE]` placeholders.
- [ ] **Signer D Sequestration:** Deterministic domain-level Signer D exclusion verified intact.
- [ ] **Admission Safety Separation:** `manifest_mutation_authorized = False` preserved in QC tools.

### 15.2 Provisional Policies Checklist (Senior Lead Decisions Required)
- [ ] **Rest Buffer Policy:** Formal policy enacted by Senior Lead; all admitted clips compliant.
- [ ] **Boundary Agreement Gate:** Formal Senior Lead decision on $\text{tIoU} \ge 0.80$.
- [ ] **Frame State Agreement Gate:** Formal Senior Lead decision on $\kappa \ge 0.90$.

### 15.3 Proposed Planning Targets (Advisory — Not Admission Gates)
- [ ] **Signer Cohort Scale:** Physical recordings collected across minimum 8 signers.
- [ ] **Session Independence:** Minimum 3 independent sessions per signer with $>24\text{ hours}$ separation.
- [ ] **11-Category Repertoire:** Prioritized coverage across categories C1 through C11.
- [ ] **1080p @ 60fps Target:** Evaluated as an advisory target where hardware permits.

### 15.4 Evidence Required Before Admission (Audit Artifacts)
- [ ] **Tier 1 Parquet Tables:** Verified on disk for 100% of candidate clips.
- [ ] **Tier 4 Sequence JSON Records:** Verified on disk with complete audit trails.
- [ ] **Cryptographic Verification:** SHA-256 hashes of all raw videos, landmarks, and annotations match manifest entries bit-for-bit.
- [ ] **QC Evaluation Audit:** Automated QC tool reports `RECOMMENDATION = ADMIT` with 0 warnings.
- [ ] **Multi-Party Governance Authorization:** Valid `ExternalGovernanceAuthorization` record signed by Senior Lead.

---

## 16. Failure / Quarantine Handling

When defects or ambiguities occur during collection or annotation, operators must follow standardized protocols:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              DEFECT HANDLING PROTOCOL                                  │
├───────────────────────────────┬────────────────────────────────────────────────────────┤
│ Defect Encountered            │ Operational Procedure                                  │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Failed Framing Preflight      │ Abort take immediately. Adjust camera/signer position. │
│                               │ Re-run verify_clip_preflight. Do not log take in manifest│
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Duplicate SHA-256 Hash        │ Fatal error. Ingest halted. Isolate file, verify       │
│                               │ storage volume for file duplication bugs.             │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Truncated / Corrupt Video     │ Mark take INVALID. Move raw file to quarantine/ folder.│
│                               │ Re-record entire take under new clip ID.               │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Landmark Tracking Loss > 5%   │ Inspect lighting / hand contrast. If unrecoverable,    │
│                               │ re-record take. Annotations cannot proceed on lost data│
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Dropped Frames > 1.0%         │ Hardware bottleneck. Close background tasks, check CPU │
│                               │ load / capture drive I/O. Discard take and re-record.  │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Annotation Boundary Discrepancy│ Delta > +-3 frames triggers joint arbitration. If     │
│                               │ unresolvable, mark clip QUARANTINED_UNRESOLVED.        │
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Semantic Label Ambiguity      │ Disputed handshape referred to Senior Linguistics Lead.│
│                               │ If ambiguous, mark sign [AMBIGUOUS] and quarantine clip│
├───────────────────────────────┼────────────────────────────────────────────────────────┤
│ Non-Flush Transition Topology │ Invalidation error. Re-run annotation validation tool. │
│                               │ Adjust boundary markers until 100% contiguous.         │
└───────────────────────────────┴────────────────────────────────────────────────────────┘
```

---

## 17. Provenance Requirements

Every finalized annotation artifact must incorporate tamper-evident provenance metadata:

```json
{
  "schema_version": "1.1.0",
  "git_commit_sha": "1e7bcac3996440abb33763991c34e2e6af0cebc9",
  "source_clip_sha256": "3a8f9c1b...",
  "primary_annotator_id": "annotator_linguist_01",
  "audit_pass_stage": "PASS_2_AUDITED",
  "revisions": [
    {
      "revision_id": "rev_001",
      "timestamp_utc": "2026-09-21T10:15:00.000Z",
      "author_id": "annotator_linguist_01",
      "action": "PRIMARY_SEGMENTATION",
      "prior_value": null,
      "new_value": "Initialized 5 sign events, 6 transitions",
      "rationale": "Initial kinematic pass"
    },
    {
      "revision_id": "rev_002",
      "timestamp_utc": "2026-09-21T14:30:00.000Z",
      "author_id": "auditor_lead_02",
      "action": "BOUNDARY_ADJUSTMENT",
      "prior_value": "sign_003 end_frame=103",
      "new_value": "sign_003 end_frame=105",
      "rationale": "Aligned with velocity dip inflection minimum"
    }
  ]
}
```

---

## 18. Operator Checklist

The operational technician must execute this checklist for every collection and annotation run:

### Phase 1: Pre-Collection Calibration
- [ ] Clean camera lens, mount on rigid tripod, position $1.2\text{--}1.8\text{ m}$ from signer.
- [ ] Set illumination to $400\text{--}800\text{ lux}$; eliminate harsh shadows and backlighting.
- [ ] Verify capture format: H.264 MP4, $\ge 720$p, $\ge 30$ fps, shutter $\ge 1/120\text{s}$.
- [ ] Execute framing preflight probe (`verify_clip_preflight`). Ensure 5/5 test frames detect hand.

### Phase 2: Capture Execution
- [ ] Present recording prompt card to signer.
- [ ] Coach signer: begin with stationary rest, sign fluidly, bounce double letters, return to rest.
- [ ] Record clip. Ensure file is written cleanly to disk.

### Phase 3: Post-Capture Ingestion
- [ ] Compute cryptographic SHA-256 hash. Assert zero duplicate matches in manifest.
- [ ] Execute `verify_clip_preflight`. Verify `is_ready == True` and zero fatal issues.
- [ ] Extract landmarks via MediaPipe Tasks Vision. Verify tracking confidence $\ge 0.80$ on $\ge 95\%$ active frames.
- [ ] Store raw video in `data/dataset_c/raw/<signer_id>/<session_id>/`.

### Phase 4: Dual-Pass Annotation
- [ ] Pass 1: Segment boundaries, label $K=24$ letters, classify transitions, assign lexical target.
- [ ] Pass 2: Independent auditor reviews boundaries and labels.
- [ ] Compute $\text{tIoU}$ and frame-state $\kappa$. Arbitrate any delta $> \pm 3\text{ frames}$.
- [ ] Export Tier 1 Parquet table and Tier 4 sequence JSON with complete provenance.

### Phase 5: Submission & Review
- [ ] Verify manifest remains UNMUTATED (`manifest_mutation_authorized = False`).
- [ ] Run `propose_dataset_c_disposition.py` to generate non-authoritative candidate proposal.
- [ ] Submit audit package to Senior Architecture / QA Lead for review.

---

## 19. Required Senior Lead Decisions

The following policy decisions are blocking for future operational milestones and must be resolved by the Senior Architecture / QA / Governance Lead:

1. **Rest Buffer Policy Enactment:**
   - *Decision:* Formally adopt candidate tiered kinematic buffer ($\ge 300\text{ ms}$ rest + $\ge 150\text{ ms}$ transit $\ge 450\text{ ms}$) OR enforce strict 1.0s studio rest.
2. **Consensus Metric Freezing:**
   - *Decision:* Formally freeze $\text{tIoU} \ge 0.80$ and structural $\kappa \ge 0.90$ as production admission gates OR retain as advisory calibration metrics.
3. **Session SES01 / SES02 Dispositions:**
   - *Decision:* Issue formal `ExternalGovernanceAuthorization` to apply M8-F proposals (quarantine `SES01`, reject `SES02`).
4. **Next Milestone Authorization:**
   - *Decision:* Authorize Milestone M8-H (Controlled Multi-Signer Physical Collection Pilot).

---

## 20. Explicit Non-Authorization Statement

> [!IMPORTANT]
> **GOVERNANCE DIRECTIVE — ZERO EXECUTION AUTHORIZED:**
> 
> * **Dataset C is NOT ADMITTED** (`admission_status` remains `"PENDING_ADMISSION"`).
> * **Dataset C Manifest is NOT MUTATED** (SHA-256 `606a1348...` remains bit-for-bit unchanged).
> * **No Data Collection is Authorized or Performed.**
> * **No Annotations are Created, Modified, or Relabeled.**
> * **Signer D Remains Deterministically Sealed in Cold Storage.**
> * **Milestone M9 is NOT AUTHORIZED** (Model training and continuous benchmarking strictly barred).
> * **Git State is Untouched** (Zero commits, zero tags, zero pushes executed).

---

## 21. Changelog

- **v1.0.0 (2026-09-20):** Initial Stage 4 M8-G Dataset C Expansion & Collection Readiness Plan established. Defined cohort expansion, session independence, 11-category repertoire matrix, capture standards, four-tier semantic annotation workflow, repeated-sign invariants, rest-buffer policy comparison, leakage-safe evaluation design, admission readiness checklist, failure protocols, and operator guidelines. Preserved all governance boundaries, non-authoritative proposal wording, and manifest immutability.

---
*End of Stage 4 M8-G Dataset C Expansion & Collection Readiness Plan.*

