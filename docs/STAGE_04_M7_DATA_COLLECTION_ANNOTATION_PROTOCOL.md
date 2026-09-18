# Stage 4 Milestone 7: Continuous Dataset C Collection & Annotation Protocol Plan

Document Version: 1.1.0  
Milestone: Stage 4 Milestone 7 — Architecture & Design Specification  
Status: PLANNING ONLY — PENDING SENIOR LEAD REVIEW  
Baseline: stage4-m6 / b740138a3c14fcc0be10b0785c40451cb963a0c5  
Parent Architectures:  
- [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
- [`docs/STAGE_04_M6_CONTINUOUS_DATA_ARCHITECTURE.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M6_CONTINUOUS_DATA_ARCHITECTURE.md)  
Author: Antigravity (Implementation Engineer)  
Reviewer: ChatGPT (Senior Architecture / ML / QA Lead)  
Operator / Approver: User  

---

## 1. Executive Summary

### 1.1 Purpose of Milestone 7
Stage 4 Milestone 7 (M7) establishes the formal planning and design specification for the future **Continuous Dataset C Collection & Annotation Protocol**. 

Following the completion and formal approval of:
- **Milestone 5 (M5):** Deterministic temporal translation baseline (`stage4-m5`); and
- **Milestone 6 (M6):** Continuous signing data and temporal evaluation architecture (`stage4-m6`),

the project has established the theoretical, contractual, and metric framework for continuous temporal processing. However, a major engineering barrier remains: **No genuine human-recorded continuous signing dataset currently exists within the repository.** The existing dataset (`fingerspelling5`) consists exclusively of stationary held signs recorded without dynamic inter-sign transitions, coarticulation, or fluid word sequences.

Milestone 7 bridges the gap between M6 architectural requirements and physical data collection by defining how continuous human signing data (Dataset C) will eventually be captured, organized, annotated across a four-tier hierarchy, audited for quality, versioned, and partitioned in a strictly leakage-safe manner.

### 1.2 Explicit Non-Performance & Non-Existence Disclaimer
**Dataset C does NOT currently exist.** No continuous signing data has been captured, downloaded, inspected, annotated, or admitted under this milestone. Furthermore, **this document makes zero claims of continuous-sign recognition performance.** All numerical capture settings, cohort distributions, timing estimates, agreement thresholds, and quality gates in this specification are explicitly classified as *proposed requirements*, *illustrative examples*, *empirical values requiring calibration*, or *provisional future acceptance gates*.

---

## 2. M7 Scope and Non-Scope

### 2.1 Scope (Planning Only)
Milestone 7 defines:
1. Physical capture guidelines (environment, lighting, optical framing, hardware timestamps);
2. Signer cohort recruitment principles, diversity considerations, and session independence;
3. Recording protocols for 11 continuous signing categories (isolated baselines, continuous words, repeated signs, coarticulation, speed tiers, resting postures, occlusions);
4. Multi-tier annotation schema (Tier 1 Frame, Tier 2 Sign Event, Tier 3 Transition, Tier 4 Sequence);
5. Annotation quality control, dual-pass review workflow, and arbitration procedures;
6. Formal manifest and metadata schemas for raw video, extracted landmarks, and annotations;
7. Leakage-safe partitioning architecture ($\mathbf{SIGNER} \to \mathbf{SESSION} \to \mathbf{CLIP} \to \mathbf{WINDOW}$);
8. Strict preservation of the **deterministic domain-level Signer D sequestration invariant**;
9. Proposed dataset admission and quarantine criteria;
10. The formal handoff specification for future Milestone 8 (M8).

### 2.2 Non-Scope (Strict Hard Restrictions)
Under Milestone 7:
- **NO source code** is implemented or modified.
- **NO unit or integration tests** are created.
- **NO models** are trained, fine-tuned, or evaluated.
- **NO Dataset C recordings** are captured, downloaded, or ingested.
- **NO annotation software** is implemented.
- **NO dataset files or parquet tables** are created.
- **NO access to Signer D** has occurred or will occur.
- **NO changes to M1–M6 contracts** are made (`TemporalFrameInput`, `TemporalWindow`, `TemporalModelInput`, `TemporalPredictionPacket`, `TemporalDecoder`, `SignSegmenter`, `DecodedSign`, `SignSequence`, `TranslationPort`, `TranslationResult`).
- **NO commits, tags, or pushes** are authorized.
- **NO initiation of Milestone 8** is permitted.

---

## 3. Scientific Motivation and Dataset C Boundary

### 3.1 The Reality of Continuous Human Signing
Human fingerspelling is a continuous, dynamic articulatory process characterized by fluid kinematic motion, velocity fluctuations, and pervasive coarticulation:
1. **Articulatory Transitions:** When moving between two signs (e.g. `'C'` to `'A'`), the fingers follow non-linear physical trajectories. Handshapes during the transition do not correspond to any valid sign.
2. **Coarticulation Effects:** The physical execution of sign $i$ is heavily influenced by the departing posture of sign $i-1$ and the anticipatory posture of sign $i+1$.
3. **Kinematic Pulses in Repeated Signs:** When a signer executes identical adjacent letters (e.g. `'L'` $\to$ `'L'` in `'HELLO'`), native signers do not hold the hand static; they execute a subtle lateral displacement, a slight vertical bounce, or a momentary articulatory pulse.
4. **Velocity Dips vs. Holds:** In rapid fingerspelling, true stationary "holds" may last fewer than $100\text{ ms}$, manifesting primarily as local minima in finger joint velocity rather than extended static plateaus.

### 3.2 Strict Prohibition on Synthetic or Fabricated Continuous Data
To prevent scientific invalidity, Dataset C must consist exclusively of **genuine, unmanipulated human video recordings**. Under no circumstances shall:
- Static held-sign clips from `fingerspelling5` be concatenated or stitched together;
- Synthetic transitions (e.g. linear landmark interpolation) be treated as human kinematics;
- Artificial pseudo-transition labels be synthesized from stationary data; or
- Stationary held signs be presented as evidence of continuous signing capability.

Synthetic sequences created during Milestone 5 serve solely as software unit-test mocks for state-machine verification, not as empirical validation data.

### 3.3 Project Scope Boundary
The scope of Stage 4 is **strictly limited to fingerspelling, lexical sign-sequence assembly, and deterministic rule-based translation**. Complex whole-language ASL grammar—including non-manual facial markers, spatial grammatical indexing, directional verbs, and classifier predicates—is explicitly out of scope for Stage 4 and is not addressed by Dataset C.

---

## 4. Capture Environment and Hardware Protocol

All specifications in this section are **proposed engineering requirements** designed to standardize capture conditions across recording sessions.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Proposed Capture Environment                                    │
│                                                                                             │
│       Diffused Frontal Key Light              Diffused Fill Light                           │
│             [Light 1]                              [Light 2]                                │
│                 \                                      /                                    │
│                  \          ~45 deg          ~45 deg  /                                     │
│                   \                                  /                                      │
│                    ▼                                ▼                                       │
│                ┌────────────────────────────────────────┐                                   │
│                │           Human Signer                 │                                   │
│                │    Seated / Standing in Frame          │                                   │
│                │    Signing Space: Torso to Head        │                                   │
│                └────────────────────────────────────────┘                                   │
│                                    ▲                                                        │
│                                    │ Optical Distance: ~0.8m - 1.2m                         │
│                                    │ (Proposed setup guideline)                             │
│                                    ▼                                                        │
│                      ┌───────────────────────────┐                                          │
│                      │  Webcam / Digital Camera  │                                          │
│                      │  1080p @ 60fps Nominal    │                                          │
│                      │  Hardware Monotonic Clock │                                          │
│                      └───────────────────────────┘                                          │
│                                    │                                                        │
│                                    ▼ USB 3.0 / Direct Ingress                               │
│                      ┌───────────────────────────┐                                          │
│                      │  Capture Workstation      │                                          │
│                      │  Raw Video + Frame Sync   │                                          │
│                      └───────────────────────────┘                                          │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Capture Parameter | Proposed Specification | Category | Engineering Rationale | Validation Required |
|---|---|---|---|---|
| **Video Resolution** | 1080p ($1920 \times 1080$) nominal, 720p minimum | *Proposed guideline* | Ensures hand bounding box maintains sufficient pixel density ($\ge 200 \times 200\text{ px}$) for MediaPipe landmark tracking. | Validate landmark tracking stability across webcam sensor sizes. |
| **Nominal Frame Rate** | 60 fps target, 30 fps absolute minimum | *Proposed requirement* | At 60 fps, an $80\text{ ms}$ transition spans $\approx 5\text{ frames}$; at 30 fps, it spans only $\approx 2.4\text{ frames}$, leading to temporal aliasing. | Measure dropped frame rate and CPU load at 60 fps on capture hardware. |
| **Timestamp Capture** | Hardware monotonic clock ($\text{ms}$ precision) | *Proposed requirement* | Wall-clock time suffers from NTP adjustments and OS scheduling jitter; monotonic capture timestamps guarantee true frame delta $\Delta t$. | Verify video capture device driver provides true hardware capture timestamps. |
| **Optical Framing** | Mid-torso to crown of head, full horizontal signing corridor | *Proposed guideline* | Captures preparation movements from lap/rest, active signing space, and departures. | Establish visual framing guides for recording operators. |
| **Illumination** | Dual-point diffused frontal lighting ($>300\text{ lux}$ studio guideline) | *Proposed studio guideline* | Prevents deep finger shadows and motion blur that trigger MediaPipe tracking loss. Not an empirical model cutoff. | Measure landmark tracking confidence across lux variations ($150\text{--}600\text{ lux}$). |
| **Background** | Matte, uniform, neutral background (gray, blue, or off-white) | *Proposed guideline* | Eliminates background clutter, edge confusion, and false-positive hand detections. | Audit background interference in pilot recordings. |
| **Shutter Speed / Exposure** | Fast fixed shutter ($\ge 1/120\text{ s}$ proposed) | *Proposed guideline* | Minimizes motion blur during rapid finger transitions. | Check image sharpness on high-speed fingerspelling clips. |

---

## 5. Signer Recruitment and Cohort Design

To avoid the severe signer-overfitting observed in Stage 3 static experiments, Dataset C must be collected from a structured, diverse cohort of human signers.

### 5.1 Cohort Size & Structure
- **Signer Count:** Proposed illustrative target of **minimum 8 distinct human signers** (excluding Signer D).
- **Fluency Distribution:** Proposed recruitment across three tiers:
  1. *Native / Deaf Fluent Signers:* High-tempo signing, fluid coarticulation, natural kinematic pulses for repeated signs.
  2. *Fluent L2 Signers (Interpreters / Educators):* Clear, standardized articulatory trajectories with consistent hand orientations.
  3. *L2 Learners / Beginners:* Slower, deliberate signing with pronounced hold phases and hesitation pauses.
- **Handedness:** Representation of both right-hand dominant and left-hand dominant signers (e.g. proposed illustrative minimum of 2 left-dominant signers in cohort).

### 5.2 Demographic and Morphological Considerations
- **Sampling Principle:** The cohort must encompass diverse hand morphologies:
  - Varied finger length-to-palm ratios;
  - Diverse hand sizes (small, medium, large);
  - Varied joint flexibility and skin tones;
  - Presence of minor visual attributes (e.g. short fingernails, rings, wristwatches) to test feature invariance.
- **Classification:** Demographic factors are classified as **proposed sampling considerations** to avoid cohort-specific bias. Skin tone is recognized as one of several morphological and visual factors affecting optical tracking, not as an isolated determinant.

---

## 6. Session and Clip Organization

To enforce rigorous session isolation, recording activities must follow a strictly hierarchical organization:

```
Dataset C Ingress Hierarchy
├── Signer ID (e.g., signer_01)
│   ├── Session ID (e.g., session_20261020_01 - Day 1, Morning)
│   │   ├── Clip ID (e.g., clip_signer01_s01_word_cat_fast_001)
│   │   ├── Clip ID (e.g., clip_signer01_s01_word_hello_normal_002)
│   │   └── ...
│   ├── Session ID (e.g., session_20261024_02 - Day 5, Afternoon, Recalibrated)
│   └── Session ID (e.g., session_20261028_03 - Day 9, Lighting Variation)
└── Signer ID (e.g., signer_02) ...
```

### 6.1 Multi-Session Protocol
1. **Temporal Separation:** Every signer must participate in a **minimum of 3 distinct recording sessions** separated by at least $24\text{ hours}$ (proposed requirement).
2. **Physical Re-Setup:** Between sessions, the camera must be unmounted, re-mounted, re-framed, and re-calibrated. Signers must wear different clothing across sessions.
3. **Session Independence:** Enforces physical and environmental variability, ensuring models cannot memorize session-specific ambient features.

### 6.2 Clip Naming and Metadata Structure
Every video clip is assigned a globally unique `clip_id` conforming to the schema:
```text
clip_{signer_id}_{session_id}_{content_category}_{prompt_token}_{speed_tier}_{take_index}
Example: clip_s03_sess02_word_water_normal_001
```

---

## 7. Continuous Signing Content Specification

Continuous recordings must sample the complete articulatory space required for fingerspelling and sign sequencing.

### 7.1 Eleven Structured Recording Categories

| Category Index | Category Name | Description & Objectives | Target Count per Signer (Proposed Target) |
|---|---|---|---|
| **C1** | **Isolated Static Calibration** | Single letters held static in neutral signing space for $2\text{--}3\text{ seconds}$. Establishes baseline hand geometry and verifies backward compatibility. | 24 letters $\times$ 2 takes = 48 clips |
| **C2** | **Continuous Multi-Letter Words** | Standard English words (2 to 6+ letters) signed fluidly without artificial pauses (e.g., `CAT`, `DOG`, `HELP`, `WATER`, `PROJECT`). | 50 distinct words $\times$ 2 takes = 100 clips |
| **C3** | **Repeated Sign Sequences** | Words with identical adjacent letters (e.g., `LL` in `HELLO`, `EE` in `SEEN`, `PP` in `APPLE`, `SS` in `PASS`, `OO` in `BOOK`). Crucial for pulse detection. | 15 distinct words $\times$ 3 takes = 45 clips |
| **C4** | **Contrasting Inter-Sign Transitions** | Targeted pairs sampling contrasting transitions: fist-to-open (`S` $\to$ `B`), open-to-compact (`B` $\to$ `E`), finger-crossing (`R` $\to$ `V`). | 20 pairs $\times$ 2 takes = 40 clips |
| **C5** | **Variable Speed Tiers** | Identical words signed deliberately at three explicit tempos: Slow ($1\text{--}2\text{ signs/s}$), Normal ($2\text{--}4\text{ signs/s}$), Fast ($>4\text{ signs/s}$). | 10 words $\times$ 3 speeds $\times$ 2 takes = 60 clips |
| **C6** | **Variable Pause Durations** | Word sequences incorporating micro-pauses ($50\text{--}150\text{ ms}$), lexical inter-word pauses ($300\text{--}800\text{ ms}$), and extended pauses ($>1000\text{ ms}$). | 15 sequences $\times$ 2 takes = 30 clips |
| **C7** | **Resting Posture Ingress/Egress** | Clips beginning with hands resting in lap or at sides, rising to sign, and returning to rest. Tests idle detection and false-activation suppression. | 20 sequences $\times$ 2 takes = 40 clips |
| **C8** | **Hand Loss and Occlusion** | Intentional drops of hand below camera frame edge, face occlusions, or brief rotation away from camera. Tests missing-hand sentinel recovery. | 15 sequences $\times$ 2 takes = 30 clips |
| **C9** | **Visually Confusable Subsets** | Sequences combining high-confusion handshape groups: `{A, E, S, M, N, T}`, `{K, V, U, R}`, `{G, H}`, `{D, 1}`. | 20 sequences $\times$ 2 takes = 40 clips |
| **C10** | **Alphanumeric Sequences** | Numbers (`1` through `10`) and mixed alphanumeric sequences (e.g., zip codes, flight codes). | 15 sequences $\times$ 2 takes = 30 clips |
| **C11** | **Conversational Sign Phrases** | Common fingerspelled phrases (e.g., `HOW ARE YOU`, `THANK YOU`, `NICE TO MEET YOU`). | 10 phrases $\times$ 2 takes = 20 clips |

*Note: All clip counts above represent proposed illustrative targets subject to feasibility review during recruitment.*

---

## 8. Recording Procedure & Protocol

To ensure operational consistency across recording sessions, operators must follow a strict, standardized execution procedure.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              Standard Recording Procedure                                   │
│                                                                                             │
│  [Step 1: Calibration]      Check lighting, framing, 60fps sensor lock, monotonic clock     │
│             │                                                                               │
│             ▼                                                                               │
│  [Step 2: Signer Prep]      Review prompt cards, explain natural speed, no robotic pausing  │
│             │                                                                               │
│             ▼                                                                               │
│  [Step 3: Capture Trigger]  Start recording -> Buffer 1.0s lead-in rest posture             │
│             │                                                                               │
│             ▼                                                                               │
│  [Step 4: Active Signing]   Visual cue -> Signer executes continuous phrase naturally       │
│             │                                                                               │
│             ▼                                                                               │
│  [Step 5: Rest Lead-Out]    Return hand to lap -> Buffer 1.0s lead-out rest posture         │
│             │                                                                               │
│             ▼                                                                               │
│  [Step 6: Ingress Audit]    Verify zero dropped frames, check landmark tracking score       │
│             │                                                                               │
│             ▼                                                                               │
│  [Step 7: Checksum/Store]   Compute SHA-256, write metadata record, archive raw footage     │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Prompt Presentation:** Prompts are presented on an operator monitor positioned directly behind the camera lens, ensuring the signer maintains natural forward eye gaze without turning their head.
2. **Lead-In and Lead-Out Rest Buffers (Proposed Requirement):** Every recording clip is proposed to capture a minimum of $1.0\text{ second}$ of stationary resting posture before signing commences and $1.0\text{ second}$ after signing concludes (proposed capture requirement subject to pilot validation).
3. **Immediate Retake Criteria:** A take is immediately discarded and re-recorded if:
   - The hardware reports dropped frames during capture ($\Delta t > 1.5 \times \Delta t_{\text{nominal}}$);
   - The signer hesitates unnaturally or self-corrects mid-word;
   - An accidental hand movement occurs outside the defined camera field of view.

---

## 9. Four-Tier Annotation Schema: Specifications & Contracts

Annotations must strictly implement the M6 four-tier hierarchy. Ground truth data is structured into four mutually coherent tabular layers.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                            Four-Tier Annotation Architecture                                │
│                                                                                             │
│  Tier 4: Sequence Level   [clip_id, ordered_tokens: ('H','E','L','L','O'), target: "HELLO"] │
│  Tier 3: Transition Level [Rest->H], [H->E], [E->L], [L->L (pulse)], [L->O], [O->Rest]     │
│  Tier 2: Sign Event Level [H hold: 120-260ms], [E hold: 310-440ms], [L1 hold], [L2 hold]  │
│  Tier 1: Frame Level      Per-frame: timestamp_ms, hand_detected, landmarks, active_label   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 9.1 Tier 1 — Frame-Level Schema
Every individual frame within an admitted video clip maps to a structured JSON/Parquet record:
```json
{
  "clip_id": "clip_s01_sess01_word_hello_normal_001",
  "frame_index": 145,
  "timestamp_ms": 2416.67,
  "hand_detected": true,
  "landmark_tracking_confidence": 0.962,
  "active_tier2_sign_id": "sign_0104",
  "active_tier3_trans_id": null,
  "frame_class_label": "L",
  "is_transition": false
}
```
If the frame falls within an articulatory transition:
`active_tier2_sign_id: null`, `active_tier3_trans_id: "trans_0088"`, `frame_class_label: "TRANSITION"`, `is_transition: true`.

If no hand is detected in frame:
`hand_detected: false`, `landmark_tracking_confidence: 0.0`, `active_tier2_sign_id: null`, `active_tier3_trans_id: null`, `frame_class_label: "NO_HAND"`, `is_transition: false`.

### 9.2 Tier 2 — Sign-Level Schema (Discrete Sign Events)
Defines the physical hold epoch during which finger posture stabilizes into a target sign configuration:
```json
{
  "sign_id": "sign_0104",
  "clip_id": "clip_s01_sess01_word_hello_normal_001",
  "label": "L",
  "start_frame": 138,
  "end_frame": 162,
  "start_timestamp_ms": 2300.00,
  "end_timestamp_ms": 2700.00,
  "hold_duration_ms": 400.00,
  "qc_status": "VERIFIED_CONSENSUS",
  "annotation_source": "DUAL_PASS_AUDITED"
}
```

### 9.3 Tier 3 — Transition-Level Schema (Kinematic Trajectories)
Defines the kinematic movement epoch connecting adjacent signs or rest states:
```json
{
  "transition_id": "trans_0088",
  "clip_id": "clip_s01_sess01_word_hello_normal_001",
  "start_frame": 121,
  "end_frame": 137,
  "start_timestamp_ms": 2016.67,
  "end_timestamp_ms": 2283.33,
  "duration_ms": 266.66,
  "preceding_sign_id": "sign_0103",
  "preceding_label": "E",
  "succeeding_sign_id": "sign_0104",
  "succeeding_label": "L",
  "transition_type": "INTER_SIGN"
}
```
Valid `transition_type` values:
- `INTER_SIGN`: Movement connecting two distinct consecutive letter handshapes.
- `REPEATED_SIGN_PULSE`: Kinematic re-articulation dip/bounce connecting two identical letters.
- `ENTRY_FROM_REST`: Movement from lap/neutral rest into the initial sign.
- `EXIT_TO_REST`: Movement from final sign back to lap/neutral rest.
- `COGNITIVE_PAUSE`: Stationary hand held in neutral signing space during thought/hesitation.

### 9.4 Tier 4 — Sequence-Level Schema (Lexical Targets)
Defines sequence-level ground truth and clip-level metadata:
```json
{
  "clip_id": "clip_s01_sess01_word_hello_normal_001",
  "signer_id": "signer_01",
  "session_id": "session_20261020_01",
  "ordered_sign_ids": ["sign_0102", "sign_0103", "sign_0104", "sign_0105", "sign_0106"],
  "ordered_sign_labels": ["H", "E", "L", "L", "O"],
  "lexical_target": "HELLO",
  "total_frames": 310,
  "total_duration_ms": 5166.67,
  "nominal_fps": 60.0,
  "video_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
}
```

---

## 10. Repeated-Sign Annotation Protocol

Accurately modeling repeated signs (e.g. `'L'` $\to$ `'L'` in `'HELLO'`, `'E'` $\to$ `'E'` in `'SEEN'`) is a critical architectural requirement established in M5 and M6.

### 10.1 Multi-Entity Representation Invariant
- Under this protocol, **each repeated sign is an entirely separate, independent physical event**.
- In the sequence `'HELLO'`, the two `'L'` handshapes produce two discrete Tier 2 entities: `sign_0104` ($L_1$) and `sign_0105` ($L_2$).
- The interval between them is explicitly annotated as a Tier 3 transition with `transition_type = "REPEATED_SIGN_PULSE"`.
- **Terminology Invariant:** Legitimate repeated signs are preserved as discrete physical sign events. Consecutive identical window predictions spanning a single continuous hold are consolidated by the `SignSegmenter` state machine, while distinct consecutive articulations are maintained as separate events in sequence order.

### 10.2 Disambiguation of Three Operational Concepts
To eliminate ongoing confusion, three distinct operational concepts are formally distinguished:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                       Disambiguation of Repeated Sign Concepts                              │
│                                                                                             │
│  1. Legitimate Repeated Sign (Physical Reality):                                            │
│     Signer articulates L, performs a kinematic bounce/pulse, articulates L again.           │
│     -> Annotated as: [Sign L1] -> [Transition PULSE] -> [Sign L2]                           │
│     -> Emitted sequence: ('L', 'L')                                                         │
│                                                                                             │
│  2. Redundant Sliding-Window Predictions (Algorithm Artifact):                              │
│     A single static hold of 'L' spanning 15 frames produces 15 consecutive predictions.     │
│     -> Consolidated by M5 SignSegmenter state machine into ONE DecodedSign.                 │
│     -> Emitted sequence: ('L')                                                              │
│                                                                                             │
│  3. Accidental Duplicate Emission (System Failure Mode):                                    │
│     A micro-flicker in confidence during one hold causes the segmenter to finalize, exit,  │
│     and immediately re-enter, emitting two 'L's from one physical hold.                     │
│     -> Mitigated by M5 hysteresis exit counter and minimum dead-time refractory period.     │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 11. Annotation Tooling, Training, and Quality Control

High-fidelity continuous ground truth requires specialized video annotation software, trained human annotators, and quantifiable inter-annotator agreement standards.

### 11.1 Annotation Tooling Functional Requirements
The annotation platform selected or configured for Dataset C must support:
1. **Multi-Track Timeline Visualization:** Simultaneous display of raw video, synchronized 3D landmark skeleton overlay, optical velocity curves, and four annotation tracks.
2. **Frame-Accurate Scrubbing:** Sub-frame scrubbing, 0.25x / 0.5x slow-motion playback, and keyboard-driven boundary snapping.
3. **Kinematic Velocity Overlay:** Automatic computation and display of landmark velocity peaks ($\frac{d\mathbf{x}}{dt}$) to assist annotators in identifying physical hold boundaries and repeated-sign pulses.
4. **Automated Structural Linting:** In-tool validation preventing overlapping Tier 2 intervals, unlabeled frame gaps, or mismatched Tier 4 lexical target strings.

### 11.2 Annotator Training & Certification
1. **Curriculum:** Annotators must complete a comprehensive training module on ASL fingerspelling phonology, MediaPipe tracking artifacts, and the four-tier schema.
2. **Certification Benchmark:** Prior to working on production clips, candidate annotators must label a standardized 15-clip calibration set. Certification requires:
   - Sign label agreement Cohen's Kappa $\kappa \ge 0.92$;
   - Temporal boundary overlap $\text{tIoU} \ge 0.85$ against expert consensus.

### 11.3 Dual-Pass Review & Consensus Arbitration
1. **Pass 1 (Primary Labeling):** Primary annotator creates onset, offset, transition, and sequence labels.
2. **Pass 2 (Independent Audit):** Senior linguistics reviewer inspects all boundaries, verifies confusable signs, and flags discrepancies exceeding boundary tolerance ($\Delta t > \pm 50\text{ ms}$).
3. **Consensus Arbitration:** Flagged clips are reviewed in a three-party arbitration session. If consensus cannot be achieved, the clip is tagged `QUARANTINED_UNRESOLVED` and excluded from model splits.

### 11.4 Inter-Annotator Agreement Metrics (Proposed Quality Gates)

| Metric | Proposed Evaluation Target | Category | Engineering Rationale |
|---|---|---|---|
| **Cohen's Kappa ($\kappa$)** | $\kappa \ge 0.90$ across all 24 letter classes | *Proposed QC gate* | Assures high label semantic reliability across human annotators. |
| **Temporal IoU ($\text{tIoU}$)** | Mean $\text{tIoU} \ge 0.80$ for Tier 2 sign hold intervals | *Proposed QC gate* | Ensures tight physical hold boundary consistency. |
| **Boundary Offset Tolerance** | $\le \pm 3\text{ frames}$ ($\pm 50\text{ ms}$ at 60 fps) | *Proposed guideline* | Reflects the realistic limit of human visual onset detection. |
| **Repeated-Sign Pulse Agreement** | $\ge 95\%$ agreement on presence of Tier 3 pulse | *Proposed QC gate* | Critical to prevent repeated sign collapse in ground truth. |

---

## 12. Dataset Manifest, Versioning, and Provenance

To guarantee complete reproducibility, Dataset C must be governed by an immutable manifest and SHA-256 integrity hashing.

### 12.1 Manifest Schema (`dataset_c_manifest.json`)

#### **ILLUSTRATIVE MANIFEST EXAMPLE — NOT ACTUAL DATASET C**

> [!NOTE]
> This block is an illustrative JSON template showing the manifest schema. Dataset C does not exist yet; no files have been recorded, processed, or hashed.

```json
{
  "manifest_version": "1.0.0",
  "dataset_id": "dataset_c_illustrative_only",
  "created_at": "<UNKNOWN_UNTIL_CAPTURE>",
  "git_baseline": "<APPROVED_BASELINE>",
  "total_signers": "<PROPOSED_TARGET_SIGNER_COUNT>",
  "total_sessions": "<PROPOSED_TARGET_SESSION_COUNT>",
  "total_clips": "<PROPOSED_TARGET_CLIP_COUNT>",
  "total_tokens": "<PROPOSED_TARGET_TOKEN_COUNT>",
  "total_frames": "<UNKNOWN_UNTIL_CAPTURE>",
  "nominal_fps": "<PROPOSED_TARGET>",
  "partition_summary": {
    "train_clips": "<PROPOSED_TARGET>",
    "val_clips": "<PROPOSED_TARGET>",
    "test_clips": "<PROPOSED_TARGET>"
  },
  "clips": [
    {
      "clip_id": "<ILLUSTRATIVE_CLIP_ID>",
      "video_relative_path": "<ILLUSTRATIVE_PATH>",
      "video_file_size_bytes": "<UNKNOWN_UNTIL_CAPTURE>",
      "video_sha256": "<ILLUSTRATIVE_HASH_DO_NOT_USE>",
      "landmarks_relative_path": "<ILLUSTRATIVE_PATH>",
      "landmarks_file_size_bytes": "<UNKNOWN_UNTIL_CAPTURE>",
      "landmarks_sha256": "<ILLUSTRATIVE_HASH_DO_NOT_USE>",
      "annotations_relative_path": "<ILLUSTRATIVE_PATH>",
      "annotations_file_size_bytes": "<UNKNOWN_UNTIL_CAPTURE>",
      "annotations_sha256": "<ILLUSTRATIVE_HASH_DO_NOT_USE>",
      "split_partition": "<ILLUSTRATIVE_SPLIT>",
      "qc_state": "<ILLUSTRATIVE_STATE>"
    }
  ]
}
```

### 12.2 Provenance & Versioning Rules
1. **Immutable Artifact Hashing:** Raw video files, extracted landmark parquet tables, and annotation files must each be recorded with their SHA-256 hash. Any byte-level alteration invalidates the manifest.
2. **Semantic Dataset Versioning:** Releases follow semantic data versioning (`vMAJOR.MINOR.PATCH`). Adding new signers or altering split partitions triggers a MAJOR bump. Adding clips to existing signers triggers a MINOR bump. Correcting annotation boundaries triggers a PATCH bump.

---

## 13. Data Split Architecture & Leakage Prevention

Dataset C strictly inherits the hierarchical partitioning rule established in M6:

$$\mathbf{SIGNER} \longrightarrow \mathbf{SESSION} \longrightarrow \mathbf{CLIP} \longrightarrow \mathbf{WINDOW}$$

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Hierarchical Partitioning Policy                                │
│                                                                                             │
│      Signer Cohort (e.g. 8 Signers - Proposed Illustrative Allocation)                      │
│      ├── Train Signers:        {Signer 01, Signer 02, Signer 03, Signer 04, Signer 05}     │
│      ├── Validation Signer:    {Signer 06}                                                  │
│      ├── Held-Out Test Signer: {Signer 07, Signer 08}                                       │
│      └── PERMANENTLY SEALED:   {Signer D} (Deterministic Domain-Level Sequestration)        │
│                                                                                             │
│      Within Train Signers: Partitioned strictly by SESSION -> CLIP -> WINDOW                │
│      Zero overlapping sliding windows may EVER cross split boundaries                       │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 13.1 Strict Prohibition on Random Window Splitting
In temporal sequence processing, sliding windows ($W=12$, stride $S=1$) extracted from a video clip share $W-1$ ($91.7\%$) identical frames with adjacent windows. **If windows or frames are partitioned randomly, identical frames are exposed to both training and test sets, causing catastrophic data leakage and invalidating all benchmark results.** 

Windowing must occur strictly *after* clip-level partitioning.

### 13.2 Partitioning Invariants
1. **Signer Isolation (Primary Gate):** $\text{Signers}_{\text{Train}} \cap \text{Signers}_{\text{Val}} \cap \text{Signers}_{\text{Test}} = \emptyset$.
2. **Normalization Isolation:** Scalers, normalizers, and PCA projections must be computed strictly on the Training split. Applying scalers fit on the full dataset is strictly prohibited.
3. **Augmentation Isolation:** Landmark augmentations must be generated dynamically online within the training loader only.
4. **Hyperparameter Isolation:** Model selection, hysteresis thresholds, and segmentation parameters must be calibrated strictly on the Validation partition. The Test partition must be evaluated exactly once.

---

## 14. Security & Governance: Signer D Sequestration

### 14.1 Authoritative Terminology Standard
This protocol strictly enforces the approved project governance terminology:

> **"deterministic domain-level Signer D sequestration invariant"**

The protection is enforced strictly through architectural boundary decoupling, domain assertions, and dataset loading invariants, without reliance on mathematical cipher suites.

### 14.2 Sequestration Enforcement Rules
1. **Permanent Sequestration:** Signer D remains permanently sealed in cold storage.
2. **Absolute Non-Access:** M7 planning, future Dataset C collection, annotation tooling, and model development must NEVER open, inspect, transform, train on, validate against, or test on Signer D data.
3. **No Automatic Unsealing:** Any future utilization of Signer D is **never automatic**. It requires separate, explicit governance review and operator authorization following full verification across all Dataset C test signers.

---

## 15. Proposed Dataset C Admission, Rejection, and Quarantine Criteria

> [!NOTE]
> The admission, rejection, and quarantine criteria below are proposed engineering rules designed for Dataset C quality control. They are unvalidated proposals subject to pilot calibration and formal approval before Dataset C collection begins.

To ensure that only high-quality recordings enter the model development pipeline, clips must satisfy formal admission rules.

### 15.1 Admission Criteria
A recording clip is formally marked `ADMITTED` in the dataset manifest if and only if:
1. **Hardware Clock Integrity:** Timestamps are strictly monotonic ($t_k - t_{k-1} > 0$) with zero negative deltas.
2. **Dropped Frame Rate:** Total dropped frames $\le 1.0\%$; zero occurrences of $>2$ consecutive dropped frames.
3. **Landmark Tracking Quality:** MediaPipe landmark tracking confidence $\ge 0.80$ on $\ge 95\%$ of active signing frames.
4. **Dual-Pass Verification:** Tier 2 and Tier 3 annotations have passed Pass 2 verification with $\text{tIoU} \ge 0.80$.
5. **Repeated Sign Integrity:** All repeated sign instances have explicit Tier 3 transition pulses.
6. **Lead-In/Lead-Out Buffers:** Minimum $1.0\text{ s}$ of resting posture before and after active signing (proposed admission requirement subject to pilot validation).

### 15.2 Rejection and Quarantine Criteria
- **`QUARANTINED_CORRUPT`:** Clips exhibiting timestamp inversions, video codec errors, or $>1.0\%$ dropped frames are quarantined immediately.
- **`QUARANTINED_DISAGREEMENT`:** Clips with unresolvable annotator disagreement ($\kappa < 0.85$ or $\text{tIoU} < 0.70$) after arbitration are quarantined from training and evaluation.
- **`QUARANTINED_TRACKING_FAILURE`:** Clips where MediaPipe loses tracking on $>10\%$ of active frames due to lighting or occlusion are quarantined.

---

## 16. Data Privacy, Ethics, and Consent Considerations

Human data collection must strictly comply with ethical and privacy standards:
1. **Informed Consent:** Every participating signer must execute an informed consent agreement outlining data usage, storage, and dissemination.
2. **Face Blurring / De-Identification:** If raw video recordings are shared externally, face regions outside the lower jaw/mouth must be blurred or cropped to preserve signer anonymity, while retaining the upper torso signing space.
3. **Biometric Data Protection:** Hand landmark coordinates are classified as sensitive biometric trajectory data. Raw video and landmark parquets must reside on encrypted storage with role-based access control.
4. **Right of Revocation:** Signers maintain the right to withdraw consent prior to model release, prompting clip deletion from training manifests.

---

## 17. Future Milestone 8 (M8) Handoff Contract

The following table specifies the proposed Dataset C data structures and handoff specification for M8, subject to M7 approval and pilot validation:

| Artifact / Interface | Format / Contract | Emitted / Consumed Entity | Handoff Role in M8 |
|---|---|---|---|
| `dataset_c_manifest.json` | JSON Schema v1.0.0 | Manifest record | Dataset discovery, partition splits, SHA-256 integrity verification |
| `raw_video/` | H.264 MP4 (60 fps) | Raw frames ($1920 \times 1080$) | Ground truth visual reference and quality audit |
| `landmarks/` | Parquet tables | `TemporalFrameInput` (M1) | Input landmarks ($N=21$, 3D coordinates + confidence) |
| `TemporalWindowBuilder` | Python Service (M2) | `TemporalWindow` (M2) | Window generation; M8 may evaluate window sizes selected under its separately approved experimental protocol; candidate values may include $W \in \{8, 12, 16, 24\}$ (proposed experimental candidates, not validated requirements) |
| `annotations/tier1_frame.json` | JSON Schema Tier 1 | Frame-level classes | Frame-level classification supervision |
| `annotations/tier2_events.json` | JSON Schema Tier 2 | Sign hold intervals | Evaluation of M5 `SignSegmenter` segmentation boundaries |
| `annotations/tier3_transitions.json` | JSON Schema Tier 3 | Transition events | Coarticulation and repeated-sign pulse evaluation |
| `annotations/tier4_sequences.json` | JSON Schema Tier 4 | Lexical targets / tokens | Evaluation of M5 `TranslationPort` lexical translations |

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                              M7 to M8 Handoff Boundary                                      │
│                                                                                             │
│  M7 Deliverables (Frozen Dataset C Package):                                                │
│  ├── dataset_c_manifest.json         (Manifest: clip metadata, splits, SHA-256 hashes)      │
│  ├── raw_video/                      (Raw MP4 continuous recordings)                        │
│  ├── landmarks/                      (Parquet tables: 21 3D landmarks + confidences)        │
│  │   └── Emits: TemporalFrameInput   (Conforms strictly to M1 domain contract)              │
│  └── annotations/                    (JSON records: Tiers 1, 2, 3, 4)                       │
│      ├── Tier 1: Frame classes       (frame_index, active_sign_id, is_transition)           │
│      ├── Tier 2: Sign events         (sign_id, label, start_ms, end_ms, hold_duration)     │
│      ├── Tier 3: Transitions         (transition_id, type, preceding, succeeding)           │
│      └── Tier 4: Sequence targets    (ordered_tokens: tuple[str, ...], lexical_target)      │
│                                                                                             │
│  M8 Consumption Contract:                                                                   │
│  - M8 loads TemporalFrameInput via M1 ReaderContract                                        │
│  - M8 generates TemporalWindow via M2 TemporalWindowBuilder (candidate W in {8, 12, 16, 24})  │
│  - M8 trains/benchmarks models via M3 TemporalModelPort                                     │
│  - M8 evaluates segmentation via M5 SignSegmenter against Tier 2 ground truth               │
│  - M8 evaluates translation via M5 TranslationPort against Tier 4 lexical targets           │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 17.1 Immutable Contract Guarantees for M8
- M8 shall **not** redefine dataset schemas, manifest formats, or annotation tiers.
- M8 shall consume `TemporalFrameInput` entities adhering strictly to Stage 4 M1.
- M8 shall consume `TemporalWindow` entities constructed via Stage 4 M2 `TemporalWindowBuilder`. M8 may evaluate window sizes selected under its separately approved experimental protocol; candidate values may include $W \in \{8, 12, 16, 24\}$ (proposed experimental candidates, not validated requirements).
- M8 shall evaluate candidate models adhering strictly to Stage 4 M3 `TemporalModelPort`.
- M8 shall pass emitted sequences to Stage 4 M5 `SignSegmenter` and `TranslationPort` without interface changes, preserving the exact M5 `TranslationResult` contract fields (`translation_id`, `sequence_id`, `text`, `is_partial`, `engine_name`, `latency_ms`, `validation_state`, `metadata`) without adding any generic confidence field.

---

## 18. Known Limitations

1. **Lack of Non-Manual Markers:** Dataset C captures upper-body hand kinematics only. Non-manual grammatical markers (facial grammar, mouth morphemes, head tilts) are not captured or annotated.
2. **Webcam Optical Limitations:** Standard 60 fps webcams introduce rolling-shutter artifacts during extremely rapid finger motions.
3. **Annotation Subjectivity:** The physical transition boundary between a decaying hold and an emerging transition contains an unavoidable human ambiguity window ($\approx 30\text{--}50\text{ ms}$).
4. **Signer Fluency Heterogeneity:** Small cohort sizes ($N \approx 8$) cannot capture the complete sociological, regional, and kinematic diversity of the signing population.
5. **Artificial Studio Setting:** Studio recording conditions cannot replicate all real-world environmental challenges (backlit windows, moving visual distractions, variable camera angles).

---

## 19. Open Research & Engineering Questions

The following questions are identified for empirical investigation during future milestones. None of these questions may be resolved without measured empirical evidence:

1. **Optimal High-Speed Ingress:** Can standard consumer-grade USB 3.0 webcams maintain a stable 60 fps capture stream without dropped frames under sustained 15-minute recording sessions?
2. **Velocity Threshold Calibration:** What is the precise mathematical formula and threshold for finger joint velocity ($\frac{d\mathbf{x}}{dt}$) that best automates Tier 2 onset/offset boundary snapping?
3. **Repeated Sign Pulse Generalization:** Do kinematic pulses in repeated signs generalize across signers, or do individual signers employ idiosyncratic ballistic mechanisms (bounce vs. lateral slide vs. hold)?
4. **Transition Duration Distribution:** What is the empirical distribution of transition durations across the 24 static letter pairs, and does a global average exist?
5. **Minimum Cohort Generalization Threshold:** What is the minimum number of human signers required in training before cross-signer Macro F1 reaches asymptotic saturation on continuous fingerspelling?
6. **Annotation Ergonomics Platform:** Does an existing open-source tool (e.g. ELAN, Label Studio, VIA) satisfy all multi-track velocity overlay requirements, or is a specialized lightweight web annotator required?

---

## 20. Tentative Future Roadmap

The following future milestones are **planning proposals and do not constitute approved milestone specifications**. Implementation of future milestones must not begin without formal authorization.

- **Future Milestone 7 (Current Milestone):** Continuous Dataset C Collection & Annotation Protocol (Planning Only).
- **Future Milestone 8 (Planning Proposal):** Continuous Temporal Model Benchmarking (Training & Evaluation of TCN, GRU, Temporal MLP on Dataset C).
- **Future Milestone 9 (Planning Proposal):** Real-Time Streaming Segmentation Optimization (Live WebSocket backpressure, latency optimization, UI integration).
- **Future Milestone 10 (Planning Proposal):** Full Pipeline Integration & Independent Verification (End-to-end continuous benchmark; authorized Signer D unsealing gate).

---

## 21. Document Change History

| Version | Date | Status | Description |
|---|---|---|---|
| **1.0.0** | 2026-09-19 | PLANNING ONLY — PENDING SENIOR LEAD REVIEW | Initial architectural design specification for Stage 4 Milestone 7 (M7). Defines capture protocol, cohort design, 11 continuous recording categories, four-tier annotation schema, repeated-sign disambiguation, dual-pass quality control, dataset manifest schema, leakage-safe partitioning, Signer D sequestration governance, and the future M8 handoff contract. Strictly planning only: zero code, zero tests, zero models, zero experiments, zero Dataset C collection, zero Signer D access, zero commit, zero tag, zero push. |
| **1.1.0** | 2026-09-19 | PLANNING ONLY — PENDING SENIOR LEAD REVIEW | Revision v1.1.0 following Senior Lead review: (1) Harmonized lead-in / lead-out resting buffer to consistent 1.0s proposed requirement subject to pilot validation (§8, §15); (2) Replaced illustrative manifest with explicitly labeled synthetic placeholder template (<PROPOSED_TARGET_SEQUENCE_COUNT>, <ILLUSTRATIVE_HASH_DO_NOT_USE>, <UNKNOWN_UNTIL_CAPTURE>) in §12.1; (3) Qualified Section 17 handoff language to proposed Dataset C data structures and handoff specification subject to M7 approval and pilot validation; (4) Qualified M8 candidate window sizes W in {8, 12, 16, 24} as proposed experimental candidates, not validated requirements (§17); (5) Qualified Section 15 admission, rejection, and quarantine criteria with explicit note stating they are unvalidated proposed engineering rules subject to pilot calibration. Strictly planning only: zero code, zero tests, zero models, zero experiments, zero Dataset C collection, zero Signer D access, zero commit, zero tag, zero push. |

---
*End of Stage 4 Milestone 7 Continuous Dataset C Collection & Annotation Protocol Plan.*
