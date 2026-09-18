# Stage 4 Milestone 6: Continuous Signing Data & Temporal Evaluation Architecture Plan

**Document Version:** 1.1.0  
**Milestone:** Stage 4 Milestone 6 (M6) — Architecture & Design Specification  
**Status:** PLANNING ONLY — PENDING SENIOR LEAD REVIEW (ZERO IMPLEMENTATION AUTHORIZED)  
**Parent Architecture:** [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
**Baseline Implementation:** Stage 4 M5 Approved Commit `57cb9f5b7d9e115d36ebb9cdd1dfa3fe27673c28` (Tag: `stage4-m5`)  
**Author:** Antigravity (Implementation Engineer)  
**Reviewer:** ChatGPT (Senior Architecture / ML / QA Lead)  
**Operator / Approver:** User  

---

## 1. Executive Summary

### 1.1 Purpose of Milestone 6
Stage 4 Milestone 6 (M6) defines the formal architecture, data collection requirements, multi-tier annotation protocols, leakage-safe partitioning rules, and evaluation metrics required to transition the ASL Translator from a stationary held-sign experimental regime to genuine continuous temporal signing.

Following the successful completion and approval of:
- **Milestone 4 (M4):** Empirical evaluation demonstrating that causal temporal modeling provides substantial spatial-temporal filtering for MediaPipe landmark optical jitter on stationary held signs; and
- **Milestone 5 (M5):** Architectural formalization of the deterministic temporal translation pipeline (`TemporalPredictionPacket` $\to$ `TemporalDecoder` $\to$ `SignSegmenter` $\to$ `DecodedSign` / `SignSequence` $\to$ `TranslationPort` $\to$ `RuleBasedTranslationAdapter` $\to$ `TranslationResult`),

a critical scientific boundary exists: **Neither M4 nor M5 establishes readiness for genuine continuous sign recognition, dynamic articulatory transitions, or natural language translation.** The current empirical evidence is strictly derived from isolated, stationary held-sign recordings.

Milestone 6 bridges this divide by establishing the definitive architectural blueprint for future continuous temporal data (Dataset C) and its evaluation framework, without implementing code, collecting datasets, or training models prematurely.

### 1.2 Explicit Non-Performance Disclaimer
**This document makes zero claims of real-world continuous sign recognition performance.** No continuous signing data has been captured, annotated, or evaluated within this project. All numerical parameters, architectural estimates, and evaluation thresholds specified herein are explicitly categorized as either *existing validated facts* (from M4/M5 baselines), *provisional*, *proposed*, or *requiring empirical calibration*.

---

## 2. Current Baseline & Scientific Continuity

### 2.1 Current Approved Git Baseline
- **HEAD Commit:** `57cb9f5b7d9e115d36ebb9cdd1dfa3fe27673c28`
- **Annotated Tag:** `stage4-m5`
- **Commit Message:** `stage4: M5 deterministic translation baseline`
- **Preceding Milestone Deliverables:**
  - **M1 (`stage4-m1`):** Immutable temporal domain entities (`TemporalFrameInput`, `TemporalSequence`), domain validation rules, dataset reader contracts, and `SignerSplitDefinition` with deterministic domain-level Signer D sequestration invariant.
  - **M2 (`stage4-m2`):** Causal temporal sliding window pipeline (`TemporalWindow`, `TemporalWindowBuilder`, `TemporalWindowService`), strict missing-hand sentinel propagation, and deterministic sliding window generation.
  - **M3 (`stage4-m3`):** Framework-independent temporal representations (`FeatureVectorTemporalRepresentation` $\to [W, 111]$, `LandmarkTemporalRepresentation` $\to [W, 63]$), typed ingress tensor `TemporalModelInput`, and `TemporalModelPort` abstraction.
  - **M4 (`stage4-m4`):** Empirical evaluation of temporal model architectures on stationary held signs under the signer-held-out protocol (`EXP-A1 TemporalMLP` achieved Val Macro F1 $0.9639$, Worst Recall $0.7849$, Mean Latency $0.529\text{ ms}$, Artifact Size $1.450\text{ MB}$, passing all four experimental production gates on stationary held signs).
  - **M5 (`stage4-m5`):** Complete deterministic temporal decoding, hysteresis stabilization, sign segmentation state machine, immutable `SignSequence` generation, and rule-based translation adapter verified under 70 unit tests and 10 synthetic end-to-end verification suites.

### 2.2 Relevant M4 Findings vs. Limitations
The M4 empirical report established the following verified findings:
1. **Measured Fact (M4):** Moving from static frame classification ($W=1$) to temporal window modeling ($W=12$) reduced temporal prediction flip rate from $1.87\%$ to $0.09\%$ on stationary held signs.
2. **Measured Fact (M4):** Temporal modeling acts as an effective spatial-temporal filter for MediaPipe optical landmark jitter on stationary held hands.
3. **Severe Limitation (M4):** The static dataset (`fingerspelling5`) contains exclusively static, isolated held signs recorded by holding a single letter pose for multiple frames. The dataset contains **zero natural inter-sign transitions, zero coarticulation, zero multi-sign words, and zero continuous sentences.**
4. **Architectural Implication:** High validation accuracy on stationary held signs ($0.9639$ Macro F1) does **not** indicate that the model or pipeline can detect or segment signs in a continuous video stream where signs evolve dynamically through space and time. M4 EXP-A1 is historical validation evidence for stationary held signs only and is not described as a winner, superior, or continuous-sign model.

### 2.3 Authoritative M5 Translation Pipeline Contract
M5 implemented and verified the deterministic processing chain:
```
TemporalPredictionPacket (from TemporalModelPort)
  │
  ▼
TemporalDecoder (hysteresis: min_consecutive_frames, enter/exit thresholds)
  │
  ▼
SignSegmenter (state machine: IDLE -> CANDIDATE -> CONFIRMED -> STABILIZED)
  │
  ▼
DecodedSign (immutable event: sign_id, label, start_ms, end_ms, confidence, hold_duration_ms)
  │
  ▼
SignSequence (immutable sequence: tuple[DecodedSign, ...], preserves repeated signs)
  │
  ▼
TranslationPort (abstract domain boundary: translate(sequence: SignSequence) -> TranslationResult)
  │
  ▼
RuleBasedTranslationAdapter (lexicon matching + fingerspelling assembly)
  │
  ▼
TranslationResult (translation_id, sequence_id, text, is_partial, engine_name, latency_ms, validation_state, metadata)
```

The authoritative `TranslationResult` domain model contains exactly:
- `translation_id: str`: Unique translation event identifier.
- `sequence_id: str`: Identifier of the source `SignSequence`.
- `text: str`: Translated natural language text.
- `is_partial: bool`: True if translation is streaming/incomplete.
- `engine_name: str`: Identifier of the translation engine (e.g. `'RuleBasedTranslationAdapter'`).
- `latency_ms: float`: Execution latency in milliseconds.
- `validation_state: str`: Structural/semantic validation state (`'VALIDATED'`, `'FALLBACK'`, `'UNVALIDATED'`).
- `metadata: dict[str, str]`: Provenance and engine-specific metrics (e.g. `token_count`, `dictionary_match`).

`TranslationResult` contains **no generic confidence field, no source_sequence field, and no latency_summary field.**

The `TranslationPort` contract is strictly:
```python
def translate(self, sequence: SignSequence) -> TranslationResult: ...
```
No additional parameters or alternative interfaces are permitted.

### 2.4 Validated vs. Unvalidated Capabilities
To maintain strict scientific integrity, all system capabilities are separated into measured facts vs. unvalidated aspects:

| Capability / Component | Validation Status | Evidence Base |
|---|---|---|
| Temporal window extraction ($W=12$, causal) | **Validated Fact** | M2 approved test suite / milestone verification |
| Representation generation ($[W, 111]$, $[W, 63]$) | **Validated Fact** | M3 approved test suite / milestone verification |
| Optical jitter suppression on stationary held signs | **Validated Fact** | M4 EXP-A1 empirical evaluation on held signs |
| Signer-held-out split isolation (Signers A, B, C, E) | **Validated Fact** | M1/M4 dataset verification |
| Deterministic domain-level Signer D sequestration invariant | **Validated Fact** | Sealed invariant across M1–M5 |
| Temporal decoding state machine & hysteresis | **Validated Fact** (software contract on synthetic sequences) | M5 test suite (70 tests passed, synthetic data only) |
| Rule-based fingerspelling & dictionary lookup | **Validated Fact** (software contract on synthetic sequences) | M5 test suite (70 tests passed, synthetic data only) |
| Dynamic sign boundary detection in continuous human video | **Unvalidated** | Requires Dataset C continuous human recordings |
| Inter-sign transition modeling & rejection | **Unvalidated** | Requires Dataset C continuous human recordings |
| Coarticulation handling across adjacent signs | **Unvalidated** | Requires Dataset C continuous human recordings |
| Natural repeated sign discrimination | **Unvalidated** | Requires Dataset C continuous human recordings |
| End-to-end streaming latency with live camera | **Unvalidated** | Requires real-time WebSocket benchmark |
| Out-of-vocabulary handling during live streaming | **Unvalidated** | Requires continuous evaluation benchmark |

### 2.5 Strict Ban on Synthetic Data as Empirical Evidence
Synthetic sign sequences, generated in M5 via synthetic frame generation or deterministic state sequencing, serve **exclusively** as software contract and state machine verifications. 

Under no circumstances shall:
- Independent static held-sign clips be stitched together to simulate continuous signing;
- Synthetic transitions (linear landmark interpolations) be treated as genuine human kinematic trajectories;
- Pseudo-transition labels be manufactured from static data; or
- Synthetic sequences be cited as evidence of continuous signing recognition accuracy.

Genuine temporal validation mandates physical, human-recorded continuous signing data.

---

## 3. Dataset C Requirements: Capture & Signers

Dataset C is the designated FUTURE continuous temporal signing dataset required to validate dynamic ASL fingerspelling and sign sequences. All specifications below are classified as proposed requirements or requirements subject to empirical calibration.

### 3.1 Sensor & Capture Requirements

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                               Dataset C Capture Pipeline                                    │
│                                                                                             │
│  Camera Hardware      Capture Service         MediaPipe Vision         Domain Extraction    │
│  ┌──────────────┐    ┌──────────────┐        ┌────────────────┐       ┌─────────────────┐   │
│  │ 1080p / 60fps│───▶│ Monotonic    │───────▶│ Hands Pipeline │──────▶│ TemporalFrame   │   │
│  │ Global/Roll  │    │ Hardware     │        │ 21 Landmarks   │       │ Input           │   │
│  │ (Proposed)   │    │ Timestamps   │        │ 3D + Confidences       │ Strict Sentinel │   │
│  └──────────────┘    └──────────────┘        └────────────────┘       └─────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Capture Parameter | Proposed Specification | Category | Engineering Rationale | Validation Required |
|---|---|---|---|---|
| **Nominal Frame Rate** | 60 fps (target), 30 fps (minimum acceptable) | *Proposed requirement* | Higher frame rates provide greater temporal resolution for short articulatory transitions ($80\text{--}150\text{ ms}$). | Verify MediaPipe tracking stability and dropped frame rate at 60 fps across target hardware. |
| **Timestamp Mechanism** | Hardware monotonic timestamps ($\text{ms}$) | *Proposed requirement* | Prevents wall-clock skew, jitter, and clock-reset artifacts in sliding window generation. | Verify capture device driver exposes monotonic frame capture timestamps. |
| **Spatial Resolution** | 1080p ($1920 \times 1080$) nominal, 720p min | *Proposed guideline* | Provides adequate pixel density for hand bounding boxes at typical desktop distances ($0.5\text{--}1.0\text{ m}$). | Verify landmark jitter vs. resolution trade-off across webcam models. |
| **Field of View (FoV)** | Full upper torso and signing space | *Proposed guideline* | Captures preparatory movements, rest postures in lap, and transition movements into neutral space. | Verify framing guidelines during pilot recording sessions. |
| **Lighting & Environment** | Uniform, diffused frontal lighting ($>300\text{ lux}$ guideline), non-cluttered background | *Proposed studio guideline* | Minimizes optical flow artifacts and shadow-induced tracking dropouts. Not an established model cutoff threshold. | Calibrate landmark confidence distribution across lighting variations. |
| **Landmark Extractor** | MediaPipe Hands (v0.10+), `static_image_mode=False` | *Proposed requirement* | Allows MediaPipe internal tracking heuristics across sequential frames. Does not assume flawless internal filtering. | Benchmark tracking latency, jitter, and failure rates against M1/M3 contracts on continuous video. |
| **Handedness Protocol** | Right-dominant, Left-dominant, and Bi-manual subsets | *Proposed requirement* | ASL fingerspelling is typically unimanual using dominant hand. Both dominant hands must be represented. | Measure model invariance or required mirroring normalization. |
| **Dropped Frame Policy** | Invalidate clip if $>2$ consecutive dropped frames or $>2\%$ total | *Proposed filter* | Sliding window assumes approximately uniform temporal spacing. Large gaps degrade velocity features. | Validate impact of frame drops on temporal feature extraction via pilot data. |
| **Missing-Hand Policy** | Strict sentinel propagation (`hand_detected=False`, empty landmarks) | *Existing Validated Fact* | Conforms strictly to M1 `TemporalFrameInput` and M2 missing-hand propagation rules. No imputation or zero-padding. | Verified by M1/M2 test suites. |

### 3.2 Signer Cohort & Session Requirements

To support robust cross-signer generalization, Dataset C must incorporate a diverse, multi-session human cohort:

| Parameter | Proposed Specification | Category | Engineering Rationale | Validation Required |
|---|---|---|---|---|
| **Signer Count** | Minimum 8 distinct signers (excluding Signer D) | *Proposed illustrative cohort* | Provides an adequate cohort size for initial multi-signer training, validation, and testing. | Assess recruitment feasibility and signer diversity. |
| **Demographic Diversity** | Diverse cohort covering varied hand morphologies, skin tones, finger proportions, and joint structures | *Proposed sampling consideration* | Ensures landmark extraction and geometric features generalize across morphological variations. Skin tone is one of several morphological factors. | Evaluate landmark tracking confidence across diverse morphological groups. |
| **Signing Fluency** | Native signers, fluent deaf signers, and L2 learners | *Proposed sampling consideration* | Captures variation between fluid coarticulated signing and deliberate, separated signing. | Classify recordings by signer fluency tier for subgroup analysis. |
| **Signing Speed** | Three speed tiers: Slow, Normal, Fast | *Proposed experimental categories* | Captures variable velocity profiles to evaluate segmentation robustness. | Empirically calibrate speed tier boundaries from recorded hold/transition durations. |
| **Multi-Session Capture** | Minimum 3 distinct recording sessions per signer separated by $>24\text{ hours}$ | *Proposed requirement* | Prevents session-specific confounding factors (clothing, exact position, ambient lighting). | Session ID metadata tracking in clip manifests. |
| **Session Independence** | Camera re-positioned and lighting re-verified per session | *Proposed guideline* | Enforces physical session variability in addition to metadata separation. | Verified during dataset ingestion audit. |

---

## 4. Continuous Signing Content Specification

Continuous signing recordings must systematically sample the articulatory space of fingerspelling and sign sequencing.

### 4.1 Required Content Categories
Dataset C must contain 11 structured recording categories:

1. **Isolated Static Signs (Calibration Baseline):**
   - Single letters held in neutral space for $2\text{--}3\text{ seconds}$ (illustrative duration).
   - Purpose: Verifies backward compatibility with Stage 3/M4 models and provides per-signer morphological references.
2. **Continuous Multi-Letter Words (Fingerspelling):**
   - Natural fingerspelling of standard 2-, 3-, 4-, 5-, and 6+-letter words (e.g., `CAT`, `DOG`, `HELP`, `WATER`, `ASL`).
   - Words signed continuously as fluid motor units without artificial pausing.
3. **Repeated Letter Sequences (Crucial Kinematic Edge Case):**
   - Words containing adjacent identical letters: `L` $\to$ `L` (`HELLO`), `E` $\to$ `E` (`SEEN`), `P` $\to$ `P` (`APPLE`), `S` $\to$ `S` (`PASS`), `O` $\to$ `O` (`BOOK`).
   - Natural human execution: fluent signers either perform a subtle lateral displacement, a slight opening/closing pulse, or a momentary deceleration. The architecture must resolve these as distinct sign events.
4. **Natural Inter-Sign Transitions (Coarticulation Trajectories):**
   - Systematic coverage of phonologically contrasting transitions:
     - Fist to open hand (e.g., `S` $\to$ `B`, `A` $\to$ `5`);
     - Open hand to compact (e.g., `B` $\to$ `E`, `5` $\to$ `O`);
     - Finger crossings and rotations (e.g., `R` $\to$ `V`, `K` $\to$ `P`, `G` $\to$ `H`).
5. **Variable Pause Intervals:**
   - Intra-word micro-pauses (illustrative: $50\text{--}150\text{ ms}$);
   - Inter-word lexical pauses (illustrative: $300\text{--}800\text{ ms}$);
   - Conversational hesitations / thinking pauses (illustrative: $>1000\text{ ms}$).
   - All timing ranges are proposed observational estimates subject to empirical calibration.
6. **Dynamic Speed Variation:**
   - Pairs of clips where the same word is fingerspelled deliberately (slow) versus conversationally (normal) versus rapidly (fast).
7. **Resting Posture & Boundary Ingress/Egress:**
   - Clips beginning with hands resting in lap or at sides, moving into neutral space to sign, and returning to rest.
   - Purpose: Validates idle detection and prevents false activations during hand raising/lowering.
8. **Hand Disappearance, Reappearance & Occlusion:**
   - Intentional drops of the hand below camera frame edge, face occlusions, or brief hand turns away from camera.
   - Purpose: Tests missing-hand sentinel handling and hysteresis recovery in the segmenter.
9. **Difficult & Visually Confusable Pairs:**
   - Explicit sequences containing high-confusion subsets identified in Stage 3:
     - `{A, E, S, M, N, T}` (compact fist configurations);
     - `{K, V, U, R}` (two-finger upright configurations);
     - `{G, H}` (horizontal pointing configurations);
     - `{D, 1}` (index finger configurations).
10. **Number Sequences & Alphanumeric Mixtures:**
    - Fingerspelled numbers (`1` through `10`) and mixed alphanumeric sequences (e.g., addresses, codes).
11. **Common Conversational Phrases & Sign Sequences:**
    - Common fingerspelled phrases (e.g., `HOW ARE YOU`, `THANK YOU`, `NICE TO MEET YOU`).

### 4.2 Project Scope Boundary
The current architectural scope of Stage 4 is **strictly limited to fingerspelling, lexical sign sequence assembly, and rule-based translation**. Full American Sign Language (ASL) grammar—which incorporates non-manual markers (facial expressions, head tilts), spatial indexing, directional verbs, classifier predicates, and complex simultaneous morphology—is **not** part of this milestone and is not claimed by this architecture.

---

## 5. Multi-Tier Annotation Schema

To support both frame-level temporal modeling and event-level segmentation evaluation, Dataset C must implement an explicit, four-tier hierarchical annotation schema.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Multi-Tier Annotation Schema                                    │
│                                                                                             │
│  Tier 4: Sequence-Level (Clip metadata, ordered tokens: ['H','E','L','L','O'], target: HELLO)│
│  Tier 3: Transition-Level (Trajectories: Rest->H, H->E, E->L, L->L (pulse), L->O, O->Rest)  │
│  Tier 2: Sign-Level (Discrete events: [H hold], [E hold], [L1 hold], [L2 hold], [O hold])    │
│  Tier 1: Frame-Level (Per-frame: index, timestamp_ms, hand_detected, landmarks, class_id)   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 5.1 Tier 1: Frame-Level Schema
Every individual video frame is associated with an immutable tabular record:
```json
{
  "frame_index": 142,
  "timestamp_ms": 2366.67,
  "signer_id": "signer_a",
  "session_id": "session_20261015_01",
  "clip_id": "clip_hello_normal_003",
  "hand_detected": true,
  "landmark_tracking_confidence": 0.945,
  "active_sign_id": "sign_0042",
  "frame_class_label": "L",
  "is_transition": false
}
```
If no hand is detected:
`hand_detected: false`, `landmark_tracking_confidence: 0.0`, `active_sign_id: null`, `frame_class_label: "NO_HAND"`, `is_transition: false`.

### 5.2 Tier 2: Sign-Level Schema (Discrete Sign Events)
Represents the stable hold phase of each articulated sign:
```json
{
  "sign_id": "sign_0042",
  "clip_id": "clip_hello_normal_003",
  "label": "L",
  "start_frame": 135,
  "end_frame": 158,
  "start_timestamp_ms": 2250.00,
  "end_timestamp_ms": 2633.33,
  "hold_duration_ms": 383.33,
  "annotation_quality": "HIGH",
  "annotation_source": "CONSENSUS_EXPERT"
}
```

### 5.3 Tier 3: Transition-Level Schema (Kinematic Trajectories)
Represents the dynamic physical movement between adjacent signs or between rest postures and signs:
```json
{
  "transition_id": "trans_0031",
  "clip_id": "clip_hello_normal_003",
  "start_frame": 118,
  "end_frame": 134,
  "start_timestamp_ms": 1966.67,
  "end_timestamp_ms": 2233.33,
  "duration_ms": 266.66,
  "preceding_sign_id": "sign_0041",
  "preceding_label": "E",
  "succeeding_sign_id": "sign_0042",
  "succeeding_label": "L",
  "transition_type": "INTER_SIGN"
}
```
Valid `transition_type` values:
- `INTER_SIGN`: Movement between two distinct consecutive signs.
- `REPEATED_SIGN_PULSE`: Kinematic re-articulation dip/bounce between two identical signs.
- `ENTRY_FROM_REST`: Movement from lap/neutral rest into the initial sign.
- `EXIT_TO_REST`: Movement from final sign back to lap/neutral rest.
- `COGNITIVE_PAUSE`: Hand held stationary in neutral space without clear sign morphology.

### 5.4 Tier 4: Sequence-Level Schema (Lexical Targets)
Represents the ground truth sequence for an entire recording clip:
```json
{
  "clip_id": "clip_hello_normal_003",
  "signer_id": "signer_a",
  "session_id": "session_20261015_01",
  "ordered_sign_ids": ["sign_0040", "sign_0041", "sign_0042", "sign_0043", "sign_0044"],
  "ordered_sign_labels": ["H", "E", "L", "L", "O"],
  "lexical_target": "HELLO",
  "total_frames": 280,
  "total_duration_ms": 4666.67,
  "nominal_fps": 60.0
}
```

### 5.5 Legitimate Repeated Signs Representation
A critical failure mode in continuous sequence recognition is the unintentional merging of adjacent identical signs. 
- In the sequence `'HELLO'`, the sequence contains two distinct instances of `'L'`: `sign_0042` and `sign_0043`.
- Under this schema, **each repeated sign is an entirely independent entity** with a unique `sign_id`, discrete temporal boundaries, and an intervening `REPEATED_SIGN_PULSE` transition.
- **Terminology Invariant:** Repeated signs are preserved as distinct physical sign events. Consecutive redundant window predictions spanning a single continuous hold are consolidated by the `SignSegmenter`, while distinct consecutive articulations are maintained as separate events in sequence order.

---

## 6. Annotation Quality Control & Inter-Annotator Agreement

High-fidelity continuous temporal evaluation requires strict annotation protocols and measurable agreement standards.

### 6.1 Annotator Protocol & Boundary Guidelines
1. **Hold Phase Definition:** The onset of a sign (`start_frame`) is defined as the first frame where fingers reach their target configuration and velocity drops below an empirical threshold. The offset (`end_frame`) is the frame where fingers first begin opening/closing or moving away toward the subsequent posture.
2. **Transition Definition:** The epoch between the offset of sign $i$ and the onset of sign $i+1$.
3. **Dual-Pass Review:**
   - **Pass 1 (Primary Labeling):** Trained annotator sets preliminary onset, offset, and label boundaries using temporal video annotation tooling.
   - **Pass 2 (Verification & Audit):** Senior ASL linguistics reviewer audits boundaries, verifies difficult sign classifications, and resolves edge cases.
4. **Arbitration Protocol:** Disagreements exceeding boundary tolerance are flagged for consensus review. If consensus cannot be achieved, the clip is quarantined from primary evaluation splits.

### 6.2 Boundary Tolerance & Proposed Quality Gates

| QC Metric | Proposed Specification | Category | Engineering Rationale | Validation Required |
|---|---|---|---|---|
| **Boundary Tolerance ($\Delta t_{\text{tol}}$)** | $\pm 3\text{ frames}$ ($\pm 50\text{ ms}$ at 60 fps) | *Proposed guideline* | Captures expected human perception and frame sampling ambiguity. | Measure annotator boundary standard deviation on pilot continuous clips. |
| **Inter-Annotator Agreement (Labels)** | Cohen's Kappa $\kappa \ge 0.90$ | *Proposed gate* | Target agreement level to ensure unambiguous class labeling. | Benchmark dual-annotated pilot subset across all sign classes. |
| **Temporal Boundary Agreement (IoU)** | Temporal Intersection-over-Union $\text{tIoU} \ge 0.80$ | *Proposed gate* | Target consistency standard for physical hold boundaries across annotators. | Evaluate tIoU distribution between Pass 1 and Pass 2 annotators. |
| **Uncertain Label Policy** | Segments with $\kappa < 0.80$ flagged as `UNCERTAIN` | *Proposed policy* | Prevents ambiguous articulatory noise from corrupting benchmark splits. | Audit frequency of `UNCERTAIN` tags across pilot recordings. |

All QC thresholds above are proposed future gates subject to empirical calibration. None are established project facts.

---

## 7. Data Split Architecture & Leakage Prevention

To prevent cross-split leakage, Dataset C must enforce a strict, hierarchical partitioning architecture:

$$\mathbf{SIGNER} \longrightarrow \mathbf{SESSION} \longrightarrow \mathbf{CLIP} \longrightarrow \mathbf{WINDOW}$$

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Hierarchical Partitioning Policy                                │
│                                                                                             │
│      Signer Cohort (e.g. 8 signers - Proposed Illustrative Example)                         │
│      ├── Train Signers:        {Signers 1, 2, 3, 4, 5}  (Proposed allocation)               │
│      ├── Validation Signer:    {Signer 6}               (Proposed allocation)               │
│      ├── Held-Out Test Signer: {Signers 7, 8}           (Proposed allocation)               │
│      └── PERMANENTLY SEALED:   {Signer D} (Deterministic Domain-Level Sequestration)        │
│                                                                                             │
│      Within Train Signers: Partitioned by SESSION -> CLIP -> WINDOW                         │
│      Zero overlapping sliding windows may EVER cross split boundaries                       │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 7.1 Split Hierarchy Enforcement Rules
1. **Signer Isolation (Primary Boundary):**
   - A human signer assigned to the Training set must **never** appear in the Validation or Test sets.
   - Cross-signer generalization is the fundamental performance requirement for production ASL recognition.
   - The allocation `5 train / 1 validation / 2 test` is a **proposed illustrative allocation** subject to final experimental design, not an approved final split.
2. **Session Isolation (Secondary Boundary):**
   - In experiments studying within-signer temporal adaptation, distinct recording sessions (separated by days) must serve as the split boundary. Never split consecutive clips from the same session across train and validation.
3. **Clip Isolation (Tertiary Boundary):**
   - Individual continuous signing recordings (`clip_id`) must reside wholly within a single split partition.
4. **Window Isolation (Quaternary Boundary):**
   - Overlapping temporal sliding windows generated by M2 `TemporalWindowBuilder` from a single clip must strictly inherit the split assignment of their parent clip. **Windows from the same clip must never be partitioned across splits.**

### 7.2 Exhaustive Split Leakage Vector Analysis

| Leakage Vector | Mechanism of Potential Failure | Prevention & Mitigation Strategy | Validation Status |
|---|---|---|---|
| **Temporal Window Overlap** | Sliding windows with stride $S < W$ share $W-S$ identical frames. Splitting windows randomly results in extensive identical frame exposure across splits. | Hard constraint: Windowing occurs strictly *after* clip-level partitioning. Splitting is performed exclusively on `signer_id` and `clip_id`. | Conforms to M2 architecture; zero window leakage permitted. |
| **Feature Normalization Leakage** | Computing normalization statistics (mean, variance, min, max) over the entire dataset prior to splitting. | Fit all scalers, normalizers, and PCA projections strictly on the Training split. Apply frozen parameters to Val/Test. | Verified in Stage 3/M1 pipelines. |
| **Data Augmentation Leakage** | Generating augmented variants of a clip/window and placing original in Train and augmented in Val/Test. | Augmentation is executed dynamically online strictly within the Training batch loader. Never augment offline across splits. | Verified in Stage 3 landmark augmenter. |
| **Kinematic Label Leakage** | Using future frame labels or sequence-level lexical targets to inform causal window predictions. | Models and decoders strictly consume causal windows (frames $t-W+1$ to $t$). Downstream sequence targets are masked during frame prediction. | Enforced by M2 `TemporalWindow` causality contract. |
| **Hyperparameter Tuning Leakage** | Calibrating decoder thresholds (e.g., `min_consecutive_frames`, `enter_threshold`) on the Test set. | All decoder, hysteresis, and segmentation thresholds are tuned strictly on the Validation split. Test split is evaluated exactly once. | Strict protocol requirement. |

### 7.3 Signer D Sequestration Governance
Pursuant to the **deterministic domain-level Signer D sequestration invariant**:
- Signer D remains permanently sealed in cold storage.
- Signer D must never be loaded, inspected, transformed, trained on, validated against, or accessed during M6 planning, Dataset C specification, or future model development.
- All Dataset C continuous signing data and testing strategies are designed around newly recruited signers. 
- Any future unsealing of Signer D is **never automatic** and requires separate, explicit governance review and operator authorization following complete multi-signer verification.

---

## 8. Windowing and Temporal Representation Integration

Milestone 6 integrates directly with the approved Stage 4 M2 and M3 temporal pipeline interfaces.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                            Temporal Data Flow Architecture                                  │
│                                                                                             │
│  Continuous Video Stream                                                                    │
│      │                                                                                      │
│      ▼                                                                                      │
│  TemporalFrameInput (M1)   {frame_index, timestamp_ms, hand_detected, landmarks}            │
│      │                                                                                      │
│      ▼                                                                                      │
│  TemporalWindowBuilder (M2){sliding window, causal, strictly enforces no future frames}     │
│      │                                                                                      │
│      ▼                                                                                      │
│  TemporalWindow (M2)       {window_id, frames: tuple[TemporalFrameInput, ...], W}           │
│      │                                                                                      │
│      ▼                                                                                      │
│  FeatureVectorTemporalRepresentation (M3)                                                   │
│      │                     Transforms landmarks to geometric feature vectors [W, 111]       │
│      ▼                                                                                      │
│  TemporalModelInput (M3)   {tensor: [W, 111], window_metadata}                              │
│      │                                                                                      │
│      ▼                                                                                      │
│  TemporalModelPort (M3)    {predict(input: TemporalModelInput) -> TemporalPredictionPacket} │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 8.1 Window Length & Stride Considerations
- **Historical Baseline (M4):** M4 established $W=12$ ($366.7\text{ ms}$ at 30 fps, $200.0\text{ ms}$ at 60 fps) with stride $S=1$ as a validated configuration on stationary held signs.
- **Continuous Signing Reality:** 
  - Signs in continuous streams evolve dynamically with variable hold durations and transitional coarticulation.
  - A fixed window will frequently span both a transition and a hold phase (a "mixed window").
- **Engineering Specification:** **The historical $W=12$ configuration is NOT claimed as optimal for continuous sign recognition.** Proposed candidate window lengths $W \in [8, 12, 16, 24]$ ($133\text{--}400\text{ ms}$ at 60 fps) are **proposed experimental candidates** requiring systematic empirical comparison on continuous signing data.

### 8.2 Strict Causality & Timestamp Continuity
1. **Causal Invariant:** All production sliding windows are strictly causal:
   $$\text{Window}(t) = \left\{ \text{Frame}(t - W + 1), \text{Frame}(t - W + 2), \dots, \text{Frame}(t) \right\}$$
   No future frames ($t+1, t+2, \dots$) are accessible to the window builder, guaranteeing that the pipeline operates identically in offline evaluation and live production streaming.
2. **Timestamp Continuity Verification:** `TemporalWindowBuilder` must verify monotonic timestamp progression:
   $$t_{k} - t_{k-1} > 0, \quad \forall k \in [1, W-1]$$
   If a timestamp gap exceeds expected tolerances ($\Delta t > 1.5 \times \Delta t_{\text{nominal}}$), the window builder must handle the discontinuity explicitly (buffer purge or discontinuity flag).

---

## 9. Temporal Segmentation Evaluation Architecture

In continuous sign recognition, frame-level classification accuracy is completely insufficient to evaluate whether signs are correctly bounded, extracted, and emitted. M6 establishes an event-level segmentation evaluation methodology for the M5 `SignSegmenter`.

### 9.1 Frame-Level vs. Event-Level Evaluation
- **Frame-Level Evaluation:** Measures whether individual frames or windows are classified with the correct label. A model can achieve high frame accuracy while failing to segment signs (e.g. emitting duplicate events or failing to detect sign boundaries).
- **Event-Level Evaluation:** Evaluates discrete detected sign events against ground truth sign intervals:
  $$\text{Ground Truth Event: } G_i = (\text{label}_i, t_{\text{start}, i}, t_{\text{end}, i})$$
  $$\text{Detected Event: } D_j = (\text{label}_j, t_{\text{start}, j}, t_{\text{end}, j})$$

### 9.2 Event-Level Matching & Proposed Conventions
A detected sign event $D_j$ matches a ground truth sign event $G_i$ if and only if:
1. $\text{label}(D_j) == \text{label}(G_i)$; and
2. Temporal Overlap meets the Temporal Intersection-over-Union (tIoU) criterion:
   $$\text{tIoU}(D_j, G_i) = \frac{|D_j \cap G_i|}{|D_j \cup G_i|} \ge \theta_{\text{tIoU}}$$

The threshold $\theta_{\text{tIoU}} = 0.50$ is a **proposed evaluation convention** standard in action segmentation literature, not an established project result.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                            Temporal Segmentation Matching                                   │
│                                                                                             │
│  Ground Truth:          [==== Sign L1 ====]           [==== Sign L2 ====]                   │
│                                                                                             │
│  Matched Detection:     [=== Detected L1 ===]         [=== Detected L2 ===]                 │
│                         (tIoU >= 0.50: TRUE POSITIVE) (tIoU >= 0.50: TRUE POSITIVE)        │
│                                                                                             │
│  Over-Segmentation:     [== Det L1 ==][== Det L1 ==]  (1 True Positive + 1 False Insertion) │
│                                                                                             │
│  Missed Sign:           [                  ]          (DELETION / False Negative)           │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 9.3 Proposed Event-Level Metrics
- **Segment Precision ($P_{\text{seg}}$):** $\frac{TP_{\text{events}}}{TP_{\text{events}} + FP_{\text{events}}}$
- **Segment Recall ($R_{\text{seg}}$):** $\frac{TP_{\text{events}}}{TP_{\text{events}} + FN_{\text{events}}}$
- **Segment F1 ($F1_{\text{seg}}$):** $2 \cdot \frac{P_{\text{seg}} \cdot R_{\text{seg}}}{P_{\text{seg}} + R_{\text{seg}}}$
- **Mean Absolute Boundary Error ($\text{MAE}_{\text{boundary}}$):** Average temporal error (ms) between detected and ground truth onset/offset boundaries.

---

## 10. Continuous Recognition Evaluation Hierarchy

The project evaluation framework is structured into four distinct, non-overlapping metric layers:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                               Four-Tier Evaluation Layers                                   │
│                                                                                             │
│  Tier 4: Translation Level (Lexical match rate, Word Error Rate (WER), Levenshtein dist)    │
│  Tier 3: Sequence Level    (Sign Error Rate (SER), Insertions, Deletions, Substitutions)    │
│  Tier 2: Event Level       (Segment Precision, Segment Recall, Segment F1, Boundary Error)  │
│  Tier 1: Frame Level       (Frame Macro F1, Worst-Class Recall, Expected Calibration Error) │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 10.1 Tier 1: Frame- and Window-Level Metrics
- **Validation Macro F1:** Mean of F1 scores across all sign classes.
- **Worst-Class Recall:** Identifies minority or high-confusion signs.
- **Frame Confusion Matrix:** Evaluates frame-wise classification error distributions.
- **Expected Calibration Error (ECE):** Evaluates reliability of model softmax confidences.

### 10.2 Tier 2: Event- and Sign-Level Metrics
- Evaluated via Section 9: $P_{\text{seg}}$, $R_{\text{seg}}$, $F1_{\text{seg}}$ at $\text{tIoU} \ge 0.50$ across proposed speed tiers.

### 10.3 Tier 3: Sequence-Level Metrics
Evaluates the complete emitted sign sequence against ground truth using Levenshtein edit distance:

$$\text{Sign Error Rate (SER)} = \frac{S + D + I}{N} \times 100\%$$

Where $S$ = substitutions, $D$ = deletions, $I$ = insertions, and $N$ = ground truth signs.
- **Exact Sequence Match Rate:** Fraction of video clips where emitted sequence matches ground truth exactly ($S=0, D=0, I=0$).

### 10.4 Tier 4: Translation-Level Metrics
Evaluates the final output of `TranslationPort` (`RuleBasedTranslationAdapter`):
- **Word Error Rate (WER):** Levenshtein edit distance over whitespace-delimited words.
- **Lexical Exact Match Rate:** Fraction of fingerspelled words correctly assembled into their target lexical representation.
- **Character Error Rate (CER):** Character substitutions in reconstructed words.

**Explicit Qualification:** Zero continuous recognition metrics have been measured in this project to date. All metrics above are proposed future evaluation standards.

---

## 11. Candidate Continuous Temporal Model Baselines

When genuine continuous temporal data (Dataset C) becomes available, multiple temporal modeling architectures must be systematically evaluated. **This document maintains strict architectural neutrality. No architecture is declared best, superior, optimal, winner, or recommended prior to empirical benchmarking.**

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                       Candidate Continuous Temporal Model Architectures                     │
│                                                                                             │
│  1. Static Baseline + M5 Decoder     [Frame: 111] ──▶ MLP ──▶ Hysteresis Decoder            │
│  2. Temporal Feature Pooling         [W, 111] ──────▶ Mean/Max Pool ──▶ Linear Classifier   │
│  3. Causal Temporal ConvNet (TCN)    [W, 111] ──────▶ Dilated Causal 1D Convolutions        │
│  4. Causal Recurrent Unit (GRU)      [W, 111] ──────▶ Causal Unidirectional GRU Cell        │
│  5. Temporal MLP (M4 EXP-A1)         [W, 111] ──────▶ Flatten [1332] ──▶ Dense MLP Layers   │
│  6. CTC Sequence Model               Continuous ────▶ Causal Encoder ──▶ CTC Loss           │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 11.1 Systematic Architectural Comparison

| Architecture Candidate | Input Ingress | Temporal Processing Mechanism | Parameter Scale (Estimate) | Latency Profile | Theoretical Continuous Signing Trade-Off |
|---|---|---|---|---|---|
| **1. Static Frame Classifier + M5 Decoder** | $[1, 111]$ | No internal temporal model; relies on M5 `TemporalDecoder` hysteresis. | $\approx 25\text{k}$ (*illustrative estimate*) | $<0.1\text{ ms}$ (*illustrative estimate*) | Low compute; cannot model articulatory velocity or transition dynamics internally. |
| **2. Temporal Feature Pooling** | $[W, 111]$ | Moving window average/max pooling over time followed by shallow MLP. | $\approx 30\text{k}$ (*illustrative estimate*) | $<0.2\text{ ms}$ (*illustrative estimate*) | Simple smoothing; destroys sequential ordering and kinematic trajectory. |
| **3. Causal Temporal ConvNet (TCN)** | $[W, 111]$ | Stacked dilated 1D causal convolutions with residual connections. | $\approx 50\text{k}\text{--}150\text{k}$ (*illustrative estimate*) | $<1.0\text{ ms}$ (*illustrative estimate*) | High receptive field with strict causality; parallelizable; effective at multi-scale patterns. |
| **4. Causal Recurrent Unit (GRU)** | $[W, 111]$ | Unidirectional causal Gated Recurrent Unit tracking hidden state. | $\approx 40\text{k}\text{--}100\text{k}$ (*illustrative estimate*) | $<0.8\text{ ms}$ (*illustrative estimate*) | Natural stateful tracking; sensitive to long pauses unless reset. |
| **5. Causal Temporal MLP (M4 A1)** | $[W, 111] \to [1332]$ | Flattens fixed temporal window into concatenated feature vector. | $189\text{k}$ (*measured M4 artifact*) | $0.529\text{ ms}$ (*measured on stationary M4 data only; continuous latency requires measurement*) | Validated jitter filter on stationary signs; fixed window may be inflexible to continuous speed variations. |
| **6. CTC Sequence Encoder** | Stream | Connectionist Temporal Classification loss over unsegmented feature frames. | $\approx 200\text{k}\text{--}500\text{k}$ (*illustrative estimate*) | $1.5\text{--}5.0\text{ ms}$ (*illustrative estimate*) | Eliminates explicit segmentation boundaries; requires large continuous datasets to converge. |

### 11.2 Historical Context of M4 EXP-A1 Evidence
The M4 EXP-A1 Temporal MLP ($[W=12, 111]$, Val Macro F1 $0.9639$, Mean Latency $0.529\text{ ms}$) is cited **strictly as historical evidence of spatial-temporal jitter filtering on stationary held signs**. It does not constitute evidence of continuous sign recognition performance. All future continuous model performance and latency values require new empirical measurement on Dataset C.

---

## 12. M5 Integration Contract Preservation

Milestone 6 strictly preserves the approved, committed, and tagged Stage 4 Milestone 5 deterministic translation interfaces.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                            Preserved M5 Translation Pipeline                                │
│                                                                                             │
│  TemporalModelPort                                                                          │
│         │                                                                                   │
│         ▼                                                                                   │
│  TemporalPredictionPacket (sign_probabilities, active_class, frame_confidence, timestamp_ms)│
│         │                                                                                   │
│         ▼                                                                                   │
│  TemporalDecoder          (hysteresis filter, entry/exit thresholds, hold counters)         │
│         │                                                                                   │
│         ▼                                                                                   │
│  SignSegmenter            (state machine: transitions, boundary emission, pulse detection)  │
│         │                                                                                   │
│         ▼                                                                                   │
│  DecodedSign              (sign_id, label, start_ms, end_ms, confidence, hold_duration_ms)  │
│         │                                                                                   │
│         ▼                                                                                   │
│  SignSequence             (tuple[DecodedSign, ...], preserves repeated signs, immutable)    │
│         │                                                                                   │
│         ▼                                                                                   │
│  TranslationPort          (abstract application port: translate(sequence: SignSequence))    │
│         │                                                                                   │
│         ▼                                                                                   │
│  RuleBasedTranslationAdapter (lexicon matching, fingerspelling word assembly)               │
│         │                                                                                   │
│         ▼                                                                                   │
│  TranslationResult        (translation_id, sequence_id, text, is_partial, engine_name,      │
│                            latency_ms, validation_state, metadata)                          │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 12.1 Authoritative Interface Invariants
1. **DecodedSign:** Remains an immutable domain entity with fields `sign_id`, `label`, `start_time_ms`, `end_time_ms`, `confidence`, `hold_duration_ms`.
2. **SignSequence:** Remains an immutable sequence wrapper over `tuple[DecodedSign, ...]` with deterministic equality, length, indexing, and iteration.
3. **TranslationPort:** Remains the single application port abstracting all translation implementations with contract:
   ```python
   def translate(self, sequence: SignSequence) -> TranslationResult: ...
   ```
   Zero additional method parameters.
4. **RuleBasedTranslationAdapter:** Remains the approved baseline adapter implementing `TranslationPort`.
5. **TranslationResult:** Preserves the approved M5 domain contract:
   - `translation_id: str`
   - `sequence_id: str`
   - `text: str`
   - `is_partial: bool`
   - `engine_name: str`
   - `latency_ms: float`
   - `validation_state: str` (`'VALIDATED'`, `'FALLBACK'`, `'UNVALIDATED'`)
   - `metadata: dict[str, str]`
   There is NO generic confidence field, NO source_sequence field, and NO latency_summary field.
6. **Zero Code Changes:** No M5 source code, schemas, or tests are modified in M6.
7. **No Neural / LLM Translation:** M6 does not introduce neural sequence-to-sequence or Large Language Model translation.

---

## 13. Future Translation Data Architecture

If the project expands beyond deterministic fingerspelling word assembly to continuous phrase or sentence translation, explicit annotation separation is mandatory.

### 13.1 Clear Separation of Semantic Layers
To prevent compounding error ambiguity, future translation datasets must decouple three distinct layers:
1. **Sign Token Sequence (Kinematic Layer):** The precise sequence of physical signs executed by the signer (e.g. `["H", "E", "L", "L", "O"]` in fingerspelling).
2. **Lexical Normalization (Vocabulary Layer):** Standardized English lexical tokens mapped directly from sign tokens.
3. **Natural Language Translation Target (Linguistic Layer):** Grammatical English sentence.

### 13.2 Future LLM Adapter Boundary Invariants
If Large Language Models (LLMs) are evaluated in future milestones for sequence-to-text grammar reordering, they must strictly adhere to the **Six LLM Boundary Invariants** established in M5:
1. **Port Decoupling Invariant:** Any LLM must reside strictly behind `TranslationPort` as an optional infrastructure adapter. The core domain and segmenter must have zero dependency on LLM libraries.
2. **Deterministic Fallback Invariant:** The system must always support instant fallback to `RuleBasedTranslationAdapter` if the LLM fails, times out, or yields invalid syntax.
3. **Traceability Principle:** LLM adapters must record prompt metadata and translation mappings in `TranslationResult.metadata`. Automated end-to-end semantic guarantees are explicitly disclaimed due to non-deterministic generative properties.
4. **Strict Architectural Sequestration:** LLMs must never be used for temporal feature extraction, sliding window processing, sign classification, or temporal segmentation.
5. **Independent Review & Approval Gate:** Any future LLM integration requires dedicated architectural review, safety evaluation, and latency auditing before implementation.
6. **Low-Latency Streaming Budget:** Any LLM adapter must operate within an approved latency ceiling without stalling the real-time UI/API event loop.

---

## 14. Real-Time Streaming Pipeline & Operational Challenges

The future production data pipeline connects live camera input to the UI/API client:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                            Production Streaming Data Pipeline                               │
│                                                                                             │
│  [Webcam / Browser Client]                                                                  │
│         │ (Video Frame Capture @ 60fps proposed target)                                     │
│         ▼                                                                                   │
│  [MediaPipe Hands Vision Worker]                                                            │
│         │ (21 Landmarks + Tracking Confidences)                                             │
│         ▼                                                                                   │
│  [WebSocket Transport Layer]                                                                │
│         │ (JSON / Binary Landmarks Payload)                                                 │
│         ▼                                                                                   │
│  [Backend Ingress Buffer & Timestamp Validator]                                             │
│         │ (Checks Monotonicity, Discards Out-of-Order Frames)                               │
│         ▼                                                                                   │
│  [TemporalFrameInput Factory]                                                               │
│         │                                                                                   │
│         ▼                                                                                   │
│  [TemporalWindowBuilder (M2)] ──▶ Ring Buffer [W]                                           │
│         │                                                                                   │
│         ▼                                                                                   │
│  [TemporalModelPort (M3)]     ──▶ Inference Engine (ONNX / Torch Causal Model)              │
│         │                                                                                   │
│         ▼                                                                                   │
│  [TemporalDecoder (M5)]       ──▶ Hysteresis Filter & Probability Smoothing                 │
│         │                                                                                   │
│         ▼                                                                                   │
│  [SignSegmenter (M5)]         ──▶ State Machine (Emits DecodedSign on Hold Offset)          │
│         │                                                                                   │
│         ▼                                                                                   │
│  [SignSequence Accumulator]   ──▶ Builds Immutable SignSequence                             │
│         │                                                                                   │
│         ▼                                                                                   │
│  [TranslationPort (M5)]       ──▶ RuleBasedTranslationAdapter                               │
│         │                                                                                   │
│         ▼                                                                                   │
│  [WebSocket Emission / UI]    ──▶ Emits TranslationResult to Client                         │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 14.1 Operational Challenges & Pipeline Mitigations
1. **Ring Buffering:** Ingress frames are stored in a fixed-capacity ring buffer ($2 \times W$ frames proposed guideline). Oldest frames are overwritten if downstream processing lags.
2. **Backpressure Management:** If model inference or serialization exceeds frame interval, the pipeline drops intermediate sliding windows rather than queuing stale frames.
3. **Dropped Frames & Timestamp Drift:** Frame arrival timestamps are validated against monotonic clock. Gaps exceeding threshold trigger window boundary invalidation.
4. **Transient Hand Loss:** Hand loss for short bursts ($<3$ frames proposed guideline) is treated as temporary tracking occlusion; segmenter enters candidate pause state. Persistent loss triggers segmenter finalization.
5. **Out-of-Order Frame Detection:** Frames arriving with $t \le t_{\text{last}}$ are rejected immediately at transport ingress.
6. **Latency Measurement Boundaries:**
   $$\text{Total Latency} = \Delta t_{\text{capture}} + \Delta t_{\text{landmarks}} + \Delta t_{\text{transport}} + \Delta t_{\text{window}} + \Delta t_{\text{inference}} + \Delta t_{\text{decode}} + \Delta t_{\text{segment}} + \Delta t_{\text{translate}} + \Delta t_{\text{emit}}$$
   **Explicit Distinction:** M4 measured isolated model inference latency ($0.529\text{ ms}$ for EXP-A1 on stationary signs). Full end-to-end streaming latency involves all nine stages above and **has not been measured in live deployment; all future production latency values are unvalidated estimates.**

---

## 15. Authoritative Failure Modes Table

The following single, unified authoritative table documents all 18 distinct operational and temporal failure modes identified for continuous signing.

| Failure Mode | Likely Root Cause | Detection / Metric | Mitigation Strategy | Validation Status |
|---|---|---|---|---|
| **1. No Hand Present** | User is not in front of camera or hands resting out of frame. | `hand_detected == False`, empty landmark list in `TemporalFrameInput`. | Strict missing-hand sentinel propagation; segmenter transitions to `IDLE`; no predictions emitted. | **Validated Fact** (M1/M2/M5 contracts) |
| **2. Intermittent Hand Detection** | Hand crosses boundary of camera frame; lighting flicker; partial occlusion. | High frequency of `hand_detected` toggling in short window. | Transient loss tolerance buffer; segmenter requires minimum hold before reset. | *Requires empirical calibration* |
| **3. Landmark Noise / Jitter** | MediaPipe tracking instability under poor lighting or fast movement. | High landmark coordinate variance on stationary hand. | Causal temporal windowing filters spatial-temporal noise; hysteresis smoothing. | **Validated Fact** (M4 on stationary held signs only; continuous signing unvalidated) |
| **4. Dropped Video Frames** | CPU/GPU contention; USB camera bus saturation; event loop freeze. | Frame timestamp gap $\Delta t > 1.5 \times \Delta t_{\text{nominal}}$. | Ingress validator detects gap; purges discontinuous window; logs dropped frame telemetry. | *Requires empirical calibration* |
| **5. Timestamp Irregularity** | System clock drift, variable process scheduling, non-monotonic timestamps. | Non-monotonic arrival ($t_{k} \le t_{k-1}$) or variable frame intervals. | Enforce hardware monotonic clock capture; reject frames violating monotonic sequence. | *Proposed requirement* |
| **6. False Activation (Ghost Sign)** | Ingress/egress movement or scratching face classified as valid sign. | Spurious sign emitted while signer is in resting posture or moving into signing space. | Require rest posture classification; enforce minimum consecutive frames ($N_{\text{enter}}$) and confidence. | *Requires empirical calibration* |
| **7. Missed Sign (Deletion)** | Fast signing tempo; short hold duration failing to meet $N_{\text{enter}}$ threshold. | Ground truth sign event present without matching detection ($\text{tIoU} = 0$). | Adaptive duration thresholding based on estimated signing speed; multi-scale temporal modeling. | *Requires empirical calibration* |
| **8. Repeated Sign Collapse** | Two identical consecutive signs (e.g., `L` $\to$ `L`) merged into a single hold. | Emitted sequence contains single sign where ground truth contains two identical signs. | Re-articulation pulse detector; detect kinematic dip/bounce in transition-level schema. | *Proposed requirement* |
| **9. Accidental Duplicate Emission** | Slight hesitation during a single sign hold causes double-triggering. | Emitted sequence contains two consecutive identical signs from a single physical hold. | Minimum inter-sign dead time refractory period; mandatory transition phase before re-emission. | *Requires empirical calibration* |
| **10. Premature Finalization** | Segmenter emits sign before signer completes hold; micro-flicker in confidence. | Detected event duration significantly shorter than ground truth ($t_{\text{det}} < 0.5 \cdot t_{\text{gt}}$). | Hysteresis exit counter ($N_{\text{exit}} \ge 2\text{ frames}$); confidence smoothing over window. | **Validated Fact** (M5 state-machine unit tests on synthetic data only; natural continuous signing unvalidated) |
| **11. Delayed Finalization** | Segmenter hangs onto completed sign during transition into next sign. | Detected event offset exceeds ground truth offset ($t_{\text{end, det}} > t_{\text{end, gt}} + \Delta t$). | Kinematic velocity threshold: hand movement away from sign pose forces immediate exit. | *Requires empirical calibration* |
| **12. Transition Confusion** | Hand passing through intermediate shape that resembles another sign (e.g., `O` during `C` $\to$ `S`). | Insertion error ($I$) occurring exactly during inter-sign transition interval. | Model explicit `TRANSITION` class in temporal classifier; suppress predictions during high velocity. | *Requires empirical calibration* |
| **13. Rapid Signing** | Fluent signer signing at fast tempo; hold duration brief. | Spike in Deletions ($D$) under fast speed tier. | Dynamic window scaling; high frame rate capture; calibrated $N_{\text{enter}}$ under high tempo. | *Proposed requirement* |
| **14. Slow / Hesitant Signing** | Beginner signer holding sign for extended duration or pausing. | Inadvertent duplicate emissions or stalled buffer queues. | Duration-independent hold stabilization; segmenter ignores hold duration once confirmed. | **Validated Fact** (M5 state-machine unit tests on synthetic data only; natural continuous signing unvalidated) |
| **15. Long Pauses** | Signer stops to think mid-sentence with hand remaining in signing space. | Stalled segmenter state; confusion between hold and pause. | Idle timeout transitions segmenter from `STABILIZED` to `IDLE` without re-emission. | **Validated Fact** (M5 state-machine unit tests on synthetic data only; natural continuous signing unvalidated) |
| **16. Signer Morphological Variation** | Unseen hand proportions, finger length ratios, or joint flexibility. | Significant degradation in Macro F1 on held-out test signers. | Geometric feature extraction (M3) normalizes scale and wrist orientation; diverse training cohort. | **Validated Fact** (Stage 3/M3 features on static data; continuous signing unvalidated) |
| **17. Unknown / Unrecognized Sign** | Signer executes gesture outside trained 24-letter fingerspelling vocabulary. | Low maximum softmax probability across all classes. | Out-of-vocabulary thresholding; emit `UNKNOWN` token; prevent random erroneous class emission. | *Proposed requirement* |
| **18. Ambiguous Lexical Sequence** | Misrecognized letter sequence yields invalid dictionary word (e.g., `HELO`). | `RuleBasedTranslationAdapter` returns unvalidated fingerspelling assembly. | Set `validation_state = 'UNVALIDATED'`; fallback to verbatim token string. | **Validated Fact** (M5 adapter contract) |

---

## 16. Milestone Boundary & Future Roadmap

Milestone 6 is strictly a **PLANNING ONLY** milestone.

### 16.1 Explicit Non-Implementation Statement
Under Milestone 6:
- **Zero source code** has been or will be implemented.
- **Zero test files** have been or will be created.
- **Zero models** have been or will be trained, fine-tuned, or evaluated.
- **Zero dataset files** (Dataset C) have been or will be recorded, collected, or generated.
- **Zero model artifacts** (weights, bundles, metadata) have been or will be produced.
- **Zero API or frontend changes** have been or will be made.
- **Zero commits or tags** have been or will be generated.
- **Zero access to Signer D** has occurred or will occur.

### 16.2 Tentative Future Milestone Roadmap
The following future milestone boundaries are **planning proposals and are not yet individually approved milestone specifications**. Implementation of future milestones must not begin without separate formal authorization.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                            Tentative Future Milestone Roadmap                               │
│                                                                                             │
│  [M0: Architecture] ──▶ [M1: Domain/Data] ──▶ [M2: Sliding Window] ──▶ [M3: Repr/ModelPort] │
│                                                                              │              │
│  [M6: Continuous Data Arch] ◀── [M5: Deterministic Baseline] ◀── [M4: Temporal Experiments] │
│         │ (CURRENT MILESTONE - PLANNING ONLY)                                               │
│         ▼                                                                                   │
│  [Future M7 (Planning Proposal): Continuous Data Collection & Annotation Protocol]          │
│         │ (Physical Dataset C capture, dual-pass labeling, QC audit)                        │
│         ▼                                                                                   │
│  [Future M8 (Planning Proposal): Continuous Temporal Model Benchmarking]                    │
│         │ (TCN, GRU, Temporal MLP training & evaluation on Dataset C)                       │
│         ▼                                                                                   │
│  [Future M9 (Planning Proposal): Real-Time Streaming Segmentation Optimization]             │
│         │ (Live WebSocket backpressure, latency optimization, UI integration)               │
│         ▼                                                                                   │
│  [Future M10 (Planning Proposal): Full Pipeline Integration & Independent Verification]     │
│         │ (End-to-end continuous benchmark; authorized Signer D unsealing gate)             │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 17. Objective Acceptance Gates for Future Milestones

The following objective acceptance gates are established to govern future implementation milestones. Every numerical threshold is explicitly qualified.

### 17.1 Architecture Gates
- **G-ARCH-1:** All continuous data loaders must emit typed, immutable `TemporalFrameInput` entities adhering strictly to Stage 4 M1 domain contracts. (*Existing validated requirement*)
- **G-ARCH-2:** Sliding window generation must utilize Stage 4 M2 `TemporalWindowBuilder` and preserve strict causality. (*Existing validated requirement*)
- **G-ARCH-3:** Temporal models must implement Stage 4 M3 `TemporalModelPort` and accept `TemporalModelInput`. (*Existing validated requirement*)
- **G-ARCH-4:** Sequence generation and translation must utilize Stage 4 M5 `SignSegmenter` and `TranslationPort` without interface breakage. (*Existing validated requirement*)

### 17.2 Data-Quality Gates
- **G-DATA-1:** Dataset C hardware monotonic timestamps must be strictly monotonic with zero negative deltas. (*Proposed gate*)
- **G-DATA-2:** Total dropped frame rate across recorded clips must be $<1.0\%$; no clip with $>2$ consecutive dropped frames admitted. (*Proposed gate*)
- **G-DATA-3:** Minimum of 8 distinct human signers represented across diverse morphological cohorts. (*Proposed illustrative gate*)
- **G-DATA-4:** Every signer must have at least 3 distinct recording sessions separated by $>24\text{ hours}$. (*Proposed gate*)

### 17.3 Annotation-Quality Gates
- **G-ANNOT-1:** Inter-annotator sign label agreement Cohen's Kappa $\kappa \ge 0.90$ on audited subset. (*Proposed gate*)
- **G-ANNOT-2:** Inter-annotator temporal boundary overlap $\text{tIoU} \ge 0.80$ on audited subset. (*Proposed gate*)
- **G-ANNOT-3:** $100\%$ of repeated sign events (e.g., `L` $\to$ `L`) must be explicitly annotated as distinct sign entities with intervening transition pulses. (*Proposed gate*)

### 17.4 Leakage & Governance Gates
- **G-LEAK-1:** Complete physical isolation of signers: $\text{Signers}_{\text{Train}} \cap \text{Signers}_{\text{Val}} \cap \text{Signers}_{\text{Test}} = \emptyset$. (*Existing validated requirement*)
- **G-LEAK-2:** Zero sliding window overlap across split partitions. (*Existing validated requirement*)
- **G-LEAK-3:** Feature scalers, normalizers, and projection matrices must be fit strictly on the Training split. (*Existing validated requirement*)
- **G-LEAK-4:** **Deterministic domain-level Signer D sequestration invariant:** Signer D must remain untouched, sealed, and inaccessible throughout training and validation. (*Existing validated requirement*)

### 17.5 Continuous Recognition Evaluation Gates (Future Benchmark Targets)

| Metric | Target Threshold | Category | Engineering Basis |
|---|---|---|---|
| **Event-Level Segment F1 ($F1_{\text{seg}}$)** | $\ge 0.85$ at $\text{tIoU} \ge 0.50$ | *Provisional / proposed target* | Proposed baseline to evaluate stuttering emissions in real-time UI. Not an established fact. |
| **Sign Error Rate (SER)** | $\le 15.0\%$ on Held-Out Test Signers | *Provisional / proposed target* | Proposed benchmark target based on literature conventions. Not an established fact. |
| **Word Exact Match Rate** | $\ge 80.0\%$ on continuous 3- to 5-letter fingerspelled words | *Provisional / proposed target* | Proposed lexical translation viability target. Not an established fact. |
| **Worst-Class Sign Recall** | $\ge 0.70$ on Held-Out Test Signers | *Provisional / proposed target* | Proposed target to prevent high-confusion letters from collapsing. Not an established fact. |
| **Boundary Precision MAE** | $\le 60.0\text{ ms}$ | *Requires empirical calibration* | Reflects proposed boundary precision target. Requires measurement on continuous data. |

### 17.6 Engineering & Performance Gates
- **G-ENG-1:** Backend end-to-end processing latency must have Mean $\le 5.0\text{ ms}$ and p99 $\le 15.0\text{ ms}$ per frame on standard CPU. (*Proposed budget / requires measurement*)
- **G-ENG-2:** Peak RSS memory consumption must remain $<500\text{ MB}$ under sustained 10-minute streaming session. (*Proposed budget / requires measurement*)
- **G-ENG-3:** Full compliance with code hygiene: 100% Black clean, Ruff clean, Mypy strict clean. (*Existing validated requirement*)

---

## 18. Security & Governance: Signer D Sequestration

### 18.1 Authoritative Terminology Standard
This architecture strictly enforces the approved project governance terminology:

> **"deterministic domain-level Signer D sequestration invariant"**

The protection is enforced strictly through architectural boundary decoupling, domain assertions, and dataset loading invariants, without reliance on mathematical cipher suites.

### 18.2 Sequestration Enforcement Architecture
The permanent sequestration of Signer D is enforced through four independent layers:
1. **Domain Entity Layer:** The `SignerSplitDefinition` class explicitly checks and rejects any registration of Signer D into training, validation, or active test partitions:
   ```python
   if SignerSplitDefinition.is_signer_sealed(signer_id):
       raise SignerSequestrationViolationError(f"Signer {signer_id} is permanently sealed.")
   ```
2. **Dataset Reader Invariant:** The parquet dataset reader enforces an automated filter excluding Signer D paths from all standard dataset queries.
3. **CI/CD Quality Guard:** Automated repository linters and test suites scan codebase for any unauthorized reference to Signer D dataset directories.
4. **Physical File Decoupling:** Signer D raw data resides in cold, read-only storage detached from the active training environment. Any future unsealing of Signer D is never automatic and requires explicit governance review and operator authorization.

---

## 19. Open Research & Engineering Questions

The following open questions are explicitly identified for empirical investigation during future milestones. None of these questions may be resolved without measured empirical evidence.

1. **Optimal Continuous Window Length ($W$):** Does the historical $W=12$ window validated on stationary held signs cause transition smearing during rapid continuous fingerspelling, and does a dynamic multi-scale window improve event F1?
2. **Exact Dataset C Signer Cohort Size:** What is the minimum number of human signers required in Dataset C to saturate the signer-generalization learning curve for continuous fingerspelling?
3. **Transition Classification vs. Rejection:** Is it more effective to train an explicit `TRANSITION` class in the temporal model, or should transitions be handled downstream via low-confidence filtering and kinematic velocity gating?
4. **Kinematic Pulse Thresholds for Repeated Signs:** What are the exact physical velocity and handshape displacement thresholds that distinguish a legitimate repeated sign pulse (`L` $\to$ `L`) from random hand tremble during a single hold?
5. **Standardized Video Annotation Tooling:** Which open-source or custom temporal annotation platform provides optimal ergonomics for dual-pass multi-tier ASL annotation?
6. **Vocabulary Boundary vs. Open Lexicon:** Should continuous signing initially be constrained to the 24 fingerspelled letters plus common fingerspelled words, or should whole-sign lexical tokens be introduced simultaneously?
7. **Pause Duration Calibration:** What is the optimal pause duration ($t_{\text{pause}}$) before the `SignSegmenter` automatically finalizes a word sequence in conversational signing?
8. **Real-Time Browser Latency Profile:** What is the measured round-trip latency over WebSocket transport under realistic client network conditions when streaming landmarks from frontend to backend?
9. **Additional Held-Out Test Signer Protocol:** Should Dataset C designate an additional continuous test signer to evaluate cross-signer generalization before any future authorized unsealing of Signer D?

---

## 20. Document Change History

| Version | Date | Status | Description |
|---|---|---|---|
| **1.0.0** | 2026-09-17 | SUPERSEDED | Initial architectural design specification for Stage 4 Milestone 6 (M6). Formulates continuous signing data requirements (Dataset C), 4-tier annotation schema, 18-row authoritative failure modes table, leakage-safe partitioning, event-level segmentation evaluation metrics, and integration with Stage 4 M5 deterministic translation baseline. Strictly planning only. |
| **1.1.0** | 2026-09-17 | PLANNING ONLY — PENDING SENIOR LEAD REVIEW | Controlled contract and factual consistency revision: (1) Corrected M5 `TranslationResult` domain contract across all diagrams, tables, and prose to exact approved signature (`translation_id`, `sequence_id`, `text`, `is_partial`, `engine_name`, `latency_ms`, `validation_state`, `metadata`), eliminating stale unapproved attributes and scalar confidence; (2) Confirmed single authoritative `TranslationPort` signature (`translate(self, sequence: SignSequence) -> TranslationResult`); (3) Explicitly limited M5 validation claims to software contracts and synthetic state-machine verification, removing any implication of continuous signing validation; (4) Contextualized M4 EXP-A1 results strictly as stationary held-sign evidence without winner or superiority assertions; (5) Qualified all future architecture parameters, latencies, speed tiers, demographic considerations, and pause durations as proposed/illustrative estimates; (6) Reclassified Dataset C signer allocations as proposed illustrative examples; (7) Confirmed permanent deterministic domain-level Signer D sequestration invariant with explicit governance authorization requirement for any future unsealing; (8) Maintained single authoritative 18-row failure modes table with synthetic-only qualification for M5 unit tests; (9) Labeled future milestone roadmap (M7–M10) as planning proposals; (10) Refined Section 2.4 evidence references for M2 and M3 to approved milestone test suites, removing ungrounded exact test counts. Planning only: zero code, zero tests, zero models, zero experiments, zero Dataset C collection, zero Signer D access, zero commit, zero tag, zero push. |

---
*End of Stage 4 Milestone 6 Continuous Signing Data & Temporal Evaluation Architecture Plan.*
