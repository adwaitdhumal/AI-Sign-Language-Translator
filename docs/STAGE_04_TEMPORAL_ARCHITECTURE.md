# Stage 4: Temporal Integration & Dynamic Sequence Architecture
## Milestone 0: Architecture & Data-Feasibility Design Specification

**Document Version:** 1.0.0  
**Status:** DESIGN ONLY — PENDING LEAD REVIEW (NO IMPLEMENTATION)  
**Date:** September 2026  
**Workspace:** `G:\asl-translator-stage2fixed\asl-translator`  
**Git Baseline Branch:** `master`  
**Git Baseline Commit:** `dc9c8ee2d3f78a3c7536af41b48f8174da98333a` (Stage 2 approved baseline)  
**Author:** Primary Implementation & ML Engineer  
**Reviewer:** Senior Architecture / ML / QA Lead  

---

## 1. Stage 4 Problem Definition

### 1.1 Context & Motivation
Following the formal closure of Stage 3 static feature engineering, empirical evidence established that single-frame static geometric representations plateau at approximately **$88.4\%–88.6\%$ Macro F1** on unseen signers, with worst-class recall bound between **$50.5\%$ and $54.6\%$** (specifically concentrated in closed-fist signs `S`, `T`, `A`, `E`, `N` and adjacent/crossed signs `R`, `U`, `V`).

In the inspected single-camera recordings and static landmark representations, physical self-occlusion frequently obscures direct line-of-sight observation of key anatomical contacts (e.g., the thumb tucked under the index finger in `T`, resting across the proximal phalanges in `S`, or tucked under curled digits in `E`). Consequently, single-camera landmark estimators must infer these joint coordinates via statistical hand priors, resulting in overlapping landmark distributions across signers.

Stage 4 introduces **Temporal Integration** to determine whether multi-frame kinematic context can disambiguate static handshape confusion in live ASL translation.

```
                  Static Ambiguity vs. Dynamic Disambiguation
                  -------------------------------------------
  Static Frame Snapshot (Ambiguous):
  [ Curled Fist + Occluded Thumb ] ──> Ambiguous between 'S', 'T', 'E', 'N'

  Temporal Trajectory (Discriminative):
  Frame t-4: Thumb extends lateral      ──┐
  Frame t-2: Thumb wedges under index   ──┼──> Dynamic Signature of Sign 'T'
  Frame t:   Thumb locked in tuck       ──┘
```

### 1.2 Specific Capabilities Temporal Integration is Intended to Provide
1. **Transition Kinematics:** Natural ASL fingerspelling transitions from a preceding handshape into a target sign follow distinct trajectories. For example, moving into `T` requires the thumb to project upward between the index and middle fingers; moving into `S` requires the thumb to fold over the closed fist; moving into `A` requires the thumb to rest upright along the lateral margin of the index finger.
2. **Temporal Continuity & Noise Filtering:** High-frequency landmark jitter from single-frame optical landmarker predictions can be filtered across temporal windows, attenuating spurious single-frame misclassifications.
3. **Sequence Context & Boundary Stability:** Rather than treating each video frame as an isolated i.i.d. prediction, temporal modeling models the duration of a held sign and filters out transient transition states between distinct signs.
4. **Calibrated Temporal Abstention:** Confidence is aggregated over time. The system can deliberately abstain (`SignPrediction.unconfident_reason = "TRANSITION_IN_PROGRESS"`) while fingers are actively transitioning between signs, firing high-confidence predictions only when a sign stabilizes.

### 1.3 Testable Hypotheses (Non-Dogmatic Framing)
We do not assert that temporal modeling will automatically resolve all Stage 3 bottlenecks. Instead, we formulate the following testable engineering hypotheses:

- **Hypothesis H1 (Dynamic Disambiguation of Fist Signs):**  
  *Observation of the thumb's 3D motion vector relative to the index MCP during the 150–300 ms preceding a stabilized fist sign will increase cross-signer separation between `T`, `A`, and `S`, yielding measurable recall improvements over static snapshots.*
- **Hypothesis H2 (Crossed-Digit Transit Disambiguation):**  
  *The temporal trajectory of the index and middle fingertips crossing each other into sign `R` exhibits a distinct lateral velocity peak that is absent when fingers adduct in parallel into sign `U`.*
- **Hypothesis H3 (Transition False-Trigger Suppression):**  
  *A temporal sequence decoder equipped with explicit transition/null modeling will reduce spurious false-positive emissions during inter-sign movements by at least $50\%$ relative to an un-windowed static classifier.*

---

## 2. Stage 3 to Stage 4 Architectural Contract

Stage 4 does **not** replace or redesign Stage 3. Stage 3 remains a fully decoupled, reusable component providing pure frame-level geometry and per-frame domain predictions. Stage 4 sits directly downstream of Stage 3, consuming its standardized outputs.

```
 ┌──────────────────────── Stage 3 (Preserved) ────────────────────────┐
 │                                                                     │
 │   NormalizedLandmarks ──> [ GeometricFeatureExtractorV4 ] (111-D)    │
 │                                      │                              │
 │                                      ▼                              │
 │   Feature Vector (111-D) ─> [ SklearnSignClassifierAdapter ]        │
 │                                      │                              │
 │                                      ▼                              │
 │                       Frame-Level SignPrediction                    │
 └──────────────────────────────────────┬──────────────────────────────┘
                                        │
                         Stage 3 → Stage 4 Protocol Frame
                                        │
 ┌──────────────────────── Stage 4 (Downstream) ───────────────────────┐
 │                                      ▼                              │
 │                            [ TemporalFrameBuffer ]                  │
 │                                      │                              │
 │                                      ▼                              │
 │                        [ TemporalSequenceDecoder ]                  │
 └─────────────────────────────────────────────────────────────────────┘
```

### 2.1 Interface Protocol Specification: `TemporalFrameInput`

Every frame emitted by the Stage 2 / Stage 3 pipeline and delivered to Stage 4 MUST conform to the following immutable contract:

```python
@dataclass(frozen=True, slots=True)
class TemporalFrameInput:
    """Standardized Stage 3 -> Stage 4 inter-stage frame packet."""

    # 1. Temporal Metadata
    frame_index: int  # Strictly monotonic 64-bit counter
    timestamp_ns: int  # Hardware/capture timestamp in nanoseconds
    delta_time_ms: float  # Elapsed time since previous delivered frame

    # 2. Frame Validity & Landmarker Quality
    is_hand_detected: bool  # False if MediaPipe failed to detect hand
    landmark_confidence: float  # MediaPipe detector confidence [0.0, 1.0]

    # 3. Canonical Hand Data (when detected)
    hand: NormalizedHand | None  # 21 NormalizedLandmarks (Stage 2 invariant-verified)
    handedness: Handedness  # LEFT, RIGHT, or UNKNOWN

    # 4. Stage 3 Feature Representation (when valid)
    feature_vector: np.ndarray | None  # 111-D float64 array (Schema 4.0.0 or 3.0.0)
    feature_schema_version: str  # e.g., "4.0.0"

    # 5. Stage 3 Static Prediction (optional baseline reference)
    static_prediction: SignPrediction | None  # Static prediction + probability distribution
```

### 2.2 Boundary Guarantees:
- **Zero Modification to Stage 3:** Stage 3 feature extractors (`GeometricFeatureExtractorV4`, `V3`) and adapters (`SklearnSignClassifierAdapter`) remain 100% untouched.
- **Handling of Missing / Corrupted Frames:** When `is_hand_detected == False`, `hand` and `feature_vector` are `None`. Stage 4's frame buffer handles missing frames explicitly without raising exceptions.
- **Timestamp Integrity:** `timestamp_ns` must be monotonic. Out-of-order frames are rejected at the buffer ingress.

---

## 3. End-to-End Temporal Pipeline Architecture

```
[ Camera Stream ] (Webcam / Browser Client)
       │
       ▼ (Raw RGB Frame)
[ Stage 2: MediaPipe Hand Landmarker ]
       │
       ▼ (21 Raw Landmarks + Invariant Normalization)
[ Stage 2: NormalizedHand ]
       │
       ▼ (Wrist Origin, Palm-Span Scale, Handedness Canonicalization)
[ Stage 3: GeometricFeatureExtractor ] (Vectorized 111-D Features)
       │
       ▼ (Continuous 111-D Feature Vector)
[ Stage 4: Sliding Temporal Frame Buffer ] (Ring Buffer of Length W, Stride S)
       │
       ▼ (Window Tensor: W x D)
[ Stage 4: Temporal Representation Transform ] (Velocities, Trajectories, Stacks)
       │
       ▼ (Model Ingress Tensor)
[ Stage 4: Sequence Model ] (TCN / GRU / Lightweight Temporal MLP)
       │
        │
        ▼ (Sequence Class Logits / Posteriors)
[ Stage 4: Temporal Decoder & Smoothing ] (Hysteresis, Debounce, Boundary Detection)
        │
        ▼ (Raw Sequence Hypothesis)
[ Stage 4: Confidence Gating & Abstention ] (Hysteresis, Min Duration, Margin Check)
        │
        ▼
[ Output: TemporalSignPrediction ] (Delivered to WebSocket / API Consumer)
```

### Detailed Pipeline Boundaries:
1. **Camera $\to$ Stage 2:** Ingests raw video frames at target 30 FPS.
2. **Stage 2 $\to$ Stage 3:** Validates 21 normalized landmarks ($d(\mathbf{p}_0, \mathbf{p}_9) = 1.0$, wrist at origin), producing pure domain `NormalizedHand`.
3. **Stage 3 $\to$ Frame Buffer:** Computes 111-D continuous geometric feature vector (architectural estimate: $<0.1\text{ ms}$ — not measured on project hardware and not acceptance evidence). Wraps vector and metadata into `TemporalFrameInput`.
4. **Frame Buffer $\to$ Representation Transform:** Maintains a sliding window of $W$ frames sampled at approximately $\Delta t$ apart, where the temporal window span is $(W - 1) \times \Delta t$ (e.g., at 30 FPS: for $W=8$, $(8-1) \times 33.3\text{ ms} \approx 233.3\text{ ms}$; for $W=10$, $(10-1) \times 33.3\text{ ms} = 300.0\text{ ms}$; for $W=12$, $(12-1) \times 33.3\text{ ms} \approx 366.7\text{ ms}$) with stride $S$ (e.g., $S=1$ or $2$ frames). Converts ring buffer into a dense multi-frame tensor.
5. **Representation $\to$ Sequence Model:** Evaluates the temporal tensor through the chosen sequence model, generating class logits or posterior probabilities over the target vocabulary. The Stage 4 system must support transition/null handling, but implementation may use either: (a) an explicitly supervised transition/null class, (b) decoder-level abstention/boundary logic operating over the 24 primary classes, or (c) another justified sequence-decoding mechanism. The final choice depends on the structure and annotations of the future authoritative temporal dataset (the current static dataset cannot supervise this distinction).
6. **Sequence Model $\to$ Temporal Decoder:** Temporal decoding: hysteresis, debounce, boundary detection, or another sequence-decoding strategy appropriate to the selected training formulation, preventing flickering during transitions. (Note: Connectionist Temporal Classification (CTC) is not a generic decoding/smoothing operation, but may be evaluated as an end-to-end sequence training formulation if future continuous text sequence datasets warrant it.)
7. **Temporal Decoder $\to$ Output:** Evaluates confidence thresholds, minimum dwell time, and margin criteria, emitting a high-confidence `TemporalSignPrediction` or explicit abstention.

---

## 4. Evaluation of Candidate Temporal Representations

A crucial design decision is how to structure the input tensor across the $W$-frame temporal window. Below is an objective, comparative analysis of six candidate representations.

| Representation | Mathematical Formulation | Dimensions ($W=10$) | Advantages | Disadvantages | Noise Sensitivity | Computational Cost | Architecture Compatibility |
|---|---|:---:|---|---|:---:|:---:|:---:|
| **A. Stacked Frame-Level Features (V4)** | $\mathbf{X}_t = [\mathbf{f}_{t-W+1}, \dots, \mathbf{f}_t]$ where $\mathbf{f} \in \mathbb{R}^{111}$ | $10 \times 111 = 1110$ | Directly reuses validated V4 features; preserves all static geometric relations; zero extra feature extraction logic. | High dimensionality; ignores direct trajectory derivatives; assumes linear temporal correlations. | Low (inherits V4 stability) | Extremely Low (O(1) tensor slice) | **100% Native** (plugs directly into Stage 3 extractor) |
| **B. Landmark Trajectories (Raw 3D)** | $\mathbf{P}_t = [\mathbf{p}_{0,t}, \dots, \mathbf{p}_{20,t}]$ across $W$ frames | $10 \times 63 = 630$ | Compact; preserves full spatial degrees of freedom; allows model to learn arbitrary spatial-temporal correlations. | Discards all domain knowledge engineered into V4 (distances, angles, clearances); requires larger model capacity. | Moderate (MediaPipe coordinate jitter) | Low | High (requires Stage 2 `NormalizedHand` stream) |
| **C. Frame-to-Frame Displacements ($\Delta \mathbf{p}$)** | $\Delta \mathbf{p}_{i,t} = \mathbf{p}_{i,t} - \mathbf{p}_{i,t-1}$ for $i \in [0, 20]$ | $(W-1) \times 63 = 567$ | Explicitly captures movement direction and speed; invariant to static baseline offsets. | Completely loses static shape configuration; cannot distinguish two distinct stationary signs that both have zero movement. | High (amplifies tracking jitter) | Low ($\mathcal{O}(W)$ difference) | High (requires differential buffer) |
| **D. Joint Angular Velocities ($\omega$)** | $\Delta \theta_t = \frac{\theta_t - \theta_{t-1}}{\Delta t}$ across key joints | $(W-1) \times 15 = 135$ | Highly compact; directly represents joint articulation speed (e.g. thumb folding rate); invariant to camera translation. | Highly non-linear noise amplification when joints are near singularity; uninformative during held poses. | Very High (requires low-pass filtering) | Moderate (angle derivatives) | Moderate (requires specialized angle tracker) |
| **E. Combined Static + Differential Representation (Hybrid)** | $\mathbf{Z}_t = [\mathbf{f}_t, \Delta \mathbf{f}_t, \Delta^2 \mathbf{f}_t]$ where $\mathbf{f} \in \mathbb{R}^{111}$ | $111 + 111 = 222$ (for 1st derivative) | Combines static handshape state with explicit velocity vectors; decoupled from absolute window length. | Finite differences can be noisy; requires windowed temporal smoothing (Savitzky-Golay or EMA). | Moderate (mitigated by EMA smoothing) | Low (architectural estimate only — not measured on project hardware and not acceptance evidence) | **High** (natural extension of Stage 3 feature vector) |
| **F. Normalized Hand-Centric Trajectories** | Landmark positions expressed relative to palm center $\mathbf{c}_t$ and rotated by palm normal $\mathbf{n}_t$ | $W \times 63 = 630$ | Decouples whole-hand translation from finger articulation trajectories. | Redundant with intrinsic coordinates already present in V3/V4 features 0–62. | Moderate | Low | High |

### Comparative Recommendation for Investigation:
- **Representation A (Stacked V4 Features)** and **Representation E (Hybrid Static + Velocity Features)** represent the most technically sound candidates. They preserve all domain knowledge and rotation/scale invariance engineered into Stage 3 while supplying explicit temporal context.

---

## 5. Comparative Evaluation of Temporal Model Architectures

We compare four candidate model architectures across parameter complexity, inference latency, training data requirements, and deployment feasibility. No model is selected a priori; all four represent candidate baselines for empirical evaluation once temporal data is available.

> [!NOTE]
> All Stage 4 latency figures listed in this section are **architectural estimates only — not measured on project hardware and not acceptance evidence**. Actual latency will only be measured and reported following an authorized Stage 4 implementation and empirical benchmark on project hardware.

```
                           Candidate Model Archetypes
                           --------------------------
    [ 1. Lightweight MLP ]        [ 2. 1D CNN / TCN ]          [ 3. Recurrent (GRU) ]        [ 4. Transformer ]
     Flat concatenated input       Dilated temporal kernels     Hidden recurrent state        Multi-head self-attention
     W x D -> Dense layers         Causal temporal convs        h_t = f(h_t-1, x_t)           Attention across time W
```

| Architecture | Parameter Complexity | Estimated CPU Latency (Single-Thread)* | Minimum Data Requirements | Interpretability | Deployment Complexity | Architectural Fit & Risk Profile |
|---|:---:|:---:|:---:|---|:---:|---|
| **1. Lightweight Temporal MLP (Baseline)** | Very Low ($10\text{k} - 30\text{k}$ params) | **$< 0.5\text{ ms}$*** | Low ($\sim 10\text{k}$ sequences) | Low (dense weights), but feature saliency via SHAP is straightforward. | **Minimal** (scikit-learn `MLPClassifier` or ONNX runtime) | **Lowest Risk.** Acts as the necessary controlled baseline to prove whether recurrent/convolutional inductive bias is even required. |
| **2. 1D Temporal Convolutional Network (TCN)** | Low–Moderate ($30\text{k} - 80\text{k}$ params) | **$1.0 - 2.0\text{ ms}$*** | Moderate ($\sim 25\text{k}$ sequences) | Moderate (receptive fields and temporal feature maps can be visualized). | Low (exported via ONNX / TorchScript) | **Optimal Inductive Bias.** Causal dilations capture multi-scale temporal dynamics (short transitions vs held signs) with zero recurrence overhead. |
| **3. Gated Recurrent Unit (GRU)** | Moderate ($40\text{k} - 100\text{k}$ params) | **$1.5 - 3.0\text{ ms}$*** | Moderate–High ($\sim 30\text{k}$ sequences) | Low (hidden state dynamics are opaque). | Moderate (requires managing hidden state persistence across frames). | **Moderate Risk.** Excellent for variable-length streams, but sequential unrolling cannot be parallelized and hidden states risk drift during tracking dropouts. |
| **4. Temporal Transformer Encoder** | High ($150\text{k} - 500\text{k}+$ params) | **$5.0 - 15.0\text{ ms}$*** | High ($>100\text{k}$ sequences) | High (self-attention weights across temporal frames are directly inspectable). | High (requires positional encodings, attention kernel runtimes, and large memory footprint). | **High Risk.** Severe risk of overfitting on modest ASL datasets; estimated inference latency risks violating the $<5.0\text{ ms}$ real-time ceiling on consumer CPUs (architectural estimate only — not measured on project hardware and not acceptance evidence). |

\* *Architectural estimate only — not measured on project hardware and not acceptance evidence.*

---

## 6. Critical Data Feasibility Analysis

A rigorous inspection of the existing dataset (`backend/data/asl_static_landmarks.parquet`, derived from the Pugeault & Bowden ASL Finger Spelling Dataset / `fingerspelling5`) was performed to evaluate its suitability for temporal training.

### 6.1 Empirical Metadata Inspection Findings:
1. **Sample ID Structure:** Sample IDs follow the exact schema `<signer>_<label>_color_<seq>_<frame>` (e.g. `A_A_color_0_0002` through `A_A_color_0_0524`).
2. **Single-Sign Clips Exclusively:** Inspection of all 87 recording clips across Training and Validation signers reveals that **every single clip contains exactly one letter**:
   - `Signer A, Clip 0` $\to 524$ frames, 100% labeled `A`.
   - `Signer A, Clip 1` $\to 515$ frames, 100% labeled `B`.
   - `Signer A, Clip 2` $\to 556$ frames, 100% labeled `C`.
   - Across the entire dataset, there are **zero clips containing transitions between different letters** (0 multi-label sequences).
3. **Absence of Articulatory Movement:** In the inspected `fingerspelling5` recordings, the labeled clips contain single-letter handshape recordings without observed letter-to-letter articulation or inter-sign transitions. Subjects held a static handshape continuously while moving their hand around slightly in front of the Kinect camera to vary position, scale, and angle.
4. **Absence of Real-World Timestamps:** Frame numbers are 1-based sequential integers without hardware capture timestamps or frame-rate metadata.
5. **Absence of Continuous Fingerspelling:** The dataset contains no words, no sentences, and no natural co-articulation.

### 6.2 Definitive Feasibility Finding:

> **"Current dataset is insufficient for genuine temporal sequence training."**

### 6.3 Scientific & Methodological Rationale:
- **Prohibition on Synthetic Concatenation:** Fabricating temporal sequences by arbitrarily stitching together frames from unrelated still clips (e.g. taking 5 frames of static `C`, followed immediately by 5 frames of static `A`, followed by 5 frames of static `T`) would create discontinuous, artificial coordinate jumps that do not exist in human biomechanics. Training a sequence model on such synthetic data would teach the model to detect artificial jump artifacts rather than genuine human movement kinematics.
- **Risk of False Validation:** Training a temporal model on `fingerspelling5` clips would merely train the model to recognize that a stationary handshape is stationary, providing zero evidence regarding its ability to disambiguate real-world transitions or resolve static confusion during live signing.

### 6.4 Requirements for an Authoritative Temporal Dataset:
To conduct genuine Stage 4 temporal research, a dataset possessing the following mandatory characteristics is required:
1. **Continuous Video Sequences:** Real signers performing continuous fingerspelling (words, phrases, and letter-to-letter transitions) recorded at $\ge 30\text{ FPS}$.
2. **Transition Annotations:** Per-frame or interval annotations indicating:
   - Steady-state sign intervals (held letter).
   - Dynamic transition intervals (co-articulation between letters).
   - Neutral / non-signing intervals.
3. **Multi-Signer Diversity:** At least 5–10 distinct signers recorded under identical conditions to preserve signer-independent evaluation (train, validation, held-out test).
4. **Hardware Timestamps:** Monotonic capture timestamps to model real-world delta times ($\Delta t$).

---

## 7. Signer-Aware Temporal Split Design

When an authorized temporal dataset is acquired, data partitioning must strictly prevent cross-signer leakage. 

```
                                Signer-Aware Partitioning
                                -------------------------
  [ Train Signers ]                [ Validation Signer ]               [ Held-Out Test Signer ]
  e.g., Signers A, C, E            e.g., Signer B                      Signer D (SEALED)
  • 100% of training clips         • Used strictly for model           • Sealed in Stage 4 M0
  • Sequence model fitting         selection, window length tuning,    • Never loaded or inspected
  • Threshold calibration          and hyperparameter search           • Evaluated once at final gate
```

### Protocol Invariants:
1. **Complete Sequence Isolation:** A sequence clip belonging to a signer must never be split across partitions. All frames of any recording session belong exclusively to that signer's designated partition.
2. **Signer D Sequestration:** Signer D remains strictly sealed. Signer D will not be accessed, loaded, or inspected during feature representation design, temporal window tuning, or architecture selection.
3. **Zero Signer Overlap:** $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$.

---

## 8. Proposed Evaluation Metrics & Production Acceptance Plan

To evaluate future Stage 4 sequence models rigorously, metrics must assess both sequence-level classification accuracy and real-time streaming behavior.

### 8.1 Proposed Evaluation Metrics

| Metric Category | Metric Name | Definition / Mathematical Formulation | Objective |
|---|---|---|---|
| **Classification Quality** | **Sequence Macro F1** | $\frac{1}{K} \sum_{k=1}^K \frac{2 \cdot P_k \cdot R_k}{P_k + R_k}$ evaluated over stabilized sign intervals | Balance across all 24 classes |
| | **Worst-Class Recall** | $\min_{k \in [1, K]} R_k$ across all 24 classes | Eliminate catastrophic class failures |
| | **Transition False-Trigger Rate** | $\frac{\text{Spurious Emissions During Transitions}}{\text{Total Transition Intervals}}$ | Prevent garbage outputs between signs |
| **Probability Calibration** | **Sequence Multiclass Brier Score** | $\frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K (p_{ik} - y_{ik})^2$ | Ensure reliable confidence scores |
| **Temporal Latency** | **Temporal Window Span** | Duration spanned by buffer: $(W - 1) \times \Delta t$ (e.g. for $W=8$ at 30 FPS: $(8-1) \times 33.3\text{ ms} \approx 233.3\text{ ms}$; for $W=10$: $300.0\text{ ms}$; for $W=12$: $366.7\text{ ms}$) | Context duration for sequence modeling |
| | **Initial Buffer Fill Time** | Time to acquire first $W$ frames: $W \times \Delta t$ (e.g. $8 \times 33.3\text{ ms} \approx 266.7\text{ ms}$) | Startup/reset warmup duration |
| | **Incremental Streaming Latency ($L_{\text{stream}}$)** | Per-frame computational delay after buffer priming: $L_{\text{feat}} + L_{\text{inf}} + L_{\text{dec}}$ (architectural estimate: $\sim 1.0 - 2.5\text{ ms}$; not measured on project hardware and not acceptance evidence) | Streaming throughput budget |
| | **Total End-to-End Latency ($L_{\text{e2e}}$)** | Total time from camera exposure of latest frame to prediction display: $L_{\text{capture}} + L_{\text{CV}} + L_{\text{feat}} + L_{\text{inf}} + L_{\text{dec}} + L_{\text{transport}}$ | User-perceived interactive responsiveness |
| **System Behavior** | **Abstention Precision** | $\frac{\text{Correct Abstentions During Transitions}}{\text{Total Abstention Events}}$ | Verify graceful degradation |

### 8.2 Conceptual Acceptance Gates *(Proposed — Requires Lead Approval)*

The following thresholds are proposed as baseline targets for Stage 4 evaluation. **These numeric thresholds are provisional and strictly subject to Lead review and formal authorization:**

- **Proposed Gate 1 (Macro F1):** Sequence Macro F1 $\ge 0.9000$ on unseen validation signer. *(Proposed)*
- **Proposed Gate 2 (Worst-Class Recall):** Minimum per-class recall $\ge 0.7500$ (target $\ge 0.8000$). *(Proposed)*
- **Proposed Gate 3 (Transition False-Trigger Suppression):** False-positive emission rate during active inter-sign transitions $< 5.0\%$. *(Proposed)*
- **Proposed Gate 4 (Inference Latency):** Model inference latency $< 3.0\text{ ms}$ (mean) and $< 5.0\text{ ms}$ (P95) on single-thread CPU. *(Proposed — architectural estimate only, not measured on project hardware and not acceptance evidence).*
- **Proposed Gate 5 (Total Buffering Horizon):** Maximum temporal window span $(W - 1) \times \Delta t \le 366.7\text{ ms}$ ($W \le 12\text{ frames}$ at $\sim 30\text{ FPS}$) to maintain interactive conversational fluidity. *(Proposed)*
- **Proposed Gate 6 (Artifact Size):** Serialized model bundle $< 25.0\text{ MB}$. *(Proposed)*

---

## 9. Runtime Streaming Architecture & Buffer Management

```
Live Video Stream (30 FPS)
       │
       ▼
 [ Frame Queue ] ──> [ Dropped Frame Detector ] ──(If gap > 200ms)──> [ Reset Buffer & State ]
       │
       ▼
  [ Ring Buffer ] (Candidate capacity W=8–12 frames, FIFO)
        │
        ├── Case A: Buffer not full (< W frames) ──> Emit ABSTAIN ("WARMING_UP")
        ├── Case B: Hand lost in frame t         ──> Emit ABSTAIN ("HAND_OCCLUDED")
        └── Case C: Buffer full (W valid frames) ──> Dispatch to Sequence Model
                                                               │
                                                               ▼
                                                  [ Temporal Logit Stream ]
                                                               │
                                                               ▼
                                                  [ Hysteresis & Debounce ]
                                                  (Requires D consecutive frames)
                                                               │
                                                               ▼
                                                  [ Stable Output Emission ]
```

### Runtime Specifications:
1. **Window Size ($W$), Temporal Span & Stride ($S$):**
   - The candidate runtime window is **$W = 8–12\text{ frames}$**.
   - For $W$ frames sampled at approximately $\Delta t$ apart, the **temporal window span** is always:
     $$\text{window temporal span} = (W - 1) \times \Delta t$$
     *(Note: The temporal window span must NOT be described as $W \times \Delta t$.)*
   - At approximately 30 FPS ($\Delta t \approx 33.3\text{ ms}$), this corresponds to:
     - $W = 8 \to \text{span } 233.3\text{ ms}$
     - $W = 10 \to \text{span } 300.0\text{ ms}$
     - $W = 12 \to \text{span } 366.7\text{ ms}$
   - The **initial buffer fill time** is separately:
     $$\text{initial buffer fill time} = W \times \Delta t$$
     (e.g., at approximately 30 FPS: $W=8 \to 266.7\text{ ms}$, $W=10 \to 333.3\text{ ms}$, $W=12 \to 400.0\text{ ms}$).
   - Stride $S = 1$ frame (evaluated on every arriving frame for minimal latency) or $S = 2$ frames (evaluates every $\sim 66.7\text{ ms}$ to reduce CPU load).
2. **Latency Breakdown & Causal Streaming Dynamics:**
   To maintain clear causal streaming semantics, the following four latency components are distinguished:
   - **Temporal Window Span:** $(W - 1) \times \Delta t$, the continuous physical duration spanned by the frames currently present in the buffer.
   - **Initial Buffer Fill Time:** $W \times \Delta t$, the one-time transient duration required to populate an empty buffer on stream startup or after a tracking reset before the first temporal window can be evaluated.
   - **Incremental Streaming / Inference Latency:** $L_{\text{feat}} + L_{\text{inf}} + L_{\text{dec}}$, the per-frame computational delay incurred between the arrival of a new video frame at a primed buffer and the emission of an updated prediction (architectural estimate: $\sim 1.0 - 2.5\text{ ms}$; not measured on project hardware and not acceptance evidence).
   - **Total End-to-End Latency:** $L_{\text{e2e}} = L_{\text{capture}} + L_{\text{CV}} + L_{\text{feat}} + L_{\text{inf}} + L_{\text{dec}} + L_{\text{transport}}$.
   *(Note: Initial buffer fill time and user-perceived streaming latency are NOT identical; in a causal sliding window, once the buffer is primed, user-perceived updates occur incrementally at the camera's frame rate with only incremental computational delay.)*
3. **Dropped Frame & Discontinuity Handling:**
   - If $\Delta t > 200\text{ ms}$ (e.g. browser tab backgrounded, camera drop), the buffer is immediately purged and temporal hidden state is reset to prevent computing corrupt velocity spikes.
4. **Missing Hand / Tracking Loss:**
   - If MediaPipe loses tracking for $M \ge 2$ consecutive frames, the temporal state abstains immediately (`SignPrediction.unconfident_reason = "TRACKING_LOST"`).
5. **Debouncing & Output Stabilization:**
   - A sign emission requires the decoder to maintain class prediction stability for at least $D=3$ consecutive evaluations before updating the public state, eliminating single-frame flicker.

---

## 10. Failure Modes & Engineering Mitigations

| Failure Mode | Root Cause | Impact on Pipeline | Engineering Mitigation |
|---|---|---|---|
| **1. Variable Signing Speed** | Fast signers transition in $\sim 100\text{ ms}$; slow signers take $\sim 400\text{ ms}$. | Fixed window $W$ may capture multiple signs (fast) or fail to capture transition (slow). | Multi-scale dilated convolutions (TCN) or dynamic time-warping representation; adaptive stride based on velocity. |
| **2. Temporary Landmark Occlusion** | Thumb or fingers pass behind palm during complex rotation. | MediaPipe outputs erratic coordinates or snaps to palm center. | Confidence gating on landmark visibility; if detector confidence $<0.6$, freeze temporal state or abstain. |
| **3. Co-articulation Distortion** | Sign shape is influenced by preceding/succeeding letters (e.g. `T` after `O` vs `T` after `B`). | Static posture varies depending on movement origin. | Sequence models explicitly model transition context; train on continuous multi-letter sequences. |
| **4. Repeated Identical Signs** | Signer fingerspells double letters (e.g. "LL" in "HELLO"). | Continuous high confidence without transition boundary. | Implement ballistic movement detection (detecting the subtle physical "bounce" or lateral shift signers use for double letters). |
| **5. Stale Temporal State** | Signer drops hand, pauses, then raises hand in a new sign. | Old buffer frames contaminate new sign. | Velocity threshold reset: if wrist position jumps $>0.3$ normalized units or hand disappears, flush buffer. |
| **6. High-Frequency Tracking Jitter** | Sensor noise creates artificial micro-velocities when hand is stationary. | Spurious velocity features degrade stationary predictions. | Apply exponential moving average (EMA) smoothing ($\alpha = 0.7$) to landmark coordinates before differential feature extraction. |

---

## 11. Architectural Compatibility with Existing Subsystems

The proposed Stage 4 temporal architecture conforms strictly to the project's **Pragmatic Hexagonal Architecture** and Clean Architecture principles:

```
                            Hexagonal Decoupling in Stage 4
                            -------------------------------
  [ Domain Layer ]
    • Immutable dataclasses: TemporalSignPrediction, SequenceSegment, TemporalMetrics
    • Pure standard-library policies: HysteresisDebouncer, AbstentionPolicy
    • Zero external dependencies (no NumPy, no PyTorch, no scikit-learn)

  [ Application Layer ]
    • Ports: TemporalSequenceModelPort, TemporalFrameBufferPort
    • Use Case: RecognizeSignSequenceUseCase
    • Manages frame arrival, buffer dispatch, and confidence aggregation

  [ Infrastructure Layer ]
    • Adapters: TcnSequenceModelAdapter, RingBufferAdapter
    • Wraps ML runtimes (ONNX Runtime / TorchScript / scikit-learn)
    • Implements vectorized array transformations

  [ Presentation / API Layer ]
    • FastAPI WebSocket endpoint: /ws/recognition/temporal
    • Emits structured JSON events with sequence hypothesis and latency diagnostics
```

- **Stage 2 Compatibility:** Consumes standard `NormalizedHand` instances directly without modifying MediaPipe landmarker configs.
- **Stage 3 Compatibility:** Reuses `GeometricFeatureExtractorV4` and `ModelBundle` structures without modifying existing code.
- **FastAPI Transport Compatibility:** WebSocket protocols easily extend with a sequence streaming message type (`type: "sequence_prediction"`), maintaining sub-30 ms frame delivery.

---

## 12. Implementation Confirmation: Zero Modifications

Stage 4 M0 introduced zero application/source-code modifications and zero test-file modifications. Existing uncommitted Stage 3 changes remain untouched.

Pursuant to the strict governance constraints of Stage 4 Milestone 0:

- **Stage 4 source files modified:** **0**
- **Stage 4 test files modified / created:** **0**
- **Stage 4 tests executed:** **0**
- **Stage 4 models trained:** **0**
- **Stage 4 experiments executed:** **0**
- **Signer D samples accessed:** **0**

This document represents **exclusively an architectural and data-feasibility specification**.

---

## 13. Git Source-of-Truth Status

Git HEAD remains at the Stage 2 approved baseline commit. The working tree contains existing uncommitted Stage 3 work and the uncommitted Stage 4 M0 documentation. No Stage 4 M0 commit or tag has been created.

Preserved Git State:
- **Branch:** `master`
- **HEAD Commit:** `dc9c8ee2d3f78a3c7536af41b48f8174da98333a` (Stage 2 approved baseline)
- **Status:** Uncommitted, untagged state preserved. Stage 3 changes remain untouched in the working directory.

```text
G:\asl-translator-stage2fixed\asl-translator> git status
On branch master
Changes not staged for commit:
	modified:   .gitignore
	modified:   README.md
	modified:   backend/pyproject.toml
	modified:   backend/src/asl_translator/api/main.py
	modified:   backend/src/asl_translator/application/errors.py
	modified:   backend/src/asl_translator/application/ports/__init__.py
	modified:   backend/src/asl_translator/config/settings.py
	modified:   backend/src/asl_translator/domain/recognition/__init__.py
	modified:   backend/src/asl_translator/infrastructure/ml/__init__.py
	backend/tests/fixtures/sample_landmarks.py
	backend/tests/integration/test_vision_benchmark_websocket.py
	backend/uv.lock
	docs/PROJECT_MASTER.md
	docs/stages/STAGE_03_SIGN_RECOGNITION.md
	frontend/src/features/camera/CameraPreview.tsx
	frontend/tsconfig.app.tsbuildinfo

Untracked files:
	backend/models/diagnostic_separability_results.json
	backend/models/feature_v1_v2_v3_ablation_report.json
	backend/models/feature_v1_vs_v2_ablation_report.json
	backend/models/landmark_augmentation_report.json
	backend/models/model_capacity_mlp_report.json
	backend/models/training_evaluation_report.json
	backend/models/v4_controlled_experiment_report.json
	backend/scripts/extract_dataset_landmarks.py
	backend/scripts/run_controlled_v4_experiment.py
	backend/scripts/run_feature_ablation.py
	backend/scripts/run_feature_ablation_v3.py
	backend/scripts/run_landmark_augmentation_experiment.py
	backend/scripts/run_model_capacity_experiment.py
	backend/scripts/train_recognition_model.py
	backend/src/asl_translator/api/schemas/recognition_ws.py
	backend/src/asl_translator/api/websocket/recognition.py
	backend/src/asl_translator/application/ports/recognition.py
	backend/src/asl_translator/application/services/recognize_sign.py
	backend/src/asl_translator/domain/recognition/errors.py
	backend/src/asl_translator/domain/recognition/models.py
	backend/src/asl_translator/infrastructure/ml/compact_mlp.py
	backend/src/asl_translator/infrastructure/ml/dataset.py
	backend/src/asl_translator/infrastructure/ml/dataset_extractor.py
	backend/src/asl_translator/infrastructure/ml/evaluation.py
	backend/src/asl_translator/infrastructure/ml/geometric_feature_extractor.py
	backend/src/asl_translator/infrastructure/ml/landmark_augmenter.py
	backend/src/asl_translator/infrastructure/ml/model_bundle.py
	backend/src/asl_translator/infrastructure/ml/sklearn_sign_classifier.py
	backend/tests/fixtures/fake_recognition.py
	backend/tests/integration/test_recognition_pipeline.py
	backend/tests/integration/test_recognition_websocket.py
	backend/tests/performance/test_recognition_latency.py
	backend/tests/unit/application/test_recognize_sign.py
	backend/tests/unit/infrastructure/ml/
	docs/STAGE_03_ENGINEERING_REPORT.md
	docs/STAGE_03_FINAL_EVIDENCE_REVIEW.md
	docs/STAGE_03_REPRESENTATION_SEPARABILITY_ANALYSIS.md
	docs/STAGE_03_V4_FEATURE_DESIGN.md
	docs/STAGE_04_TEMPORAL_ARCHITECTURE.md
	frontend/src/features/recognition/

G:\asl-translator-stage2fixed\asl-translator> git rev-parse HEAD
dc9c8ee2d3f78a3c7536af41b48f8174da98333a
```

---

## 14. Final Status

**STAGE 4 M0 ARCHITECTURE & DATA-FEASIBILITY DESIGN COMPLETE — STOPPING FOR LEAD REVIEW**

