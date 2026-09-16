# Stage 4 Milestone 4: Temporal Model & Training Experiment Plan

**Document Version:** 1.2.0  
**Milestone:** Stage 4 Milestone 4 (M4) — Corrected Design & Experiment Plan  
**Parent Architecture:** [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
**Baseline Implementation:** [`docs/STAGE_04_M3_TEMPORAL_REPRESENTATION.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M3_TEMPORAL_REPRESENTATION.md)  
**Git Baseline Commit:** `8ae2956ea3c4305b81415dbb66bb685797de3f63` (`stage4-m3`)  
**Status:** PLAN REVISED — PENDING SENIOR LEAD APPROVAL (ZERO IMPLEMENTATION AUTHORIZED)  
**Author:** Primary Implementation & ML Engineer  
**Reviewer:** Senior Architecture / ML / QA Lead  

---

## Revision History

| Version | Date | Status | Description of Changes |
|---|---|---|---|
| **1.0.0** | 2026-09-16 | Rejected for Revision | Initial experiment plan draft for temporal sequence modeling. |
| **1.1.0** | 2026-09-16 | Rejected for Revision | **Lead Review Corrections:**<br>1. Corrected Exp 0 to authoritative frozen Stage 3 V4 Logistic Regression baseline.<br>2. Explicitly clarified current-data scope as "held-sign temporal stability / temporal aggregation experiments."<br>3. Prohibited asserting that lack of improvement on held signs disproves temporal value for genuine dynamic signing.<br>4. Established clip-level paired bootstrap methodology and recognized sliding-window correlation.<br>5. Decoupled reference comparison, statistical uncertainty, and production gates.<br>6. Moved post-hoc optimizations out of M4 scope into explicit future follow-up.<br>7. Clarified Exp 0 as frozen reference evaluation.<br>8. Separated hypothesis criteria from production gates.<br>9. Reframed future dataset specifications as initial acquisition targets. |
| **1.2.0** | 2026-09-16 | Plan Revised — Pending Lead Approval | **Lead Review Final Targeted Corrections:**<br>1. **Qualified H1 Null-Result Interpretation:** Replaced overbroad claims with experiment-local conclusion: *"On the current held-sign validation data, the tested temporal aggregation/model configurations did not produce a measurable improvement over the frozen Stage 3 V4 reference under the predefined evaluation criteria."* Clarified that evidence is specific to the current dataset, held-sign recordings, tested W/model configs, and validation protocol, and is NOT evidence about genuine dynamic signing.<br>2. **Qualified Scientific Question & Generalization Scope:** Changed opening question to *"Does temporal sequence modeling provide measurable value beyond Stage 3 static geometric recognition under the current signer-held-out validation protocol?"* Explicitly documented that M4 evaluates transfer to single validation Signer B, does not establish broad population-level generalization, broader generalization requires a larger/diverse genuine temporal dataset, and Signer D remains permanently sealed. |

---

## 1. Executive Summary & Objective

The objective of **Milestone 4 (M4)** is to design a rigorous, scientifically controlled experiment to answer a foundational engineering question:

> **"Does temporal sequence modeling provide measurable value beyond Stage 3 static geometric recognition under the current signer-held-out validation protocol?"**

### 1.1 Scope of Cross-Signer Evaluation
M4 evaluates cross-signer transfer from the training signer cohort (`Signers A, C, E`) to a single unseen validation signer (`Signer B`).
- This protocol measures cross-signer transfer under the available data partition; it does **not** establish broad population-level generalization across the wider ASL signing population.
- Establishing broad population-level generalization requires evaluation on a significantly larger, more diverse, genuine temporal dataset.
- Signer D remains permanently sealed under the authoritative domain invariant and must not be accessed or evaluated to expand or strengthen the M4 evidence.

### 1.2 Non-Dogmatic Scientific Stance
M4 does **not** assume that temporal sequence modeling will improve recognition accuracy or resolve static edge cases. The experiment is designed with complete neutrality: it is equally capable of demonstrating **improvement**, **no improvement**, or **degradation**. Scientific validity is preserved regardless of outcome.

Specifically:
- If temporal modeling **improves** validation metrics on Signer B (especially for confused fist signs `S`, `T`, `A`, `E`), the empirical lift on this validation partition is documented with appropriate statistical uncertainty (clip-level bootstrap confidence intervals).
- If temporal modeling provides **no improvement** over single-frame Stage 3 classification, the conclusion is strictly experiment-local: *on the current held-sign validation data, the tested temporal aggregation/model configurations did not produce a measurable improvement over the frozen Stage 3 V4 reference under the predefined evaluation criteria*, and Stage 3 remains the authoritative baseline.
- If temporal modeling **degrades** performance on Signer B (e.g. through overfitting to training-signer tremor, hand sway, or tracking noise across temporal windows), the failure modes are isolated, quantified, and attributed to specific architectural characteristics.

### 1.3 Strict Governance & Non-Implementation Boundary
Pursuant to project governance:
- **Zero Implementation Authorized:** No model architectures, training loops, dataset extraction scripts, or inference adapters are created in this milestone.
- **Zero Model Training:** No models are fitted, tuned, or benchmarked during the planning phase.
- **Zero Data Fabrication:** No static images or clips are artificially concatenated to simulate temporal transitions.
- **Zero Signer D Access:** Signer D remains permanently sealed under the authoritative domain invariant `SignerSplitDefinition.is_signer_sealed(signer_id)`.

---

## 2. Relationship to Stage 3 Static Recognition Baseline

### 2.1 The Authoritative Controlled Stage 3 V4 Baseline
Stage 3 developed single-frame geometric feature extraction (Schema 4.0.0, 111-D) and established an authoritative controlled baseline model using **Logistic Regression**. The frozen empirical performance metrics of this baseline model on unseen validation signer `B` (trained on signers `A, C, E`, with Signer `D` permanently sealed) are:

- **Macro F1:** **$0.8821$** ($88.21\%$)
- **Worst-Class Recall:** **$0.5242$** ($52.42\%$) (specifically concentrated in closed-fist signs `S`, `T`, `A`, `E`, `N` and adjacent/crossed signs `R`, `U`, `V`)
- **Multiclass Brier Score:** **$0.1735$**
- **Single-Thread CPU Inference Latency:** Mean **$1.6201\text{ ms}$**, P95 **$4.0832\text{ ms}$**
- **Serialized Model Artifact Size:** **$0.0233\text{ MB}$** ($24.4\text{ KB}$)
- **Production Acceptance Status:** Did **not** pass all provisional production gates (specifically worst-class recall threshold $\ge 0.7500$).

### 2.2 Physical Root Cause of Static Limitations
In the inspected single-camera recordings and static landmark representations, physical self-occlusion frequently obscures direct line-of-sight observation of key anatomical contacts:
- Thumb tucked under index finger in `T`.
- Thumb resting across proximal phalanges in `S`.
- Thumb tucked under curled digits in `E`.
- Thumb resting upright beside index MCP in `A`.

Single-camera landmark estimators infer these joint coordinates via statistical priors, resulting in overlapping landmark distributions across signers.

### 2.3 Role of Stage 4 Temporal Modeling
Stage 4 does **not** replace or redesign Stage 3. Stage 3 components remain active, decoupled, and unmodified. Stage 4 sits strictly downstream, consuming standardized frame inputs (`TemporalFrameInput`) and evaluating whether temporal context over a short sliding window ($W=12$ frames, $\approx 366.7\text{ ms}$ at 30 FPS) provides discriminative benefit beyond the authoritative Stage 3 V4 baseline under the current validation protocol.

```
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 3 (Preserved Baseline Component)                                │
│   Single Frame ──> [ GeometricFeatureExtractorV4 ] ──> 111-D Vector    │
│                           │                                            │
│                           ▼                                            │
│              [ Sklearn Logistic Regression ]                           │
│                           │                                            │
│                           ▼                                            │
│              Authoritative Stage 3 V4 Baseline:                        │
│              Macro F1:          0.8821 (88.21%)                        │
│              Worst-Class Recall: 0.5242 (52.42%)                       │
│              Brier Score:       0.1735                                 │
│              Mean Latency:      1.6201 ms (P95: 4.0832 ms)             │
│              Artifact Size:     0.0233 MB                              │
└───────────────────────────┬────────────────────────────────────────────┘
                            │ Standardized TemporalFrameInput Stream
                            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Stage 4 (Downstream Sequence Processing)                               │
│   Sliding Window (W=12) ──> [ TemporalRepresentationPort ]             │
│                                    │                                   │
│                                    ▼                                   │
│                          Temporal Model Input                          │
│                          ([W, 111] or [W, 63])                         │
│                                    │                                   │
│                                    ▼                                   │
│                          [ TemporalModelPort ]                         │
│                                    │                                   │
│                                    ▼                                   │
│              Temporal Evaluation vs. Frozen Stage 3 V4 Baseline        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Feasibility Analysis & Scope Boundaries

A rigorous architectural audit of the available project dataset (`backend/data/asl_static_landmarks.parquet`, derived from the Pugeault & Bowden `fingerspelling5` benchmark) establishes definitive boundaries for what can and cannot be evaluated.

### 3.1 Known Structural Limitations of Current Data
1. **Single-Sign Clips Exclusively:** Every recorded clip across all signers contains exactly one held letter (e.g. Signer A, Clip 0 contains 524 consecutive frames of sign `A`). There are **zero** multi-letter sequences.
2. **Zero Inter-Sign Transitions:** There are no recordings of hands moving from one sign to another. Natural biomechanical coarticulation does not exist in the dataset.
3. **Stationary Handshapes:** Signers held a static handshape while moving their hand slightly in front of the depth sensor to vary translation and orientation. The physical finger articulations do not exhibit dynamic transitions.
4. **Synthetic Monotonic Frame Counters:** Frames are indexed by 1-based sequential integers without real-world hardware timestamps or inter-frame delta-time ($\Delta t$) records.
5. **Restricted Signer Diversity:** The dataset includes only 5 signers (`A`, `B`, `C`, `D`, `E`), of which `D` is permanently sealed. Training is constrained to 3 signers (`A`, `C`, `E`), and validation to 1 signer (`B`).

### 3.2 Explicit Scope Boundary: Held-Sign Stability vs. Dynamic Sequences

> [!IMPORTANT]
> **M4 EXPERIMENTAL SCOPE DEFINITION:**
> Because the current dataset contains only isolated held-sign recordings, M4 experiments executed on this dataset are explicitly designated as **"held-sign temporal stability / temporal aggregation experiments."**
>
> They **MUST NOT** be described as genuine:
> - dynamic ASL sequence recognition
> - transition recognition
> - coarticulation learning
> - sentence or word sequence modeling

Current-data M4 results can evaluate whether short temporal context improves stability or classification of held signs under optical landmarker jitter. They **cannot** establish performance on genuine sign-to-sign transitions or natural fingerspelling sequences.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      EXPERIMENTAL SCOPE BOUNDARY                        │
├────────────────────────────────────┬────────────────────────────────────┤
│ SCOPE A: FEASIBLE ON CURRENT DATA  │ SCOPE B: REQUIRES FUTURE DATASET   │
│ (Held-Sign Stability Experiments)  │ (Genuine Dynamic Sequence Learning)│
├────────────────────────────────────┼────────────────────────────────────┤
│ • Multi-frame windowing on held    │ • Dynamic inter-sign transition    │
│   signs ([W, 111] and [W, 63])     │   disambiguation                   │
│ • Testing if temporal context      │ • Transition false-trigger rate    │
│   filters sensor/landmarker jitter │   suppression                      │
│ • Testing if temporal models       │ • Natural coarticulation modeling  │
│   overfit to signer hand sway      │ • Continuous fingerspelling        │
│ • Temporal prediction stability    │   sentence / word decoding         │
│   across adjacent sliding windows  │ • Hardware timestamp jitter and    │
│ • Single-thread CPU inference      │   frame-rate variation handling    │
│   latency benchmark                │ • Rest-pose / neutral-hand         │
│ • Model artifact size verification │   boundary detection               │
└────────────────────────────────────┴────────────────────────────────────┘
```

### 3.3 Core Scientific Principle: Negative Results Interpretation
> [!WARNING]
> **NEGATIVE RESULTS ON HELD-SIGN DATA DO NOT DISPROVE TEMPORAL SEQUENCE MODELING:**
> If temporal modeling on the current dataset yields no improvement or causes degradation, the conclusion is strictly experiment-local:
>
> *"On the current held-sign validation data, the tested temporal aggregation/model configurations did not produce a measurable improvement over the frozen Stage 3 V4 reference under the predefined evaluation criteria."*
>
> This outcome provides empirical evidence specific to the current dataset, held-sign recordings, tested window/model configurations, and the current signer-held-out validation protocol.
>
> It **DOES NOT** prove that optical landmarker jitter is not a limiting factor in general, that temporal context contains no useful discriminative information in dynamic contexts, or that temporal sequence modeling has no value for genuine dynamic signing. Genuine dynamic signing involves articulatory velocity profiles and trajectory transitions that are physically absent from stationary held-sign clips.

### 3.4 Absolute Prohibitions on Synthetic Data Manipulation
To preserve rigorous scientific integrity:
- **PROHIBITION 1: No Synthetic Sequence Stitching.** Concatenating static frames from different letter clips (e.g. stitching 10 frames of `C` to 10 frames of `A`) is strictly forbidden. Synthetic cuts create unphysical coordinate jumps that train models to detect artifact boundaries rather than human biomechanics.
- **PROHIBITION 2: No Pseudo-Transition Label Generation.** Inventing artificial transition labels (e.g. marking the boundary between two concatenated static clips as "transition") is strictly forbidden.
- **PROHIBITION 3: No Misrepresenting Held-Sign Windowing as Dynamic Modeling.** Generating sliding windows over stationary frames must be transparently documented as evaluating held-sign stability, never claimed as dynamic sequence recognition.

---

## 4. Scientific Hypotheses & Non-Dogmatic Framing

The M4 experiment is governed by four explicit, falsifiable hypotheses. All numerical thresholds in this section are pre-registered **Hypothesis / Effect-Size Criteria** for scientific evaluation and are strictly separated from Production Acceptance Gates.

### Hypothesis H1: Temporal Filtering of Sensor Jitter on Held Signs
* **Hypothesis Statement:** Feeding a sequence of $W=12$ frames ($\approx 366.7\text{ ms}$) of continuous geometric features ($[W, 111]$) to a sequence model will smooth optical landmarker coordinate jitter, improving worst-class recall on unseen Signer B relative to the frozen Stage 3 V4 baseline under the current validation protocol.
* **Pre-Registered Hypothesis / Effect-Size Criterion:**
  $$\Delta R_{\text{worst}} \ge +5.0\% \quad (R_{\text{worst}} \ge 0.5742 \text{ vs. Stage 3 baseline } 0.5242)$$
* **Null Hypothesis $H1_0$ (Temporal Inefficacy on Held Signs):**
  $$|\Delta \text{Macro F1}| < 0.5\% \quad \text{and} \quad |\Delta R_{\text{worst}}| < 2.0\%$$
  reflecting that, on the current held-sign validation data, the tested temporal aggregation/model configurations did not produce a measurable improvement over the frozen Stage 3 V4 reference under the predefined evaluation criteria.
* **Degradation Hypothesis $H1_{\text{deg}}$ (Temporal Overfitting to Hand Sway):**
  $$\Delta \text{Macro F1} < -1.0\% \quad \text{or} \quad \Delta R_{\text{worst}} < -3.0\%$$
  reflecting that temporal models appear to memorize idiosyncratic training-signer trajectory artifacts (hand sway, tremor) that do not transfer to validation Signer B under the current protocol.

### Hypothesis H2: Engineered Geometric Representation vs. Raw Landmark Trajectories
* **Hypothesis Statement:** The Stage 3 engineered geometric representation ($[W, 111]$, Schema 4.0.0) will achieve superior performance on validation Signer B compared to raw 3D landmark trajectories ($[W, 63]$) under the current signer-held-out protocol (trained on A, C, E), because pre-encoded rotational and palm-scale invariances reduce sensitivity to unaligned spatial coordinates.
* **Alternative Hypothesis $H2_{\text{alt}}$:** Raw 3D landmark trajectories ($[W, 63]$) will match or outperform $[W, 111]$ because sequence models learn optimal spatio-temporal features directly without inductive bias constraints imposed by static geometry formulas.

### Hypothesis H3: Architectural Complexity vs. Inductive Bias & Latency
* **Hypothesis Statement:** 1D Temporal Convolutional Networks (Causal TCN) will outperform recurrent architectures (GRU) in validation F1 on Signer B and single-thread CPU inference latency ($< 2.0\text{ ms}$ vs. $> 2.5\text{ ms}$) on fixed windows ($W=12$), because causal dilations provide multi-scale temporal receptive fields without sequential recurrent bottlenecks.
* **Null Hypothesis $H3_0$:** A simple flat Temporal MLP baseline will achieve equivalent accuracy to TCN and GRU, demonstrating that complex sequence inductive biases provide no measurable advantage over a fixed-length window when evaluating stationary signs.

---

## 5. Experimental Matrix & Controlled Comparison

The experimental matrix consists of a strictly controlled, 3-tier comparative design. Exp 0 is an immutable frozen reference evaluation; Exp A1–C2 are trained models evaluated against Exp 0 under identical cross-signer splits.

```
                                  EXPERIMENTAL MATRIX
                                  -------------------
  Tier 0: Frozen Reference Evaluation
  [ Exp 0: Frozen Stage 3 V4 Reference ] ──> Single Frame (111-D) ──> Pre-trained Logistic Regression
  
  Tier 1: Representation Comparison (Controlled Architecture: Temporal MLP)
  ├── [ Exp A1: Temp MLP [W, 111] ] ──> Flat (12 x 111 = 1332) ──> Dense Layers ──> Trained Model
  └── [ Exp A2: Temp MLP [W, 63]  ] ──> Flat (12 x 63 = 756)   ──> Dense Layers ──> Trained Model
  
  Tier 2: Sequence Inductive Bias on Primary Representation ([W, 111])
  ├── [ Exp B1: Causal TCN [W, 111] ] ──> 1D Dilated Causal Convs ──> Sequence Pooling ──> Trained Model
  └── [ Exp B2: Causal GRU [W, 111] ] ──> 1-Layer Causal GRU      ──> Last Hidden State ──> Trained Model
  
  Tier 3: Sequence Inductive Bias on Secondary Representation ([W, 63])
  ├── [ Exp C1: Causal TCN [W, 63]  ] ──> 1D Dilated Causal Convs ──> Sequence Pooling ──> Trained Model
  └── [ Exp C2: Causal GRU [W, 63]  ] ──> 1-Layer Causal GRU      ──> Last Hidden State ──> Trained Model
```

### 5.1 Detailed Specification Table

| Exp ID | Execution Type | Input Representation | Input Shape | Model Architecture | Train Signers | Val Signer | Sealed Signer | Core Question Answered |
|---|---|---|:---:|---|:---:|:---:|:---:|---|
| **Exp 0** | **Frozen Reference Evaluation** | Single-frame V4 Vector | $[1, 111]$ | **Pre-trained Stage 3 V4 Logistic Regression** | A, C, E *(fitted in Stage 3)* | B | D (SEALED) | Authoritative frozen baseline performance |
| **Exp A1** | Trained Experiment | Flattened V4 Window | $[1, 1332]$ | 2-layer Dense MLP (256, 128) | A, C, E | B | D (SEALED) | Does simple temporal context add value on $[W, 111]$? |
| **Exp A2** | Trained Experiment | Flattened Landmark Window | $[1, 756]$ | 2-layer Dense MLP (256, 128) | A, C, E | B | D (SEALED) | Does simple temporal context add value on $[W, 63]$? |
| **Exp B1** | Trained Experiment | Sequence of V4 Vectors | $[12, 111]$ | 3-layer Causal Dilated Conv1D | A, C, E | B | D (SEALED) | Does convolutional inductive bias improve $[W, 111]$? |
| **Exp B2** | Trained Experiment | Sequence of V4 Vectors | $[12, 111]$ | 1-layer Unidirectional GRU | A, C, E | B | D (SEALED) | Does recurrent gating improve $[W, 111]$? |
| **Exp C1** | Trained Experiment | Sequence of 3D Landmarks | $[12, 63]$ | 3-layer Causal Dilated Conv1D | A, C, E | B | D (SEALED) | Can TCN learn spatio-temporal features from raw 3D? |
| **Exp C2** | Trained Experiment | Sequence of 3D Landmarks | $[12, 63]$ | 1-layer Unidirectional GRU | A, C, E | B | D (SEALED) | Can GRU learn spatio-temporal features from raw 3D? |

### 5.2 Clarification: Exp 0 vs. Trained Experiments
- **Exp 0 is NOT trained:** It is a **frozen reference evaluation** of the pre-existing, authorized Stage 3 V4 Logistic Regression model bundle. It is not fitted, tuned, or modified during M4. It is evaluated on the exact same validation clips as the temporal models to provide an identical basis for paired clip-level comparison.
- **Exp A1–C2 are trained models:** They undergo standardized parameter initialization (seed `42`), AdamW optimization, cosine learning rate scheduling, and early stopping on Validation Signer B.

### 5.3 Controlled Experimental Constants
Across all trained experiments (Exp A1–C2):
- **Task Vocabulary:** 24 static ASL letter classes (`A`–`Y`, excluding dynamic motion letters `J` and `Z`).
- **Signer Split:** Exactly identical train (`A, C, E`), validation (`B`), and sealed test (`D`).
- **Window Length & Stride:** $W = 12$, $S = 1$ (nominal temporal span $\approx 366.7\text{ ms}$).
- **Random Seed:** Master seed `42` for weight initialization, data loader shuffling, and batching.
- **Normalization:** Feature scalers fitted strictly on training signers (`A, C, E`), applied out-of-sample to validation signer (`B`).
- **Optimization:** AdamW optimizer, initial learning rate $\eta = 10^{-3}$, weight decay $\lambda = 10^{-4}$, cosine decay, batch size 64.
- **Stopping Criterion:** Early stopping with patience of 10 epochs on Validation Macro F1.

---

## 6. Temporal Representations

The experiment compares the two formal representations approved in Milestone 3:

### 6.1 Primary Representation: `FeatureVectorTemporalRepresentation` ($[W, 111]$)
- **Input Source:** `TemporalFrameInput.feature_vector` derived from `GeometricFeatureExtractorV4`.
- **Dimensionality:** $W \times 111 = 12 \times 111$ elements.
- **Information Content:**
  - Handedness canonicalization (left hands reflected to right-hand frame).
  - 63 relative joint displacement coordinates ($21 \times 3$).
  - 15 inter-fingertip Euclidean distances.
  - 15 finger curl and articulation ratios.
  - 10 palm normal and finger plane angles.
  - 8 thumb opposition and proximity vectors.
- **Inductive Bias:** Strong domain-engineered geometric priors. Rotation-invariant and palm-scale invariant.

### 6.2 Secondary Representation: `LandmarkTemporalRepresentation` ($[W, 63]$)
- **Input Source:** `TemporalFrameInput.hand.landmarks` derived directly from Stage 2 normalizer.
- **Dimensionality:** $W \times 63 = 12 \times 63$ elements.
- **Information Content:**
  - 21 3D landmark coordinates $(x_i, y_i, z_i)$ normalized such that wrist is at origin $(0,0,0)$ and palm span $d(\mathbf{p}_0, \mathbf{p}_9) = 1.0$.
- **Inductive Bias:** Minimal geometric assumptions. Preserves spatial coordinates directly, relying on the sequence model to discover spatial-temporal patterns.

---

## 7. Temporal Model Candidates & Architectural Justification

### 7.1 Candidate 1: Lightweight Temporal MLP (Baseline)
* **Purpose:** Establish the minimal temporal baseline. Answers: *"Does concatenating $W$ consecutive frames into a dense network improve classification over single-frame Stage 3 without sequence inductive bias under the current protocol?"*
* **Architecture:**
  - Input: Flattened tensor ($1332$-D for V4; $756$-D for Raw).
  - Layers: $\text{Linear}(D_{\text{in}}, 256) \to \text{BatchNorm1d} \to \text{ReLU} \to \text{Dropout}(0.3) \to \text{Linear}(256, 128) \to \text{ReLU} \to \text{Dropout}(0.2) \to \text{Linear}(128, 24)$.
  - Parameter Count: $\approx 375\text{k}$ params (V4), $\approx 228\text{k}$ params (Raw).
  - Target Inference Latency: $< 0.5\text{ ms}$ on single-thread CPU.
  - Risk Profile: Lowest architectural complexity, but ignores temporal shift invariance and treats time steps as fixed input dimensions.

### 7.2 Candidate 2: 1D Temporal Convolutional Network (Causal TCN)
* **Purpose:** Evaluate causal temporal feature extraction with explicit receptive fields. Answers: *"Do multi-scale causal convolutions over temporal windows extract better temporal features than dense stacking or recurrence?"*
* **Architecture:**
  - Input: Sequence tensor $[B, D_{\text{in}}, W]$ where $D_{\text{in}} \in \{111, 63\}$, $W=12$.
  - Structure: 3 residual blocks with causal dilated 1D convolutions:
    - Block 1: Channels $64$, Kernel size $3$, Dilation $d=1$, Receptive field $3$ frames ($\approx 66.7\text{ ms}$).
    - Block 2: Channels $64$, Kernel size $3$, Dilation $d=2$, Receptive field $7$ frames ($\approx 200.0\text{ ms}$).
    - Block 3: Channels $64$, Kernel size $3$, Dilation $d=4$, Receptive field $15$ frames ($> W$, covers full window).
  - Head: Global average pooling over time $\to \text{Linear}(64, 24)$.
  - Parameter Count: $\approx 45\text{k} - 55\text{k}$ params.
  - Target Inference Latency: $1.0 - 2.0\text{ ms}$ on single-thread CPU.
  - Justification: Causal masking guarantees zero future-frame leakage. Strict $O(1)$ computation per frame in ring buffer. Zero hidden state drift during dropouts.

### 7.3 Candidate 3: Gated Recurrent Unit (GRU)
* **Purpose:** Evaluate recurrent hidden-state sequence modeling. Answers: *"Does recursive gating capture temporal evolution better than feedforward convolutions over short windows?"*
* **Architecture:**
  - Input: Sequence tensor $[B, W, D_{\text{in}}]$.
  - Layer: 1-layer unidirectional GRU with hidden dimension $H = 64$.
  - Dropout: Input dropout $0.2$.
  - Head: Final step hidden state $\mathbf{h}_W \to \text{Linear}(64, 24)$.
  - Parameter Count: $\approx 35\text{k} - 45\text{k}$ params.
  - Target Inference Latency: $1.5 - 2.5\text{ ms}$ on single-thread CPU.
  - Justification: Unidirectional formulation guarantees causal processing. GRU has fewer parameters and faster convergence than LSTM on short sequences ($W=12$).

### 7.4 Formally Excluded Architectures

#### Long Short-Term Memory (LSTM)
* **Status:** Formally Excluded from primary matrix.
* **Rationale:** On short temporal horizons ($W=12$ frames, $\approx 366.7\text{ ms}$), the additional cell state $\mathbf{c}_t$ and output gate in LSTM increase parameter count by $\approx 33\%$ over GRU without theoretical benefit, as vanishing gradients do not occur over 12 steps. GRU is preferred for real-time CPU efficiency.

#### Temporal Transformer / Multi-Head Self-Attention
* **Status:** Formally Excluded from M4.
* **Rationale:**
  1. *Severe Sample Inefficiency:* Self-attention lacks inductive bias for local temporal continuity and requires massive training sets ($> 100\text{k}$ diverse sequences) to learn positional relationships.
  2. *Overfitting Risk:* With only 3 training signers, a Transformer will rapidly overfit to signer-specific motion artifacts.
  3. *Latency Budget Violation:* Self-attention projections, positional encodings, and feedforward blocks incur significant computational overhead ($> 5.0\text{ ms}$ on single-thread CPU), violating the real-time production ceiling ($< 3.0\text{ ms}$ mean).

---

## 8. Windowing & Temporal Span Configuration

### 8.1 Primary Configuration Contract
Following the approved Milestone 2 and Milestone 3 contracts:
- **Primary Window Size ($W$):** $12$ frames.
- **Primary Stride ($S$):** $1$ frame (evaluated on every incoming frame).
- **Nominal Frame Rate:** $30\text{ FPS}$ ($\Delta t \approx 33.33\text{ ms}$).

### 8.2 Precise Temporal Metrics Formulation
In accordance with Stage 4 architectural standards, temporal spans are calculated strictly as:

$$\text{Temporal Window Span} = (W - 1) \times \Delta t = (12 - 1) \times 33.33\text{ ms} = 366.67\text{ ms}$$

$$\text{Initial Buffer Fill Time} = W \times \Delta t = 12 \times 33.33\text{ ms} = 400.00\text{ ms}$$

> [!IMPORTANT]
> The temporal window span represents the physical elapsed duration between the earliest frame ($t_0$) and the latest frame ($t_{W-1}$) in the buffer. It must **never** be reported as $W \times \Delta t$.

### 8.3 Secondary Sensitivity Sweeps (Controlled Exploratory)
To verify sensitivity to the temporal horizon, the winning architecture from Tier 2 will be evaluated at two additional window sizes:
- $W = 8$ frames ($\text{span } = 7 \times 33.33\text{ ms} \approx 233.3\text{ ms}$).
- $W = 10$ frames ($\text{span } = 9 \times 33.33\text{ ms} = 300.0\text{ ms}$).

Combinatorial hyperparameter sweeps are strictly prohibited. Stride remains $S=1$ across all tests.

---

## 9. Data Splitting & Signer Sequestration Policy

Signer-aware evaluation is mandatory to prevent data leakage and evaluate cross-signer transfer from the training cohort (Signers A, C, E) to unseen validation Signer B under the current protocol.

```
                           SIGNER PARTITIONING ARCHITECTURE
                           --------------------------------
  ┌─────────────────────────┐   ┌─────────────────────────┐   ┌─────────────────────────┐
  │     TRAINING SPLIT      │   │    VALIDATION SPLIT     │   │    SEALED TEST SPLIT    │
  │     Signers A, C, E     │   │        Signer B         │   │        Signer D         │
  ├─────────────────────────┤   ├─────────────────────────┤   ├─────────────────────────┤
  │ • Model parameter       │   │ • Hyperparameter        │   │ • PERMANENTLY SEALED    │
  │   optimization          │   │   selection             │   │ • Zero access permitted │
  │ • Feature scaler        │   │ • Architecture ranking  │   │ • Evaluated only at     │
  │   fitting               │   │ • Early stopping        │   │   final production gate │
  │ • 100% of train windows │   │ • 100% of val windows   │   │ • Zero leakage guard    │
  └─────────────────────────┘   └─────────────────────────┘   └─────────────────────────┘
```

### 9.1 Cross-Signer Evaluation Scope vs. Population Generalization
M4 evaluates cross-signer transfer strictly from the training cohort (`A, C, E`) to validation Signer `B`.
- This evaluation protocol measures transfer under the available data partition; it does **not** establish broad population-level generalization.
- Establishing broad population-level generalization requires evaluation on a larger and more diverse genuine temporal sequence dataset.
- Signer D remains permanently sealed under the authoritative domain invariant and must not be accessed or evaluated to strengthen or expand the M4 evidence.

### 9.2 Permanent Signer D Sequestration Guard
Signer D remains strictly sealed. Invariant enforcement:
1. All data loading, window generation, and representation code must query the authoritative domain invariant:
   $$\text{split\_def.is\_signer\_sealed}(signer\_id) == \text{True}$$
2. Any attempt to load, inspect, preprocess, transform, or evaluate samples from Signer D triggers an immediate `SignerSequestrationError`.
3. No independent or hardcoded `"D"` detection logic is permitted; all checks delegate strictly to `SignerSplitDefinition`.

### 9.3 Complete Leakage Prevention Protocol
The experiment plan enforces strict guards against 7 forms of leakage:
1. **Signer Leakage:** $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$.
2. **Sequence / Clip Leakage:** Windows are generated strictly within individual recording clips. Windows **never** span across clips or sessions.
3. **Overlapping Window Leakage:** Because clips are strictly assigned to a single signer partition, sliding windows generated with $S=1$ never cross partition boundaries.
4. **Feature Normalization Leakage:** Z-score scalers ($\mu, \sigma$) are computed strictly on the training partition (`A, C, E`). The validation partition (`B`) is transformed using training statistics without updating them.
5. **Augmentation Leakage:** Any temporal jitter or coordinate perturbation is applied exclusively during training epochs, never to validation data.
6. **Temporal Order Leakage:** Windows preserve strict chronological frame sequence ($t_0 < t_1 < \dots < t_{W-1}$). Shuffling occurs only at the *window level* across training batches, never within a temporal window.
7. **Hyperparameter Contamination:** Early stopping and model selection are conducted strictly on validation signer `B`. No hyperparameter decisions are informed by test data.

---

## 10. Training Protocol & Regularization

### 10.1 Optimization Specification (Exp A1–C2)
- **Framework:** PyTorch (implemented strictly behind `TemporalModelPort` in infrastructure layer).
- **Loss Function:** Categorical Cross-Entropy with optional label smoothing ($\epsilon = 0.05$):
  $$\mathcal{L} = - \sum_{k=1}^K y_k^{\text{smooth}} \log \hat{p}_k, \quad y_k^{\text{smooth}} = (1 - \epsilon) y_k + \frac{\epsilon}{K}$$
- **Optimizer:** AdamW with initial learning rate $\eta = 10^{-3}$ and decoupled weight decay $\lambda = 10^{-4}$.
- **Learning Rate Schedule:** Cosine Annealing decay with 3 warmup epochs:
  $$\eta_t = \eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})\left(1 + \cos\left(\frac{t}{T_{\max}}\pi\right)\right)$$
  where $\eta_{\min} = 10^{-5}$ and $T_{\max} = 50$ epochs.
- **Batch Size:** 64 sliding windows.
- **Gradient Regularization:** Gradient norm clipping at $\| \mathbf{g} \|_2 \le 1.0$ to prevent recurrent gradient explosions.

### 10.2 Early Stopping & Checkpoint Protocol
- **Monitored Metric:** Validation Macro F1 evaluated on unseen Signer B at the end of each epoch.
- **Patience:** 10 consecutive epochs without improvement.
- **Checkpoint Rule:** The model weights achieving the highest Validation Macro F1 are saved to disk with SHA256 integrity hashing.

---

## 11. Metric Framework & Statistically Valid Methodology

Evaluation is structured into three distinct categories: Primary Decision Metrics, Secondary Diagnostic Metrics, and Engineering Performance Metrics.

```
                           METRIC TAXONOMY
                           ---------------
  ┌────────────────────────────────────────────────────────────────────────┐
  │ 1. PRIMARY METRICS (Decision-Driving Comparison vs. Stage 3 Baseline) │
  │    • Sequence / Window Macro F1 on Validation Signer B                │
  │    • Worst-Class Recall (min R_k across 24 classes)                   │
  │    • Relative Lift over Stage 3 Baseline (ΔMacro F1, ΔWorst Recall)   │
  ├────────────────────────────────────────────────────────────────────────┤
  │ 2. SECONDARY DIAGNOSTICS (Scientific Analysis & Stability)             │
  │    • Macro Precision & Macro Recall                                   │
  │    • Per-class Precision, Recall, and F1                              │
  │    • 24x24 Confusion Matrix                                           │
  │    • Multiclass Brier Score (probability calibration)                 │
  │    • Temporal Prediction Consistency (adjacent window agreement)      │
  ├────────────────────────────────────────────────────────────────────────┤
  │ 3. ENGINEERING METRICS (Runtime Feasibility)                          │
  │    • Mean Single-Thread CPU Inference Latency (ms)                    │
  │    • P95 and P99 Inference Latency (ms)                               │
  │    • Representation Transformation Latency (ms)                       │
  │    • Window Preparation / Slicing Latency (ms)                        │
  │    • Total Incremental Streaming Latency (ms)                         │
  │    • Serialized Model Artifact Size (MB)                              │
  └────────────────────────────────────────────────────────────────────────┘
```

### 11.1 Statistically Valid Comparison Methodology

> [!CAUTION]
> **OVERLAPPING SLIDING WINDOWS ARE NOT INDEPENDENT STATISTICAL REPLICATES:**
> With window length $W=12$ and stride $S=1$, adjacent sliding windows share $\frac{11}{12} \approx 91.7\%$ of their frames. Treating thousands of overlapping sliding windows within a clip as independent observations is statistically invalid **pseudoreplication**.
>
> Doing so artificially inflates sample size $N$ into the tens of thousands, falsely deflating standard errors and manufacturing spurious statistical claims.

To ensure statistical rigor, the comparison methodology adheres to the following rules:

1. **Primary Statistical Unit:** The primary unit of evaluation is the **recording clip / sequence**, not the individual sliding window.
2. **Paired Evaluation:** Every recording clip belonging to Validation Signer B is evaluated in a paired manner:
   - Evaluated by the frozen Stage 3 V4 reference model (Exp 0).
   - Evaluated by each trained temporal sequence model (Exp A1–C2).
3. **Clip-Level Aggregation:** Clip-level metrics (e.g. clip accuracy, per-class clip recall, average margin) and paired differences ($\Delta = \text{Metric}_{\text{temporal}} - \text{Metric}_{\text{Stage3}}$) are computed across the validation clips.
4. **Bootstrap Confidence Intervals:** For primary metrics ($\Delta\text{Macro F1}$, $\Delta R_{\text{worst}}$), empirical $95\%$ confidence intervals are estimated via **paired clip-level bootstrap resampling** ($B = 1,000$ resamples of complete validation clips with replacement).
5. **No Manufactured Statistical Significance:** If the number of validation clips (17 clips for Signer B) is insufficient to support an asymptotic hypothesis test with adequate power, the plan strictly forbids claiming manufactured $p$-values. Instead, the report must present:
   - Empirical point estimates.
   - Paired clip-level effect sizes.
   - Non-parametric bootstrap confidence intervals.
   - Descriptive class-by-class paired confusion differences.

### 11.2 Mathematical Formulations
1. **Sequence Macro F1:**
   $$\text{Macro F1} = \frac{1}{K} \sum_{k=1}^K \frac{2 \cdot P_k \cdot R_k}{P_k + R_k} \quad (K = 24)$$
2. **Worst-Class Recall:**
   $$R_{\text{worst}} = \min_{k \in [1, K]} R_k$$
3. **Multiclass Brier Score:**
   $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K (p_{ik} - y_{ik})^2$$
4. **Temporal Consistency Metric ($C_{\text{temporal}}$):**
   Evaluates stability across adjacent sliding windows ($t, t+1$) on continuous held-sign clips:
   $$C_{\text{temporal}} = \frac{1}{N-1} \sum_{t=1}^{N-1} \mathbb{I}\left(\hat{y}_t == \hat{y}_{t+1}\right)$$
   where $\mathbb{I}$ is the indicator function. Measures whether the model eliminates high-frequency prediction flicker.

### 11.3 Explicitly Labeled Unavailable Metrics (Requiring Future Dataset)
The following metrics **cannot** be computed on the current dataset and are formally documented as out of scope until genuine continuous data is acquired:
- **Transition False-Trigger Rate:** Requires annotated intervals between distinct signs.
- **Inter-Sign Boundary Latency:** Requires ground-truth timestamps for sign onset and offset.
- **Coarticulation Robustness Score:** Requires multi-sign continuous sequence recordings.

---

## 12. Latency Measurement Methodology

To ensure latency figures represent actual execution performance rather than theoretical estimates, the following measurement protocol is mandated:

### 12.1 Execution Environment & Constraints
- **Hardware:** Standard host CPU, single-thread execution (`torch.set_num_threads(1)`).
- **Execution Mode:** Inference mode (`torch.no_grad()`, `eval()`).
- **Timing Instrument:** High-resolution monotonic clock (`time.perf_counter_ns`).

### 12.2 Measurement Protocol
1. **Warmup Phase:** 100 consecutive forward passes to prime CPU instruction caches, memory buffers, and dynamic libraries.
2. **Benchmark Phase:** 1,000 consecutive timed evaluations on representative $[12, 111]$ and $[12, 63]$ input tensors.
3. **Component Breakdown:**
   $$\text{Total Incremental Streaming Latency } (L_{\text{stream}}) = L_{\text{buf}} + L_{\text{rep}} + L_{\text{inf}}$$
   - $L_{\text{buf}}$: Latency to push latest frame into ring buffer and extract sliding window.
   - $L_{\text{rep}}$: Latency to transform window into model input tensor via `TemporalRepresentationPort`.
   - $L_{\text{inf}}$: Latency of model forward pass via `TemporalModelPort.predict()`.

### 12.3 Non-Fabrication Rule
Every reported latency value in M4 evidence must be derived from actual execution logs generated by the benchmark script. No architectural estimates may be presented as measured evidence.

---

## 13. Reproducibility & Experiment Manifest Standard

Every experimental run must emit an immutable JSON manifest (`backend/models/temporal_experiment_<exp_id>_manifest.json`) capturing the complete experimental lineage:

```json
{
  "experiment_id": "EXP-B1-TCN-V4",
  "timestamp_utc": "2026-09-16T15:00:00Z",
  "git_commit_sha": "8ae2956ea3c4305b81415dbb66bb685797de3f63",
  "git_tag": "stage4-m3",
  "master_random_seed": 42,
  "python_version": "3.12.x",
  "torch_version": "2.x.x",
  "dataset": {
    "source_file": "backend/data/asl_static_landmarks.parquet",
    "sha256_hash": "...",
    "train_signers": ["A", "C", "E"],
    "val_signers": ["B"],
    "sealed_signers": ["D"]
  },
  "window_configuration": {
    "window_size": 12,
    "stride": 1,
    "temporal_span_ms": 366.67
  },
  "representation": {
    "type": "FeatureVectorTemporalRepresentation",
    "schema_version": "4.0.0",
    "feature_dim": 111
  },
  "model": {
    "architecture": "CausalTCN",
    "parameters": 48280,
    "hidden_channels": 64,
    "kernel_size": 3,
    "dilations": [1, 2, 4]
  },
  "training": {
    "optimizer": "AdamW",
    "initial_lr": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 64,
    "epochs_trained": 32,
    "early_stopping_epoch": 22
  },
  "metrics": {
    "val_macro_f1": 0.8921,
    "val_macro_precision": 0.8980,
    "val_macro_recall": 0.8875,
    "val_worst_class_recall": 0.6250,
    "stage3_relative_macro_f1_lift": 0.0100,
    "stage3_relative_worst_recall_lift": 0.1008,
    "brier_score": 0.1420,
    "temporal_consistency": 0.9850,
    "latency_mean_ms": 1.42,
    "latency_p95_ms": 1.85,
    "artifact_size_mb": 0.22
  }
}
```

---

## 14. Objective Failure & Decision Logic

The decision framework is explicitly separated into three decoupled analytical dimensions:
1. **Reference Comparison:** Quantifying point-estimate deltas ($\Delta\text{Macro F1}$, $\Delta R_{\text{worst}}$) relative to the frozen Stage 3 V4 baseline ($0.8821$ and $0.5242$).
2. **Statistical Uncertainty:** Evaluating clip-level paired bootstrap confidence intervals and effect sizes.
3. **Production Acceptance Eligibility:** Evaluating against the provisional Stage 4 production gates.

```
                           THREE-DIMENSIONAL DECISION ARCHITECTURE
                           ---------------------------------------
  [ 1. Reference Comparison ]         [ 2. Statistical Uncertainty ]         [ 3. Production Gate Eligibility ]
   ΔMacro F1 vs. 0.8821                Clip-level 95% Bootstrap CI            Macro F1 >= 0.9000
   ΔWorst Recall vs. 0.5242            Paired clip differences                Worst Recall >= 0.7500
                                                                              Latency: Mean < 3ms, P95 < 5ms
                                                                              Artifact Size < 25 MB
```

> [!IMPORTANT]
> **BEATING THE STAGE 3 BASELINE DOES NOT EQUAL PRODUCTION APPROVAL:**
> A model that achieves $\text{Macro F1} = 0.8920$ and $R_{\text{worst}} = 0.6000$ on validation Signer B beats the historical Stage 3 baseline ($\Delta\text{F1} = +0.0099$, $\Delta R_{\text{worst}} = +0.0758$).
>
> However, it **STILL FAILS** the provisional production acceptance gates (Gate 1 requires $\ge 0.9000$, Gate 2 requires $\ge 0.7500$). Beating the baseline under the current validation protocol indicates empirical improvement; it does not confer production deployment eligibility.

### 14.1 Detailed Decision Outcomes Matrix

| Empirical Scenario | Observed Condition | Scientific Interpretation | Decision / Next Action |
|---|---|---|---|
| **Scenario 1: Consistent Improvement** | $\Delta\text{Macro F1} > 0$ AND $\Delta R_{\text{worst}} \ge +5.0\%$ (95% CI excludes 0) | Temporal aggregation successfully smooths landmarker jitter on held signs for validation Signer B. | Document empirical lift on validation partition. Check against production gates. Model is a promising candidate, but not production-approved unless all production gates pass. |
| **Scenario 2: Mixed / Class-Specific Effect** | $\Delta\text{Macro F1} > 0$ BUT $\Delta R_{\text{worst}} \le 0$ (or common signs improve while fist signs degrade) | Model trades off worst-case performance for marginal average accuracy. | **REJECT** as replacement for Stage 3. Stage 3's primary bottleneck is worst-class recall; sacrificing worst-case signs violates core design goals. |
| **Scenario 3: No Measurable Effect (Null)** | $|\Delta\text{Macro F1}| < 0.5\%$ AND $|\Delta R_{\text{worst}}| < 2.0\%$ (CI spans 0) | On the current held-sign validation data, the tested temporal aggregation/model configurations did not produce a measurable improvement over the frozen Stage 3 V4 reference under the predefined evaluation criteria. | **RETAIN Stage 3 as active baseline.** Formally document that the tested configurations did not improve upon Stage 3 on this dataset. Pivot research focus to genuine temporal data acquisition. |
| **Scenario 4: Degradation / Overfitting** | $\Delta\text{Macro F1} < -1.0\%$ OR $\Delta R_{\text{worst}} < -3.0\%$ | Model memorized training-signer hand sway, tremor, or tracking noise that degraded transfer to validation Signer B. | **REJECT.** Analyze failure modes via confusion matrix. Conclude that sequence modeling on small static cohorts causes negative transfer across signers. |
| **Scenario 5: Latency Gate Violation** | Accuracy improves, BUT mean latency $> 3.0\text{ ms}$ or P95 $> 5.0\text{ ms}$ | Model exceeds single-thread real-time budget. | **REJECT for production streaming.** Document as offline research model. Model fails Gate 3. |

### 14.2 Post-Hoc Optimizations Formally Moved Out of M4 Scope
In accordance with Lead review, post-hoc optimizations such as:
- Post-training INT8 quantization
- Structured or unstructured channel pruning
- Class-weighted / focal loss tuning
- Hybrid decision routing (static/temporal cascade)

are **STRICTLY PROHIBITED** from being executed as automatic M4 recovery actions.

> [!CAUTION]
> **Post-hoc optimizations require separate Lead authorization:**
> M4 is strictly an evidence-collection milestone to evaluate the pre-registered 7-experiment matrix. No post-hoc optimization or hyperparameter rescue is authorized within M4 merely because an experiment yields an undesirable result.
>
> Any such optimization must be proposed as a distinct:
> **"Future follow-up experiment — requires separate Lead authorization."**

---

## 15. Future Temporal Dataset Requirements Specification

Because the current dataset cannot support dynamic transition learning, the following initial acquisition targets are specified for an authoritative Stage 4 sequence dataset:

### 15.1 Video Capture & Ingestion Targets (Recommended Specifications)
- **Target Frame Rate:** Minimum $30\text{ FPS}$ (constant frame rate target, nominal $\Delta t = 33.33\text{ ms}$).
- **Target Resolution & Quality:** Recommended $1080\text{p}$ ($1920 \times 1080$), recommended high-bitrate RGB ($> 15\text{ Mbps}$) to minimize compression artifacts around fingers.
- **Target Timestamps:** Hardware-level capture timestamps in nanoseconds ($t_{\text{capture}}$) with frame interval metadata ($\Delta t$).

### 15.2 Subject & Demographic Targets (Recommended Specifications)
- **Signer Cohort Target:** Recommended 8–12 fluent deaf / native ASL signers.
- **Physical Diversity Targets:** Broad distribution across skin tones (recommended Fitzpatrick scale I–VI coverage), hand spans, finger proportions, and natural signing speeds ($1.5$ to $4.0$ letters/sec).

### 15.3 Linguistic Content & Structure
- **Isolated Signs:** Held single-letter recordings ($2.0\text{ s}$ duration).
- **Phonetically Balanced Words:** Common English words fingerspelled naturally (Pangrams, high-frequency words).
- **Critical Transition Pairs:** Directed recordings of highly confusable transitions:
  - `A` $\to$ `T`, `T` $\to$ `A`, `S` $\to$ `T`, `T` $\to$ `S`, `E` $\to$ `S`.
  - `U` $\to$ `R`, `R` $\to$ `U`, `V` $\to$ `U`, `U` $\to$ `V`.
- **Repeated Double Signs:** Words containing double letters (e.g. "LL" in "HELLO", "EE" in "FEET") to capture ballistic repositioning dynamics.
- **Non-Signing Rest Gestures:** Transitions into and out of neutral resting position (hands dropping to lap or sides).

### 15.4 Annotation Schema
Every frame must be annotated with a 3-part label:
```json
{
  "frame_id": 1042,
  "timestamp_ns": 34733333333,
  "active_sign": "T",
  "segment_type": "STEADY_STATE",
  "transition_from": "A",
  "transition_to": "T",
  "confidence": 1.0
}
```
- `segment_type`: One of `STEADY_STATE` (held sign), `TRANSITION` (dynamic movement between signs), or `REST_POSE` (non-signing).

---

## 16. Governance & Ethical Controls

1. **Signer D Protection Invariant:** Signer D data will not be accessed, extracted, inspected, preprocessed, or evaluated during any phase of M4.
2. **Deterministic Versioning:** All experimental code and configuration must be committed to git with clean working trees before running benchmarks.
3. **Traceability:** Every benchmark result must reference a verified git commit SHA and an immutable experiment manifest.

---

## 17. Implementation Boundaries & Port Decoupling

When M4 implementation is eventually authorized by the Lead:
- **Domain Layer:** Pure standard library. Implements `TemporalSignPrediction` and temporal evaluation data structures. Zero ML dependencies.
- **Application Layer:** Defines `TemporalModelPort` and orchestrates validation services.
- **Infrastructure Layer:** Implements concrete model adapters (`TorchTcnModelAdapter`, `TorchGruModelAdapter`, `SklearnTemporalMlpAdapter`), isolating PyTorch/scikit-learn dependencies.
- **Presentation / API / Frontend:** 100% out of scope. No WebSocket endpoints or UI changes.

---

## 18. M4 Gate Checklist & Sign-Off Criteria

Before Stage 4 Milestone 4 can be considered complete and ready for Lead review, the following checklist must be satisfied:

- [ ] **M4 Corrected Plan Approved:** Senior Architecture / ML / QA Lead explicitly reviews and approves this revised document (Version 1.2.0).
- [ ] **Controlled Matrix Executed:** Experiments 0 (frozen reference), A1, A2, B1, B2, C1, C2 executed strictly under identical seeds and splits.
- [ ] **Signer D Sequestration Verified:** Zero access to Signer D during preprocessing, training, validation, or selection.
- [ ] **Statistically Valid Analysis:** Clip-level paired evaluations and bootstrap confidence intervals reported; no sliding-window pseudoreplication.
- [ ] **Latency Empirically Measured:** Single-thread CPU latency measured with high-resolution timer over 1,000 iterations.
- [ ] **Manifests Generated:** Immutable JSON experiment manifests produced for every run.
- [ ] **Decision Logic Applied:** Three-dimensional decision logic evaluated without post-hoc rationalization.
- [ ] **Zero Unrelated Code Touched:** Pre-existing Stage 3 uncommitted files preserved untouched.

---

## 19. Current Git Status & Governance Verification

- **Branch:** `master`
- **Current HEAD:** `8ae2956ea3c4305b81415dbb66bb685797de3f63` (`stage4-m3`)
- **Status:** PLAN REVISED — PENDING SENIOR LEAD APPROVAL.
- **Zero Implementation:** No code files created or modified.
- **Zero Model Training:** No models initialized, trained, or evaluated.
- **Zero Dataset Access:** `asl_static_landmarks.parquet` unaccessed.
- **Zero Signer D Access:** Sealed test signer untouched.
- **Zero Git State Modification:** Zero files staged, zero commits created, zero tags created.

---

> [!IMPORTANT]
> **STOP CONDITION MET:**
> Stage 4 Milestone 4 Corrected Design & Experiment Plan (v1.2.0) is complete. Antigravity has stopped all operations. Awaiting formal review and explicit approval from the Senior Architecture / ML / QA Lead before any M4 implementation begins.
