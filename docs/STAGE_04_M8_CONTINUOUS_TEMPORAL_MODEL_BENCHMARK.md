# Stage 4 Milestone 8: Continuous Temporal Model Benchmarking Protocol Plan

Document Version: 1.0.0
Milestone: Stage 4 Milestone 8 — Architecture & Design Specification
Status: PLANNING ONLY — PENDING SENIOR LEAD REVIEW
Baseline: stage4-m7 / 84fd0187e71f6133af0d6625d26c0be2f00466a5
Parent Architectures:
- [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)
- [`docs/STAGE_04_M6_CONTINUOUS_DATA_ARCHITECTURE.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M6_CONTINUOUS_DATA_ARCHITECTURE.md)
- [`docs/STAGE_04_M7_DATA_COLLECTION_ANNOTATION_PROTOCOL.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_M7_DATA_COLLECTION_ANNOTATION_PROTOCOL.md)
Author: Antigravity (Implementation Engineer)
Reviewer: ChatGPT (Senior Architecture / ML / QA Lead)
Operator / Approver: User

---

## 1. Executive Summary

### 1.1 Purpose of Milestone 8
Stage 4 Milestone 8 (M8) establishes the formal, controlled experimental protocol for training, evaluating, and benchmarking temporal recognition models on future genuine human-recorded continuous American Sign Language (ASL) signing data (**Dataset C**).

Following the completion and formal approval of:
- **Milestone 5 (M5):** Deterministic temporal translation baseline (`stage4-m5`);
- **Milestone 6 (M6):** Continuous signing data and temporal evaluation architecture (`stage4-m6`); and
- **Milestone 7 (M7):** Continuous Dataset C collection and multi-tier annotation protocol (`stage4-m7`),

the project possesses a complete contractual and metric foundation for continuous sequence decoding. Milestone 8 defines the controlled scientific methodology required to benchmark candidate temporal model families against this framework once physical data collection is realized.

### 1.2 Absolute Non-Existence and Non-Performance Disclaimer
> [!IMPORTANT]
> **Dataset C does NOT currently exist within the repository.** No continuous signing video clips have been recorded, downloaded, ingested, annotated, or admitted. Consequently:
> - **No temporal models have been trained or evaluated on continuous signing data under this milestone.**
> - **Zero continuous-sign recognition performance is measured, reported, or claimed in this document.**
> - **All numerical values in this specification are strictly classified as *inherited validated facts*, *proposed experimental candidates*, *illustrative engineering estimates*, *provisional future gates*, or *calibration targets requiring empirical validation*.**
> - Any past numbers reported from Milestone 4 (`stage4-m4`) reflect stationary held signs from `fingerspelling5` and do NOT constitute evidence of continuous-sign recognition capability.

### 1.3 Distinction Between Planning and Execution
This document serves exclusively as an **experimental design specification and planning gate**. It establishes the hypotheses, candidate architectures, training procedures, evaluation metrics, statistical aggregation rules, and failure analysis protocols *before* physical experimentation occurs. Under this milestone, zero implementation, zero model training, zero testing, and zero benchmark runs are authorized.

---

## 2. Scope and Non-Scope

### 2.1 In-Scope (Planning Only)
Milestone 8 defines:
1. The controlled experimental design for benchmarking temporal models on Dataset C;
2. Candidate temporal model families (Temporal MLP, Causal Temporal Convolutional Network [TCN], Causal Gated Recurrent Unit [GRU]);
3. The experimental matrix for temporal window candidates ($W \in \{8, 12, 16, 24\}$, proposed experimental candidates);
4. Input representation protocols (normalized 3D landmarks, geometric features, kinematic velocity channels);
5. Controlled training, early stopping, and checkpoint provenance procedures;
6. Comprehensive multi-tier evaluation metrics (recognition, calibration, segmentation, translation, performance);
7. Statistical aggregation and cross-signer confidence reporting protocols across pre-registered training seeds;
8. Formal baseline comparisons between stationary baselines and continuous candidate models;
9. Dedicated evaluation protocols for repeated-sign pulses and articulatory transitions;
10. Integration evaluation with M5 `SignSegmenter` and `TranslationPort`;
11. Latency, throughput, and computational resource benchmarking methodology;
12. A structured failure analysis taxonomy across 10 distinct error modes;
13. Acceptance gates separating mandatory scientific validity from provisional performance targets;
14. The handoff boundary specification for future Milestone 9 (Real-Time Streaming Optimization).

### 2.2 Out-of-Scope (Strict Hard Restrictions)
Under Milestone 8:
- **NO source code** is implemented or modified.
- **NO unit or integration tests** are created.
- **NO models** are trained, fine-tuned, or evaluated.
- **NO experimental benchmark runs** are executed.
- **NO Dataset C recordings** are captured, downloaded, or ingested.
- **NO access to Signer D** has occurred or will occur (**deterministic domain-level Signer D sequestration invariant**).
- **NO changes to M1–M6 software contracts** are permitted (`TemporalFrameInput`, `TemporalWindow`, `TemporalModelInput`, `TemporalPredictionPacket`, `TemporalDecoder`, `SignSegmenter`, `DecodedSign`, `SignSequence`, `TranslationPort`, `TranslationResult`).
- **NO Stage 5 user interface work** is initiated.
- **NO claims of full ASL grammar comprehension** are made (scope is strictly fingerspelling and lexical sequences).
- **NO commits, tags, or pushes** are authorized by this planning document.
- **NO initiation of Milestone 9** is permitted.

---

## 3. Scientific Hypotheses

All experimental investigations planned for Milestone 8 are formulated as testable, falsifiable scientific hypotheses. None of these hypotheses may be asserted as factual conclusions without measured empirical evidence gathered on admitted Dataset C data:

- **Hypothesis 1 ($H_1$ — Temporal Context Advantage):**
  *Models possessing a multi-frame temporal receptive field ($W > 1$) achieve statistically significant improvements in Macro F1 and transition filtering compared to static single-frame classifiers ($W = 1$) on continuous signing, because temporal context allows the model to differentiate dynamic inter-sign articulatory transitions from stable held signs.*

- **Hypothesis 2 ($H_2$ — Signer-Independent Generalization Bottleneck):**
  *Generalization across unseen signers ($\text{Macro F1}_{\text{Unseen}}$ on held-out test signers) exhibits substantially higher error rates than cross-session generalization on seen signers ($\text{Macro F1}_{\text{Seen}}$), confirming that idiosyncratic hand kinematics and morphological variations remain the primary bottleneck in continuous sign recognition.*

- **Hypothesis 3 ($H_3$ — Repeated-Sign Pulse Disambiguation):**
  *Temporal models with receptive fields spanning $\ge 200\text{ ms}$ ($W \ge 12$ at $60\text{ fps}$, proposed experimental candidate) can detect the subtle kinematic velocity dip or spatial pulse separating adjacent identical letters (e.g. `'L'` $\to$ `'L'` in `'HELLO'`), preventing accidental hold collapse and reducing segmentation insertion/deletion errors.*

- **Hypothesis 4 ($H_4$ — Receptive Field vs. Latency Diminishing Returns):**
  *Increasing the temporal window size beyond $W = 16$ ($266.7\text{ ms}$, proposed candidate) yields diminishing returns in Macro F1 while linearly increasing buffering latency and memory consumption, establishing an empirical upper bound on optimal window length for interactive recognition.*

- **Hypothesis 5 ($H_5$ — Convolutional vs. Recurrent Inductive Biases):**
  *Causal Temporal Convolutional Networks (TCN), due to causal dilated convolutions and explicit temporal receptive field bounds, achieve superior segmentation boundary precision ($\text{tIoU}$) with lower per-window inference variance than Causal Gated Recurrent Units (GRU).*

---

## 4. Dataset C Readiness Preconditions

Milestone 8 execution must not commence until physical Dataset C data is admitted under the approved M7 protocol. A rigorous pre-flight readiness gate must verify:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                             Dataset C Readiness Precondition Gate                           │
│                                                                                             │
│  [1. Collection Ingress]      Genuine human-recorded footage (zero synthetic/held data)     │
│             │                                                                               │
│             ▼                                                                               │
│  [2. Monotonic Clock]         Monotonic timestamps (zero dropped/inverted frames)           │
│             │                                                                               │
│             ▼                                                                               │
│  [3. Multi-Tier Annotations]  Tiers 1, 2, 3, 4 complete; dual-pass agreement verified       │
│             │                                                                               │
│             ▼                                                                               │
│  [4. Integrity Verification]  SHA-256 manifest validation; zero modified files              │
│             │                                                                               │
│             ▼                                                                               │
│  [5. Partition Freeze]        Signer-independent splits frozen; Signer D sealed             │
│             │                                                                               │
│             ▼                                                                               │
│  [6. M8 Authorization]        Preconditions satisfied -> Proceed to M8 benchmark execution │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Genuine Human Recordings:** The dataset must consist entirely of physical human signers recorded at $60\text{ fps}$ under controlled studio conditions. Static held-sign datasets (`fingerspelling5`) or synthetically concatenated sequences are strictly prohibited as continuous test evidence.
2. **Quality Control Admission:** All admitted clips must pass the proposed M7 QC criteria:
   - Monotonic hardware timestamps ($t_k - t_{k-1} > 0$);
   - Dropped frame rate $\le 1.0\%$; zero occurrences of $>2$ consecutive dropped frames;
   - MediaPipe tracking confidence $\ge 0.80$ on $\ge 95\%$ of active signing frames;
   - Rest buffers: minimum $1.0\text{ s}$ resting posture before and after active signing (proposed requirement subject to pilot validation);
   - Multi-tier annotation agreement ($\kappa \ge 0.90$, $\text{tIoU} \ge 0.80$, proposed gates subject to pilot calibration).
3. **Manifest Integrity:** `dataset_c_manifest.json` must be present, valid, and verified against SHA-256 hashes of all raw video files, landmark Parquet files, and annotation JSON files.
4. **Leakage-Safe Partition Freeze:** Signer cohort splits must be permanently frozen prior to experiment execution.
5. **Signer D Sequestration:** The **deterministic domain-level Signer D sequestration invariant** must be verified intact. Signer D data must remain untouched in cold storage.

---

## 5. Dataset Split Protocol

Milestone 8 strictly enforces the hierarchical partitioning architecture established in M6 and M7:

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

### 5.1 Prohibition of Random Window / Frame Splitting
In continuous temporal processing, sliding windows ($W=12$, stride $S=1$) extracted from a video clip share $W-1$ ($91.7\%$) identical frames with adjacent windows. **If frames or sliding windows are partitioned randomly, identical physical frames are simultaneously exposed to training and test sets, causing catastrophic data leakage and rendering benchmark results scientifically invalid.**

Sliding window extraction must occur strictly *after* clip-level partitioning.

### 5.2 Split Invariants and Strict Test Sequestration
1. **Signer Isolation (Primary Boundary):**
   $$\text{Signers}_{\text{Train}} \cap \text{Signers}_{\text{Val}} \cap \text{Signers}_{\text{Test}} = \emptyset$$
   Models must be evaluated on signers whom they have never encountered during training or hyperparameter tuning.
2. **Session and Clip Isolation:** Within the training cohort, cross-validation folds must respect session boundaries.
3. **Preprocessing Isolation:** Scalers, normalizers, and dimensional projections must be fit strictly on the Training split. Applying scalers fit across the full dataset is strictly prohibited.
4. **Hyperparameter Isolation:** Architecture selection, learning rate schedules, hysteresis thresholds, and segmentation parameters must be tuned exclusively on the Validation split.
5. **Absolute Test Sequestration:**
   > [!IMPORTANT]
   > Test partition data is **never** used for:
   > - hyperparameter tuning
   > - feature selection
   > - architecture selection
   > - window-size selection
   > - threshold tuning
   > - checkpoint selection
   > - early stopping
   > - model ranking
   > - post-hoc model modification
   >
   > The test partition remains completely sealed and inaccessible until the candidate configuration for each model family is frozen.

### 5.3 Test Execution Protocol: Frozen Configuration vs. Three Pre-Registered Seeds
To ensure statistical rigor without compromising test sequestration, the benchmark strictly separates **configuration selection** from **test evaluation**:

```
Configuration selection / tuning
        ↓
Validation partition only
        ↓
Freeze configuration (per model family)
        ↓
Sealed test benchmark
        ├── Seed 42   (independent training & test evaluation)
        ├── Seed 1337 (independent training & test evaluation)
        └── Seed 2026 (independent training & test evaluation)
        ↓
Aggregate and report seeded test results (Mean ± Seed Std, 95% Bootstrap CI)
```

- Exactly **one frozen configuration per model family** is submitted to the sealed test benchmark.
- That frozen configuration is trained and evaluated independently under the **three pre-registered seeds (42, 1337, 2026)**.
- The three test seeds do **not** constitute multiple opportunities to tune the model:
  - No result from Seed 42 may influence Seed 1337 or Seed 2026 configuration changes.
  - No result from any test seed may cause another benchmark configuration to be created.
  - All three seeded test evaluations are performed without any post-test tuning, architecture changes, hyperparameter changes, feature changes, or model-selection changes.

---

## 6. Candidate Temporal Models

Milestone 8 defines three candidate model families to be implemented and benchmarked under strictly identical input and evaluation conditions. All architectural parameters below represent **proposed starting configurations and experimental candidates**, not empirically validated facts.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                Candidate Model Architectures                                │
│                                                                                             │
│  [A. Temporal MLP]      (Flattened Window: W*F -> Dense Layers -> Logits)                   │
│                         - Compact temporal aggregation baseline; flattened representation   │
│                                                                                             │
│  [B. Causal TCN]        (Causal Dilated 1D Convolutions + Residual Connections)             │
│                         - Causal temporal convolution; local temporal dynamics              │
│                                                                                             │
│  [C. Causal GRU]        (Unidirectional Recurrent Hidden States)                            │
│                         - Streaming-compatible recurrent dynamics; step-by-step state       │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 6.1 Model Family A: Temporal Multi-Layer Perceptron (Temporal MLP)
- **Conceptual Foundation:** Compact temporal aggregation baseline extending the Stage 4 M4 architecture.
- **Input Representation:** Flattened temporal window tensor $\mathbf{X} \in \mathbb{R}^{W \times F} \to \mathbb{R}^{W \cdot F}$.
- **Receptive Field:** Rigidly fixed to window span $W \cdot \Delta t_{\text{nominal}}$.
- **Proposed Architecture:** 2 to 3 fully connected feedforward blocks with Layer Normalization, ReLU/GELU activations, and Dropout ($p=0.2$) (*proposed starting configuration*).
- **Output Semantics:** Emits class logits $\mathbf{z} \in \mathbb{R}^{C}$ representing the active sign at terminal frame $t_W$.
- **Parameter Scale:** $P \approx 50\text{K} \text{--} 250\text{K}$ parameters (*illustrative engineering estimate; actual parameter count determined upon code implementation*).
- **Computational Cost:** $\approx 0.1 \text{--} 0.5\text{ MFLOPs}$ per window (*illustrative engineering estimate; FLOPs measured upon implementation*).
- **Inference Expectation:** Sub-millisecond deterministic feedforward execution (*provisional target; actual latency unknown until benchmark execution*).

### 6.2 Model Family B: Causal Temporal Convolutional Network (Causal TCN)
- **Conceptual Foundation:** Deep stack of causal, dilated 1D convolutions with residual skip connections modeling local temporal dynamics.
- **Input Representation:** Sequence tensor $\mathbf{X} \in \mathbb{R}^{B \times F \times W}$.
- **Receptive Field:** Controlled by proposed dilation factors $d \in \{1, 2, 4, 8\}$ and kernel size $K=3$:
  $$R_f = 1 + \sum_{l=0}^{L-1} (K - 1) \cdot d_l$$
  (*proposed candidate configuration*).
- **Architecture:** Causal convolution padding ensures no future frame leakage. Weight normalization and spatial dropout ($p=0.2$) applied across residual blocks.
- **Output Semantics:** Emits per-frame feature representations; terminal frame mapped to class logits $\mathbf{z} \in \mathbb{R}^{C}$.
- **Parameter Scale:** $P \approx 150\text{K} \text{--} 500\text{K}$ parameters (*illustrative engineering estimate*).
- **Computational Cost:** $\approx 0.5 \text{--} 2.0\text{ MFLOPs}$ per window (*illustrative engineering estimate*).
- **Inference Expectation:** Highly parallelizable, deterministic latency with zero recurrent state drift (*actual latency unknown until benchmark execution*).

### 6.3 Model Family C: Causal Gated Recurrent Unit (Causal GRU)
- **Conceptual Foundation:** Streaming-compatible recurrent temporal dynamics utilizing gating mechanisms to regulate temporal memory.
- **Input Representation:** Sequential frame vectors $\mathbf{x}_t \in \mathbb{R}^{F}$ for $t \in \{1, \dots, W\}$.
- **Receptive Field:** Dynamically spans the sequence via causal hidden state $\mathbf{h}_t = \text{GRU}(\mathbf{x}_t, \mathbf{h}_{t-1})$.
- **Proposed Architecture:** 1 to 2 stacked unidirectional GRU layers (proposed hidden dimension $H \in \{64, 128\}$), followed by a linear classification head applied to terminal hidden state $\mathbf{h}_W$ (*proposed starting configuration*).
- **Output Semantics:** Terminal state $\mathbf{h}_W \to \text{Linear} \to \mathbf{z} \in \mathbb{R}^{C}$.
- **Parameter Scale:** $P \approx 100\text{K} \text{--} 400\text{K}$ parameters (*illustrative engineering estimate*).
- **Computational Cost:** $\approx 0.3 \text{--} 1.5\text{ MFLOPs}$ per window (*illustrative engineering estimate*).
- **Inference Expectation:** Step-by-step state propagation; requires strict hidden state reset between independent video clips (*actual latency unknown until benchmark execution*).

### 6.4 Model Architectural Comparison Matrix (Proposed Specifications)
| Dimension | Model A: Temporal MLP | Model B: Causal TCN | Model C: Causal GRU |
|---|---|---|---|
| **Primary Inductive Bias** | Spatial correlation across flattened window | Localized causal temporal convolutions | Sequential causal state recurrence |
| **Receptive Field Mechanism** | Rigid window concatenation | Dilated causal kernel stack | Hidden state memory accumulation |
| **Parallel Inference** | Fully parallel matrix multiplication | Fully parallel 1D convolution | Sequential recurrence across $W$ steps |
| **Target Parameters (Estimate)** | $P \approx 100\text{K}$ (*illustrative*) | $P \approx 250\text{K}$ (*illustrative*) | $P \approx 200\text{K}$ (*illustrative*) |
| **Output Classes ($C$)** | 24 letters + Transition/Rest | 24 letters + Transition/Rest | 24 letters + Transition/Rest |
| **Interface Port** | Implements `TemporalModelPort` | Implements `TemporalModelPort` | Implements `TemporalModelPort` |

---

## 7. Temporal Window Experimental Matrix

Milestone 7 identified candidate window sizes $W \in \{8, 12, 16, 24\}$ as proposed experimental candidates. Milestone 8 formalizes their empirical evaluation across all candidate model families.

### 7.1 Temporal Window Candidates and Physical Durations
At the nominal sensor frame rate of $60.0\text{ fps}$ ($\Delta t_{\text{nominal}} = 16.67\text{ ms}$):

| Window Candidate ($W$) | Temporal Duration ($\text{ms}$) | Physical Signing Receptive Scope | Experimental Role |
|---|---|---|---|
| **$W = 8$** | $133.3\text{ ms}$ | Ultra-low latency; captures static holds, short transition onsets | *Proposed experimental candidate* |
| **$W = 12$** | $200.0\text{ ms}$ | M2/M4 baseline standard; spans average hold core and partial transition | *Proposed experimental candidate* |
| **$W = 16$** | $266.7\text{ ms}$ | High-context window; spans complete sign hold and inter-sign boundary | *Proposed experimental candidate* |
| **$W = 24$** | $400.0\text{ ms}$ | Extended context; spans hold plus preceding and succeeding transitions | *Proposed experimental candidate* |

### 7.2 Stride Configurations
- **Evaluation Stride ($S = 1$):** Evaluated strictly with unit stride ($S=1$, $16.67\text{ ms}$ step) across all test clips to simulate live real-time frame ingress.
- **Training Stride ($S \in \{1, 2, 4\}$):** Evaluated as a sub-sampling candidate parameter during training data windowing to balance sample diversity and training throughput (*proposed candidate*).

### 7.3 Controlled Experimental Matrix
To prevent combinatorial explosion, the experimental protocol follows a staged screening approach:
1. **Screening Phase (Validation Split Only):** All 3 model families evaluated across all 4 window sizes ($3 \times 4 = 12$ primary configurations) using default feature representation.
2. **Deep Evaluation Phase:** The top-performing configuration per model family on the Validation split advances to feature ablation and hyperparameter refinement.
3. **Benchmark Phase (Held-Out Test Split):** Exactly one frozen configuration per model family is evaluated across the three pre-registered seeds ($42, 1337, 2026$) on the sealed test set.

---

## 8. Feature / Representation Protocol

Every feature representation evaluated under Milestone 8 must be treated as an explicit experimental variable, deterministically computed, and conformant to M1/M3 contracts.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                Feature Representation Pipeline                              │
│                                                                                             │
│  [Raw MediaPipe Landmarks] (21 3D landmarks + confidence = 84 values per frame)             │
│             │                                                                               │
│             ├──> [Variant 1: Normalized 3D Coordinates]  (F = 63, wrist-centered, scaled)   │
│             │                                                                               │
│             ├──> [Variant 2: Stage 3 Geometric Features] (F = 63+, angles, pairwise dist)   │
│             │                                                                               │
│             └──> [Variant 3: Kinematic Velocity Vector]  (F = 126, dx/dt first derivative)  │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 8.1 Feature Variants
- **Feature Variant 1 (Normalized 3D Landmarks):**
  Wrist-centered ($x_0, y_0, z_0 = 0$), scale-normalized by middle-finger MCP distance ($d(\text{wrist}, \text{middle\_mcp}) = 1.0$), yielding $21 \times 3 = 63$ features per frame ($F=63$).
- **Feature Variant 2 (Stage 3 Geometric Features):**
  Inherits Stage 3 geometric feature extraction (inter-fingertip Euclidean distances, pairwise joint angles, palm plane normal vectors), isolating rotational and morphological invariance.
- **Feature Variant 3 (Kinematic Velocity Features):**
  Appends first-order backward finite-difference velocities for all 21 joints:
  $$\mathbf{v}_t = \frac{\mathbf{x}_t - \mathbf{x}_{t-1}}{\Delta t}$$
  yielding $63 \text{ (positions)} + 63 \text{ (velocities)} = 126$ features per frame ($F=126$).

### 8.2 Missing Hand and Tracking Drop Representation
If a frame within an admitted clip exhibits transient tracking loss:
- The missing hand is represented by a zero-filled landmark vector ($\mathbf{0} \in \mathbb{R}^{63}$);
- An explicit binary presence flag channel ($m_t \in \{0, 1\}$) is concatenated to denote tracking validity.
- The pipeline must never interpolate across dropped intervals exceeding 2 consecutive frames ($33.3\text{ ms}$).

---

## 9. Training Protocol

### 9.1 Deterministic Initialization and Random Seed Policy
To guarantee full experimental reproducibility:
- Global random seeds must be explicitly set across Python `random`, `numpy`, and PyTorch:
  $$\text{Pre-Registered Seeds} \in \{42, 1337, 2026\}$$
- PyTorch deterministic operations must be enforced (`torch.use_deterministic_algorithms(True)`).
- GPU execution must set `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.

### 9.2 Optimization Configuration
- **Optimizer:** AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.999$, weight decay $\lambda = 10^{-4}$, *proposed starting configuration*).
- **Learning Rate Schedule:** Initial warm-up of 5 epochs followed by Cosine Annealing decay down to $\eta_{\text{min}} = 10^{-6}$. Initial learning rate $\eta_0 = 10^{-3}$ (MLP, TCN) or $\eta_0 = 5 \times 10^{-4}$ (GRU) (*proposed starting values*).
- **Batch Size:** $B = 64$ sliding windows (*proposed starting configuration*).
- **Loss Function:** Categorical Cross-Entropy loss with label smoothing ($\alpha = 0.05$):
  $$\mathcal{L} = -\sum_{c=1}^{C} y_c \log \hat{y}_c$$

### 9.3 Early Stopping and Checkpoint Provenance
- Training runs monitor **Validation Macro F1** strictly at the end of each epoch.
- **Patience:** 10 epochs without validation improvement triggers early stopping.
- Checkpoints are saved alongside an immutable metadata snapshot:
  - Exact epoch number;
  - Validation loss, Macro F1, and per-class metrics;
  - SHA-256 checksum of model weights;
  - Git commit SHA of the training codebase.

---

## 10. Evaluation Metrics

Milestone 8 establishes a comprehensive, five-dimensional evaluation metric suite. All metrics must be computed deterministically.

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 M8 Evaluation Metric Suite                                  │
│                                                                                             │
│  1. Recognition Metrics:   Macro F1, Per-Class Precision/Recall, Worst-Class Recall         │
│  2. Calibration Metrics:   Multiclass Brier Score, Expected Calibration Error (ECE)         │
│  3. Segmentation Metrics:  Temporal IoU (tIoU), Boundary Offset Error, Insertion/Deletion   │
│  4. Translation Metrics:   Exact Sequence Match, Normalized Levenshtein Edit Distance (NLED)│
│  5. Performance Metrics:   Mean/P95 Latency (ms), Throughput (fps), RAM/VRAM Memory, Size   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 10.1 Recognition Metrics
- **Macro F1 Score (Primary Metric):** Unweighted mean of F1 scores across all 24 letter classes:
  $$\text{Macro F1} = \frac{1}{C} \sum_{c=1}^{C} \frac{2 \cdot P_c \cdot R_c}{P_c + R_c}$$
- **Per-Class Precision ($P_c$) and Recall ($R_c$):** Measured independently for each sign class $c \in \{1, \dots, 24\}$.
- **Worst-Class Recall ($\min_c R_c$):** Identifies vulnerable minority classes prone to systematic misclassification.
- **Full Confusion Matrix:** $25 \times 25$ contingency matrix (24 letters + Transition/Rest).

### 10.2 Calibration Metrics
- **Multiclass Brier Score:** Measures the mean squared calibration error of predicted probabilities:
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} (p_{ic} - y_{ic})^2$$
- **Expected Calibration Error (ECE):** Partitions confidence into $M=10$ bins and computes weighted absolute difference between confidence and accuracy.

### 10.3 Segmentation Metrics (Evaluated against Tier 2 Ground Truth)
- **Temporal Intersection over Union ($\text{tIoU}$):**
  $$\text{tIoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
  Evaluated at thresholds $\text{tIoU} \in \{0.50, 0.75, 0.90\}$.
- **Boundary Offset Error:** Mean absolute error between predicted onset/offset times and ground truth annotations:
  $$\Delta t_{\text{onset}} = |\hat{t}_{\text{start}} - t_{\text{start}}|,\quad \Delta t_{\text{offset}} = |\hat{t}_{\text{end}} - t_{\text{end}}|$$
- **Event Error Rates:**
  - *Insertion Rate ($R_{\text{ins}}$):* Spurious sign events emitted during transition/rest periods.
  - *Deletion Rate ($R_{\text{del}}$):* True sign hold intervals completely omitted by the segmenter.
  - *Merge Rate ($R_{\text{merge}}$):* Adjacent distinct sign events incorrectly combined into a single hold.

### 10.4 Sequence / Translation Metrics (Evaluated against Tier 4 Ground Truth)
- **Sequence Exact Match (EM):** Binary indicator ($1$ if emitted sign sequence matches lexical target exactly, $0$ otherwise).
- **Normalized Levenshtein Edit Distance (NLED):**
  $$\text{NLED}(S_{\text{pred}}, S_{\text{target}}) = \frac{\text{Levenshtein}(S_{\text{pred}}, S_{\text{target}})}{\max(|S_{\text{pred}}|, |S_{\text{target}}|)}$$
- **Repeated-Sign Preservation Accuracy:** Proportion of double-letter sequences (e.g. `'LL'` in `'HELLO'`) correctly decoded as two distinct tokens.

### 10.5 Computational Resource and Latency Metrics
- **Mean and P95 Latency:** Latency measured across window preprocessing, model inference, decoding, and translation.
- **Throughput:** Processed frames per second and evaluated sliding windows per second.
- **Memory Footprint:** Peak resident set size (RSS RAM) and GPU VRAM allocation.
- **Artifact Size:** Serialized model bundle size on disk (MB).

---

## 11. Statistical Reporting Protocol

### 11.1 Signer-Level Aggregation
To evaluate genuine cross-signer generalization, metrics must never be aggregated purely as a single flat pool of frames. Results must be computed:
1. **Per-Signer Metrics:** Independently compute Macro F1, tIoU, and NLED for each held-out test signer ($s \in \text{Signers}_{\text{Test}}$).
2. **Cohort Aggregation:** Report Mean, Standard Deviation, and Minimum across signers:
   $$\mu_{\text{signer}} = \frac{1}{|S|} \sum_{s \in S} M_s,\quad \sigma_{\text{signer}} = \sqrt{\frac{1}{|S|-1} \sum_{s \in S} (M_s - \mu_{\text{signer}})^2}$$

### 11.2 Confidence Intervals
- Benchmark reports must present **95% Bootstrap Confidence Intervals** (computed across $B = 1000$ bootstrap resamples of test clips).
- Reporting format: $\text{Macro F1} = \mu \; [95\%\text{ CI: } \text{lower}, \text{upper}]$.

### 11.3 Multi-Seed Aggregation Protocol
Every frozen model configuration evaluated on the test set is trained and evaluated independently under the three pre-registered seeds ($42, 1337, 2026$). Benchmark reports must state:
- Individual metric scores for each seed ($M_{42}, M_{1337}, M_{2026}$);
- Multi-seed mean and standard deviation: $\mu_{\text{seed}} \pm \sigma_{\text{seed}}$.

### 11.4 Missing Class and Failure Handling
If an experimental run produces undefined metrics for a class (e.g. zero precision due to zero positive predictions), the score for that class is set strictly to $0.0$. Omission of low-performing classes from Macro averages is strictly prohibited.

---

## 12. Baseline Comparisons

To isolate the scientific contribution of temporal modeling, Milestone 8 establishes three required baseline tiers:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 Multi-Tier Baseline Structure                               │
│                                                                                             │
│  [Tier 1: Static Classifier]      Frame-by-frame static MLP (Stage 3 baseline, W=1)        │
│                                   - Measures performance without temporal context           │
│                                                                                             │
│  [Tier 2: Stationary Temporal]    M4 Temporal MLP trained on fingerspelling5 (held signs)   │
│                                   - Highlights failure of held-sign models on transitions   │
│                                                                                             │
│  [Tier 3: Continuous Candidates]  M8 Temporal MLP, TCN, GRU trained on Dataset C            │
│                                   - Evaluates genuine continuous temporal modeling          │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

1. **Tier 1: Static Single-Frame Baseline ($W=1$):**
   Evaluates the Stage 3 static sign recognition classifier frame-by-frame on continuous Dataset C video. Demonstrates the error rate induced by transition frames when no temporal context is available.
2. **Tier 2: Stationary Temporal Model Baseline (`stage4-m4`):**
   Evaluates the M4 Temporal MLP model (trained exclusively on static held signs from `fingerspelling5`) on continuous Dataset C data. Empirically verifies that stationary held-sign models cannot handle dynamic inter-sign coarticulation.
3. **Tier 3: Continuous Temporal Candidates (M8):**
   Evaluates candidate models (Temporal MLP, TCN, GRU) trained directly on continuous Dataset C data.

---

## 13. Repeated-Sign Evaluation Protocol

Milestone 8 strictly enforces the architectural invariant established in M5 and M7 regarding repeated signs:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                               Repeated Sign Invariant Rules                                 │
│                                                                                             │
│  Rule 1: Single Continuous Hold -> Exactly ONE DecodedSign event (no duplicate emissions)   │
│  Rule 2: Genuine Repeated Sign  -> TWO distinct DecodedSign events separated by pulse       │
│  Rule 3: Repeated-Sign Pulse    -> Maps to Tier 3 Transition event                          │
│  Rule 4: Spurious Duplicate     -> Counted strictly as Segmentation Insertion Error         │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 13.1 Evaluation Criteria
- **Repeated Token Exact Match:** In sequences containing adjacent identical letters (e.g. `'B'-'O'-'O'-'K'`, `'H'-'E'-'L'-'L'-'O'`), the segmenter must emit exactly two distinct `DecodedSign` instances.
- **Pulse Detection Accuracy:** Proportion of ground truth Tier 3 transition pulses correctly detected by the temporal model.
- **Spurious Double Emission Rate:** Proportion of single-hold signs incorrectly split into multiple emissions due to prediction flicker.

---

## 14. Transition and Coarticulation Evaluation Protocol

Continuous signing contains dynamic transitions that do not correspond to any valid sign. Milestone 8 establishes dedicated evaluation across the 6 transition categories defined in M6 and M7:

1. **Rest-to-Sign Ingress Transitions:** Hand transitions from resting lap posture to first active sign.
2. **Inter-Sign Coarticulation Transitions:** Dynamic trajectory between distinct signs (e.g. `'C'` to `'A'`).
3. **Repeated-Sign Kinematic Pulses:** Subtle kinematic dips between identical signs.
4. **Sign-to-Rest Egress Transitions:** Hand returns from terminal sign to resting lap posture.
5. **High-Velocity Confusable Transitions:** Transitions between morphologically confusable signs (e.g. `'M'` $\leftrightarrow$ `'N'`).
6. **Tracking Loss and Occlusion Transitions:** Frame intervals where finger landmarks are temporarily occluded.

### 14.1 Metric Isolation
The benchmark must report **Transition False Trigger Rate ($R_{\text{trans\_err}}$)**: the proportion of transition frames incorrectly classified as confident active signs rather than rejected as non-sign transitions.

---

## 15. Segmentation Evaluation Protocol

Milestone 8 evaluates the integration between candidate temporal models and the Stage 4 M5 `SignSegmenter` against M7 Tier 2 ground truth annotations.

### 15.1 Evaluated Segmentation Parameters
The following segmentation parameters must be systematically calibrated on the Validation split:
- **Minimum Hold Duration ($\tau_{\text{hold}}$):** Proposed calibration range $[80\text{ ms}, 200\text{ ms}]$.
- **Onset Confidence Threshold ($\theta_{\text{onset}}$):** Proposed calibration range $[0.60, 0.85]$.
- **Offset Confidence Threshold ($\theta_{\text{offset}}$):** Proposed calibration range $[0.30, 0.60]$.
- **Hysteresis Margin:** $\Delta \theta = \theta_{\text{onset}} - \theta_{\text{offset}} > 0$.

### 15.2 Ground Truth Matching
A predicted `DecodedSign` event is matched to a ground truth Tier 2 event if and only if:
1. The predicted sign label matches ground truth label ($y_{\text{pred}} = y_{\text{true}}$);
2. $\text{tIoU} \ge 0.50$ with the ground truth interval $[t_{\text{start}}, t_{\text{end}}]$.

---

## 16. Translation Evaluation Protocol

Milestone 8 must consume the existing Stage 4 M5 translation architecture without modifying interface contracts:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                               Translation Handoff Boundary                                  │
│                                                                                             │
│  [DecodedSign Sequence] ──> [TranslationPort] ──> [RuleBasedTranslationAdapter]             │
│                                                          │                                  │
│                                                          ▼                                  │
│                                               [TranslationResult]                           │
│                                               - translation_id:   str                       │
│                                               - sequence_id:      str                       │
│                                               - text:             str                       │
│                                               - is_partial:       bool                      │
│                                               - engine_name:      str                       │
│                                               - latency_ms:       float                     │
│                                               - validation_state: str                       │
│                                               - metadata:         dict                      │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 16.1 Invariant Contract Preservation
- The emitted `TranslationResult` must preserve the exact M5 schema:
  - `translation_id: str`
  - `sequence_id: str`
  - `text: str`
  - `is_partial: bool`
  - `engine_name: str`
  - `latency_ms: float`
  - `validation_state: str`
  - `metadata: dict[str, Any]`
- **No generic confidence field** may be added to `TranslationResult`.
- End-to-end translation accuracy is benchmarked by comparing `TranslationResult.text` directly against Tier 4 sequence ground truth lexical targets.

---

## 17. Latency and Resource Benchmarking Protocol

### 17.1 Granular Latency Profiling
Latency must be measured across 6 distinct sub-pipeline components:
1. **$\mu_{\text{prep}}$:** Landmark extraction and coordinate normalization;
2. **$\mu_{\text{buffer}}$:** Sliding window queue push/pop and tensor construction;
3. **$\mu_{\text{infer}}$:** Neural model forward inference pass;
4. **$\mu_{\text{decode}}$:** Prediction packet emission and probability smoothing;
5. **$\mu_{\text{seg}}$:** SignSegmenter state transition and boundary detection;
6. **$\mu_{\text{trans}}$:** TranslationPort dictionary lookup and string formatting.
7. **$\mu_{\text{total}}$:** Cumulative frame-ingress to translation-emission latency:
   $$\mu_{\text{total}} = \mu_{\text{prep}} + \mu_{\text{buffer}} + \mu_{\text{infer}} + \mu_{\text{decode}} + \mu_{\text{seg}} + \mu_{\text{trans}}$$

### 17.2 Reporting Standards
- All latency metrics must report: Mean, Median, 95th Percentile (P95), 99th Percentile (P99), and Maximum observed time over $\ge 10,000$ consecutive evaluation frames.
- Measurements must be conducted under two separate execution targets:
  - Target 1: CPU-only execution (Intel/AMD x86_64, single-thread reference);
  - Target 2: Hardware-accelerated execution (NVIDIA CUDA GPU, if available).

---

## 18. Experimental Controls

To eliminate confounding variables and experimental bias:
1. **Locked Software Dependencies:** Execution must occur within an isolated environment locked by `uv.lock`.
2. **Fixed Hardware Telemetry:** Hardware specifications (CPU model, clock frequency, RAM capacity, GPU model, driver version) must be logged for every benchmark run.
3. **Preprocessing Parity:** All candidate models must consume identical preprocessed sliding window tensors.
4. **No Post-Test Tuning:** Adjusting hyperparameters, thresholds, or model weights after inspecting test set performance is strictly prohibited. Any post-hoc modification invalidates the benchmark.

---

## 19. Experiment Naming and Reproducibility

Every experiment conducted under Milestone 8 must be identified by a deterministic, structured name:

$$\mathbf{M8\_[MODEL]\_[WINDOW]\_[FEATURE]\_[OPTIM]\_[SEED]}$$

*Example Identifiers:*
- `M8_TMLP_W12_NORM3D_ADAMW_S42`
- `M8_TCN_W16_GEOM_ADAMW_S1337`
- `M8_GRU_W12_VELOC_ADAMW_S2026`

### 19.1 Deterministic Reproducibility Requirement
> [!IMPORTANT]
> **Deterministic reproducibility is required within a fixed execution environment, dependency lock state, dataset version, preprocessing configuration, model configuration, and random seed.** Any unavoidable numerical variation observed across hardware or execution backends must be explicitly reported rather than silently treated as identical.

### 19.2 Mandatory Experiment Metadata Record (`experiment_manifest.json`)
Every benchmark execution must record:
```json
{
  "experiment_id": "M8_TCN_W12_NORM3D_ADAMW_S42",
  "git_commit": "84fd0187e71f6133af0d6625d26c0be2f00466a5",
  "dataset_manifest_hash": "<SHA256_OF_DATASET_C_MANIFEST>",
  "model_family": "TCN",
  "window_size": 12,
  "nominal_fps": 60.0,
  "feature_variant": "NORM3D",
  "random_seed": 42,
  "environment": {
    "python_version": "3.11.x",
    "torch_version": "2.x.x",
    "cuda_version": "12.x",
    "hardware_target": "CPU"
  },
  "metrics": {
    "test_macro_f1": "<MEASURED_UPON_EXECUTION>",
    "test_tiou_050": "<MEASURED_UPON_EXECUTION>",
    "p95_latency_ms": "<MEASURED_UPON_EXECUTION>"
  },
  "bundle_sha256": "<SHA256_OF_FROZEN_MODEL_BUNDLE>"
}
```

---

## 20. Acceptance Gates

Milestone 8 establishes two strictly separated categories of acceptance gates:

### 20.1 Category A: Mandatory Scientific Validity Gates (Non-Negotiable Pass/Fail)
A benchmark run is strictly **INVALID** if any of the following gates fail:
1. **Zero Signer Leakage:** $\text{Signers}_{\text{Train}} \cap \text{Signers}_{\text{Val}} \cap \text{Signers}_{\text{Test}} = \emptyset$. Zero frames or windows from test signers appear in training or validation splits.
2. **Signer D Sequestration:** Confirmed zero access, zero loading, zero evaluation on Signer D (**deterministic domain-level Signer D sequestration invariant**).
3. **Deterministic Reproducibility:** Results must be deterministically reproducible within a fixed environment and seed.
4. **Contract Invariance:** Emitted data structures strictly adhere to M1 `TemporalFrameInput`, M2 `TemporalWindow`, M3 `TemporalModelInput`, M4 `TemporalPredictionPacket`, and M5 `TranslationResult`.
5. **No Synthetic Test Data:** Evaluation executed exclusively on admitted genuine human Dataset C footage.

### 20.2 Category B: Proposed Performance Gates (PROVISIONAL / SUBJECT TO EMPIRICAL VALIDATION)
The following numerical targets are **provisional engineering proposals** designed to guide model qualification. They do NOT constitute validated requirements and must be calibrated during initial benchmark execution:
- **Cross-Signer Recognition Target:** Macro F1 $\ge 0.85$ on held-out test signers (*provisional target*).
- **Temporal Segmentation Target:** $\text{tIoU} \ge 0.75$ at $50\%$ overlap on Tier 2 hold events (*provisional target*).
- **Repeated-Sign Preservation Target:** $\ge 90\%$ accuracy on repeated-letter token detection (*provisional target*).
- **Inference Latency Target:** Total pipeline P95 latency $\le 50.0\text{ ms}$ on reference CPU hardware (*provisional target*).

---

## 21. Model Selection Policy

Milestone 8 defines a structured qualification lifecycle for temporal models:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 Model Qualification Lifecycle                               │
│                                                                                             │
│  [Stage 1: Candidate Design]          Architectural specification defined (Planning)        │
│                │                                                                            │
│                ▼                                                                            │
│  [Stage 2: Validation-Qualified]      Passes Category A gates; top Macro F1 on Validation   │
│                │                                                                            │
│                ▼                                                                            │
│  [Stage 3: Configuration Freeze]      Model weights, hyperparameters, preprocessing frozen  │
│                │                                                                            │
│                ▼                                                                            │
│  [Stage 4: Sealed Test Benchmark]     Evaluated independently across seeds (42, 1337, 2026) │
│                │                                                                            │
│                ▼                                                                            │
│  [Stage 5: Benchmark-Qualified]       Meets provisional performance targets -> M9 Handoff   │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

- **Validation-Driven Tuning:** All architecture, hyperparameter, and window adjustments occur strictly in Stage 2 on the Validation split.
- **Strict Non-Ranking Rule:** No model family is declared "the best model" or "production-ready" during planning. Model selection will be dictated strictly by empirical test-set evidence gathered across the three pre-registered test seeds.

---

## 22. Failure Analysis Taxonomy

Benchmark reports must systematically decompose model errors across 10 mandatory failure analysis slices:

1. **Signer Domain Transfer Failure:** Errors driven by unseen hand proportions, skin tone, or idiosyncratic signing styles.
2. **Transition Coarticulation Confusion:** Transition frames misclassified as active sign holds.
3. **Repeated-Sign Pulse Collapse:** Adjacent identical signs incorrectly merged into a single hold.
4. **Spurious Duplicate Emission:** A single held sign incorrectly fragmented into multiple emission events.
5. **Landmark Tracking Loss:** Misclassifications caused by transient MediaPipe joint jitter or finger occlusion.
6. **Confusable Sign Confusion:** Confusion between structurally similar handshapes (e.g. `'M'` vs. `'N'`, `'A'` vs. `'S'`).
7. **Signing Speed Sensitivity:** Performance degradation observed during rapid fingerspelling vs. normal speed.
8. **Boundary Onset / Offset Jitter:** Premature or delayed segmentation boundaries exceeding $\pm 50\text{ ms}$.
9. **Translation Assembly Failure:** Emitted sequence rejected or corrupted during lexical target lookup.
10. **Resource / Latency Spike:** Memory exhaustion or inference latency spikes exceeding $100\text{ ms}$.

---

## 23. Reproducibility and Artifact Governance

### 23.1 Model Bundle Structure
Benchmark-qualified models must be serialized into a frozen, self-contained model bundle directory:
```
model_bundle_m8_<model_name>/
├── model_weights.pt                 (Serialized PyTorch model weights)
├── model_config.json                (Model architecture and hyperparameters)
├── preprocessor_params.joblib       (Fitted feature scalers from Train split)
├── segmentation_config.json         (Calibrated hysteresis and hold thresholds)
└── bundle_manifest.json             (SHA-256 integrity hashes for all bundle files)
```

### 23.2 Immutable Checksumming
Every file within the bundle must be recorded with its SHA-256 hash. Altering any weight, hyperparameter, or preprocessor setting invalidates the bundle.

---

## 24. Security and Signer D Governance

The project enforces the **deterministic domain-level Signer D sequestration invariant**:
1. **Permanent Isolation:** Signer D data is strictly isolated in cold storage.
2. **Absolute Non-Access:** Milestone 8 planning, candidate model training, validation tuning, test benchmarking, and exploratory analysis must NEVER open, load, inspect, or process Signer D data.
3. **Governance Gate:** Unsealing Signer D for independent validation is strictly reserved for a future milestone (Milestone 10) and requires separate, explicit governance authorization.

---

## 25. M8 Execution Preconditions Checklist

Before any M8 code implementation or experimentation may begin, all items on this checklist must be verified:

- [ ] Stage 4 Milestone 7 formally approved and tagged (`stage4-m7`).
- [ ] Dataset C physical collection complete under approved M7 protocol.
- [ ] Dataset C clips admitted and verified against M7 QC criteria.
- [ ] `dataset_c_manifest.json` integrity verified via SHA-256 hashing.
- [ ] Signer cohort splits permanently frozen ($\text{Train} \cap \text{Val} \cap \text{Test} = \emptyset$).
- [ ] Zero cross-split window leakage confirmed.
- [ ] Signer D verified permanently sequestered in cold storage.
- [ ] M1–M5 contracts verified intact in `asl_translator`.
- [ ] M8 experimental protocol plan formally approved by Senior Lead.
- [ ] Held-out test set locked and sealed.

---

## 26. Planned Future M8 Deliverables

The future execution phase of Milestone 8 is planned to produce:
1. `src/asl_translator/infrastructure/ml/temporal/` — Implementations of candidate model architectures (`temporal_mlp.py`, `tcn.py`, `gru.py`) implementing `TemporalModelPort`.
2. `scripts/run_m8_continuous_benchmark.py` — Controlled, reproducible benchmark execution harness.
3. `docs/STAGE_04_M8_BENCHMARK_REPORT.md` — Empirical benchmark results and multi-model comparison report.
4. Evaluation tables, confusion matrices, and calibration curves across all evaluated models.
5. Segmentation boundary error analysis against Tier 2 ground truth.
6. Latency, throughput, and hardware resource profiling report.
7. Serialized, checksummed model bundles for benchmark-qualified models.

---

## 27. Known Limitations

1. **Dataset C Non-Existence:** Dataset C does not yet exist; all proposed protocols remain theoretical until physical data collection and annotation are executed.
2. **Provisional Thresholds:** All numerical acceptance gates and calibration ranges are engineering proposals requiring empirical calibration during initial pilot ingress.
3. **Kinematic Scope:** Upper-body hand kinematics only; non-manual facial and torso grammatical markers are not captured or modeled.
4. **Cohort Diversity Constraints:** A studio cohort ($N \approx 8$) cannot capture the complete statistical diversity of the global signing population.
5. **Lexical Domain Limitation:** Scope is strictly fingerspelling and lexical sequences; full ASL spatial grammar and classifier predicates are not modeled.

---

## 28. Open Research and Engineering Questions

1. What is the optimal temporal receptive field $W$ that maximizes coarticulation disambiguation while keeping buffer latency below interactive thresholds?
2. Does causal convolutional inductive bias (TCN) outperform recurrent memory (GRU) on continuous fingerspelling transitions?
3. Are explicit velocity derivative features necessary, or do deep temporal architectures learn superior internal kinematic representations directly from coordinates?
4. How stably do repeated-sign kinematic pulse signatures generalize across unseen signers with differing physical hand geometries?
5. What is the empirical performance degradation between stationary held signs and dynamic continuous signing under identical model capacities?

---

## 29. M8 → M9 Handoff Boundary

Milestone 8 establishes the bridge to future **Milestone 9 (Real-Time Streaming Segmentation Optimization)**:
- M8 must deliver an approved, benchmark-qualified temporal model bundle.
- M8 must provide verified latency profiles, calibrated segmentation thresholds, and baseline error characteristics.
- Milestone 9 will consume the frozen model bundle to optimize live WebSocket backpressure, frame buffering, and client UI synchronization.
- **Implementation of Milestone 9 is strictly prohibited until Milestone 8 execution is complete and approved.**

---

## 30. Document Governance and Change History

| Version | Date | Status | Description |
|---|---|---|---|
| **1.0.0** | 2026-09-19 | PLANNING ONLY — PENDING SENIOR LEAD REVIEW | Initial architectural planning specification for Stage 4 Milestone 8 (M8). Defines the controlled experimental protocol for continuous temporal model benchmarking on future Dataset C. Covers candidate model architectures (Temporal MLP, Causal TCN, Causal GRU), temporal window candidate matrix ($W \in \{8, 12, 16, 24\}$), feature representation protocol, controlled training across pre-registered seeds (42, 1337, 2026), multi-tier evaluation metrics, statistical aggregation across signers, repeated-sign and transition protocols, M5 TranslationPort integration, latency profiling, failure analysis taxonomy, acceptance gates, and M9 handoff boundary. Strictly planning only: zero code, zero tests, zero models, zero experiments, zero Dataset C collection, zero Signer D access, zero commit, zero tag, zero push. |

---
*End of Stage 4 Milestone 8 Continuous Temporal Model Benchmarking Protocol Plan.*
