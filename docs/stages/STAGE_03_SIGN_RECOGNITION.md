# Stage 3 Specification: Static Sign & Fingerspelling Recognition

## 1. Objective

The objective of Stage 3 is to design, implement, evaluate, and integrate a robust, deterministic, real-time machine learning classification pipeline for static American Sign Language (ASL) signs and fingerspelling.

The pipeline takes normalized 3D hand landmarks produced by the approved Stage 2 vision pipeline (transported from the browser over WebSocket), extracts geometric and topological feature representations, classifies the hand pose using a trained, calibrated classical machine learning model, and produces a domain-level recognition result with confidence scoring.

Architecturally, the recognition engine must be decoupled behind clean application ports (`SignClassifierPort`, `FeatureExtractorPort`) within a hexagonal (ports-and-adapters) architecture so that the underlying model, feature engineering strategy, or training dataset can be modified or replaced without touching the domain logic, use cases, or API transport layers.

---

## 2. Scope

### In-Scope Functionality
- **Primary Static ASL Alphabet Benchmark (24 Classes):** Static single-hand manual alphabet letters `['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']`. Dynamic letters `J` and `Z` are excluded because they require motion tracing.
- **Optional Extension Benchmark (34 Classes):** Static numerical digits `['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']` evaluated alongside the 24 alphabet letters as an extended benchmark.
- **Single-Frame Static Scope:** Classification strictly operates on single-frame handshape postures from verified `NormalizedHand` landmarks.
- **Deterministic Feature Engineering:** Conversion of domain `NormalizedHand` landmarks into a fixed-size 107-dimensional feature vector based on canonical normalized hand coordinates and invariant geometric relationships.
- **Classical Machine Learning Classifier:** Scikit-learn based multi-class classification with probability estimation and calibration.
- **Model Training & Evaluation Pipeline:** Offline, reproducible training script with stratified validation, hyperparameter tuning, metrics reporting, and model artifact serialization.
- **Hexagonal Architecture Integration:**
  - Pure domain models (`domain/recognition/`)
  - Application use case and ports (`application/ports/recognition.py`, `application/services/recognize_sign.py`)
  - Infrastructure ML adapters (`infrastructure/ml/`)
- **Real-Time Recognition WebSocket:** A dedicated endpoint (`/ws/recognition`) accepting normalized landmark envelopes and streaming recognition results.
- **Comprehensive Unit, Integration, and Performance Tests:** Verification across all boundaries.

---

## 3. Explicitly Out-of-Scope Functionality

To maintain strict architectural boundaries and prevent premature complexity, the following are explicitly out of scope for Stage 3:
- **Dynamic/Motion-Based Signs:** Signs requiring temporal motion trajectories (e.g., J, Z, or motion verbs like "Run", "Help").
- **Static Vocabulary / Word-Level Signs:** Word-level signs, greeting signs, or multi-hand signs (e.g., "Hello", "Yes", "No", "Thank You", "I Love You") are explicitly out of scope for Stage 3 and deferred to a later approved stage. Stage 3 is strictly scoped to single-hand static fingerspelling (A–Y) and digits (0–9).
- **Temporal Sequence Modeling:** Recurrent neural networks (RNN), Long Short-Term Memory (LSTM), Gated Recurrent Units (GRU), Temporal Convolutional Networks (TCN), or Video Transformers.
- **Video Sequence Classification:** Processing raw video streams or consecutive multi-frame buffers on the backend.
- **Translation Engine:** Token buffering, spell-checking, grammar restructuring, gloss-to-English translation, or phrase assembly (strictly deferred to Stage 4).
- **Speech Synthesis (TTS):** Audio generation or third-party speech provider integration (strictly deferred to Stage 5).
- **Frontend UI Redesign:** Polished animation suites, marketing entry pages, or high-fidelity UI themes (deferred to Stage 5).
- **Containerization & Deployment Infrastructure:** Docker multi-stage builds, cloud scaling, and production orchestration (deferred to Stage 6).

---

## 4. Input Contract

The recognition use case consumes verified, normalized hand landmarks emitted by the Stage 2 pipeline.

### Input Data Structure
```python
from asl_translator.domain.vision.models import NormalizedHand, NormalizedLandmark, Handedness

# NormalizedHand contains:
# - landmarks: tuple[NormalizedLandmark, ...] (exactly 21 landmarks)
# - handedness: Handedness (LEFT, RIGHT, or UNKNOWN)
```

### Preconditions and Validation Invariants
1. **Count Invariant:** The landmark tuple must contain exactly 21 landmarks (indices 0 to 20 matching the MediaPipe hand landmark topology).
2. **Coordinate Invariant:** Every coordinate $(x, y, z)$ must be a finite floating-point number (no `NaN`, `+Inf`, or `-Inf`).
3. **Reference Invariant:** The wrist landmark (index 0) is situated at origin $(0.0, 0.0, 0.0)$.
4. **Scale Invariant:** The Euclidean distance between wrist (index 0) and middle finger MCP (index 9) is normalized to exactly $1.0$ (within floating point precision).
5. **Boundary Defense:** The application service re-validates input constraints before invoking feature extraction; if an invalid hand or empty detection result is received, an explicit application error or empty recognition result is returned without throwing unhandled exceptions.

---

## 5. Landmark Representation

The recognition engine directly consumes Stage 2's `NormalizedHand` model from `asl_translator.domain.vision.models`. No secondary or conflicting landmark representation may be introduced.

### MediaPipe Landmark Index Topology
- **Wrist:** `0`
- **Thumb:** CMC `1`, MCP `2`, IP `3`, TIP `4`
- **Index Finger:** MCP `5`, PIP `6`, DIP `7`, TIP `8`
- **Middle Finger:** MCP `9`, PIP `10`, DIP `11`, TIP `12`
- **Ring Finger:** MCP `13`, PIP `14`, DIP `15`, TIP `16`
- **Pinky Finger:** MCP `17`, PIP `18`, DIP `19`, TIP `20`

---

## 6. Feature Engineering Strategy

Raw coordinates alone are sensitive to minor 3D rotations and anatomical variations in hand dimensions. The feature extractor transforms the 21 normalized landmarks into an engineered, fixed-dimension 1D feature vector $\mathbf{f} \in \mathbb{R}^{107}$ designed to maximize separability among static hand postures.

### Architectural Foundation & Invariance Boundary

The feature extractor operates on Stage 2 `NormalizedHand` data. Translation and scale normalization are guaranteed by the Stage 2 normalization contract:
- The wrist landmark (index 0) is situated at origin $(0.0, 0.0, 0.0)$.
- The Euclidean distance between wrist (index 0) and middle finger MCP (index 9) is normalized to exactly $1.0$.

The Cartesian coordinate features therefore represent the canonical normalized hand coordinate frame rather than independently performing translation/scale invariance. The pairwise Euclidean distance features are scale-normalized by virtue of the Stage 2 coordinate frame and inherently translation-invariant because pairwise distance $d(\mathbf{p}_i, \mathbf{p}_j) = \|\mathbf{p}_i - \mathbf{p}_j\|$ is independent of spatial translation. The joint angle cosine features are scale- and rotation-invariant to overall hand scale and flexion.

### Handedness Canonicalization Policy

The domain input `NormalizedHand` specifies `handedness: Handedness` (`RIGHT`, `LEFT`, or `UNKNOWN`). Static ASL fingerspelling and digits share identical anatomical handshapes whether signed with the right or left hand; a left-hand sign is a lateral reflection of the corresponding right-hand sign.

To ensure the classification model learns a single unified representation per sign without requiring separate left/right classes or double the model parameters, the feature extractor applies **Right-Hand Canonicalization**:

1. **Canonical Transformation Rule:**
   - **RIGHT Hand (`Handedness.RIGHT`):** Landmarks are already in canonical orientation. Coordinates remain unchanged: $(x_i, y_i, z_i) \gets (x_i, y_i, z_i)$.
   - **LEFT Hand (`Handedness.LEFT`):** The $x$-coordinates of all 21 landmarks are mirrored across the sagittal plane: $x_i \gets -x_i$ for all $i \in [0, 20]$. The $y$ and $z$ coordinates remain unchanged: $y_i \gets y_i, z_i \gets z_i$.
   - **UNKNOWN Hand (`Handedness.UNKNOWN`):** Treated as canonical right-hand orientation (no reflection applied: $x_i \gets x_i$) to guarantee deterministic, unblocked execution.
2. **Execution Timing:**
   - Canonicalization occurs immediately upon entry to the feature extractor (`FeatureExtractorPort` implementation), after boundary validation and before computing Cartesian coordinates, pairwise distances, joint angles, or palm normal.
3. **Feature Exclusion:**
   - Handedness itself is **strictly excluded** from the 107-dimensional feature vector. The model evaluates purely geometric hand posture, making classification hand-agnostic.
4. **Palm Normal Consistency:**
   - Because $x$ is mirrored for left hands, the orientation of vectors $\mathbf{v}_{0 \to 5}$ and $\mathbf{v}_{0 \to 17}$ is canonicalized, ensuring the resulting palm normal vector behaves consistently across both hands.

### Feature Composition

1. **Normalized Cartesian Coordinates (63 features):**
   $$\mathbf{f}_{\text{coords}} = [x_0, y_0, z_0, x_1, y_1, z_1, \dots, x_{20}, y_{20}, z_{20}]$$
   Following right-hand canonicalization, these 63 coordinates capture the canonical hand posture relative to the wrist origin at unit scale.

2. **Key Pairwise Euclidean Distances (26 features):**
   Euclidean distances between 26 anatomically critical, distinct landmark pairs:
   - Fingertip to wrist distances (5 features): $d(0, 4), d(0, 8), d(0, 12), d(0, 16), d(0, 20)$
   - Adjacent fingertip distances (4 features): $d(4, 8), d(8, 12), d(12, 16), d(16, 20)$
   - Non-adjacent fingertip distances (6 features): $d(4, 12), d(4, 16), d(4, 20), d(8, 16), d(8, 20), d(12, 20)$
   - Fingertip to palm center (MCP 9) distances (4 features): $d(9, 4), d(9, 8), d(9, 16), d(9, 20)$
   - Fingertip to own base MCP distances (5 features): $d(2, 4), d(5, 8), d(9, 12), d(13, 16), d(17, 20)$
   - Palm structural spans (2 features): $d(5, 17)$ (palm width across outer base MCPs), $d(1, 17)$ (diagonal palm span from thumb CMC to pinky MCP)
   Total distance features: $5 + 4 + 6 + 4 + 5 + 2 = 26$.
   These distances are scale-invariant because the hand is normalized by Stage 2, and translation-invariant because pairwise distances are invariant to origin shifts.

3. **Joint Angle Cosines (15 features):**
   The cosine of angles between consecutive skeletal segments, capturing finger curl/flexion:
   $$\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$$
   - Numerical stability: Cosine values are clipped to $[-1.0, 1.0]$. If $\|\mathbf{u}\| < 10^{-6}$ or $\|\mathbf{v}\| < 10^{-6}$ (degenerate zero-length segment), the cosine deterministically falls back to $1.0$ ($0^\circ$ deflection).
   - Thumb: $\angle(\mathbf{v}_{1 \to 2}, \mathbf{v}_{2 \to 3})$, $\angle(\mathbf{v}_{2 \to 3}, \mathbf{v}_{3 \to 4})$ (2 features)
   - Index: $\angle(\mathbf{v}_{5 \to 6}, \mathbf{v}_{6 \to 7})$, $\angle(\mathbf{v}_{6 \to 7}, \mathbf{v}_{7 \to 8})$, $\angle(\mathbf{v}_{0 \to 5}, \mathbf{v}_{5 \to 6})$ (3 features)
   - Middle: $\angle(\mathbf{v}_{9 \to 10}, \mathbf{v}_{10 \to 11})$, $\angle(\mathbf{v}_{10 \to 11}, \mathbf{v}_{11 \to 12})$, $\angle(\mathbf{v}_{0 \to 9}, \mathbf{v}_{9 \to 10})$ (3 features)
   - Ring: $\angle(\mathbf{v}_{13 \to 14}, \mathbf{v}_{14 \to 15})$, $\angle(\mathbf{v}_{14 \to 15}, \mathbf{v}_{15 \to 16})$, $\angle(\mathbf{v}_{0 \to 13}, \mathbf{v}_{13 \to 14})$ (3 features)
   - Pinky: $\angle(\mathbf{v}_{17 \to 18}, \mathbf{v}_{18 \to 19})$, $\angle(\mathbf{v}_{18 \to 19}, \mathbf{v}_{19 \to 20})$, $\angle(\mathbf{v}_{0 \to 17}, \mathbf{v}_{17 \to 18})$ (3 features)
   - **Inter-finger MCP spread (1 feature):** The angle between vector $\mathbf{v}_{0 \to 5} = \mathbf{p}_5 - \mathbf{p}_0$ (wrist to index MCP) and vector $\mathbf{v}_{0 \to 17} = \mathbf{p}_{17} - \mathbf{p}_0$ (wrist to pinky MCP). Both vectors explicitly originate at the wrist (landmark 0):
     $$\cos(\theta_{\text{spread}}) = \frac{\mathbf{v}_{0 \to 5} \cdot \mathbf{v}_{0 \to 17}}{\|\mathbf{v}_{0 \to 5}\| \|\mathbf{v}_{0 \to 17}\|}$$
   Total angle features: $2 + 3 + 3 + 3 + 3 + 1 = 15$.

4. **Palm Normal Vector (3 features):**
   The unit normal vector of the palm plane, capturing palm orientation (facing toward camera, inward, or outward):
   - **Coordinate-System Convention:** MediaPipe 3D coordinate frame where the palm plane is spanned by vectors from the wrist to the index MCP and pinky MCP.
   - **Cross-Product Ordering:**
     $$\mathbf{v}_{0 \to 5} = \mathbf{p}_5 - \mathbf{p}_0, \quad \mathbf{v}_{0 \to 17} = \mathbf{p}_{17} - \mathbf{p}_0$$
     $$\mathbf{n}_{\text{raw}} = \mathbf{v}_{0 \to 5} \times \mathbf{v}_{0 \to 17}$$
   - **Normal Orientation Convention:** In the canonical right-hand coordinate frame (and mirrored left-hand frame), $\mathbf{v}_{0 \to 5} \times \mathbf{v}_{0 \to 17}$ points consistently along the palm normal.
   - **Degenerate Case & Epsilon Threshold:**
     - Degeneracy threshold: $\epsilon = 10^{-6}$.
     - If $\|\mathbf{n}_{\text{raw}}\| < \epsilon$ (landmarks 0, 5, and 17 are collinear or coincident, forming a degenerate palm plane):
       - The feature extractor must **never** produce `NaN` or `Inf`.
       - A controlled deterministic fallback is applied: $\mathbf{n}_{\text{palm}} = [0.0, 0.0, 1.0]$ (canonical unit normal along the z-axis).
     - If $\|\mathbf{n}_{\text{raw}}\| \ge \epsilon$:
       $$\mathbf{n}_{\text{palm}} = \frac{\mathbf{n}_{\text{raw}}}{\|\mathbf{n}_{\text{raw}}\|}$$

**Total Feature Dimensionality:** $63 + 26 + 15 + 3 = 107$ continuous features.

### Strict Determinism Requirement
- The feature transformation must be purely functional, stateless, and deterministic.
- The identical feature extraction code must be executed during dataset creation, offline model training, and online inference.
- The feature extractor is implemented in `infrastructure/ml/geometric_feature_extractor.py` and accessed solely via `FeatureExtractorPort`.

---

## 7. Dataset Requirements

### Vocabulary Specification
- **Primary Benchmark (24 Classes):** 24 static letters of the ASL alphabet:
  `['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y']`
  (Dynamic letters `J` and `Z` are excluded because they require motion/trajectory tracing).
- **Optional Extension (34 Classes):** 24 static letters plus 10 static numerical digits:
  `['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']`.
- **Explicit Class Boundary:** Word-level vocabulary signs are deferred to a later stage. Stage 3 evaluates exclusively the 24-class primary alphabet benchmark and the 34-class letters+digits extension.

### Volume and Diversity
- Minimum **100 valid samples per class** across at least 3 distinct signers / recording conditions.
- Varied hand distances, tilt angles (within $\pm 25^\circ$), and lighting environments.

### File Format & Storage Structure
- Standardized tabular format: `dataset.parquet` or `dataset.csv` with schema:
  - `sample_id` (str)
  - `signer_id` (str)
  - `label` (str)
  - `handedness` (str)
  - `landmark_0_x` ... `landmark_20_z` (63 float columns)
- Dataset location is configured via `Settings.dataset_path`, defaulting to `data/asl_static_landmarks.parquet`. No hard-coded local absolute paths.

### Dataset Integrity and Source Verification Rule
- No dataset may be fabricated, synthesized artificially to mask real-world difficulty, or assumed to exist prior to physical verification.
- When Stage 3 implementation begins, the engineering team must inspect and verify the physical dataset file, its provenance, licensing, class distribution, and signer metadata.
- Signer-aware splitting is mandatory whenever signer IDs are available in the dataset, ensuring zero data leakage across signers between training and test sets.

---

## 8. Dataset Split & Cross-Validation Strategy

To guarantee realistic generalization and prevent data leakage:

1. **Signer-Aware Split:**
   - Signer-aware partitioning is strictly mandatory whenever `signer_id` is present.
   - For the Pugeault & Bowden benchmark (5 signers A, B, C, D, E), the **Vocabulary-Constrained Signer-Aware Split (Option A)** partitions full-coverage signers (A, B, C, D) and partial-coverage signer (E) as follows:
     - **Training Set (3 signers):** Signers `A`, `C`, `E` ($33,357$ samples, $55.60\%$).
     - **Validation Set (1 signer):** Signer `B` ($13,809$ samples, $23.02\%$).
     - **Test Set (1 signer):** Signer `D` ($12,834$ samples, $21.39\%$).
   - All three partitions contain all 24 classes with zero signer overlap:
     $$\text{Train} \cap \text{Val} = \emptyset, \quad \text{Train} \cap \text{Test} = \emptyset, \quad \text{Val} \cap \text{Test} = \emptyset$$

2. **Isolation Rule:**
   - The test set (Signer D) is sequestered immediately upon data ingestion.
   - All feature scaling parameters (e.g., mean and variance from `StandardScaler`) are computed strictly from the training partition and applied to validation/test partitions.
   - The test partition is evaluated exactly once for final model verification after all gates pass.

3. **Methodological Revision: Signer-Independent Grouped Cross-Validation (Proposal A):**
   - *Previous Requirement:* 5-fold Stratified Cross-Validation on the training partition.
   - *Leakage Discovery & Rationale for Change:* Standard `StratifiedKFold` splits samples purely based on class labels, completely ignoring signer identity. Because the training partition contains 3 signers (`A`, `C`, `E`), 5-fold StratifiedKFold placed $\sim 80\%$ of each signer's frames into the train fold and $\sim 20\%$ into the validation fold of every fold (100% signer overlap). This caused severe signer identity leakage within CV, artificially inflating CV F1 scores ($>0.99$) and masking cross-signer generalization bottlenecks.
   - *Mathematical & Dataset Constraints:*
     - 5-fold signer-grouped CV is mathematically impossible because the training partition contains only 3 independent signers (`GroupKFold` cannot create 5 folds from 3 groups).
     - Full-coverage training signers `A` ($12,469$ samples) and `C` ($13,212$ samples) contain all 24 classes.
     - Partial-coverage training signer `E` ($7,676$ samples) contains only 15 classes (letters `A`–`P` excl. `J`; missing 9 classes `Q` through `Y`). Evaluating Signer `E` as a validation fold would cause missing-class evaluation anomalies and divide-by-zero errors in 24-class Macro F1 calculation.
   - *Approved Specification Policy (Proposal A — 2-Fold Symmetrical Signer-Grouped CV):*
     - **Fold 1:** Train on Signers `C` + `E` ($20,888$ samples, all 24 classes); Validate on Signer `A` ($12,469$ samples, all 24 classes).
     - **Fold 2:** Train on Signers `A` + `E` ($20,145$ samples, all 24 classes); Validate on Signer `C` ($13,212$ samples, all 24 classes).
     - **Guarantees:**
       - **Zero Signer Overlap:** In every fold, the validation signer does not appear in the training fold ($\text{Train}_{\text{fold}} \cap \text{Val}_{\text{fold}} = \emptyset$).
       - **100% Class Representation:** Every training fold and every validation fold contains all 24 classes.
       - **Signer E as Pure Training Augmentation:** Partial-coverage Signer E contributes 7,676 samples of training diversity in both folds without introducing missing-class distortion into validation scoring.
       - **True Generalization Metric:** Yields an honest, un-leaked measure of cross-signer generalization before evaluating the unseen outer validation signer (Signer B).

---

## 9. Candidate Machine Learning Models

Four distinct classical machine learning algorithms from `scikit-learn` are evaluated:

1. **Multinomial Logistic Regression:**
   - Linear baseline with Softmax activation.
   - Regularization: L2 ($C \in [0.01, 0.1, 1.0, 10.0]$), `class_weight='balanced'`.
   - Strengths: Sub-millisecond inference, fully calibrated probabilities, low memory footprint.

2. **Support Vector Classifier (SVC):**
   - Kernel: Radial Basis Function (RBF) and Linear.
   - Hyperparameters: $C \in [0.1, 1.0, 10.0]$, $\gamma \in ['scale', 'auto', 0.01, 0.1]$.
   - Probability estimation: Platt scaling (`probability=True`).
   - Strengths: High discrimination in non-linear margin boundaries; robust to moderate feature dimensions.

3. **Random Forest Classifier:**
   - Ensemble of decision trees.
   - Hyperparameters: `n_estimators` $\in [100, 200]$, `max_depth` $\in [10, 20, \text{None}]$, `min_samples_split` $\in [2, 5]$.
   - Strengths: Natural handling of non-linear feature interactions without feature scaling; robust against outliers.

4. **Histogram-Based Gradient Boosting (HistGradientBoostingClassifier):**
   - High-performance gradient boosted decision trees.
   - Hyperparameters: `learning_rate` $\in [0.05, 0.1]$, `max_iter` $\in [100, 200]$, `max_depth` $\in [5, 10]$.
   - Strengths: Fast training and inference; competitive accuracy on tabular numerical data.

---

## 10. Model Selection Methodology

The final production model is selected through a rigorous multi-criteria decision matrix evaluated on the approved signer-independent cross-validation (Section 8.3) and out-of-distribution validation partition:

| Criterion | Weight | Threshold Requirement |
|---|---|---|
| **Macro F1-Score** | 40% | $\ge 0.90$ validation macro F1 |
| **Inference Latency** | 25% | Mean $< 3.0\text{ ms}$, p95 $< 5.0\text{ ms}$ on single CPU core |
| **Worst-Case Class Recall** | 20% | No single class recall $< 0.80$ |
| **Model Artifact Size** | 10% | Serialized bundle $< 25\text{ MB}$ |
| **Calibration Reliability** | 5% | Multiclass Brier score $\le 0.15$ on validation set (lower is better) |

The model achieving the highest composite score that satisfies all threshold constraints is selected as the production model artifact.

### Policy on Failure to Satisfy Mandatory Thresholds (Rejection Policy)

If **no candidate model satisfies all mandatory production thresholds**:
1. Stage 3 **MUST NOT** declare a production-ready model or serialize a passing model artifact.
2. The engineering team must **NOT** silently select the "best failing" candidate or weaken the thresholds to declare success.
3. The Stage 3 Engineering Report must explicitly document:
   - Which candidate models failed,
   - Which specific threshold(s) failed for each candidate with exact measured numerical metrics,
   - Likely root causes (e.g., data sparsity, subtle inter-class ambiguity such as M/N/T, model capacity constraints, or feature representation limits),
   - Concrete, actionable recommendations for remediation (e.g., dataset augmentation, targeted feature refinement, hyperparameter search expansion).
4. The project execution will halt at the Stage 3 Review Gate under status **BLOCKED / THRESHOLDS UNMET** until the reviewer evaluates the report and approves a specific resolution path.

---

## 11. Evaluation Metrics

Model performance is evaluated and reported with full scientific transparency:

1. **Overall Accuracy:** Percentage of correct classifications across all test instances.
2. **Macro-Averaged Precision, Recall, and F1-Score:** Unweighted mean across all classes, preventing majority-class dominance from masking minority-class failures:
   $$\text{Macro F1} = \frac{1}{K} \sum_{k=1}^K F1_k$$
3. **Per-Class Metrics Table:** Precision, Recall, F1, and Support for every individual sign class.
4. **Full Confusion Matrix:** $K \times K$ normalized matrix identifying specific pairwise confusions (e.g., 'A' vs 'S', 'K' vs 'V', 'M' vs 'N').
5. **Calibration Metric (Multiclass Brier Score):**
   $$\text{BS} = \frac{1}{N} \sum_{i=1}^N \sum_{k=1}^K (p_{ik} - y_{ik})^2$$
   where $p_{ik}$ is the predicted probability for class $k$ on sample $i$, and $y_{ik} \in \{0, 1\}$ is the ground-truth binary indicator ($y_{ik} = 1$ if sample $i$ belongs to class $k$, $0$ otherwise).
   - Scale: $0.0 \le \text{BS} \le 2.0$. Lower is better ($0.0$ indicates perfect probability calibration and 100% accuracy).
   - Partition isolation protocol: Calibration models are fitted using cross-validation strictly on the training partition (70%); Multiclass Brier score is evaluated on the validation partition (15%) for model selection; final test partition (15%) is evaluated exactly once at acceptance.
   - Expected Calibration Error (ECE) across 10 probability bins may also be reported as an auxiliary diagnostic, but the Multiclass Brier Score remains the authoritative quantitative selection metric.
6. **Inference Latency Distribution:** Mean, Median, P95, P99, Min, and Max execution time measured per the standardized benchmark protocol.

---

## 12. Confidence Handling

Raw classification outputs must never be accepted blindly. Confidence evaluation is governed by explicit thresholds:

### Probability Calibration
- For models without naturally calibrated probabilities (e.g. SVM), Platt scaling (`CalibratedClassifierCV`) or isotonic regression is fitted strictly using internal cross-validation on the **training partition** (70%), preventing data leakage.
- Predictions produce a posterior probability distribution over all classes $\mathbf{p} = [p_1, p_2, \dots, p_K]$ where $\sum p_k = 1.0$.
- Validation of calibration quality is quantitatively governed by the Multiclass Brier Score ($\le 0.15$ on the validation partition).

### Thresholding Logic
- **Primary Threshold (`min_confidence`):** Configurable in `Settings.recognition_min_confidence` (default: `0.70`). If $\max(\mathbf{p}) < \text{min\_confidence}$, the prediction is flagged as low confidence.
- **Ambiguity Margin (`min_margin`):** Configurable in `Settings.recognition_min_margin` (default: `0.15`). If $p_{\text{top1}} - p_{\text{top2}} < \text{min\_margin}$, the prediction is marked ambiguous (e.g., distinguishing near-identical handshapes like 'M' and 'N').
- **Domain Outcome:** Unconfident or ambiguous predictions return a `RecognitionResult` with `is_confident=False` and explicit reason (`LOW_CONFIDENCE` or `AMBIGUOUS_MARGIN`), allowing the translation layer to avoid accumulating false tokens.

---

## 13. Model Persistence and Loading

### Artifact Package Format
The trained model is serialized as a self-contained bundle using `joblib` containing:
```python
{
    "model_version": "1.0.0",
    "feature_schema_version": "1.0.0",
    "feature_names": list[str],
    "classes": list[str],
    "pipeline": sklearn.pipeline.Pipeline,  # Contains Scaler (if used) + Classifier
    "metadata": {
        "created_at": str,
        "algorithm": str,
        "train_samples": int,
        "macro_f1": float,
    }
}
```

### Loading & Integrity Guarantees
- Model file path is injected via `Settings.recognition_model_path`, defaulting to `models/sign_classifier.joblib`.
- Loading occurs once at application startup (or connection initialization), not per frame.
- The adapter verifies file presence, read permissions, bundle dictionary keys, and version compatibility.
- Any loading failure (missing file, corrupted bytes, unpickling error, schema mismatch) is captured and translated into an application-level `ModelLoadError`.

---

## 14. Inference Architecture (Hexagonal Design)

```
                       [ WebSocket / HTTP Transport ]
                                     ↓
                      [ RecognizeSignUseCase ] (Application)
                       ↙                   ↘
       [ FeatureExtractorPort ]       [ SignClassifierPort ] (Ports)
                 ↑                              ↑
   [ GeometricFeatureExtractor ]   [ SklearnSignClassifierAdapter ] (Infra)
                 ↑                              ↑
           (Pure Math)                (scikit-learn Pipeline)
```

### 1. Domain Layer (`domain/recognition/`)
Contains framework-independent domain models and rules:
- `models.py`:
  - `SignPrediction`: Immutable value object with `label: str`, `confidence: float`, `is_confident: bool`, `top_probabilities: dict[str, float]`.
  - `RecognitionResult`: Contains one or more `SignPrediction`s and frame metadata.
- `errors.py`:
  - `InvalidFeatureVectorError`, `SignRecognitionError`.

### 2. Application Layer (`application/`)
- `ports/recognition.py`:
  - `FeatureExtractorPort`: Protocol defining `extract_features(hand: NormalizedHand) -> list[float]`.
  - `SignClassifierPort`: Protocol defining `classify(features: list[float]) -> SignPrediction`.
- `services/recognize_sign.py`:
  - `RecognizeSignUseCase`: Coordinates feature extraction, classification, confidence checks, and returns `RecognitionResult`.

### 3. Infrastructure Layer (`infrastructure/ml/`)
- `geometric_feature_extractor.py`: Implements `FeatureExtractorPort` using optimized NumPy vectorization.
- `sklearn_sign_classifier.py`: Implements `SignClassifierPort` wrapping the loaded scikit-learn model pipeline and translating exceptions into application errors.

### 4. API Layer (`api/`)
- `schemas/recognition_ws.py`: Pydantic request/response schemas for recognition.
- `websocket/recognition.py`: Dedicated WebSocket endpoint `/ws/recognition` streaming landmark inputs and recognition outputs.

---

## 15. Error Handling Contract

No third-party library exceptions (`sklearn`, `scipy`, `numpy`, `joblib`) may leak through application ports into the domain or API layers.

| Failure Mode | Infrastructure Origin | Application / Domain Error | API / WebSocket Response |
|---|---|---|---|
| Model file does not exist | `FileNotFoundError` | `ModelLoadError` | Close socket with code 1011 & `ErrorMessage` |
| Model file corrupted | `joblib.load` / `pickle.UnpicklingError` | `ModelLoadError` | Close socket with code 1011 & `ErrorMessage` |
| Incompatible model version | Version check failure | `IncompatibleModelError` | Close socket with code 1011 & `ErrorMessage` |
| Empty / malformed hand | Empty tuple / invalid points | `InvalidLandmarkDataError` | `ErrorMessage` (socket stays open) |
| Feature dimension mismatch | Shape check failure | `InvalidFeatureVectorError` | `ErrorMessage` (socket stays open) |
| Inference computational error | `sklearn.exceptions.NotFittedError` | `InferenceError` | `ErrorMessage` (socket stays open) |
| Low confidence prediction | Score below threshold | (Handled gracefully) | `RecognitionResult` with `is_confident=False` |

---

## 16. Testing Strategy

### Unit Tests
1. **Feature Extractor (`tests/unit/infrastructure/ml/test_feature_extractor.py`):**
   - Output dimensionality matches exact specification (107 features).
   - Determinism: Two calls with identical `NormalizedHand` inputs produce identical floating-point vectors.
   - Handedness canonicalization: A hand marked as `LEFT` has its $x$-coordinates reflected ($x_i \gets -x_i$), producing identical feature representations to the equivalent canonical `RIGHT` hand posture.
   - End-to-end normalization boundary verification: Raw hand landmarks translated or scaled in camera space yield consistent normalized features when passed through the full pipeline (Stage 2 normalization $\to$ Stage 3 feature extraction). Unit tests on `GeometricFeatureExtractor` strictly test deterministic extraction from pre-normalized `NormalizedHand` inputs without invalidly translating/scaling already-normalized data.
   - Degenerate palm plane handling: Collinear or coincident landmarks (0, 5, 17) with $\|\mathbf{n}_{\text{raw}}\| < 10^{-6}$ handle deterministically (fallback to $[0.0, 0.0, 1.0]$) without `NaN`, `Inf`, or unhandled exceptions.
   - Zero-length segment and joint angles: Coincident joints or zero-length vectors handle deterministically (cosine clamped/fallback to 1.0) without zero-division crashes.
   - Inter-finger MCP spread: Verified using wrist-origin vectors $\mathbf{v}_{0 \to 5}$ and $\mathbf{v}_{0 \to 17}$.
2. **Classifier Adapter (`tests/unit/infrastructure/ml/test_sklearn_sign_classifier.py`):**
   - Happy path inference on synthetic test artifact.
   - Missing model file triggers `ModelLoadError`.
   - Corrupt model file triggers `ModelLoadError`.
   - Mismatched feature vector length raises `InvalidFeatureVectorError`.
3. **Use Case (`tests/unit/application/test_recognize_sign.py`):**
   - Orchestration verified with mock ports.
   - Confidence thresholding logic: Score below `min_confidence` (0.70) marks `is_confident=False` with reason `LOW_CONFIDENCE`.
   - Ambiguity margin logic: Top two probabilities differing by less than `min_margin` (0.15) marks `is_confident=False` with reason `AMBIGUOUS_MARGIN`.
   - Empty hand detection result returns empty recognition without invoking classifier.

### Integration Tests
1. **End-to-End Pipeline (`tests/integration/test_recognition_pipeline.py`):**
   - Raw landmarks $\to$ Stage 2 normalization $\to$ Stage 3 feature extraction $\to$ classification $\to$ domain result.
2. **Recognition WebSocket (`tests/integration/test_recognition_websocket.py`):**
   - `/ws/recognition` connection lifecycle.
   - Valid landmark frame stream receives valid prediction frames.
   - Malformed message sends `ErrorMessage` and keeps socket open.
   - Missing model at startup rejects connection cleanly.

### Performance Tests
- `tests/performance/test_recognition_latency.py`:
  - Executes the standardized benchmark protocol across 1,000 measured iterations (following 100 unmeasured warm-ups) with batch size = 1 on a single CPU core.
  - Measures and asserts latency distributions for:
    1. Feature extraction ($T_{\text{feat}}$): mean $< 1.0\text{ ms}$,
    2. Model inference ($T_{\text{infer}}$): mean $< 3.0\text{ ms}$, p95 $< 5.0\text{ ms}$,
    3. Combined pipeline ($T_{\text{combined}}$): mean $< 5.0\text{ ms}$.
  - Reports complete distribution statistics: Mean, Median (P50), P95, P99, Min, Max.

---

## 17. Performance Requirements & Benchmarking Protocol

### Standardized Benchmarking Protocol

To ensure latency and throughput benchmarks are fully reproducible across hardware environments, all Stage 3 performance tests must adhere to the following protocol:

1. **Hardware & Runtime Environment:**
   - Target Processor: Standard x86_64 single CPU core (e.g. Intel Core i7/i9 or AMD Ryzen).
   - Operating System: Documented host environment (Windows 11 / Linux).
   - Python Runtime: Python 3.11.x virtual environment (`.venv`).
   - Process Isolation: Single OS process, single worker thread, background load minimized.
2. **Benchmark Execution Configuration:**
   - **Batch Size:** Strictly $1$ (single-frame inference, mirroring live WebSocket stream conditions).
   - **Model Loading Exclusion:** Model deserialization from disk (`joblib.load`) is excluded from per-frame inference latency (measured separately as cold-start initialization latency, required $\le 500\text{ ms}$).
   - **Warm-Up Phase:** Exactly $100$ consecutive unmeasured iterations prior to timing, allowing CPU cache warming, NumPy BLAS threadpool initialization, and Python bytecode caching.
   - **Measurement Phase:** Exactly $1,000$ consecutive timed iterations using high-resolution monotonic timing (`time.perf_counter_ns()`).
3. **Measured Stages:**
   - **Feature Extraction Latency ($T_{\text{feat}}$):** Time required to transform `NormalizedHand` into the 107-dimensional feature vector via `GeometricFeatureExtractor`.
   - **Model Inference Latency ($T_{\text{infer}}$):** Time required to execute classification and probability estimation on the 107-dimensional vector via `SklearnSignClassifierAdapter`.
   - **Combined Pipeline Latency ($T_{\text{combined}} = T_{\text{feat}} + T_{\text{infer}}$):** End-to-end execution of `RecognizeSignUseCase.execute()`.
4. **Reported Statistical Metrics:**
   Every benchmark must report the complete latency distribution:
   - Mean
   - Median (P50)
   - 95th Percentile (P95)
   - 99th Percentile (P99)
   - Minimum
   - Maximum

### Latency & Throughput Targets

- **Feature Extraction Latency:** Mean $\le 1.0\text{ ms}$ on single CPU core.
- **Model Inference Latency:** Mean $\le 3.0\text{ ms}$, P95 $\le 5.0\text{ ms}$ on single CPU core.
- **Combined Recognition Latency:** Mean $\le 5.0\text{ ms}$ on single CPU core.
- **Classifier-Stage Throughput:** $\ge 200\text{ FPS}$ computational throughput capability ($\le 5.0\text{ ms}$ combined processing per sample enables $\ge 200$ classification operations per second on a single CPU core).
  > [!IMPORTANT]
  > The "$\ge 200\text{ FPS}$" metric refers strictly to the **classifier-stage computational throughput capability** on a single CPU core. It does **NOT** claim or require that the full end-to-end user application (webcam hardware capture, browser render loop, client-side MediaPipe landmark extraction, WebSocket network transport, or React UI rendering) operates at 200 FPS. The full application's frame rate is constrained by webcam hardware capture rate (typically 30 FPS or 60 FPS) and network transport.
- **Model Artifact Memory Footprint:** Serialized model file size $\le 25\text{ MB}$; runtime RSS memory increase $\le 50\text{ MB}$.
- **Streaming Concurrency:** Single-worker process must handle $\ge 100$ recognition requests per second without latency degradation.

---

## 18. Documentation Requirements

During and following Stage 3 implementation, the following documentation must be updated:
- `docs/PROJECT_MASTER.md`: Update Section 3 (Project Status), Section 4 (Architecture), and append Section 18 with Stage 3 execution records, evaluation metrics, and verified test passes.
- `README.md`: Document model training workflow, configuration flags (`RECOGNITION_MODEL_PATH`, `RECOGNITION_MIN_CONFIDENCE`), and test execution steps.
- Code-level docstrings: Complete Google-style or standard Python docstrings and complete type annotations on all classes, ports, and methods.

---

## 19. Acceptance Criteria

Stage 3 will be considered complete and ready for review gate evaluation only when all of the following criteria are satisfied:
1. **Specification Approved:** This document is explicitly reviewed and approved by the reviewer.
2. **Quality Gates Green:**
   - `uv run pytest`: 100% pass on all existing Stage 1, Stage 2, and new Stage 3 tests.
   - `uv run ruff check .`: 0 errors.
   - `uv run black --check .`: 0 format violations.
   - `uv run isort --check-only .`: 0 import order violations.
   - `uv run mypy src`: 0 type violations in strict mode.
3. **Empirical Evaluation Documented:**
   - Real model trained on reproducible dataset (no fabricated datasets, synthetic surrogates, or fabricated metrics).
   - Primary 24-class static alphabet benchmark evaluated (and optional 34-class letters+digits benchmark).
   - Macro F1 score on holdout test set $\ge 0.85$ (with CV macro F1 $\ge 0.90$ during model selection).
   - Multiclass Brier score on validation set $\le 0.15$.
   - All mandatory model selection thresholds satisfied (or documented failure report compiled if thresholds cannot be met, halting Stage 3).
   - Confusion matrix and per-class metrics table recorded in `PROJECT_MASTER.md`.
4. **Performance Validated:**
   - Combined feature extraction + inference latency empirically measured at mean $< 5.0\text{ ms}$ using the 1,000-iteration standardized benchmark protocol on a single CPU core.
5. **No Regressions:**
   - Existing Stage 1 health endpoint, Stage 2 landmark normalization, and transport benchmark tools remain intact and fully passing.

---

## 20. Review Gate

Upon completion of the implementation:
1. All changes will be staged and inspected via `git diff` / `git diff --stat`.
2. A comprehensive Stage 3 Engineering Report will be compiled detailing dataset metrics, model selection rationale, evaluation results, latency measurements, and test outcomes.
3. The implementation engineer will **STOP at the Stage 3 Review Gate**.
4. No work on Stage 4 (Translation Engine) will commence until explicit approval is granted by the reviewer.

---

## 21. Known Limitations

- **Ambiguity in Visually Identical Handshapes:** Signs such as 'M', 'N', and 'T' differ primarily in thumb positioning under overlapping curled fingers; partial camera occlusion can cause lower confidence or confusion between these letters.
- **Dynamic Letter Exclusion:** ASL alphabet letters 'J' and 'Z' require path tracing and cannot be classified from a single static landmark frame without temporal modeling.
- **Invariance Limits:** Extreme camera angles ($> 45^\circ$ elevation or azimuth) degrade MediaPipe's single-camera depth ($z$) coordinate estimation, which may impact 3D angle and distance features.
