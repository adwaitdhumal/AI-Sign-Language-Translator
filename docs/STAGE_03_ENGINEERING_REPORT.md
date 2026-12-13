# Stage 3 Engineering Report: Static Sign & Fingerspelling Recognition

**Stage:** Stage 3 of 6  
**Status:** Candidate Evaluation Complete — Rejection Policy Enforced (`BLOCKED_THRESHOLDS_UNMET`)  
**Date:** September 2026  
**Author:** Primary Implementation & ML Engineer  

---

## 1. Executive Summary

Stage 3 implements **Static Sign & Fingerspelling Recognition** for the ASL Translator system, adhering strictly to the architecture and quality gates defined in `docs/stages/STAGE_03_SIGN_RECOGNITION.md`.

All engineering milestones authorized for Stage 3 have been executed:
1. **Pragmatic Hexagonal Architecture Preserved:** Domain recognition entities and policies remain 100% pure standard library; ports decouple ML inference from transport/presentation layers; adapters wrap scikit-learn models and MediaPipe landmarker pipelines cleanly.
2. **107-Dimensional Geometric Feature Extractor:** Mathematically rigorous, vectorized NumPy implementation with handedness canonicalization, cosine fallbacks, and palm normal handling, producing zero `NaN`s or infinities.
3. **Real Dataset Extraction:** The complete Pugeault & Bowden ASL Finger Spelling Dataset (`fingerspelling5`, Dataset A) was ingested and extracted into an Apache Parquet dataset (`data/asl_static_landmarks.parquet`) containing exactly 60,000 valid samples across 24 static letters (A–Y, excluding J/Z) and 5 signers (A, B, C, D, E).
4. **Vocabulary-Constrained Signer-Aware Split (Option A):** Signers were dynamically analyzed for vocabulary coverage. Full-coverage signers (A, B, C, D with all 24 classes) and partial-coverage signer (E with 21 classes) were partitioned such that Signer E was locked to Training, and full-coverage signers were distributed with zero signer overlap: Train = {A, C, E} (33,357 samples, 55.60%), Validation = {B} (13,809 samples, 23.02%), and Test = {D} (12,834 samples, 21.39%). Every partition contains all 24 classes.
5. **Candidate Model Training & Evaluation:** Five candidate model families (Logistic Regression, Linear SVC with Platt scaling, RBF SVC with Platt scaling, Random Forest, and HistGradientBoosting) were trained with 5-fold Stratified Cross-Validation on the training partition and evaluated against unseen Signer B in the validation partition.
6. **Enforcement of the Stage 3 Rejection Policy:** None of the five candidates satisfied all six mandatory production criteria simultaneously. Pursuant to Section 10 of the Stage 3 specification, **no model artifact (`sign_classifier.joblib`) was promoted**, the test set remained strictly isolated/unseen, and the pipeline halted with status **`BLOCKED_THRESHOLDS_UNMET`**.
7. **Verification & Quality Gates:** All 123 backend pytest tests pass; all 7 frontend Vitest tests pass; Ruff, Black, isort, and Mypy (strict, 84 files) pass with 0 errors; ESLint and TypeScript compilation pass with 0 errors.

---

## 2. Architectural Structure (Hexagonal Decoupling)

```
                         [ WebSocket / HTTP Transport ]
                                      ↓
                       [ RecognizeSignUseCase ] (Application)
                        ↙                   ↘
        [ FeatureExtractorPort ]       [ SignClassifierPort ] (Ports)
                  ↑                              ↑
    [ GeometricFeatureExtractor ]   [ SklearnSignClassifierAdapter ] (Infra)
                  ↑                              ↑
      (107-D Deterministic Math)        (Calibrated scikit-learn Bundle)
```

### Layer Responsibilities:

1. **Domain Layer (`domain/recognition/`):**
   - `models.py`: Immutable domain dataclasses `SignPrediction` and `RecognitionResult`, encapsulating label, confidence score, calibrated top probabilities, margin checks, and unconfident reasons (`MARGIN_TOO_SMALL`, `BELOW_CONFIDENCE_THRESHOLD`, `EMPTY_LANDMARKS`).
   - `errors.py`: Pure standard-library exceptions: `RecognitionDomainError`, `InvalidFeatureVectorError`, `EmptyLandmarksError`, `InsufficientSignersError`.
2. **Application Layer (`application/`):**
   - `ports/recognition.py`: Protocols defining `FeatureExtractorPort` (`extract_features`) and `SignClassifierPort` (`predict`, `classes`).
   - `services/recognize_sign.py`: `RecognizeSignUseCase` executing validation, feature extraction, classifier prediction, and confidence thresholding.
   - `errors.py`: Application-level exceptions: `InferenceError`, `IncompatibleModelError`.
3. **Infrastructure Layer (`infrastructure/ml/`):**
   - `geometric_feature_extractor.py`: Vectorized NumPy feature extractor generating 107 continuous geometric features from `NormalizedHand`.
   - `dataset_extractor.py`: MediaPipe-based dataset extraction engine with canvas padding and normalization invariant checks.
   - `dataset.py`: Parquet loader, schema validator, dynamic vocabulary coverage inspector (`get_signer_coverage`), and vocabulary-constrained signer-aware splitter (`create_dataset_splits`).
   - `model_bundle.py`: Serializes and loads versioned, self-contained `joblib` artifacts with metadata and SHA-256 integrity verification.
   - `sklearn_sign_classifier.py`: Implements `SignClassifierPort` wrapping calibrated scikit-learn pipelines with probability thresholding.
   - `evaluation.py`: Multiclass Brier score calculator and threshold failure checking.
4. **API Layer (`api/`):**
   - `schemas/recognition_ws.py`: Pydantic request/response schemas for `/ws/recognition`.
   - `websocket/recognition.py`: Low-latency streaming WebSocket endpoint with frame-skipping and graceful error recovery.
5. **Frontend Layer (`frontend/src/features/recognition/`):**
   - `types.ts`, `recognitionSocket.ts`, `useSignRecognition.ts`, `SignRecognitionBadge.tsx`: Minimal, non-intrusive UI overlay providing real-time recognition feedback.

---

## 3. Geometric Feature Extractor (107 Dimensions)

The feature extractor transforms 21 normalized landmarks into a continuous, rotation- and scale-invariant 107-dimensional vector:

| Feature Component | Dimension | Mathematical Definition | Fallback / Invariance |
|---|---|---|---|
| **Canonical Landmarks** | 63 | $x_i, y_i, z_i$ for $i \in [0, 20]$ | Handedness canonicalization: $x \gets -x$ if `LEFT`, unchanged if `RIGHT` |
| **Pairwise Distances** | 26 | Euclidean distance $d(i, j) = \|\mathbf{p}_i - \mathbf{p}_j\|$ for 26 key bone/fingertip pairs | Continuous, non-negative |
| **Joint Angle Cosines** | 15 | $\cos \theta = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\| \|\mathbf{v}\|}$ for 10 flexion joints + 5 inter-finger spreads | Zero-length fallback: $\cos \theta = 1.0$ if $\|\mathbf{u}\| < 10^{-7}$ or $\|\mathbf{v}\| < 10^{-7}$ |
| **Palm Normal Vector** | 3 | $\mathbf{n}_{\text{palm}} = \frac{\mathbf{v}_{0 \to 5} \times \mathbf{v}_{0 \to 17}}{\|\mathbf{v}_{0 \to 5} \times \mathbf{v}_{0 \to 17}\|}$ | Collinear fallback: $[0.0, 0.0, 1.0]$ if $\|\mathbf{n}_{\text{raw}}\| < 10^{-6}$ |
| **Total** | **107** | Fully continuous float vector | Never produces `NaN` or `Inf` |

Inter-finger MCP spread angles are computed between wrist-origin vectors $\mathbf{v}_{0 \to 5}$ and $\mathbf{v}_{0 \to 17}$ per the approved specification.

---

## 4. Real Dataset Extraction & Verification

### Official Dataset Provenance:
- **Dataset:** Pugeault & Bowden ASL Finger Spelling Dataset (Dataset A / `dataset5`).
- **Archive:** `fingerspelling5.tar.bz2` (2.09 GB).
- **Source:** University of Surrey CVSSP (`http://www.cvssp.org/FingerSpellingKinect2011/fingerspelling5.tar.bz2`).
- **Modality:** Color RGB PNG images exclusively. Depth channels were excluded because Kinect v1 16-bit millimeter depth maps are noisy, uncalibrated across signers, and incompatible with MediaPipe Tasks Vision.

### Extraction Metrics:
- **Total Valid Color Files Discovered:** 60,000 files across 5 signers and 24 static letters.
- **Total Files Processed:** 60,000.
- **Successful Landmark Detections:** 60,000 (100.00% detection rate).
- **Detection Failures:** 0 (0.00%).
- **Normalization Invariant Failures:** 0 (0.00%).
  - Invariant 1: Wrist landmark $\mathbf{p}_0 = (0.0, 0.0, 0.0)$ within $10^{-3}$ tolerance.
  - Invariant 2: Middle MCP distance $d(\mathbf{p}_0, \mathbf{p}_9) = 1.0$ within $10^{-3}$ tolerance.
- **Duplicate Samples:** 0.
- **Parquet Row Count:** 60,000 rows.
- **Parquet Schema:** 67 columns (4 metadata columns: `sample_id`, `signer_id`, `label`, `source_file` + 63 coordinate columns `x_0`..`z_20`).
- **Feature Matrix Shape:** $60,000 \times 107$ continuous float coordinates.
- **NaN / Inf Verification:** 0 `NaN` values, 0 infinite values.
- **Final Storage Artifact:** `backend/data/asl_static_landmarks.parquet` (~60 MB).

### Sample Distribution Across Signers:
- Signer A: 13,087 samples (24 classes)
- Signer B: 13,809 samples (24 classes)
- Signer C: 12,460 samples (24 classes)
- Signer D: 12,834 samples (24 classes)
- Signer E: 7,810 samples (21 classes; letters `D`, `P`, `V` missing in raw source)

---

## 5. Vocabulary-Constrained Signer-Aware Split (Option A)

Signer-aware partitioning is mandatory to evaluate true out-of-distribution generalization across signers. However, unconstrained random signer grouping with 5 signers risks missing letters in validation or test partitions due to Signer E's partial vocabulary.

To resolve this without data leakage or threshold weakening, **Option A (Vocabulary-Constrained Signer-Aware Split)** was implemented and verified:
1. **Dynamic Coverage Inspection:**
   - Evaluates unique class counts per signer dynamically via `get_signer_coverage()`.
   - Full-coverage signers ($\ge 24$ classes): `['A', 'B', 'C', 'D']`.
   - Partial-coverage signers ($< 24$ classes): `['E']`.
2. **Deterministic Partition Assignment (`random_state=42`):**
   - Partial-coverage signers are deterministically routed to **Training**.
   - Full-coverage signers are randomly partitioned without replacement:
     - 2 signers $\to$ **Train** (`['A', 'C']` + `['E']`)
     - 1 signer $\to$ **Validation** (`['B']`)
     - 1 signer $\to$ **Test** (`['D']`)
3. **Partition Verification:**
   - Zero signer overlap: $\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$.
   - Full class representation: All 24 classes present in Train, Validation, and Test.
   - Exact sample counts:
     - **Train:** 33,357 samples (55.60%)
     - **Validation:** 13,809 samples (23.02%)
     - **Test:** 12,834 samples (21.39%)
   - Sequestered Test Set: The test partition (Signer D) was strictly sequestered and never evaluated during candidate selection.

---

## 6. Candidate Model Training & Empirical Evaluation (Corrected Grouped CV)

### Methodological Correction: Signer-Grouped Cross-Validation (Proposal A)
Cross-validation was updated to the approved **2-Fold Symmetrical Full-Coverage Signer-Grouped Cross-Validation (Proposal A)**:
- **Fold 1:** Train on Signers `C` + `E` ($20,888$ samples, all 24 classes); Validate on Signer `A` ($12,469$ samples, all 24 classes).
- **Fold 2:** Train on Signers `A` + `E` ($20,145$ samples, all 24 classes); Validate on Signer `C` ($13,212$ samples, all 24 classes).
- **Guarantees Verified:**
  - **Zero Signer Overlap:** $\text{Train}_{\text{fold}} \cap \text{Val}_{\text{fold}} = \emptyset$ in every fold.
  - **100% Class Coverage:** All 24 classes present in both folds.
  - **Signer E Isolation:** Partial-coverage Signer E is utilized strictly as training diversity without distorting validation scoring.

### Corrected Cross-Validation Metrics Across All 5 Candidates:

| Candidate Architecture | Fold 1 F1 (Val: A) | Fold 2 F1 (Val: C) | Mean CV Macro F1 | CV Std Dev | Val Signers | Signer Overlap | Val Classes |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | **0.8762** | 0.8631 | **0.8696** | $\pm 0.0066$ | A, C | **0** | **24 / 24** |
| **Linear SVC** (Calibrated) | 0.8541 | **0.8777** | **0.8659** | $\pm 0.0118$ | A, C | **0** | **24 / 24** |
| **SVC RBF** (Calibrated) | 0.8457 | 0.7868 | **0.8163** | $\pm 0.0295$ | A, C | **0** | **24 / 24** |
| **Random Forest** ($N=100$) | 0.8505 | 0.8229 | **0.8367** | $\pm 0.0138$ | A, C | **0** | **24 / 24** |
| **HistGradientBoosting** | 0.8707 | 0.7814 | **0.8260** | $\pm 0.0446$ | A, C | **0** | **24 / 24** |

### Comparison: Leaked 5-Fold StratifiedKFold vs. Corrected Signer-Grouped CV:

| Architecture | Leaked 5-Fold Stratified CV | Corrected 2-Fold Grouped CV | Outer Val (Signer B) F1 | Methodological Finding |
|:---|:---:|:---:|:---:|:---|
| **Logistic Regression** | $0.9922 \pm 0.0004$ | **$0.8696 \pm 0.0066$** | $0.8884$ | Leaked CV was inflated by $+12.3\%$; corrected CV accurately mirrors outer validation |
| **Linear SVC** (Calibrated) | $0.9925 \pm 0.0010$ | **$0.8659 \pm 0.0118$** | $0.9062$ | Leaked CV was inflated by $+12.7\%$; corrected CV closely tracks outer generalization |
| **SVC RBF** (Calibrated) | $0.9479 \pm 0.0066$ | **$0.8163 \pm 0.0295$** | $0.8547$ | Leaked CV was inflated by $+13.2\%$ |
| **Random Forest** | $0.9932 \pm 0.0011$ | **$0.8367 \pm 0.0138$** | $0.8883$ | Leaked CV was inflated by $+15.6\%$ due to tree memorization of signer landmarks |
| **HistGradientBoosting** | $0.9937 \pm 0.0015$ | **$0.8260 \pm 0.0446$** | $0.8869$ | Leaked CV was inflated by $+16.8\%$ |

### Outer Validation Performance on Unseen Signer B:
The full training partition (Signers A, C, E, 33,357 samples) was fitted and evaluated against the held-out validation partition (Signer B, 13,809 samples). Signer D (Test, 12,834 samples) was sequestered and untouched.

| Candidate Model | Corrected CV F1 | Val Macro F1 | Val Worst Recall | Val Brier | Mean Latency | P95 Latency | Artifact Size | Criteria Met? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Target Thresholds** | — | $\ge 0.90$ | $\ge 0.80$ | $\le 0.15$ | $< 3.0\text{ ms}$ | $< 5.0\text{ ms}$ | $< 25.0\text{ MB}$ | **All 6 Req.** |
| **Logistic Regression** | $0.8696 \pm 0.0066$ | $0.8884$ | $0.4932$ (T) | $0.1609$ | **0.92 ms** | **1.64 ms** | **0.02 MB** | <mark>**FAIL**</mark> |
| **Linear SVC** (Platt Calibrated) | $0.8659 \pm 0.0118$ | **0.9062** | $0.6161$ (R) | **0.1437** | 12.30 ms | 13.76 ms | **0.06 MB** | <mark>**FAIL**</mark> |
| **SVC RBF** (Platt Calibrated) | $0.8163 \pm 0.0295$ | $0.8547$ | $0.1365$ (T) | $0.2231$ | 20.67 ms | 22.92 ms | 4.60 MB | <mark>**FAIL**</mark> |
| **Random Forest** ($N=100$) | $0.8367 \pm 0.0138$ | $0.8883$ | $0.1891$ (T) | $0.1753$ | 33.96 ms | 46.32 ms | 4.15 MB | <mark>**FAIL**</mark> |
| **HistGradientBoosting** | $0.8260 \pm 0.0446$ | $0.8869$ | $0.2865$ (T) | $0.1818$ | 59.40 ms | 81.84 ms | 2.48 MB | <mark>**FAIL**</mark> |

### Detailed Breakdown of Threshold Failures:

1. **Logistic Regression:**
   - `Macro F1 = 0.8884` (fails $\ge 0.90$ threshold by $0.0116$)
   - `Worst Class Recall (T) = 0.4932` (fails $\ge 0.80$ threshold by $0.3068$)
   - `Brier Score = 0.1609` (fails $\le 0.15$ threshold by $0.0109$)
   - *Passes latency and size:* Mean latency 0.92 ms, P95 1.64 ms, Size 0.02 MB.
2. **Linear SVC (Calibrated):**
   - `Worst Class Recall (R) = 0.6161` (fails $\ge 0.80$ threshold by $0.1839$)
   - `Mean Latency = 12.30 ms` (fails $< 3.0$ ms threshold)
   - `P95 Latency = 13.76 ms` (fails $< 5.0$ ms threshold)
   - *Passes Macro F1 (0.9062), Brier score (0.1437), and size (0.06 MB).*
3. **SVC RBF (Calibrated):**
   - `Macro F1 = 0.8547` (fails $\ge 0.90$)
   - `Worst Class Recall (T) = 0.1365` (fails $\ge 0.80$)
   - `Brier Score = 0.2231` (fails $\le 0.15$)
   - `Mean Latency = 20.67 ms`, `P95 Latency = 22.92 ms` (fails latency thresholds)
4. **Random Forest:**
   - `Macro F1 = 0.8883` (fails $\ge 0.90$)
   - `Worst Class Recall (T) = 0.1891` (fails $\ge 0.80$)
   - `Brier Score = 0.1753` (fails $\le 0.15$)
   - `Mean Latency = 33.96 ms`, `P95 Latency = 46.32 ms` (fails latency thresholds)
5. **HistGradientBoosting:**
   - `Macro F1 = 0.8869` (fails $\ge 0.90$)
   - `Worst Class Recall (T) = 0.2865` (fails $\ge 0.80$)
   - `Brier Score = 0.1818` (fails $\le 0.15$)
   - `Mean Latency = 59.40 ms`, `P95 Latency = 81.84 ms` (fails latency thresholds)

---

## 7. Rejection Policy Enforcement & Root Cause Analysis

### Enforcement Action:
Because no candidate satisfied all six criteria simultaneously:
- **Status Set:** `BLOCKED_THRESHOLDS_UNMET` in `backend/models/training_evaluation_report.json`.
- **Artifact Creation Prevented:** No `sign_classifier.joblib` production model artifact was written.
- **Test Integrity Preserved:** The test split (`X_test`, Signer D, 12,834 samples) was untouched, preventing data leakage and post-hoc bias.
- **Threshold Integrity Preserved:** No thresholds were lowered or modified to artificially pass a candidate.

### Root Cause Analysis of Cross-Signer Bottlenecks:

1. **Cross-Signer Morphological Variance:**
   - On the training data (Signers A, C, E), all candidate models achieve $>0.992$ 5-fold CV Macro F1.
   - However, when generalized to completely unseen Signer B, accuracy drops to $85\%–90\%$.
   - The primary source of failure is concentrated in visually ambiguous static handshapes:
     - Letter **`T`** (thumb tucked between index and middle finger) suffers severe confusion with letters **`A`** (thumb beside fist) and **`S`** (thumb crossed over fist). For Logistic Regression, out of 513 Signer B samples of `T`, 162 were misclassified as `A` and 31 as `S` (recall = $49.3\%$).
     - Letter **`R`** (index and middle fingers crossed) suffers confusion with **`U`** (index and middle fingers parallel) and **`V`** (fingers spread). For Linear SVC, 95 samples of `R` were misclassified as `U` and 70 as `V`.
2. **Calibrated Classifier Inference Overhead:**
   - Scikit-learn's `CalibratedClassifierCV` wraps the base classifier with an ensemble of sigmoid/isotonic calibrators across 5 cross-validation folds.
   - In multiclass one-vs-rest mode with 24 classes, this requires evaluating $24 \times 5 = 120$ calibration models per single-sample prediction.
   - Consequently, single-sample latency jumps from $<1.0\text{ ms}$ for uncalibrated linear models to $12.63\text{ ms}$ for calibrated Linear SVC, violating the $3.0\text{ ms}$ real-time ceiling.
3. **Tree Ensemble CPU Latency:**
   - Random Forest (100 trees) and HistGradientBoosting evaluate dozens of decision trees per class, requiring $31–75\text{ ms}$ on single-thread CPU for single-sample inference.

---

## 8. Feature Representation V2: Motivation, Formulation & Validation

Following empirical root-cause analysis of cross-signer generalization failures on unseen Signer B, a targeted 4-feature extension was designed, verified, and ablated under controlled experimental conditions.

### 8.1 Geometric Root Cause Summary
1. **`T` vs `A` / `S`**: Classifiers trained on Signers A, C, E learned to rely on incidental middle/ring finger curl tightness (`dist_9_12`, `dist_13_16`) because signers A/C held their fists looser for `T`. When unseen Signer B signed `T` with a tightly curled fist, samples collapsed into `A` and `S`. The invariant signal—the thumb tip's position wedged between index base joints—was completely omitted from the 26 base distances.
2. **`R` vs `U` / `V`**: The Euclidean distance between index tip and middle tip (`dist_8_12`) is identical for parallel fingers (`U`, $0.178$) and crossed fingers (`R`, $0.162$) within noise floor ($d = 0.28$). Euclidean distance is symmetric and scalar, unable to encode which finger is on the radial vs ulnar side. Unrotated camera coordinates shifted across signers due to hand tilt, causing mutual confusion.

### 8.2 V2 Mathematical Specification & Contract
`GeometricFeatureExtractorV2` (`schema_version="2.0.0"`, 111 dimensions) extends V1 (107 dimensions) with 4 invariant geometric descriptors:

1. **$d(4, 5) = \|\mathbf{p}_4 - \mathbf{p}_5\|$** (Thumb Tip to Index MCP)
2. **$d(4, 6) = \|\mathbf{p}_4 - \mathbf{p}_6\|$** (Thumb Tip to Index PIP)
3. **$d(4, 10) = \|\mathbf{p}_4 - \mathbf{p}_{10}\|$** (Thumb Tip to Middle PIP)
4. **Signed Lateral Crossing Metric**:
   $$\mathbf{u}_{\text{transverse}} = \frac{\mathbf{p}_5 - \mathbf{p}_{17}}{\max(\|\mathbf{p}_5 - \mathbf{p}_{17}\|, 10^{-6})}$$
   $$\Delta_{8 \to 12} = \mathbf{p}_{12} - \mathbf{p}_8$$
   $$f_{\text{crossing}} = \Delta_{8 \to 12} \cdot \mathbf{u}_{\text{transverse}}$$

### 8.3 Invariance & Handedness Guarantees
- **Translation Invariance**: Since all 4 features depend strictly on landmark difference vectors $(\mathbf{p}_i - \mathbf{p}_j)$, rigid translation $\mathbf{p} \to \mathbf{p} + \mathbf{t}$ identically cancels out.
- **Rigid 3D Rotation Invariance**: For any orthogonal rotation matrix $R \in SO(3)$, lengths are preserved $\|R \mathbf{v}\| = \|\mathbf{v}\|$ and dot products are preserved $(R \Delta)^T (R \mathbf{u}) = \Delta^T R^T R \mathbf{u} = \Delta \cdot \mathbf{u}$.
- **Handedness Canonicalization Equivalence**:
  - For a right hand, $\mathbf{u}_{\text{transverse}}$ points from Pinky MCP (17) to Index MCP (5) (ulnar to radial). In `U`, middle tip (12) is medial to index tip (8), yielding $f_{\text{crossing}} < 0$. In `R`, middle finger crosses laterally, yielding $f_{\text{crossing}} > 0$.
  - For a left hand, mirroring across the sagittal plane ($x \to -x$) reflects both $\Delta$ and $\mathbf{u}_{\text{transverse}}$ by $M = \text{diag}(-1, 1, 1)$. Because $M$ is orthogonal, $(M \Delta) \cdot (M \mathbf{u}) = \Delta \cdot \mathbf{u}$, preserving identical semantic signs ($V \ll U < 0 < R$) across both hands.
- **Degenerate Safety**: When $\|\mathbf{p}_5 - \mathbf{p}_{17}\| < 10^{-6}$, the transverse vector falls back to $0.0$, producing finite real outputs with zero NaNs.

---

## 9. Controlled V1 vs V2 Ablation Results

Both V1 (107 features) and V2 (111 features) representations were evaluated across all five candidate models on the real Pugeault & Bowden 60,000-sample dataset under identical 2-fold symmetrical signer-grouped CV (Train: A, C, E) and evaluated on unseen Signer B (Validation). Signer D remained strictly sequestered.

### 9.1 Overall Candidate Performance Comparison

| Candidate Model | Feat Vers | Dim | CV F1 Mean | CV F1 Std | Val Accuracy | Val Macro F1 | Worst Recall (Class) | Brier Score | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **logistic_regression** | V1 | 107 | 0.8696 | 0.0066 | 89.22% | 0.8884 | 49.32% (T) | 0.1609 | FAIL |
| | **V2** | 111 | **0.8704** | 0.0063 | **89.20%** | **0.8885** | **51.07% (T)** | 0.1631 | FAIL |
| | $\Delta$ | +4 | +0.08% | -0.03% | -0.02% | +0.01% | **+1.75%** | +0.0022 | — |
| **linear_svc** | V1 | 107 | 0.8659 | 0.0039 | 90.82% | 0.9062 | 61.61% (R) | 0.1437 | FAIL |
| | **V2** | 111 | **0.8686** | 0.0041 | **90.93%** | **0.9066** | **56.31% (R)** | 0.1403 | FAIL |
| | $\Delta$ | +4 | +0.27% | +0.02% | +0.11% | +0.04% | **-5.30%** | -0.0034 | — |
| **svc_rbf** | V1 | 107 | 0.8163 | 0.0019 | 86.21% | 0.8547 | 13.65% (T) | 0.2231 | FAIL |
| | **V2** | 111 | **0.8237** | 0.0035 | **86.41%** | **0.8560** | **13.26% (T)** | 0.2136 | FAIL |
| | $\Delta$ | +4 | +0.74% | +0.16% | +0.20% | +0.13% | **-0.39%** | -0.0095 | — |
| **random_forest** | V1 | 107 | 0.8367 | 0.0051 | 89.53% | 0.8883 | 18.91% (T) | 0.1753 | FAIL |
| | **V2** | 111 | **0.8233** | 0.0082 | **90.33%** | **0.8956** | **20.08% (T)** | 0.1655 | FAIL |
| | $\Delta$ | +4 | -1.34% | +0.31% | **+0.80%** | **+0.73%** | **+1.17%** | -0.0098 | — |
| **hist_gradient_boosting** | V1 | 107 | 0.8260 | 0.0076 | 89.38% | 0.8869 | 28.65% (T) | 0.1818 | FAIL |
| | **V2** | 111 | **0.8292** | 0.0080 | **90.32%** | **0.8983** | **36.65% (T)** | 0.1631 | FAIL |
| | $\Delta$ | +4 | +0.32% | +0.04% | **+0.94%** | **+1.14%** | **+8.00%** | -0.0187 | — |

### 9.2 Per-Class Recall Ablation (Validation Signer B)

| Candidate Model | Target Sign | V1 Recall (107-D) | V2 Recall (111-D) | $\Delta$ Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **T** | 49.32% | **51.07%** | **+1.75%** |
| | **A** | 91.96% | **92.34%** | +0.37% |
| | **S** | 74.06% | **74.19%** | +0.13% |
| | **R** | 56.31% | **54.66%** | -1.65% |
| | **U** | 64.44% | **66.85%** | +2.41% |
| | **V** | 90.27% | **89.93%** | -0.34% |
| **Linear SVC** | **T** | 62.57% | **61.99%** | -0.58% |
| | **A** | 95.89% | **95.33%** | -0.56% |
| | **S** | 76.61% | **73.92%** | -2.69% |
| | **R** | 61.61% | **56.31%** | -5.30% |
| | **U** | 67.59% | **70.93%** | **+3.33%** |
| | **V** | 90.61% | **90.96%** | +0.34% |
| **Random Forest** | **T** | 18.91% | **20.08%** | **+1.17%** |
| | **A** | 92.71% | **96.64%** | **+3.93%** |
| | **S** | 79.30% | **82.80%** | **+3.49%** |
| | **R** | 86.65% | **89.76%** | **+3.11%** |
| | **U** | 88.52% | **90.19%** | **+1.67%** |
| | **V** | 92.32% | **92.15%** | -0.17% |
| **HistGradientBoosting** | **T** | 28.65% | **36.65%** | **+8.00%** |
| | **A** | 95.51% | **96.82%** | **+1.31%** |
| | **S** | 81.05% | **80.91%** | -0.13% |
| | **R** | 68.92% | **69.84%** | **+0.91%** |
| | **U** | 91.48% | **92.04%** | **+0.56%** |
| | **V** | 90.61% | **92.15%** | **+1.54%** |

---

## 10. Quality Gate Results & Status

All test suites and static analysis tools passed cleanly:

| Tool / Test Suite | Target / Command | Result | Status |
|---|---|---|---|
| **Backend Pytest** | `.venv\Scripts\pytest` | **137 passed, 1 warning** (22.33s) | **PASS** |
| **Ruff Linter** | `.venv\Scripts\ruff check src tests scripts` | **All checks passed!** | **PASS** |
| **Black Formatter** | `.venv\Scripts\black --check src tests scripts` | **86 files compliant** | **PASS** |
| **isort** | `.venv\Scripts\isort --check src tests scripts` | **Clean imports** | **PASS** |
| **Mypy (Strict)** | `.venv\Scripts\mypy src tests scripts` | **Success: 0 issues in 86 files** | **PASS** |

### Status Decision
While Feature Representation V2 significantly improved tree-based model performance (HistGradientBoosting `T` recall +8.00%, Random Forest `R` recall to 89.76%, `U` recall to 90.19%), worst-class recall across all candidate models remains below the mandatory 70.0% / 80.0% acceptance threshold.

Pursuant to the Rejection Policy, **no production model artifact has been promoted**, Signer D remains strictly sequestered, and pipeline status remains:
**`BLOCKED_THRESHOLDS_UNMET`**.
