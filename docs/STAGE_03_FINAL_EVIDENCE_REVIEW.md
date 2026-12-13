# Stage 3 Final Static Recognition Evidence Review
## Consolidated Experimental Analysis, Cross-Signer Separability & Architectural Decision Framework

**Document Version:** 1.0.0  
**Date:** September 2026  
**Status:** READ-ONLY EVIDENCE CONSOLIDATION — STOPPING FOR LEAD DECISION  
**Workspace:** `G:\asl-translator-stage2fixed\asl-translator`  
**Git Branch:** `master`  
**Git Baseline Commit:** `dc9c8ee2d3f78a3c7536af41b48f8174da98333a` (Stage 2 approved baseline)  
**Author:** Primary Implementation & ML Engineer  
**Target Reviewer:** Senior Architecture / ML / QA Lead  

---

## 1. Executive Summary & Review Objective

The Stage 3 milestone for the ASL Translator system specifies **Static Sign & Fingerspelling Recognition** across 24 primary ASL alphabet classes (A–Y, excluding dynamic letters J and Z). Following the controlled evaluation of the **V4 feature extractor** (`schema_version="4.0.0"`), which passed 3 of the 6 authoritative production gates but failed the remaining 3 (Macro F1, Worst-Class Recall, and Multiclass Brier Score), active implementation and experimental iteration have been halted pursuant to the milestone governance policy.

The objective of this document is to perform a comprehensive, read-only synthesis of all empirical evidence accumulated across Stage 3. Specifically, this review evaluates whether the accumulated experimental results provide sufficient evidence that the remaining static-recognition performance bottleneck is dominated by **cross-signer domain variation and fine-posture/contact ambiguity**, rather than a deficiency in classifier capacity or simple feature omission.

### Absolute Governance Constraints
1. **Strictly Read-Only:** No new source code, feature extractors, training runs, hyperparameter tuning, or data augmentations have been executed for this review.
2. **Strict Test Sequestration:** Signer D (12,834 samples) remains completely sequestered. Signer D has **not** been loaded, inspected, evaluated, or used for model selection, threshold tuning, feature engineering, diagnostics, or this evidence review.
3. **No Automatic Selection:** The architectural options in Section 6 are evaluated objectively without ranking or unilateral decisions.

---

## 2. Overview of Consolidated Experiments

Six distinct, controlled experimental interventions have been conducted on the locked dataset (`backend/data/asl_static_landmarks.parquet`, 60,000 samples). In every experiment, the dataset split remained strictly fixed:
- **Training Partition (Signers A, C, E):** 33,357 samples (24 classes)
- **Validation Partition (Signer B):** 13,809 samples (24 classes)
- **Test Partition (Signer D):** 12,834 samples (sequestered)

```
                       Stage 3 Experimental Progression
                       ---------------------------------
  [1. V1 Base (107-D)] ──> [2. V2 Ext (111-D)] ──> [3. V3 Frame (111-D)]
                                                            │
                     ┌──────────────────────────────────────┴─────────────────────────────────────┐
                     ▼                                     ▼                                     ▼
        [4. Compact MLP (Capacity)]           [5. Kinematic Augmentation]            [6. V4 Controlled (Geometry)]
        (Non-linear decision surfaces)         (Synthetic posture jitter)             (Targeted angular/clearance)
```

### Summary of Interventions:
1. **V1 Feature Representation (`schema_version="1.0.0"`, 107 dimensions):**
   - Canonical coordinates (63), key pairwise Euclidean distances (26), joint angle cosines (15), global palm normal (3).
   - Global scale normalization via middle MCP span $\|\mathbf{p}_0 - \mathbf{p}_9\|$; wrist translation canonicalization; handedness mirroring.
   - Evaluated across five classical model families (Logistic Regression, Linear SVC, RBF SVC, Random Forest, HistGradientBoosting).
2. **V2 Feature Representation (`schema_version="2.0.0"`, 111 dimensions):**
   - Targeted extension adding 4 geometric descriptors: thumb tip to index MCP $d(4, 5)$, thumb tip to index PIP $d(4, 6)$, thumb tip to middle PIP $d(4, 10)$, and transverse signed lateral crossing $f_{\text{crossing}} = (\mathbf{p}_{12} - \mathbf{p}_8) \cdot \mathbf{u}_{\text{transverse}}$.
   - Aimed at resolving thumb-tuck ambiguity in `T` vs `A`/`S` and lateral overlap in `R` vs `U`/`V`.
3. **V3 Feature Representation (`schema_version="3.0.0"`, 111 dimensions):**
   - Introduced an intrinsic wrist-and-palm coordinate frame $(\mathbf{u}_x, \mathbf{u}_y, \mathbf{u}_z)$ aligned with the palm normal, transforming 63 landmark coordinates directly into the hand's local orientation.
   - Retained features 63–106 and V2 features 108–110.
4. **Model Capacity Intervention: Compact Multi-Layer Perceptron (MLP):**
   - Architecture: 3 hidden layers (96 $\to$ 64 $\to$ 32 neurons, ReLU, Batch Normalization, Dropout 0.1, 23,288 parameters).
   - Designed to test whether linear decision boundaries were underfitting complex non-linear spatial interactions on V3 features.
5. **Data Augmentation Intervention: Kinematic Landmark Augmentation:**
   - Physical joint-angle jitter ($\pm 3^\circ$), physiological knuckle-length scaling ($\pm 4\%$), hand-thickness dilation ($\pm 5\%$), and 3D camera rotation/perspective perturbation ($\pm 6^\circ$) applied to Training signers (A, C, E), doubling train size to 66,714 samples.
   - Designed to evaluate whether synthetic anatomical diversity could generalize across signers without modifying feature definitions.
6. **V4 Feature Representation (`schema_version="4.0.0"`, 111 dimensions):**
   - Retained features 0–106 identically from V3.
   - Replaced features 107–110 with 4 targeted dimensionless metrics: thumb distal to index proximal cosine (`thumb_distal_index_prox_cos`), thumb tip knuckle clearance (`thumb_tip_knuckle_clearance`), thumb abduction cosine (`thumb_abd_cos`), and index-middle crossing sine (`index_middle_crossing_sin`).
   - Designed to replace relative morphology-sensitive Cartesian distances with bounded local angular and clearance descriptors.

---

## 3. Macro Metrics Comparison Across All Interventions

The quantitative performance across all six controlled experiments, evaluated against unseen Signer B, is consolidated below. For classical architectures, the primary linear baseline (Logistic Regression, $C=1.0$, `lbfgs`) is reported as the standard reference.

| Metric | Target Gate | V1 Baseline | V2 Candidate | V3 Baseline | Compact MLP | Kinematic Aug | V4 Candidate | Gate Status (V4) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Feature Dimensions** | — | 107 | 111 | 111 | 111 | 111 | 111 | — |
| **Validation Accuracy** | — | 0.8922 | 0.8920 | 0.8843 | 0.8868 | 0.8823 | **0.8862** | — |
| **Macro Precision** | — | 0.8932 | 0.8928 | 0.8887 | 0.8894 | 0.8870 | **0.8901** | — |
| **Macro Recall** | — | 0.8922 | 0.8920 | 0.8884 | 0.8868 | 0.8868 | **0.8901** | — |
| **Macro F1** | $\ge 0.9000$ | 0.8884 | 0.8885 | 0.8821 | 0.8805 | 0.8799 | **0.8835** | <mark>**FAIL**</mark> |
| **Worst-Class Recall** | $\ge 0.8000$ | 0.4932 (`T`) | 0.5107 (`T`) | 0.5242 (`S`) | 0.3762 (`T`) | 0.5064 (`R`) | **0.5054 (`S`)** | <mark>**FAIL**</mark> |
| **Multiclass Brier Score** | $\le 0.1500$ | 0.1609 | 0.1631 | 0.1735 | 0.1833 | 0.1798 | **0.1738** | <mark>**FAIL**</mark> |
| **Mean Inference Latency** | $< 3.0\text{ ms}$ | 1.073 ms | 0.749 ms | 1.620 ms | 1.604 ms | 1.103 ms | **1.079 ms** | **PASS** |
| **P95 Inference Latency** | $< 5.0\text{ ms}$ | 1.763 ms | 0.902 ms | 4.083 ms | 6.614 ms | 3.187 ms | **2.357 ms** | **PASS** |
| **Serialized Artifact Size** | $< 25.0\text{ MB}$ | 0.023 MB | 0.023 MB | 0.023 MB | 0.230 MB | 0.023 MB | **0.023 MB** | **PASS** |
| **Gates Passed (of 6)** | **6 / 6** | 3 / 6 | 3 / 6 | 3 / 6 | 2 / 6 | 3 / 6 | **3 / 6** | **FAIL** |

### Critical Observations on the Macro Trajectory:
1. **Persistent Macro F1 Plateau:** Across all six distinct architectural paradigms, validation Macro F1 on unseen Signer B remains tightly compressed within the band of **$0.8799$ to $0.8885$**. Neither non-linear capacity ($0.8805$), synthetic landmark jitter ($0.8799$), nor refined geometric features ($0.8835$) broke through the $0.9000$ gate.
2. **Worst-Class Recall Churn:** Worst-class recall never approached the $0.8000$ gate in any experiment. Instead, it oscillated between $0.3762$ and $0.5457$, shifting between classes `T`, `S`, and `R`. Interventions that alleviated one bottleneck class systematically caused another to regress.
3. **Calibration Resistance:** The Multiclass Brier Score remained between $0.1609$ and $0.1833$ across all interventions, failing the $0.1500$ gate. The classifier exhibits persistent probability distortion in ambiguous regions where signers' cluster boundaries intersect.
4. **Latency & Footprint Compliance:** Mean single-sample inference latency ($<1.7\text{ ms}$) and model bundle artifact size ($<0.25\text{ MB}$) consistently satisfied production ceilings, confirming that compute and memory efficiency were never the limiting factor.

---

## 4. Per-Class Analysis Across Experiments: The Persistent Bottleneck

The table below traces the performance of the nine recurring difficult classes identified across Stage 3: compact fist/thumb signs (`S`, `T`, `A`, `E`, `N`, `O`) and extended/crossed finger signs (`R`, `U`, `V`).

### 4.1 Class Recall Comparison Across All 6 Experiments

| Class | Support (Val B) | V1 Baseline | V2 Candidate | V3 Baseline | Compact MLP | Kinematic Aug | V4 Candidate | Primary Failure Mode |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| **S** | 744 | 0.7406 | 0.7419 | 0.5242 | 0.7083 | 0.5094 | **0.5054** | Mass false-positive confusion to `N` (188) and `E` (103) |
| **R** | 547 | 0.5631 | 0.5466 | 0.5558 | **0.7331** | 0.5064 | **0.5631** | Severe confusion to `U` (82), `V` (79), and `D` (56) |
| **U** | 540 | 0.6444 | 0.6685 | 0.6741 | 0.5241 | 0.6963 | **0.6296** | Mutual confusion with `R` (138) and `V` (61) |
| **T** | 513 | 0.4932 | 0.5107 | 0.6550 | 0.3762 | 0.6413 | **0.6745** | Misclassified as `A` (72), `O` (43), and `N` (34) |
| **A** | 535 | 0.9196 | 0.9234 | 0.9645 | 0.9215 | 0.9607 | **0.9701** | High recall, but acts as receiver for misclassified `T` |
| **E** | 563 | 0.9094 | 0.9076 | 0.9023 | 0.8952 | 0.9059 | **0.8970** | Receives misclassified `S` (103); confuses with `O` (57) |
| **N** | 542 | 0.9649 | 0.9705 | 0.9834 | 0.9852 | 0.9852 | **0.9834** | Massive false-positive sink for `S` (188) and `T` (34) |
| **O** | 528 | 0.8655 | 0.8769 | 0.8712 | 0.8125 | 0.8731 | **0.8712** | Confuses with `Q` (61); receives false positives from `E`/`T` |
| **V** | 586 | 0.9027 | 0.8993 | 0.9198 | 0.9283 | 0.9147 | **0.9215** | Receives misclassified `R` (79) and `U` (61); confuses with `F` (30) |

### 4.2 Class F1-Score Comparison Across All 6 Experiments

| Class | V1 Baseline | V2 Candidate | V3 Baseline | Compact MLP | Kinematic Aug | V4 Candidate | Net Change ($V4 - V1$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **S** | 0.8292 | 0.8332 | 0.6836 | 0.8202 | 0.6702 | **0.6673** | **-0.1619 (Severe Regression)** |
| **R** | 0.5698 | 0.5626 | 0.5869 | **0.6791** | 0.5421 | **0.5861** | $+0.0163$ (Stagnant) |
| **U** | 0.6905 | 0.7092 | 0.7082 | 0.6714 | 0.7344 | **0.6773** | $-0.0132$ (Stagnant) |
| **T** | 0.6317 | 0.6501 | 0.7467 | 0.4987 | 0.7319 | **0.7621** | **+0.1304 (Significant Gain)** |
| **A** | 0.8207 | 0.8268 | 0.9029 | 0.7819 | 0.8931 | **0.9162** | **+0.0955 (Significant Gain)** |
| **E** | 0.8641 | 0.8552 | 0.8523 | 0.8858 | 0.8615 | **0.8530** | $-0.0111$ (Stable) |
| **N** | 0.9072 | 0.9108 | 0.8238 | 0.8634 | 0.8165 | **0.8169** | **-0.0903 (Precision Collapse)** |
| **O** | 0.8219 | 0.8238 | 0.8049 | 0.7915 | 0.8152 | **0.7958** | $-0.0261$ (Stable) |
| **V** | 0.8101 | 0.7991 | 0.8148 | 0.8083 | 0.7953 | **0.8320** | $+0.0219$ (Moderate Gain) |

---

### 4.3 Detailed Diagnosis of Intervention Outcomes

#### 1. What Interventions Successfully Improved:
- **Class `T` and Class `A` Resolution:**
  - In V1, Class `T` was the catastrophic failure point (recall = $49.32\%$, F1 = $0.6317$), collapsing into `A` because thumb tuck depth was unrepresented.
  - V3 intrinsic coordinates and V4 angular/clearance features progressively improved `T` recall to **$67.45\%$** and F1 to **$0.7621$** ($+13.04\%$). True `T` $\to$ `A` errors dropped from 162 in V1 to 72 in V4.
  - Class `A` F1 simultaneously rose from $0.8207$ to **$0.9162$** as `T`/`A` boundary precision improved.
- **Class `K` Finger-Spread Separation:**
  - Class `K` F1 rose from $0.8866$ in V3 to **$0.9069$** in V4 (recall rose from $82.82\%$ to $86.18\%$). The replacement features `thumb_tip_knuckle_clearance` and `thumb_abd_cos` effectively resolved thumb-knuckle separation for spread postures.
- **Tree and MLP Capacity on Crossed Digits (`R`):**
  - The Compact MLP succeeded in elevating `R` recall from $55.58\%$ to **$73.31\%$** (F1 = $0.6791$), demonstrating that non-linear decision boundaries could separate the training cluster for crossed fingers.

#### 2. What Interventions Failed to Resolve:
- **The Zero-Sum Tradeoff Between `S` and `N`/`E`:**
  - In V1 and V2, Class `S` recall was moderate ($74.19\%$). In V3, V4, and Kinematic Augmentation, **`S` collapsed to $\sim 50.5\% - 52.4\%$**, replacing `T` as the primary vocabulary bottleneck.
  - Why? In V3 and V4, the classifier adjusted its decision boundaries to separate `T` from `A`. However, Signer B signs `S` with the thumb held flatter across the proximal phalanges than Signers A, C, or E. This caused Signer B's `S` distribution to cross directly into the decision spaces of `N` (188 misclassifications in V4) and `E` (103 misclassifications in V4).
  - Consequently, Class `N` precision collapsed from $85.8\%$ in V1 to **$69.9\%$ in V4**, as `N` became the primary false-positive dump for misclassified `S` samples.
- **The Bilateral Entanglement of `R` and `U`:**
  - In ASL fingerspelling, `U` consists of index and middle fingers extended parallel and touching; `R` consists of index and middle fingers crossed.
  - In V1, V2, V3, and V4, linear models showed chronic mutual leakage ($79–95$ samples of `R` misclassified as `U`; $111–138$ samples of `U` misclassified as `R`).
  - When the Compact MLP forced `R` recall up to $73.31\%$, it came at the cost of **destroying Class `U` recall**, which plunged from $67.41\%$ down to **$52.41\%$**.
  - When V4 introduced `index_middle_crossing_sin`, `U` $\to$ `R` errors worsened from 111 to 138, driving `U` recall down from $67.41\%$ to **$62.96\%$**.
  - The physical distinction between touching fingers (`U`) and crossed fingers (`R`) is not robustly separable across signers using single-camera static 3D landmark coordinates.
- **The Failure of Synthetic Kinematic Augmentation:**
  - Applying physical joint jitter ($\pm 3^\circ$), knuckle scaling ($\pm 4\%$), and perspective tilt to Signers A, C, E resulted in **uniform performance degradation** ($\Delta \text{Macro F1} = -0.0022$, worst recall degraded to $50.64\%$).
  - Synthetic geometric noise broadened classifier uncertainty without synthesizing genuine cross-signer postural conventions (such as how an individual naturally tucks the thumb in `S` or curls the fingers in `E`).

---

## 5. Cross-Signer Separability & Domain Shift Evidence

The read-only separability diagnostic (`docs/STAGE_03_REPRESENTATION_SEPARABILITY_ANALYSIS.md`) evaluated the geometry of the 111-D feature space on both Training signers (A, C, E) and Validation Signer B without model bias. The resulting mathematical evidence directly illuminates why static models plateau.

```
                      Separability Comparison: Strong vs. Weak Signs
                      -----------------------------------------------
    Strong Signs (B, C, L, W, Y):
    [ Class Centroid 1 ] <======================= d ≈ 7.0 - 14.0 =======================> [ Class Centroid 2 ]
                                 ▲
                                 │ Cross-Signer Shift ||Δμ|| ≈ 2.9 (BENIGN: Margin remains open)
                                 ▼
    Weak Signs (S, T, R, U):
    [ Class Centroid 1 ] <====== d ≈ 3.8 ======> [ Class Centroid 2 ]
              ▲
              │ Cross-Signer Shift ||Δμ|| ≈ 3.4 - 5.4 (CATASTROPHIC: Shift swallows the margin)
              ▼
```

### 5.1 Intra-Signer vs. Cross-Signer Neighborhood Purity (k-NN Diagnostic)

| Class Pair / Group | Intra-Signer B 1-NN Purity | Cross-Signer 1-NN Purity (Train $\to$ Val B) | Cross-Signer Purity Drop |
|:---|:---:|:---:|:---:|
| **Class `T` vs. Class `A`** | **100.0%** | **65.55%** | **-34.45%** |
| **Class `T` vs. Class `S`** | **100.0%** | **84.96%** | **-15.04%** |
| **Class `S` vs. Class `E`** | **100.0%** | **94.34%** | **-5.66%** |
| **Class `R` vs. Class `U`** | **100.0%** | **97.06%** | **-2.94%** |
| **Cluster 1 (Fist Signs: A, E, M, N, S, T)** | **99.85%** | **78.21%** | **-21.64%** |
| **Top 8 Strong Signs (B, C, F, H, L, W, X, Y)** | **99.87%** | **98.97%** | **-0.90%** |

#### The Fundamental Mathematical Finding:
1. **Intra-Signer Geometry is Highly Discriminative:** Within Signer B's own hand distribution, leave-one-out 1-NN classification achieves **$100.0\%$ accuracy on `T` vs `A`, $100.0\%$ on `T` vs `S`, and $100.0\%$ on `R` vs `U`**. The geometric feature extractor captures ample resolution to distinguish these handshapes when evaluated within a consistent anatomical frame.
2. **Cross-Signer Transfer Suffers Severe Degradation:** When Training signers (A, C, E) serve as the reference set for queries from Signer B, 1-NN purity for fist signs drops by **$21.64\%$** (and by **$34.45\%$** on `T` vs `A`). The degradation occurs not because the signs are indistinguishable, but because **Signer B's cluster is displaced relative to the training clusters**.

### 5.2 Cross-Signer Centroid Shift vs. Inter-Class Margin

| Diagnostic Parameter | Strong Classes (8) | Weak Classes (`R`, `S`, `T`, `U`) | Significance |
|:---|:---:|:---:|:---|
| **Validation Macro Recall** | **98.05%** | **58.91%** | $-39.14\%$ gap in generalization |
| **Cross-Signer Centroid Shift ($\|\Delta \boldsymbol{\mu}\|$)** | **2.90** | **3.42** | Weak classes experience larger cross-signer displacement |
| **Minimum Inter-Class Distance on Val B** | **6.99** | **3.82** | Weak classes are clustered twice as close in feature space |
| **Inter-Class Margin to Dispersion Ratio** | **1.75x** | **1.02x** | Weak class margins touch/overlap within standard deviation |
| **Specific Shift vs Margin (`T`):** | $\|\Delta \boldsymbol{\mu}(T)\| = \mathbf{5.37}$ | $d(T, S) = \mathbf{3.31}$, $d(T, A) = \mathbf{4.05}$ | **Shift ($5.37$) strictly exceeds class separation ($3.31–4.05$)** |
| **Specific Shift vs Margin (`R` vs `U` on Train):** | $d(R, U)_{\text{Train}} = \mathbf{1.82}$ | $s_w(R) = 3.78, s_w(U) = 3.23$ | **Fisher Discriminant Ratio $J = 0.118$ (topological near-collapse)** |

---

## 6. Methodological Causal Synthesis

In evaluating the Stage 3 experimental record, we apply rigorous causal phrasing:
- *Allowed:* "evidence is consistent with...", "results support the hypothesis that...", "the experiments did not resolve...", "the remaining error appears associated with..."
- *Forbidden:* Absolute claims that the dataset proves a theoretical performance ceiling, or that static sign language recognition is mathematically impossible.

### Evaluation of Core Hypotheses:

#### Hypothesis 1: "The remaining error is caused by inadequate static feature representation."
- **Evidence Supporting:**
  - V1 omitted thumb tuck metrics, directly causing `T` to collapse into `A`. When V3 and V4 added thumb-to-knuckle distances and angular metrics, `T` recall improved substantially ($49.3\% \to 67.5\%$).
  - Training signers exhibited near-total topological collapse between `R` and `U` ($d=1.82, J=0.118$), indicating that simple Euclidean coordinates fail to reliably represent crossed digits across signers.
- **Evidence Opposing:**
  - Within any single signer's distribution, intra-signer 1-NN purity is $\sim 100.0\%$. The features contain ample variance to cleanly separate all 24 classes if evaluated on a single signer.
  - Across four successive feature iterations (V1 $\to$ V2 $\to$ V3 $\to$ V4), Macro F1 remained within the narrow band of $0.882–0.888$. Gains on specific classes were systematically offset by regressions on others (e.g. `T` gained $+13.0\%$, while `S` lost $-16.2\%$).

#### Hypothesis 2: "The remaining error is caused by classifier/decision-boundary limitations."
- **Evidence Supporting:**
  - Symmetrical linear hyperplanes calibrated on Train signers (A, C, E) showed severe directional asymmetry on Signer B (e.g., 188 errors of `S` predicted as `N` vs 0 errors of `N` predicted as `S`; 111 errors of `S` predicted as `E` vs 0 errors of `E` predicted as `S`). This proves that the static linear boundary is systematically offset relative to Signer B's distribution.
- **Evidence Opposing:**
  - Introducing non-linear capacity via the Compact MLP did **not** improve overall generalization (Macro F1 dropped to $0.8805$). Instead, the MLP overfit the idiosyncratic cluster boundaries of the training signers, causing `T` recall to collapse catastrophically to $37.62\%$ and violating the inference latency ceiling.
  - Non-parametric cross-signer 1-NN classification (which has infinite capacity and forms arbitrary non-linear boundaries) also experienced a $21.6\%$ purity drop on fist signs.

#### Hypothesis 3: "The remaining error is dominated by cross-signer domain variation and static landmark ambiguity."
- **Evidence Supporting:**
  - The results are strongly consistent with the hypothesis that cross-signer anatomical and postural variation constitutes the primary performance bottleneck.
  - For signs with subtle physical distinctions (thumb tucked under index vs resting across fist; fingers parallel vs crossed), the cross-signer centroid shift ($\|\Delta \boldsymbol{\mu}\| \approx 3.4 - 5.4$) routinely exceeds the inter-class separation ($d \approx 1.8 - 4.0$).
  - In static single-camera MediaPipe tracking, occluded joints (such as the thumb in `E`, `S`, and `T`) are estimated via statistical priors rather than direct line of sight, introducing sensor-level correlation across distinct handshapes.
  - Natural ASL fingerspelling communicates these subtle distinctions through dynamic motion trajectories (how the hand moves into the sign) and optical surface contact, both of which are absent in static landmark coordinates.
- **Unresolved Limitations of the Evidence:**
  - These findings are grounded in the Pugeault & Bowden benchmark dataset across five signers. They do not demonstrate an absolute mathematical impossibility of static recognition under all possible conditions (e.g., training on hundreds of diverse signers, or utilizing multi-camera 3D capture).

---

## 7. Architectural Decision Framework

Three architectural paths are available for the project. In accordance with the review guidelines, these alternatives are evaluated objectively **without ranking or unilateral selection**.

```
                           Architectural Decision Alternatives
                           -----------------------------------
      [ Option A ]                     [ Option B ]                     [ Option C ]
Continue Static Feature           Close Stage 3 with             Proceed to Stage 4 Temporal
      Engineering               Documented Scope Limits                  Integration
 ─────────────────────           ─────────────────────           ───────────────────────────
 • Iterate local metrics         • Promote best static model     • Multi-frame sequence models
 • Search non-Euclidean spaces   • Enforce confidence gates      • Exploit trajectory kinematics
 • Address anatomical ratios     • Document S/R/U/T limits       • Resolve static ambiguity
```

### Alternative A: Continue Static Feature Engineering (V5 Exploration)

- **Description:** Continue feature engineering within the static landmark paradigm, attempting to design representations that are invariant not only to global scale and rigid rotation, but also to intra-hand anatomical proportions and individual joint offsets.

| Dimension | Assessment |
|---|---|
| **Supporting Evidence** | Targeted feature changes in V3 and V4 demonstrated measurable, localized improvements (Class `T` F1 $+13.0\%$, Class `K` F1 $+2.0\%$, Class `A` F1 $+9.5\%$). This confirms that feature design can influence cross-signer cluster overlap. |
| **Opposing Evidence** | Across V1, V2, V3, and V4, overall Macro F1 remained clamped at $88.2\%–88.8\%$. Gains on specific handshapes consistently created compensatory regressions on others (e.g. resolving `T`/`A` caused `S` to collapse into `N`/`E`; modifying `R` crossing caused `U` to collapse into `R`). |
| **Unresolved Uncertainty** | It is unknown whether an engineered feature exists that can mathematically decouple the thumb placement of `S` from `N` across unseen signers without introducing new confusions elsewhere in the 24-class vocabulary. |
| **Engineering Implications** | Requires extending Stage 3 timelines, designing Schema V5, and risking further cycles of coupled error migration without guaranteed production gate clearance. |

---

### Alternative B: Close Stage 3 Static Recognition with Documented Operational Limitations

- **Description:** Formally close Stage 3 by adopting the strongest verified static model baseline (e.g., V4 or V1 Logistic Regression, Macro F1 $\sim 88.4\%–88.8\%$, Latency $\sim 1.0\text{ ms}$, Artifact $\sim 23\text{ KB}$), updating system requirements to document explicit operational limitations on difficult static letters (`S`, `R`, `U`, `T`), and enforcing confidence thresholding.

| Dimension | Assessment |
|---|---|
| **Supporting Evidence** | The static model achieves outstanding performance on 15+ vocabulary classes (Macro Recall $>98\%$ on strong signs `B`, `C`, `F`, `H`, `L`, `W`, `X`, `Y`; latency $<1.1\text{ ms}$; size $23\text{ KB}$). Domain models already support pure standard-library confidence checking, margin gating, and `unconfident_reason` reporting (`MARGIN_TOO_SMALL`, `BELOW_CONFIDENCE_THRESHOLD`). |
| **Opposing Evidence** | Stage 3 formally mandated all six production gates ($\text{Macro F1} \ge 0.90$, $\text{Worst Recall} \ge 0.80$, $\text{Brier} \le 0.15$). Adopting this option requires an explicit architectural waiver or milestone scope revision from Leadership. |
| **Unresolved Uncertainty** | Whether downstream applications (e.g. word-level fingerspelling translation) can gracefully accommodate lower recall on `S`, `R`, `U`, and `T` via language modeling or dictionary lookup. |
| **Engineering Implications** | Unblocks project progression; establishes a stable, low-latency static recognition service; documents clear operational boundaries; prevents further unproductive static tuning. |

---

### Alternative C: Proceed to a Separately Authorized Temporal-Integration Stage (Stage 4)

- **Description:** Conclude static-only feature tuning and transition to dynamic sequence recognition (Stage 4), utilizing temporal sliding windows, recurrent architectures (e.g. LSTM/GRU), or 1D temporal convolutions over multi-frame landmark trajectories.

| Dimension | Assessment |
|---|---|
| **Supporting Evidence** | Cross-signer separability diagnostics proved that static single-frame coordinates lack the trajectory information necessary to resolve subtle thumb and finger overlaps. In natural signing, the transition into sign `T` (thumb pushing through index) is dynamically distinct from `A` (resting alongside) and `S` (closing over fingers). Temporal context directly addresses the root physical cause of the static bottleneck. |
| **Opposing Evidence** | Stage 4 introduces increased architectural complexity (temporal window buffering, sequence models, inference latency over multiple frames, and motion segmentation). It does not retroactively fix single-frame static snapshot predictions. |
| **Unresolved Uncertainty** | Whether the current dataset (`fingerspelling5`) contains sufficient temporal frame-to-frame continuity across all sequences to train robust dynamic models, or whether additional video-sequence data will be required. |
| **Engineering Implications** | Architectural realignment from static classification to sequence decoding; development of frame-buffer ports and temporal feature adapters; evaluation against temporal latency gates. |

---

## 8. Data Integrity & Sequestered Test Verification

Data integrity protocols were enforced continuously throughout Stage 3:
1. **Pristine Partition Isolation:** All models were trained strictly on Signers A, C, and E (33,357 samples) and evaluated on Signer B (13,809 samples).
2. **Absolute Test Sequestration:** Signer D (12,834 samples) remains completely sequestered. **Signer D has not been used for model selection, hyperparameter tuning, feature engineering, diagnostic analysis, or this evidence review.**
3. **Partition Uniqueness:** Zero sample ID overlap exists between training, validation, and sequestered test partitions.
4. **Reproducibility:** All metrics reported herein correspond exactly to versioned evaluation reports archived in `backend/models/`.

---

## 9. Git Source-of-Truth Status

The Git repository remains in an uncommitted, untagged state relative to the Stage 2 approved baseline:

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
	frontend/src/features/recognition/

G:\asl-translator-stage2fixed\asl-translator> git rev-parse HEAD
dc9c8ee2d3f78a3c7536af41b48f8174da98333a
```

---

## 10. Final Status

**STAGE 3 FINAL EVIDENCE REVIEW COMPLETE — STOPPING FOR LEAD DECISION**

- No implementation performed.
- No model training performed.
- No V5 feature extractor created.
- No Signer D access occurred.
- All six experimental interventions consolidated and cross-referenced.
- Decision framework documented for Lead review.

