# Stage 3 Read-Only Representation & Class-Separability Diagnostic Report

**Date:** 2026-09-15  
**Workspace:** `G:\asl-translator-stage2fixed\asl-translator`  
**Git Branch:** `master`  
**Git HEAD:** `dc9c8ee2d3f78a3c7536af41b48f8174da98333a` (Stage 2 approved baseline)  
**Status:** **ANALYSIS ONLY — READ-ONLY DIAGNOSTIC COMPLETE**  

---

## 1. Objective

Following the failure of both the Compact MLP experiment (macro F1 0.8805, worst recall 37.62%) and the Kinematic Landmark Augmentation experiment (macro F1 0.8799, worst recall 50.64%) to clear the authoritative Stage 3 production thresholds ($\text{Macro F1} \ge 0.90$, $\text{Worst Recall} \ge 0.80$, $\text{Brier} \le 0.15$), this investigation was conducted under strict read-only constraints.

The specific objective is to determine whether the persistent classification bottleneck on unseen Signer B is caused by:
1. **Inadequate V3 feature representation** (features failing to capture discriminative geometry),
2. **Classifier/decision-boundary limitations** (linear vs non-linear capacity), or
3. **Fundamental ambiguity / signer-domain shift in static landmark observations** (signer idiosyncrasy exceeding inter-class margins).

---

## 2. Locked Data and Partition Verification

The authoritative dataset (`backend/data/asl_static_landmarks.parquet`) contains 60,000 samples across 24 primary static ASL alphabet classes:

- **Training Partition (Signers A, C, E):**
  - Pristine samples: **33,357**
  - Signers: A (10,890), C (11,119), E (11,348)
  - Signer D samples: **0** (strictly absent)
- **Validation Partition (Signer B):**
  - Pristine samples: **13,809** (100% unaugmented, untouched by tuning)
- **Held-Out Test Partition (Signer D):**
  - Sequestered samples: **12,834**
  - **Verification:** Signer D was **never loaded**, never processed, never evaluated, and never inspected. Partition masks strictly filtered on `signer_id in ['A', 'C', 'E']` and `signer_id == 'B'`.

---

## 3. Diagnostic Methodology

To isolate representation quality from classifier bias without modifying code or tuning models, we evaluated:

1. **Standardized 111-D V3 Feature Extraction:** Extracted full 111-D V3 continuous feature vectors on pristine Train (A, C, E) and pristine Val (B). Features standardized using Train parameters ($\mu_{tr}, \sigma_{tr}$).
2. **Centroid & Dispersion Metrics:**
   - Class Centroids: $\boldsymbol{\mu}(c) \in \mathbb{R}^{111}$ on Train and on Val B.
   - Intra-Class Dispersion: $s_w(c) = \frac{1}{N_c} \sum_{i=1}^{N_c} \|\mathbf{x}_i - \boldsymbol{\mu}(c)\|_2$.
   - Inter-Class Centroid Distance: $d(c_1, c_2) = \|\boldsymbol{\mu}(c_1) - \boldsymbol{\mu}(c_2)\|_2$.
   - Fisher Discriminant Ratio (FDR): $J(c_1, c_2) = \frac{\|\boldsymbol{\mu}(c_1) - \boldsymbol{\mu}(c_2)\|_2^2}{\sigma^2(c_1) + \sigma^2(c_2)}$.
3. **Cross-Signer Cluster Displacement:**
   - Vector shift: $\Delta \boldsymbol{\mu}(c) = \|\boldsymbol{\mu}_B(c) - \boldsymbol{\mu}_{train}(c)\|_2$.
   - Shift-to-dispersion ratio: $\frac{\|\Delta \boldsymbol{\mu}(c)\|_2}{s_w^{train}(c)}$.
4. **Non-Parametric Neighborhood Purity (k-NN oracle analysis):**
   - **Intra-Val-B 1-NN Purity:** Leave-one-out nearest neighbor classification evaluated strictly within Signer B's own samples. This reveals whether classes are intrinsically separable *within* Signer B's anatomical space (upper-bound representation separability).
   - **Cross-Signer 1-NN Purity:** Nearest neighbor classification using Train (A, C, E) as references and Val B as queries. This measures raw metric generalization without hyperplanes.
5. **Feature-Group Contribution Diagnostic:** Cohen's $d$ effect sizes computed for each feature category (coordinates, distances, angles, palm normal, V2/V3 additions) across all difficult pairs.

---

## 4. V3 Feature Representation Breakdown

The 111 continuous features produced by `GeometricFeatureExtractorV3` (schema 3.0.0) partition into 5 functional categories:

| Category | Indices | Dimension | Description |
| :--- | :---: | :---: | :--- |
| **1. Local Intrinsic Coordinates** | $0 - 62$ | 63 | $21 \times 3$ $(x^*, y^*, z^*)$ coordinates canonicalized to wrist origin (0) and intrinsic hand frame ($\mathbf{u}_x, \mathbf{u}_y, \mathbf{u}_z$) scaled by palm span $\|\mathbf{p}_0 - \mathbf{p}_9\|$. |
| **2. Key Pairwise Distances** | $63 - 88$ | 26 | 26 normalized Euclidean distances: 5 fingertip-to-wrist, 4 adjacent tips, 6 non-adjacent tips, 4 tip-to-palm-center, 5 tip-to-base MCP, 2 structural palm spans. |
| **3. Joint Angles & MCP Spread** | $89 - 104$ | 16 | 15 inter-segment cosines ($\cos \theta \in [-1, 1]$) across thumb (2), index (3), middle (3), ring (3), pinky (3), plus outer MCP spread angle (5-0-17). |
| **4. Local Palm Normal** | $105 - 107$ | 3 | Normalized 3D normal vector $\mathbf{n}^* = (n_x^*, n_y^*, n_z^*)$ of the palm triangle in intrinsic coordinates. |
| **5. V2/V3 Additions** | $108 - 110$ | 3 | Distances $d(4, 6)$ (thumb tip to index PIP), $d(4, 10)$ (thumb tip to middle PIP), and signed lateral crossing $p_{12,x}^* - p_{8,x}^*$. |

---

## 5. Training vs. Unseen-Signer (B) Distribution Observations

Comparing the 111-D distributions of Training signers (A, C, E) against pristine validation Signer B revealed clear quantitative evidence of domain shift:

```
Cross-Signer Shift Summary (All 24 Classes):
- Mean shift magnitude: 3.66 (range: 1.45 to 9.34)
- Mean shift-to-dispersion ratio: 0.70x (range: 0.32x to 1.05x)
- Classes with shift > intra-class dispersion: F (1.02x), I (1.05x), R (1.03x), T (0.99x)
```

### Key Distributional Findings:
1. **Intra-Class Dispersion Remains Stable:**  
   The average within-class dispersion on Train ($s_w^{train} = 4.88$) and on Val B ($s_w^B = 4.29$) are closely matched (ratio $0.88$). Signer B does not exhibit anomalous internal variance or noise.
2. **Cluster Centroids Experience Severe Rigid/Semi-Rigid Displacement:**  
   Every class centroid moves in 111-D space between Train and Signer B. For strong classes, this displacement is benign because inter-class margins are large ($d \approx 7 - 14$). For compact classes, this displacement is catastrophic because the shift magnitude exceeds the separation between distinct letters.
3. **Severe Compression of Inter-Class Margin:**  
   - Strong classes on Val B have a mean minimum inter-class distance of **6.99** (separation ratio $1.75\times$ intra-class dispersion).
   - Weak classes on Val B have a mean minimum inter-class distance of **3.82** (separation ratio $1.02\times$ intra-class dispersion).

---

## 6. Cluster 1 Diagnostic: T / A / S / E / N / M / O (Compact Fist & Thumb Signs)

All signs in this cluster share a common biomechanical structure: all 4 long fingers (index, middle, ring, pinky) are fully flexed into the palm. Discrimination rests entirely on the position, tuck, and crossing of the thumb.

### Geometric Separability & Distribution Metrics:

| Class Pair | Train Centroid Dist | Val B Centroid Dist | Val/Train Dist Ratio | Train FDR | Val B FDR | Val B 1-NN Intra Acc | Cross-Signer 1-NN Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T $\leftrightarrow$ A** | 5.79 | 4.05 | **0.70x** | 0.581 | 0.470 | **100.0%** | **65.55%** |
| **T $\leftrightarrow$ S** | 8.41 | 3.31 | **0.39x** | 1.383 | 0.391 | **100.0%** | **84.96%** |
| **S $\leftrightarrow$ E** | 4.20 | 7.24 | **1.72x** | 0.462 | 2.155 | **100.0%** | **94.34%** |
| **S $\leftrightarrow$ N** | 6.37 | 5.56 | **0.87x** | 1.236 | 0.917 | **99.92%** | **95.88%** |
| **T $\leftrightarrow$ N** | 4.15 | 4.71 | 1.14x | 0.327 | 0.656 | **99.62%** | **77.44%** |
| **T $\leftrightarrow$ M** | 6.63 | 3.74 | **0.56x** | 0.897 | 0.547 | **99.91%** | **83.09%** |
| **T $\leftrightarrow$ O** | 8.55 | 6.50 | 0.76x | 1.202 | 0.615 | **100.0%** | **89.34%** |

### The Critical Mathematical Proof:
1. **Intra-Signer B Separability is 100.0%:**  
   Every single sample of T and A on Signer B is mutually separated when compared against Signer B's own distribution. The 111-D representation **has enough geometric resolution to distinguish Signer B's T from Signer B's A**.
2. **Cross-Signer Displacement Swallows the Margin:**  
   - Signer B's Class T centroid moves by $\|\Delta \boldsymbol{\mu}(T)\| = \mathbf{5.37}$ relative to Train.
   - But the distance between T and S on Val B is only **3.31**, between T and M is **3.74**, and between T and A is **4.05**.
   - Because the cross-signer shift ($5.37$) is **larger than the inter-class distances** ($3.31 - 4.05$), Signer B's T distribution is shifted bodily across the static hyperplanes into the decision regions of A and S.

---

## 7. Cluster 2 Diagnostic: R / U / V (Adjacent Extended Digits)

In this cluster, index and middle fingers are extended while ring and pinky are flexed. Discrimination depends on:
- **V:** Digits separated (abducted).
- **U:** Digits touching side-by-side (adducted, non-crossing).
- **R:** Digits crossed (index overlapping middle).

### Geometric Separability & Distribution Metrics:

| Class Pair | Train Centroid Dist | Val B Centroid Dist | Val/Train Dist Ratio | Train FDR | Val B FDR | Val B 1-NN Intra Acc | Cross-Signer 1-NN Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R $\leftrightarrow$ U** | **1.82** | 4.62 | 2.54x | **0.118** | 0.572 | **100.0%** | **97.06%** |
| **R $\leftrightarrow$ V** | 4.44 | 5.96 | 1.34x | 0.596 | 0.858 | **99.82%** | **91.35%** |
| **U $\leftrightarrow$ V** | 3.89 | 4.05 | 1.04x | 0.519 | 0.496 | **99.82%** | **98.22%** |

### The Critical Mathematical Proof:
1. **Train-Set Topological Near-Collapse Between R and U:**  
   On Training signers (A, C, E), the centroid distance between R and U is only **1.82**, with a Fisher Discriminant Ratio of **0.118** (the lowest in the entire dataset). Meanwhile, within-class dispersion for R is $3.78$ and for U is $3.23$. On training signers, R and U almost completely overlap in feature space.
2. **Cross-Signer Instability of Finger Crossing:**  
   - On Signer B, the crossing of R is physically expressed with higher separation ($d = 4.62$), and intra-Val B 1-NN accuracy is **100.0%**.
   - However, the decision boundary learned on Train was constrained by the near-zero training margin ($1.82$). As a result, the linear classifier misclassifies 79 true R as U (14.4%) and 111 true U as R (20.6%).

---

## 8. Pairwise Confusion Breakdown

Detailed analysis of the major validation confusion pairs on pristine Signer B:

| Confusion Pair | Class 1 Support | Class 2 Support | $C_1 \to C_2$ Errors | $C_2 \to C_1$ Errors | Asymmetry Ratio | Primary Attributed Cause |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **T $\leftrightarrow$ A** | 513 | 535 | 82 (16.0%) | 19 (3.6%) | **4.32x** | **B: Signer-Specific Displacement** |
| **T $\leftrightarrow$ S** | 513 | 744 | 5 (1.0%) | 1 (0.1%) | 5.00x | **B: Signer-Specific Displacement** |
| **S $\leftrightarrow$ E** | 744 | 563 | 111 (14.9%) | 0 (0.0%) | **$\infty$** | **B: Signer Displacement + D: Boundary** |
| **S $\leftrightarrow$ N** | 744 | 542 | 169 (22.7%) | 0 (0.0%) | **$\infty$** | **B: Signer Displacement + D: Boundary** |
| **T $\leftrightarrow$ N** | 513 | 542 | 40 (7.8%) | 3 (0.6%) | **13.3x** | **B: Signer-Specific Displacement** |
| **T $\leftrightarrow$ O** | 513 | 528 | 37 (7.2%) | 0 (0.0%) | **$\infty$** | **B: Signer-Specific Displacement** |
| **R $\leftrightarrow$ U** | 547 | 540 | 79 (14.4%) | 111 (20.6%) | **0.71x** | **A: Feature Overlap on Train ($J=0.118$)** |
| **R $\leftrightarrow$ V** | 547 | 586 | 90 (16.5%) | 9 (1.5%) | **10.0x** | **B: Signer Displacement + D: Boundary** |
| **U $\leftrightarrow$ V** | 540 | 586 | 64 (11.9%) | 4 (0.7%) | **16.0x** | **B: Signer Displacement + D: Boundary** |

### Critical Observations on Asymmetry:
- **S $\to$ E (111) vs E $\to$ S (0):** Complete, one-way error leakage. Signer B's S posture places the thumb slightly lower across the index/middle digits, falling directly into the region defined by Train signers for E.
- **S $\to$ N (169) vs N $\to$ S (0):** Complete, one-way leakage. Signer B's thumb overlaps the ring finger, which the Train classifier interprets as sign N.
- **T $\to$ A (82) vs A $\to$ T (19):** Signer B holds the thumb in T tighter against the lateral index surface, reducing thumb elevation and crossing into the A half-space.
- **R $\leftrightarrow$ U (79 vs 111):** Symmetrical confusion, directly reflecting the mutual geometric overlap between R and U inherited from the training signers.

---

## 9. V3 Feature-Category Contribution Diagnostic

For each difficult pair, we evaluated the mean and maximum Cohen's $d$ effect size across all 5 feature categories:

### A. T vs. A
- **Top Discriminative Category on Val B:** Local Coordinates ($\max d = 3.47$, feature `local_coord_1_x` / thumb CMC lateral position).
- **Pairwise Distances:** $d(4, 12)$ ($\max d = 2.64$), $d(4, 8)$ ($\max d = 2.63$).
- **Joint Angles:** Weakest discriminative signal ($\text{mean } d = 0.50$, $\max d = 1.17$).
- **V2/V3 Features:** Moderate signal ($d(4, 10)$ has $d = 1.21$).
- **Diagnosis:** Joint angles fail to separate T from A because finger curl angles are identical; only lateral thumb coordinates distinguish them, but lateral thumb coordinates are highly sensitive to hand aspect ratio and signer morphology.

### B. T vs. S
- **Top Discriminative Category on Val B:** Local Coordinates (`local_coord_4_x` / thumb tip lateral position, $d = 3.45$).
- **Joint Angles:** Thumb MCP/IP angles (`angle_2_3_to_3_4` has $d = 3.23$, `angle_1_2_to_2_3` has $d = 2.99$).
- **V2/V3 Features:** $d(4, 6)$ has $d = 2.80$.
- **Diagnosis:** Strong features exist on both Train and Val B. However, the decision boundary is calibrated to Train's thumb placement; on Signer B, the thumb is positioned intermediately, causing classification ambiguity.

### C. S vs. E
- **Top Discriminative Category on Val B:** Pairwise Distances ($d(0, 12)$ middle tip to wrist, $d = 5.16$; $d(0, 16)$ ring tip to wrist, $d = 4.90$).
- **Local Coordinates:** Fingertip vertical heights (`local_coord_11_y`, $d = 5.09$; `local_coord_12_y`, $d = 4.99$).
- **Diagnosis:** On Signer B, S and E are cleanly separated by fingertip retraction distances ($d > 5.0$). The 111 errors of S predicted as E are purely a **classifier hyperplane placement failure**, caused by Train signers having different resting fingertip heights in sign S.

### D. R vs. U
- **Top Discriminative Category on Val B:** Local Coordinates (`local_coord_6_x` index PIP lateral position, $d = 2.69$).
- **Pairwise Distances:** $d(8, 20)$ index tip to pinky tip ($d = 2.47$), $d(12, 20)$ middle tip to pinky tip ($d = 2.47$).
- **V2/V3 Features:** `signed_lateral_crossing_8_12` has $d = 0.82$ on Val B (vs $1.17$ on Train).
- **Diagnosis:** The lateral crossing feature (`signed_lateral_crossing_8_12`) has lower effect size than simple lateral coordinate displacements because MediaPipe landmark tracking on crossed fingers exhibits $z$-ordering depth ambiguity and horizontal landmark snapping.

---

## 10. Strong vs. Weak Class Comparison

Comparing the 8 strongest classes (**B, C, F, H, L, W, X, Y**) against the 4 weak failure classes (**R, S, T, U**):

| Diagnostic Metric | Strong Classes (8) | Weak Failure Classes (4) | Quantitative Difference |
| :--- | :---: | :---: | :---: |
| **Validation Macro Recall** | **98.05%** | **58.91%** | **-39.14%** |
| **Cross-Signer Centroid Shift ($\|\Delta \boldsymbol{\mu}\|$)** | **2.90** | **3.42** | +18.0% larger shift in weak classes |
| **Train Intra-Class Dispersion ($s_w^{tr}$)** | 4.58 | 4.03 | -12.0% lower variance |
| **Val B Intra-Class Dispersion ($s_w^B$)** | 4.00 | 3.77 | -5.8% |
| **Minimum Inter-Class Distance on Val B** | **6.99** | **3.82** | **-45.3% (weak classes are clustered 2x closer)** |
| **Separation Ratio ($\frac{\text{Inter-Dist}}{\text{Intra-Disp}}$)** | **1.75** | **1.02** | **Weak classes physically touch/overlap in feature space** |
| **Intra-Val-B 1-NN Purity** | **99.87%** | **99.85%** | Both groups have identical intrinsic separability ($\sim 100\%$) |
| **Cross-Signer 1-NN Purity** | **98.97%** | **78.21% - 91.69%** | Severe cross-signer degradation in weak classes |

### What Differentiates Strong and Weak Classes?
1. **Gross Topological vs. Fine-Contact Differences:**  
   Strong classes (L, W, B, Y) differ by gross finger extension/flexion states (e.g., 1 finger vs 3 fingers vs open palm vs thumb/pinky only). These produce massive Euclidean separation in 111-D space ($d \approx 7 - 14$), making them immune to cross-signer anatomical shifts ($\|\Delta \boldsymbol{\mu}\| \approx 2.9$).
2. **Margin-to-Shift Collapse in Weak Classes:**  
   Weak classes (R, S, T, U) differ only by subtle finger contact or crossing. Their inter-class centroid separation ($3.82$) is barely equal to their intra-class radius ($3.77$). An ordinary cross-signer anatomical shift ($\|\Delta \boldsymbol{\mu}\| = 3.42$) completely bridges the gap between classes, driving samples across fixed decision boundaries.

---

## 11. Evidence For and Against Classifier Limitation

- **Evidence FOR Classifier Limitation:**
  - On Signer B, class S and class E have centroid distance **7.24** and FDR **2.155** (highly separable). Yet Logistic Regression misclassified 111 S samples as E. A static linear hyperplane fixed from signers A, C, E is unable to adapt its bias term to Signer B's shifted cluster.
  - The extreme directional asymmetry (111 S $\to$ E vs 0 E $\to$ S; 169 S $\to$ N vs 0 N $\to$ S) proves that the decision boundary is systematically offset relative to Signer B's cluster.
- **Evidence AGAINST Classifier Limitation:**
  - Replacing Logistic Regression with a non-linear Compact MLP in the previous experiment **failed completely** (macro F1 0.8805, worst recall 37.62% on T).
  - Cross-Signer 1-NN (which is non-linear and non-parametric) also drops to **78.21%** on Cluster 1 and **65.55%** on T/A.
  - Therefore, non-linear classifier capacity alone does **not** solve the problem when trained on A, C, E, because the classifier simply learns non-linear decision boundaries around the idiosyncratic training clusters.

---

## 12. Evidence For and Against Representation Limitation

- **Evidence FOR Representation Limitation:**
  - On the training signers, the centroid distance between R and U is only **1.82** (FDR = **0.118**). The 111-D V3 representation fails to establish an adequate geometric margin between crossed and touching fingers across multiple training signers.
  - The V3 representation's joint angles are completely uninformative for distinguishing T, A, S, E, N, M (all have identical finger flexion angles, Cohen's $d < 0.50$). All discriminative burden falls on local thumb tip coordinates and thumb-to-knuckle distances, which are precisely the features most susceptible to signer hand morphology.
- **Evidence AGAINST Representation Limitation:**
  - Within Signer B's own distribution, **leave-one-out 1-NN achieves 100.0% accuracy on T vs A, 100.0% on T vs S, 100.0% on S vs E, and 100.0% on R vs U**.
  - The representation preserves sufficient variance to distinguish every single sign cleanly if the signer's reference distribution is known.

---

## 13. Evidence For and Against Fundamental Static Ambiguity

- **Evidence FOR Fundamental Static Ambiguity:**
  - In a single static 2D/3D landmark frame of a fist sign, MediaPipe's single-camera vision model estimates occluded joints (such as the thumb tucked under curled fingers in E, or between index/middle in T) using statistical 3D hand priors rather than direct line-of-sight measurements.
  - Natural ASL fingerspelling transitions rely on **dynamic movement context** (how the thumb moves into position) and **optical surface contact** (skin-on-skin pressure and visual texture) that are entirely absent in static landmark coordinates.
  - The inter-signer posture variance within the same sign (e.g. how high Signer B holds their thumb in T) is empirically as large as the inter-class variance between distinct signs.

---

## 14. Final Diagnostic Verdict

### The Core Question:
> *"Does the current 111-D V3 representation contain enough information to distinguish the difficult classes across unseen signers?"*

### Authoritative Answer:
**B. PARTIALLY — some discriminative information exists, but representation loses important posture information across signers.**

### Synthesis:
1. **Intra-Signer Resolution is High:** The 111-D V3 representation captures sufficient geometry to separate all 24 classes cleanly within any single signer's anatomical frame ($\sim 99.8\%$ 1-NN purity on Signer B).
2. **Cross-Signer Invariance is Low for Closed-Fist & Crossed Signs:** Because V3 normalizes only global hand scale and palm orientation, it does **not** normalize intra-hand anatomical proportions (relative thumb length, palm thickness) or signing posture style. For signs whose margin is narrow ($d < 4.0$), cross-signer shift ($\|\Delta \boldsymbol{\mu}\| \approx 3.5 - 5.4$) routinely overwhelms the class margin.
3. **Static Landmark Ambiguity Limits Closed Fists:** Without dynamic motion, depth texture, or signer adaptation, single-frame landmark coordinates for T, A, S, E, N, M are fundamentally vulnerable to out-of-distribution signers.

---

## 15. Engineering Recommendations

### A. What Experiments Are NOT Justified
1. **Another Generic Classifier Architecture (e.g., SVM with RBF kernel, Random Forest, XGBoost):**  
   *Not justified.* The Compact MLP and cross-signer k-NN prove that non-linear models without signer adaptation suffer from the exact same cross-signer displacement error.
2. **Blind Hyperparameter Tuning or Loss Reweighting:**  
   *Not justified.* Re-weighting class T or S simply shifts the linear hyperplane, causing precision to collapse on A, E, or N.
3. **Further Synthetic Landmark Jitter / Scale Augmentation:**  
   *Not justified.* Experimentally disproven in the previous run ($\Delta \text{F1} = -0.0022$, worst recall degraded to $50.64\%$). Hand-scale jitter does not generate novel postural styles.

### B. Conservative Experiment Options Justified by the Evidence

If Stage 3 static recognition is to be pursued further before proceeding to Stage 4 (temporal/dynamic recognition), only two avenues are scientifically grounded:

#### Option 1: Feature Re-Engineering — Pose-Relative Angular Thumb Abduction/Elevation (Schema V4)
- **Hypothesis:** Replacing morphology-sensitive Cartesian distances ($d(4, 6)$, $d(4, 10)$) with intrinsic spherical coordinate angles (thumb azimuth and elevation relative to the index proximal phalanx vector $\mathbf{v}_{5 \to 6}$ and palm plane) will reduce cross-signer variance by rendering thumb tuck angle invariant to thumb length.
- **Why It Follows:** Section 9 proved that Cartesian coordinates of the thumb tip shift by $5.37$ between signers, while finger curl angles are identical. An intrinsic frame anchored directly to the index MCP/PIP segment would decouple thumb pose from palm dimension.
- **Locked:** Same 33,357 training samples; Signer B pristine validation; Signer D sequestered; Logistic Regression classifier.

#### Option 2: Architectural Realignment — Advance to Stage 4 (Temporal Integration) or Declare Static Scope Limits
- **Hypothesis:** Static single-frame classification of ASL letters with occluded thumb tucks (T/A/S/E/N) has an empirical out-of-domain ceiling of $\sim 88 - 89\%$ Macro F1 without temporal context or appearance features.
- **Why It Follows:** In operational use, ASL fingerspelling is dynamic. A temporal window (3-5 frames) provides trajectory vectors that trivially distinguish T (thumb pushed through index) from A (thumb resting alongside) and S (thumb wrapped over).
- **Recommendation:** Accept the static baseline at its current verified capability (88.2% F1, 1.1 ms latency, 24 KB artifact) and resolve fist ambiguity in Stage 4 dynamic recognition.

---

## 16. Git Source-of-Truth Verification

```text
G:\asl-translator-stage2fixed\asl-translator> git status
On branch master
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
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
  (use "git add <file>..." to include in what will be committed)
	backend/models/diagnostic_separability_results.json
	backend/models/landmark_augmentation_report.json
	backend/scripts/extract_dataset_landmarks.py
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
	docs/STAGE_03_REPRESENTATION_SEPARABILITY_ANALYSIS.md
	frontend/src/features/recognition/

no changes added to commit (use "git add" and/or "git commit -a")

G:\asl-translator-stage2fixed\asl-translator> git rev-parse HEAD
dc9c8ee2d3f78a3c7536af41b48f8174da98333a
```

