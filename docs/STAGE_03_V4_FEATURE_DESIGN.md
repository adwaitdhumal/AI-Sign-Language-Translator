# Stage 3 V4 Feature Representation Design

## Mathematical and Architectural Specification

### Metadata

- **Date:** 2026-09-15
- **Author:** Implementation Engineer (AI Sign Language Translator)
- **Reviewer:** Senior Architecture / ML / QA Lead
- **Target Schema Version:** 4.0.0
- **Target Feature Dimensionality:** 111 dimensions
- **Status:** SPECIFICATION COMPLETE — STOPPING FOR LEAD REVIEW

---

## 1. Context and Motivation

The Stage 3 evaluation focuses on isolated American Sign Language (ASL) fingerspelling recognition across 24 static alphabet classes (excluding dynamic classes J and Z). In prior development iterations, three controlled Stage 3 experiments were conducted on the validated dataset using identical training splits (Signers A, C, E) and validation split (Signer B):

1. **Baseline V3 Logistic Regression:**
   - Macro F1: 0.8821
   - Worst-Class Recall: 52.42% (Class S)
   - Brier Score: 0.1735
   - Production Gate: FAILED (Worst-class recall < 0.8000, Macro F1 < 0.9000, Brier > 0.1500)

2. **Compact Multi-Layer Perceptron (MLP):**
   - Macro F1: 0.8805
   - Worst-Class Recall: 37.62% (Class T)
   - Brier Score: 0.1833
   - Production Gate: FAILED (Worst-class recall degraded; model capacity increase did not resolve cross-signer error)

3. **Kinematic Landmark Augmentation:**
   - Macro F1: 0.8799
   - Worst-Class Recall: 50.64% (Class R)
   - Brier Score: 0.1798
   - Production Gate: FAILED (Synthetic landmark scaling/jitter did not generalize across anatomical domain shifts)

Subsequent representation and class-separability diagnostics revealed critical geometric insights:
- **Intra-Signer Purity:** Within unseen validation Signer B, topological cluster purity is 99.72%. For key confusions (T/A, T/S, S/E, R/U), intra-signer separation purity reaches 100.0%.
- **Cross-Signer Centroid Shifts:** Cross-signer centroid displacement between signers often equals or exceeds the margin between adjacent letter classes. Specifically:
  - Class T cross-signer centroid shift between Signer A/C/E and Signer B is approximately 5.37 Euclidean units in normalized feature space.
  - The inter-class distance from Class T to Class S is approximately 3.31 units.
  - The inter-class distance from Class T to Class A is approximately 4.05 units.
- **Morphological Sensitivity vs. Scale Invariance:** The existing V2/V3 pairwise Euclidean distances are normalized by palm scale ($s = ||p_9 - p_0||$) and are therefore strictly invariant to uniform global scale. However, human hands exhibit substantial variation in relative morphological proportions (e.g., individual distal-to-proximal phalanx ratios, thumb metacarpal lengths relative to palm length). Pairwise Euclidean metrics across non-rigidly coupled finger joints register these biometric differences as postural shifts.
- **V4 Objective:** The objective of the V4 representation is to replace selected morphology-sensitive pairwise distance features with intrinsic angular and topological relationships that isolate postural finger configuration from individual hand morphology, while strictly preserving the 111-dimensional schema.

---

## 2. V3 Coordinate Frame

The V4 feature representation directly preserves the established V3 intrinsic hand-coordinate frame. Let the raw 21 MediaPipe hand landmarks in $\mathbb{R}^3$ be denoted $p_0, p_1, \dots, p_{20}$.

### 2.1 Intrinsic Coordinate Basis Construction

1. **Origin Translation:**
   The wrist landmark $p_0$ is chosen as the coordinate origin:
   $$p'_i = p_i - p_0 \quad \text{for } i = 0, \dots, 20$$

2. **Longitudinal Axis ($u_y$):**
   The primary palm axis connects the wrist ($p_0$) to the middle-finger metacarpophalangeal (MCP) joint ($p_9$):
   $$s = ||p_9 - p_0||$$
   $$u_y = \frac{p_9 - p_0}{s}$$
   where $s > 0$ defines the intrinsic palm scale.

3. **Palm Normal ($n_{\text{palm}}$):**
   An initial unconstrained palm normal is computed from the directed cross product of the index MCP ray ($p_5 - p_0$) and pinky MCP ray ($p_{17} - p_0$):
   $$n_{\text{palm}} = \frac{(p_5 - p_0) \times (p_{17} - p_0)}{||(p_5 - p_0) \times (p_{17} - p_0)||} = \frac{p'_5 \times p'_{17}}{||p'_5 \times p'_{17}||}$$

4. **Orthogonalized Normal Axis ($u_z$):**
   Gram-Schmidt orthogonalization removes the projection of $n_{\text{palm}}$ along $u_y$:
   $$v_z = n_{\text{palm}} - (n_{\text{palm}} \cdot u_y) u_y$$
   $$u_z = \frac{v_z}{||v_z||}$$
   By construction, $u_z \cdot u_y = 0$ and $||u_z|| = 1$.

5. **Transverse Axis ($u_x$):**
   The transverse axis is completed via the right-handed cross product:
   $$u_x = u_y \times u_z$$

6. **Radial Orientation Rule (Handedness Canonicalization):**
   To ensure consistent radial-to-ulnar orientation across both left and right hands, the direction of $u_x$ is aligned toward the index MCP ($p_5$) relative to the pinky MCP ($p_{17}$):
   $$\text{if } u_x \cdot (p_5 - p_{17}) < 0:$$
   $$u_x \leftarrow -u_x$$
   $$u_z \leftarrow -u_z$$
   This inversion preserves the right-handed orthonormal property:
   $$u_x \times u_y = (-u_x) \times u_y = -(u_x \times u_y) = -(-u_z) = u_z$$
   $$\det([u_x \quad u_y \quad u_z]) = +1$$

7. **Canonical Rotation Matrix and Normalized Coordinates:**
   The rotation matrix $R \in \mathrm{SO}(3)$ mapping world vectors to canonical hand space is:
   $$R = \begin{bmatrix} u_x^T \\ u_y^T \\ u_z^T \end{bmatrix}$$
   The canonical scale-normalized intrinsic landmarks $p_i^* \in \mathbb{R}^3$ are given by:
   $$p_i^* = \frac{1}{s} R (p_i - p_0) \quad \text{for } i = 0, \dots, 20$$
   By construction, $p_0^* = (0, 0, 0)^T$ and $p_9^* = (0, 1, 0)^T$. The rotation matrix $R$ remains right-handed with determinant $+1$.

---

## 3. Palm-Normal Retention Decision

In the V3 feature vector, features 104–106 represent the components of the normalized palm vector $n_{\text{palm}}$ expressed in the canonical intrinsic frame:
$$\mathbf{n}_{\text{local}} = R\, n_{\text{palm}} = \begin{bmatrix} u_x \cdot n_{\text{palm}} \\ u_y \cdot n_{\text{palm}} \\ u_z \cdot n_{\text{palm}} \end{bmatrix} = \begin{bmatrix} n_{\text{local},x} \\ n_{\text{local},y} \\ n_{\text{local},z} \end{bmatrix} = \begin{bmatrix} \text{Feature 104} \\ \text{Feature 105} \\ \text{Feature 106} \end{bmatrix}$$

### 3.1 Mathematical Analysis of Components

1. **Component 104 ($n_{\text{local},x} = u_x \cdot n_{\text{palm}}$):**
   By definition of the Gram-Schmidt basis, $u_x = u_y \times u_z = u_y \times \frac{v_z}{||v_z||}$. Since $v_z = n_{\text{palm}} - (n_{\text{palm}} \cdot u_y)u_y$, the vector $u_x$ is perpendicular to both $u_y$ and $n_{\text{palm}}$. Consequently:
   $$u_x \cdot n_{\text{palm}} \equiv 0$$
   Feature 104 is mathematically constant zero under this coordinate construction.

2. **Components 105 and 106 ($n_{\text{local},y}$ and $n_{\text{local},z}$):**
   Component 105 represents $u_y \cdot n_{\text{palm}}$, the longitudinal projection of the palm normal. Component 106 represents $u_z \cdot n_{\text{palm}}$, the out-of-plane projection. In the empirical static dataset:
   - Feature 105 exhibits observed dataset variance ($\sigma \approx 0.0056$, non-zero range).
   - Feature 106 exhibits observed dataset variance ($\sigma \approx 0.00016$, non-zero range).

### 3.2 Retention Rule and Architectural Verdict

Under the project's architectural guidelines:
- If a feature is not provably constant across all valid inputs, it must be retained to avoid inadvertent loss of representation.
- Non-zero variance must be reported as observed dataset variance without asserting causal physiological explanations.

Therefore, **Features 104, 105, and 106 are retained in the V4 feature set**. They remain preserved in their exact V3 positions.

---

## 4. Exact V4 Feature Set

The V4 feature vector maintains an exact dimensionality of **111 dimensions**, structured into five groups:

| Group | Dimension Range | Count | Description | Disposition |
| :--- | :--- | :--- | :--- | :--- |
| **Group 1** | Features 0–62 | 63 | Local intrinsic scale-normalized coordinates ($p_i^* \in \mathbb{R}^3$ for $i=0,\dots,20$) | Retained from V3 |
| **Group 2** | Features 63–88 | 26 | Normalized pairwise inter-joint Euclidean distances | Retained from V3 |
| **Group 3** | Features 89–103 | 15 | 14 skeletal joint-angle cosines + 1 index-to-pinky MCP spread cosine | Retained from V3 |
| **Group 4** | Features 104–106 | 3 | Local canonical palm-normal vector components ($n_{\text{local},x}, n_{\text{local},y}, n_{\text{local},z}$) | Retained from V3 |
| **Group 5** | Features 107–110 | 4 | Targeted intrinsic angular and topological replacement features | V4 Replacements |
| **Total** | **Features 0–110** | **111** | **Authoritative Stage 3 V4 Feature Representation** | **111 Dimensions** |

---

## 5. Mathematical Specification of Features 107–110

Group 5 consists of exactly four targeted replacements designed to resolve specific pairwise morphology sensitivities identified in the diagnostic review.

### 5.1 Replacement Mapping

| Feature Index | V3 Feature Name (Replaced) | V4 Feature Name (Authoritative) | Target Discrimination Task |
| :---: | :--- | :--- | :--- |
| **107** | `dist_4_6` | `thumb_distal_index_prox_cos` | T vs. A vs. S thumb-index angular posture |
| **108** | `dist_4_5` | `thumb_tip_knuckle_clearance` | T vs. E thumb anterior/posterior tucking |
| **109** | `dist_4_10` | `thumb_abd_cos` | A vs. S thumb lateral abduction/adduction |
| **110** | `signed_lateral_crossing_8_12` | `index_middle_crossing_sin` | R vs. U vs. V index/middle crossing state |

### 5.2 Feature 107: `thumb_distal_index_prox_cos`

- **Replaces:** `dist_4_6` (Feature 107 in V3)
- **Input Landmarks:** $p_3$ (Thumb IP), $p_4$ (Thumb Tip), $p_5$ (Index MCP), $p_6$ (Index PIP)
- **Mathematical Formulation:**
  Let $u$ denote the thumb distal segment vector and $w$ denote the index proximal phalanx vector in canonical coordinates:
  $$u = p_4^* - p_3^*$$
  $$w = p_6^* - p_5^*$$
  Using numerical guard $\epsilon = 10^{-6}$:
  $$\text{Feature 107} = \begin{cases} \text{clamp}\left( \frac{u \cdot w}{||u||\, ||w||}, -1.0, 1.0 \right) & \text{if } ||u|| \ge \epsilon \text{ and } ||w|| \ge \epsilon \\ 0.0 & \text{otherwise} \end{cases}$$
- **Interpretation:** 3D angular alignment (cosine of subtended spatial angle) between the distal phalanx of the thumb and the proximal phalanx of the index finger.
- **Invariance and Properties:**
  - Invariant to 3D translation, uniform scaling, and 3D rigid rotation.
  - Intrinsically reflection-invariant because it is evaluated via a scalar dot product of segment vectors.
  - Comparable across left and right hands after canonicalization (mathematically equivalent up to floating-point numerical tolerance).

### 5.3 Feature 108: `thumb_tip_knuckle_clearance`

- **Replaces:** `dist_4_5` (Feature 108 in V3)
- **Input Landmarks:** $p_4$ (Thumb Tip), $p_5$ (Index MCP), $p_9$ (Middle MCP)
- **Mathematical Formulation:**
  Let $m_{5,9}^*$ denote the midpoint between the index and middle finger MCP joints:
  $$m_{5,9}^* = \frac{1}{2}(p_5^* + p_9^*)$$
  Let $w_{\text{knuckle}}$ denote the transverse MCP separation:
  $$w_{\text{knuckle}} = ||p_9^* - p_5^*||$$
  Using numerical guard $\epsilon = 10^{-6}$:
  $$\text{Feature 108} = \begin{cases} \frac{p_{4,z}^* - m_{5,9,z}^*}{w_{\text{knuckle}}} & \text{if } w_{\text{knuckle}} \ge \epsilon \\ 0.0 & \text{otherwise} \end{cases}$$
- **Interpretation:** Signed displacement of the thumb tip along the canonical +z axis relative to the z-coordinate of the index/middle MCP midpoint, normalized by the index-middle MCP separation.
- **Invariance and Properties:**
  - Invariant to 3D translation, uniform scaling, and 3D rigid rotation.
  - Dependent on out-of-plane frame orientation; not intrinsically reflection-invariant, but mathematically equivalent up to floating-point numerical tolerance after handedness canonicalization.
  - Normalization by $w_{\text{knuckle}}$ decouples clearance from overall palm length.
  - Displays moderate sensitivity to MediaPipe depth ($z$) coordinate noise.

### 5.4 Feature 109: `thumb_abd_cos`

- **Replaces:** `dist_4_10` (Feature 109 in V3)
- **Input Landmarks:** $p_2$ (Thumb MCP), $p_4$ (Thumb Tip)
- **Mathematical Formulation:**
  Let $v_{\text{thumb}}$ denote the total thumb ray from MCP to tip:
  $$v_{\text{thumb}} = p_4^* - p_2^*$$
  Project $v_{\text{thumb}}$ onto the canonical palm plane ($x$-$y$ plane):
  $$v_{xy} = \begin{bmatrix} v_{\text{thumb},x}^* \\ v_{\text{thumb},y}^* \end{bmatrix}$$
  Using numerical guard $\epsilon = 10^{-6}$:
  $$\text{Feature 109} = \begin{cases} \text{clamp}\left( \frac{v_{\text{thumb},x}^*}{||v_{xy}||}, -1.0, 1.0 \right) & \text{if } ||v_{xy}|| \ge \epsilon \\ 0.0 & \text{otherwise} \end{cases}$$
- **Interpretation:** Cosine of the thumb ray heading in the intrinsic palm plane relative to the transverse $+x$ (radial) axis.
- **Invariance and Properties:**
  - Invariant to 3D translation, uniform scaling, and 3D rigid rotation.
  - Dependent on the radial axis sign; mathematically equivalent up to floating-point numerical tolerance after handedness canonicalization.
  - Exhibits low sensitivity to individual distal phalanx ratios; robust against MediaPipe depth noise.

### 5.5 Feature 110: `index_middle_crossing_sin`

- **Replaces:** `signed_lateral_crossing_8_12` (Feature 110 in V3)
- **Input Landmarks:** $p_5$ (Index MCP), $p_8$ (Index Tip), $p_9$ (Middle MCP), $p_{12}$ (Middle Tip)
- **Mathematical Formulation:**
  Define the projected 2D rays in the canonical palm plane ($x$-$y$):
  $$v_I = \begin{bmatrix} p_{8,x}^* - p_{5,x}^* \\ p_{8,y}^* - p_{5,y}^* \end{bmatrix}, \quad v_M = \begin{bmatrix} p_{12,x}^* - p_{9,x}^* \\ p_{12,y}^* - p_{9,y}^* \end{bmatrix}$$
  Compute the 2D planar cross product normalized by the product of projected ray lengths:
  $$\text{cross}_{2D}(v_I, v_M) = v_{I,x} v_{M,y} - v_{I,y} v_{M,x}$$
  Using numerical guard $\epsilon = 10^{-6}$:
  $$\text{Feature 110} = \begin{cases} \text{clamp}\left( \frac{v_{I,x} v_{M,y} - v_{I,y} v_{M,x}}{||v_I||\, ||v_M||}, -1.0, 1.0 \right) & \text{if } ||v_I|| \ge \epsilon \text{ and } ||v_M|| \ge \epsilon \\ 0.0 & \text{otherwise} \end{cases}$$
- **Interpretation:** Sine of the oriented planar crossing angle from the index finger ray to the middle finger ray in the intrinsic palm plane.
- **Invariance and Properties:**
  - Invariant to 3D translation, uniform scaling, and 3D rigid rotation.
  - Dependent on the planar orientation; mathematically equivalent up to floating-point numerical tolerance after handedness canonicalization.
  - Quantifies overlapping/crossing state for distinguishing ASL letters R, U, and V without relying on unconstrained Euclidean distance.

---

## 6. Invariance Analysis

### 6.1 Translation Invariance
Let $t \in \mathbb{R}^3$ denote an arbitrary constant translation vector applied to all raw landmarks: $\tilde{p}_i = p_i + t$.
- In the initial translation step: $\tilde{p}'_i = \tilde{p}_i - \tilde{p}_0 = (p_i + t) - (p_0 + t) = p_i - p_0 = p'_i$.
- Because all subsequent basis vectors ($u_x, u_y, u_z$), scale factor $s$, and rotated points $p_i^*$ are derived strictly from differences $(p_i - p_0)$, all 111 features are strictly invariant to 3D translation.

### 6.2 Uniform Scale Invariance
Let $\alpha > 0$ denote an arbitrary uniform scale factor: $\tilde{p}_i = \alpha p_i$.
- The scale factor transforms as $\tilde{s} = ||\alpha p_9 - \alpha p_0|| = \alpha s$.
- The basis vectors $u_y, u_z, u_x$ are normalized unit vectors and remain unchanged under positive scaling.
- The canonical coordinates transform as:
  $$\tilde{p}_i^* = \frac{1}{\tilde{s}} R (\tilde{p}_i - \tilde{p}_0) = \frac{1}{\alpha s} R (\alpha (p_i - p_0)) = p_i^*$$
- Features 0–62 (canonical coordinates), Features 63–88 (scale-normalized distances), Features 89–103 (angle cosines), Features 104–106 (palm normal components), and Features 107–110 (dimensionless ratios and angles) are strictly invariant to positive uniform scaling.

### 6.3 3D Rigid Rotation Invariance
Let $Q \in \mathrm{SO}(3)$ denote a global rotation matrix: $\tilde{p}_i = Q p_i$.
- Hand rays transform as: $\tilde{p}_i - \tilde{p}_0 = Q(p_i - p_0)$.
- The longitudinal axis transforms as $\tilde{u}_y = Q u_y$.
- The cross product transforms as $(Q a) \times (Q b) = Q(a \times b)$, meaning $\tilde{n}_{\text{palm}} = Q n_{\text{palm}}$, $\tilde{u}_z = Q u_z$, and $\tilde{u}_x = Q u_x$.
- The canonical rotation matrix transforms as:
  $$\tilde{R} = \begin{bmatrix} \tilde{u}_x^T \\ \tilde{u}_y^T \\ \tilde{u}_z^T \end{bmatrix} = \begin{bmatrix} (Q u_x)^T \\ (Q u_y)^T \\ (Q u_z)^T \end{bmatrix} = \begin{bmatrix} u_x^T Q^T \\ u_y^T Q^T \\ u_z^T Q^T \end{bmatrix} = R Q^T$$
- The canonical coordinates satisfy:
  $$\tilde{p}_i^* = \frac{1}{s} \tilde{R} (\tilde{p}_i - \tilde{p}_0) = \frac{1}{s} (R Q^T) (Q (p_i - p_0)) = \frac{1}{s} R (p_i - p_0) = p_i^*$$
- Consequently, all canonical coordinates and derived geometric features are strictly invariant to global 3D rigid rotations.

### 6.4 Handedness Canonicalization and Reflection Behavior
All features are translation, positive uniform-scale, and global 3D rotation invariant through the canonical coordinate construction.
- Feature 107 is intrinsically reflection invariant because it uses a scalar dot product.
- Features 108–110 are not intrinsically reflection invariant.
- After handedness canonicalization via the radial orientation rule, Features 108–110 are mathematically equivalent up to floating-point numerical tolerance across left and right hands.

---

## 7. Numerical Stability and Deterministic Behavior

### 7.1 Numerical Guarding and Fallback
Every division and normalization across the V4 feature extractor is guarded by $\epsilon = 10^{-6}$:
1. Palm scale $s$: If $s < \epsilon$, scale normalization sets $s = 1.0$ or returns zero.
2. Basis vectors: If $||p'_5 \times p'_{17}|| < \epsilon$ or $||v_z|| < \epsilon$, fallback unit vectors are assigned.
3. Feature 107 denominator: If $||u|| < \epsilon$ or $||w|| < \epsilon$, returns $0.0$.
4. Feature 108 denominator: If $w_{\text{knuckle}} < \epsilon$, returns $0.0$.
5. Feature 109 denominator: If $||v_{xy}|| < \epsilon$, returns $0.0$.
6. Feature 110 denominator: If $||v_I|| < \epsilon$ or $||v_M|| < \epsilon$, returns $0.0$.

### 7.2 Value Range Clamping
All cosine and sine formulations (Features 89–103, Feature 107, Feature 109, Feature 110) are explicitly clamped to $[-1.0, 1.0]$:
$$\text{clamped\_val} = \max(-1.0, \min(1.0, \text{raw\_val}))$$
This eliminates numerical floating-point leakage beyond mathematical bounds and avoids undefined behavior without requiring transcendental functions (`acos`, `asin`, `atan2`).

### 7.3 Computational Complexity and Latency Assessment
The proposed operations are computationally lightweight; actual latency must be measured during the authorized experiment. The mathematical formulation avoids expensive transcendentals, keeping total floating-point operation counts comparable to V3.

---

## 8. MediaPipe Noise Assessment

Landmark jitter from MediaPipe Hand tracking exhibits anisotropic error, with depth ($z$) variance typically higher than in-plane ($x, y$) variance. The targeted V4 features are evaluated for qualitative noise sensitivity:

| Feature Index | Feature Name | Primary Plane / Coordinate Component | Qualitative Noise Sensitivity | Sensitivity Mitigation Mechanism |
| :---: | :--- | :--- | :---: | :--- |
| **107** | `thumb_distal_index_prox_cos` | 3D segment dot product | **Low** | Normalization over full segment lengths ($||p_4 - p_3||$ and $||p_6 - p_5||$) filters single-landmark jitter. |
| **108** | `thumb_tip_knuckle_clearance` | Out-of-plane ($z$) clearance | **Moderate** | Uses MCP midpoint averaging ($0.5(p_5 + p_9)$) to stabilize reference plane; normalized by transverse width $w_{\text{knuckle}}$. |
| **109** | `thumb_abd_cos` | In-plane ($x$-$y$) projection | **Low** | Relies on high-confidence transverse ($x$) and longitudinal ($y$) tracker coordinates. |
| **110** | `index_middle_crossing_sin` | In-plane ($x$-$y$) projection | **Low-to-Moderate** | Leverages multi-joint rays ($p_8 - p_5$ and $p_{12} - p_9$) over substantial spatial baselines. |

---

## 9. Difficult-Class Empirical Hypotheses

The following are empirical hypotheses to be tested, not established ASL signatures:

### 9.1 Hypothesis 1: Separation of Letters A, S, and T
In ASL fingerspelling, A, S, and T represent closed-fist configurations distinguished primarily by thumb placement:
- **Class A Hypothesis:** The thumb rests erect alongside the index finger. Feature 107 (`thumb_distal_index_prox_cos`) is hypothesized to cluster near $+0.85 \text{ to } +1.0$ (parallel alignment), with Feature 109 (`thumb_abd_cos`) $> 0$ (radially abducted).
- **Class S Hypothesis:** The thumb folds across the curled fingers. Feature 107 is hypothesized to cluster near $0.0 \pm 0.3$ (transverse orientation), with Feature 109 $< 0$ (adducted across the fist).
- **Class T Hypothesis:** The thumb tucks between the index and middle fingers. Feature 107 is hypothesized to exhibit an intermediate alignment of approximately $0.4 \text{ to } 0.7$, while Feature 108 (`thumb_tip_knuckle_clearance`) $> 0$ (thumb tip protruding above the index-middle MCP junction).

### 9.2 Hypothesis 2: Separation of Letters T and E
- **Class T vs. E Hypothesis:** In Class E, all four fingers curl tightly downward onto the palm with the thumb tucked below their distal tips. Feature 108 (`thumb_tip_knuckle_clearance`) is hypothesized to be $\le 0$ for Class E, contrasting with positive values ($> 0$) for Class T.

### 9.3 Hypothesis 3: Separation of Letters R, U, and V
Letters R, U, and V involve extended index and middle fingers:
- **Class V Hypothesis:** Fingers are widely spread without crossing. Feature 110 (`index_middle_crossing_sin`) is hypothesized to be strongly negative ($\ll -0.15$).
- **Class U Hypothesis:** Fingers are held parallel and touching. Feature 110 is hypothesized to cluster near zero ($0.0 \pm 0.08$).
- **Class R Hypothesis:** The index and middle fingers cross. Feature 110 is hypothesized to be distinctly positive ($> +0.12$).

---

## 10. Controlled Experiment Protocol

*This is a design-only protocol. No experiment is being executed as part of this documentation task.*

### 10.1 Dataset Partitioning and Integrity
- **Dataset File:** `backend/data/asl_static_landmarks.parquet`
- **Total Dataset Size:** 60,000 samples across 24 classes
- **Training Partition (Signers A, C, E):** 33,357 pristine samples
- **Validation Partition (Signer B):** 13,809 pristine samples
- **Sequestered Test Partition (Signer D):** 12,834 samples (strictly quarantined; never accessed during development or tuning)

### 10.2 Training and Evaluation Configuration
- **Feature Extraction:** Comparison of baseline V3 extractor (111 dims) vs. candidate V4 extractor (111 dims).
- **Data Augmentation:** None (no synthetic scaling, jitter, or rotation).
- **Hyperparameter Tuning:** None (no parameter grid sweeps).
- **Preprocessing:** `StandardScaler()` fit strictly on the training set (Signers A, C, E) and applied to validation set (Signer B).
- **Model Specification:**
  ```python
  LogisticRegression(
      C=1.0,
      max_iter=150,
      solver="lbfgs",
      random_state=42
  )
  ```
- **Controlled Comparison:** Both models will be trained on the identical training split and evaluated on the identical validation split using identical metrics and random seeds.

---

## 11. Acceptance and Rejection Criteria

### 11.1 Authoritative Production Gates
To be accepted for production transition to Stage 4, the candidate model must satisfy all six authoritative gates simultaneously on unseen validation Signer B:

| Metric | Required Production Threshold | Baseline V3 Logistic Regression | Stage 3 Gate Status |
| :--- | :---: | :---: | :---: |
| **Macro F1** | $\ge 0.9000$ | 0.8821 | Evaluated in Experiment |
| **Worst-Class Recall** | $\ge 0.8000$ | 0.5242 (Class S) | Evaluated in Experiment |
| **Mean Inference Latency** | $< 3.0\text{ ms}$ | Baseline reference | Evaluated in Experiment |
| **P95 Inference Latency** | $< 5.0\text{ ms}$ | Baseline reference | Evaluated in Experiment |
| **Multiclass Brier Score** | $\le 0.1500$ | 0.1735 | Evaluated in Experiment |
| **Model Artifact Size** | $< 25.0\text{ MB}$ | 0.05 MB | Evaluated in Experiment |

### 11.2 Failure Interpretation
If the candidate V4 representation fails to achieve all six production thresholds:
- Failure provides evidence that this specific static geometric feature-engineering direction did not sufficiently resolve the observed cross-signer domain shift.
- Any decision to proceed toward Stage 4 temporal integration or impose a static-scope limitation remains subject to Lead approval.

---

## 12. Implementation Test Plan

*This is a design-only test plan. No tests are being created or executed as part of this documentation task.*

Prior to running the controlled ML experiment, the candidate implementation must pass an automated unit verification suite covering 10 testing dimensions:

1. **Dimensionality Invariant:** Output vector must be exactly of length 111 for every valid 21-landmark input.
2. **Schema Integrity:** Model bundle metadata must specify `schema_version == "4.0.0"`.
3. **Translation Invariance:** Shifting input landmarks by an arbitrary vector $t = (10.0, -5.0, 2.5)$ must produce feature outputs differing by less than $10^{-6}$.
4. **Uniform Scale Invariance:** Scaling input landmarks by $\alpha = 2.5$ must produce feature outputs differing by less than $10^{-6}$.
5. **3D Rotation Invariance:** Applying arbitrary 3D rotation matrices $Q \in \mathrm{SO}(3)$ must yield feature outputs differing by less than $10^{-5}$.
6. **Handedness Canonicalization:** Left and right hands with identical relative poses must yield mathematically equivalent outputs up to numerical tolerance.
7. **Numerical Stability:** Guarding must prevent `NaN`, `Inf`, or division-by-zero errors when handling zero or near-zero segment vectors.
8. **Degenerate Geometries:** Graceful handling of edge cases, including all-zero coordinates, collinear palm landmarks ($p_0, p_5, p_{17}$), and zero knuckle separation ($p_5 = p_9$).
9. **Determinism:** Identical landmark inputs must produce deterministic identical floating-point feature vectors.
10. **Signer Isolation:** Extractor evaluation must strictly verify zero data leakage from sequestered Signer D.

---

## 13. Risk Analysis

| Identified Risk | Risk Description | Technical Mitigation Strategy |
| :--- | :--- | :--- |
| **1. Collinearity Instability** | If palm landmarks ($p_0, p_5, p_{17}$) approach collinearity, $n_{\text{palm}}$ normal computation degrades. | Fallback logic assigns a default canonical unit vector if vector norms drop below $\epsilon = 10^{-6}$. |
| **2. MediaPipe Landmark Snapping** | MediaPipe hand tracker may snap thumb joints to neighboring finger surfaces in tight fist poses. | Angular alignments (Features 107, 109) rely on proximal landmarks ($p_2, p_3, p_5, p_6$) that exhibit lower occlusion jitter than distal tips alone. |
| **3. Inadvertent Signer B Overfitting** | Iterative feature engineering may optimize for Signer B specific idiosyncrasies. | All transformations are derived strictly from biomechanical invariants; Signer D remains fully sequestered as an independent test set. |
| **4. Latency Degradation** | Additional mathematical operations could increase CPU inference time. | Formulations are restricted to basic dot products, cross products, and vector arithmetic; transcendental functions (`acos`, `asin`, `atan2`) are strictly excluded. |

---

## 14. Final Design Status

**STATUS: SPECIFICATION COMPLETE — STOPPING FOR LEAD REVIEW**

- Source code implementation has not been performed.
- Feature extraction source files have not been modified.
- Machine learning experiments have not been executed.
- Model training has not been initiated.
- Sequestered test split (Signer D) has not been loaded or accessed.
- Implementation and testing await explicit authorization from the Senior Architecture / ML / QA Lead.
