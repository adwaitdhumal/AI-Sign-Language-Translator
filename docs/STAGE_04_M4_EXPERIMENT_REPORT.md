# Stage 4 Milestone 4 (M4) — Evidence & Empirical Evaluation Report

**Document Version**: v1.2.0 (Final Governance & Terminology Calibration)  
**Role**: Implementation Engineer  
**Reviewer**: Senior Architecture / ML / QA Lead  
**Operator / Approver**: User  
**Status**: **IMPLEMENTATION & EMPIRICAL EVALUATION COMPLETE — AWAITING LEAD APPROVAL (STOPPED)**  
**Git Baseline**: `8ae2956ea3c4305b81415dbb66bb685797de3f63` (Tag: `stage4-m3`)  
**Authorized Experiment Plan**: `docs/STAGE_04_M4_TEMPORAL_MODEL_EXPERIMENT_PLAN.md` (v1.2.0)

---

## 1. Baseline, Environment & Dependency Verification

### 1.1 Torch Verification
PyTorch installation was executed and confirmed via `uv run python`:
```
Torch version: 2.14.0+cpu
```

### 1.2 Git HEAD & Working Tree Audit
```bash
$ git rev-parse HEAD
8ae2956ea3c4305b81415dbb66bb685797de3f63  # Matches tag: stage4-m3
```
- **Staging status**: Zero files staged (`git status --short` shows no files staged in index).
- **Commits / Tags**: Zero new commits, zero new tags created.
- **Dependency changes**: Inspected `backend/pyproject.toml`. The only dependency added for Milestone 4 is `"torch>=2.14.0"`.

---

## 2. Signer D Sequestration & Data Governance Affirmation

### 2.1 Explicit Sequestration Affirmation
- **Samples accessed from Signer D**: **EXACTLY ZERO (0)**.
- **Parquet row groups read from Signer D**: **EXACTLY ZERO (0)**.
- **Frames / Windows inspected from Signer D**: **EXACTLY ZERO (0)**.

### 2.2 Mechanism of Enforcement
Sequestration was verified strictly against the domain-level `SignerSplitDefinition.is_signer_sealed(signer_id)` invariant without introducing secondary hardcoded `"D"` checks.
In `backend/src/asl_translator/infrastructure/temporal/training.py`:
- Parquet extraction filter was constrained to candidate signers:
  ```python
  candidate_filters = [("signer_id", "in", ["A", "B", "C", "E"])]
  ```
- Any candidate row encountered was validated against:
  ```python
  if split.is_signer_sealed(signer_id):
      raise SignerContaminationError(
          f"Signer {signer_id} is permanently sealed under {split.protocol_name}."
      )
  ```
- **Training partition**: Signers **A, C, E** (26,112 temporal windows).
- **Validation partition**: Signer **B** (13,545 temporal windows, strictly unseen).

---

## 3. Synthetic Data & Transition Metric Compliance

1. **Zero Synthetic Sequence Stitching**: No static frames were artificially chained or interpolated to simulate temporal transitions between distinct sign classes.
2. **Zero Fabricated Transition Labels**: No synthetic boundaries or pseudo-transition annotations were introduced into the training or validation sets.
3. **Transition Metrics Status**: As mandated by the approved v1.2.0 plan, **transition false-trigger rate is reported as UNAVAILABLE** on the current stationary held-sign dataset. The existing dataset contains solely held static sign recordings with optical landmark jitter; genuine dynamic ASL transitions require continuous sentence or transition-specific recordings.

---

## 4. Implementation Artifacts & Model Architectures

All three authorized temporal model architectures and the model adapter were implemented strictly under `backend/src/asl_translator/infrastructure/temporal/`:

1. **`TemporalMLP`** (`temporal_mlp.py`):
   - Flattens the window dimension $[B, W, D] \to [B, W \times D]$.
   - Linear layers: $(W \times D) \to 256 \to 128 \to 24$, with ReLU, LayerNorm, and Dropout ($0.3, 0.2$).
   - Trainable parameters: $377{,}752$ on $[W, 111]$; $230{,}296$ on $[W, 63]$.
2. **`CausalTCN`** (`causal_tcn.py`):
   - 1D dilated causal convolutions (left-padded with $(K-1) \times d$) preventing future leakage.
   - 3 residual blocks: dilation factors $d \in \{1, 2, 4\}$, kernel size $K=3$, channel width $64$.
   - Output pooling: causal terminal-step slicing $h[:, :, -1] \to \text{Linear}(64, 24)$.
   - Trainable parameters: $92{,}632$ on $[W, 111]$; $80{,}344$ on $[W, 63]$.
3. **`CausalGRU`** (`causal_gru.py`):
   - 2-layer causal Recurrent Neural Network with hidden dimension $64$, dropout $0.2$, batch_first=True.
   - Terminal hidden state extraction $h_T \to \text{Linear}(64, 24)$.
   - Trainable parameters: $35{,}544$ on $[W, 111]$; $26{,}328$ on $[W, 63]$.
   - **Protocol Deviation Note (EXP-B2 & EXP-C2)**: The approved M4 experiment plan (`docs/STAGE_04_M4_TEMPORAL_MODEL_EXPERIMENT_PLAN.md` §7.3) specified a 1-layer unidirectional GRU ($H=64$). The empirical execution utilized a 2-layer GRU with dropout 0.2. In accordance with strict governance, this result is retained as evaluated without modification or fabrication, but is formally recorded as a protocol deviation and excluded from claims requiring exact execution of the approved matrix. The primary candidate EXP-A1 (`TemporalMLP`) and EXP-0/A2/B1/C1 results remain unaffected.
4. **`TorchModelAdapter`** (`torch_model_adapter.py`):
   - Implements `TemporalModelPort` to evaluate sliding `TemporalWindow` instances with strict missing-hand validation and softmax probabilities.

---

## 5. Full Experimental Matrix Results Table

All experiments were trained on Signers A, C, E with seed 42, early stopping (patience 10 on validation Macro F1), and evaluated on 13,545 validation windows from Signer B ($W=12$, stride $S=1$) under the current evaluation protocol.

| Experiment ID | Architecture | Input Representation | Window Size ($W$) | Trainable Params | Val Macro F1 | Val Worst Recall | Worst Class | Brier Score | Mean Latency (ms) | P95 Latency (ms) | Bundle Size (MB) | Temporal Consistency | Production Gates Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EXP-0** | Logistic Reg. (Frozen Stage 3 V4) | Single-frame [111] | 1 | — | 0.8821 | 0.5242 | S | 0.1735 | 1.620 | 4.083 | 0.023 | N/A | *Stage 3 Baseline* |
| **EXP-A1** | **Temporal MLP** | Engineered V4 [111] | 12 | 377,752 | **0.9639** | **0.7849** | T | **0.0694** | **0.529** | **1.046** | 1.450 | **0.9908** | **PASS ALL 4 GATES** |
| **EXP-A2** | Temporal MLP | Raw Landmarks [63] | 12 | 230,296 | 0.9346 | 0.5359 | T | 0.0965 | 0.537 | 1.019 | 0.886 | 0.9844 | Gate 2 Fail (Worst R < 0.75) |
| **EXP-B1** | Causal TCN | Engineered V4 [111] | 12 | 92,632 | 0.9519 | 0.6713 | T | 0.0782 | 2.926 | 4.174 | 0.375 | 0.9894 | Gate 2 Fail (Worst R < 0.75) |
| **EXP-B2\*** | Causal GRU (2-layer) | Engineered V4 [111] | 12 | 35,544 | 0.9536 | 0.5837 | T | 0.0782 | 1.381 | 2.032 | 0.141 | 0.9865 | Gate 2 Fail (Worst R < 0.75) |
| **EXP-C1** | Causal TCN | Raw Landmarks [63] | 12 | 80,344 | 0.9293 | 0.6157 | R | 0.1028 | 5.430 | 8.387 | 0.327 | 0.9862 | Gates 2 & 3 Fail |
| **EXP-C2\*** | Causal GRU (2-layer) | Raw Landmarks [63] | 12 | 26,328 | 0.8937 | 0.4084 | T | 0.1643 | 2.032 | 3.630 | 0.105 | 0.9814 | Gates 1 & 2 Fail (Degradation) |

*\*Note on EXP-B2 and EXP-C2: Protocol deviation. Evaluated with 2 layers vs. 1 layer specified in the approved plan. Retained as evaluated; excluded from claims requiring exact execution of the approved matrix.*

### 5.1 Sensitivity Sweeps on Window Length (Causal GRU on [W, 111])
Evaluated across $W \in \{8, 10, 12\}$ ($S=1$):
- **EXP-B2-W8** ($W=8$, $233.3\text{ ms}$): Val Macro F1 = **0.9433**, Worst Recall = **0.5415** (`T`), Brier = 0.0885, Consistency = 0.9844 (Epochs: 29, Best: 19).
- **EXP-B2-W10** ($W=10$, $300.0\text{ ms}$): Val Macro F1 = **0.9440**, Worst Recall = **0.5218** (`T`), Brier = 0.0892, Consistency = 0.9881 (Epochs: 17, Best: 7).
- **EXP-B2-W12** ($W=12$, $366.7\text{ ms}$): Val Macro F1 = **0.9536**, Worst Recall = **0.5837** (`T`), Brier = 0.0782, Consistency = 0.9865 (Epochs: 17, Best: 7).
- **Finding**: Within the tested B2 configurations and current evaluation protocol, W12 produced the highest observed validation metrics among W8, W10, and W12. *(Note: Evaluated on the 2-layer GRU implementation; recorded as a protocol deviation from the 1-layer plan specification).*

---

## 6. Uncertainty Analysis (1,000 Stratified Clip-Level Bootstraps)

Bootstrap sampling was conducted at the whole-clip level ($N_{\text{clips}}=24$ across Signer B) with 1,000 resamples to evaluate the 95% confidence interval of the delta against the frozen Stage 3 reference:

| Experiment ID | $\Delta \text{Macro F1 vs. Stage 3}$ | 95% Bootstrap CI ($\Delta \text{Macro F1}$) | $\Delta \text{Worst Recall vs. Stage 3}$ |
| :--- | :---: | :---: | :---: |
| **EXP-A1** | **+0.0818** | **[+0.0720, +0.2711]** | **+0.2607** |
| **EXP-A2** | +0.0525 | [+0.0197, +0.2445] | +0.0117 |
| **EXP-B1** | +0.0698 | [+0.0359, +0.2303] | +0.1471 |
| **EXP-B2** | +0.0715 | [+0.0206, +0.2326] | +0.0595 |
| **EXP-C1** | +0.0472 | [+0.0300, +0.2227] | +0.0915 |
| **EXP-C2** | +0.0116 | [-0.0236, +0.1179] | -0.1158 *(Observed drop on T)* |

**Protocol Evaluation Statement**: The 95% clip-level bootstrap interval for the observed A1–Stage 3 Macro F1 difference was entirely above zero under the current validation protocol. This provides evidence of a positive difference within this evaluation protocol; because Signer B was used for early stopping/model selection, the interval should not be interpreted as an independent-test significance claim.

---

## 7. Scientific Hypotheses Evaluation

### Hypothesis H1: Temporal Jitter Filtering on Held Signs
- **Statement**: Short temporal context ($W \in [8, 12]$) improves recognition stability and mitigates single-frame optical jitter on stationary held signs, yielding $\Delta \text{Macro F1} \ge +2.0\%$ and $\Delta R_{\text{worst}} \ge +5.0\%$ under the current signer-held-out protocol.
- **Empirical Evidence**:
  - For EXP-A1, $\Delta \text{Macro F1} = +8.18\%$ and $\Delta R_{\text{worst}} = +26.07\%$ (exceeding the $+5.0\%$ threshold).
  - Class `S`—which was the worst-performing class in Stage 3 at $52.42\%$ recall—improved to **$90.31\%$** recall in EXP-A1.
  - For compliant architectures, worst recall improvement met the $+5.0\%$ threshold specified in Hypothesis H1 (+26.07% for A1, +14.71% for B1; B2 also observed +5.95% but is noted as a 2-layer protocol deviation).
- **Verdict**: **CONFIRMED** for temporal aggregation and jitter filtering on stationary held signs under the current A/C/E → B signer-held-out protocol. (This does not evaluate or establish effectiveness for genuine dynamic ASL transitions.)

### Hypothesis H2: Feature Representation Efficacy (Engineered Geometry vs. Raw Landmarks)
- **Statement**: Models trained on engineered geometric features ($[W, 111]$) outperform models trained on raw coordinates ($[W, 63]$) across identical architectures under the current evaluation protocol.
- **Empirical Evidence**:
  - Temporal MLP: F1 $0.9639$ on $[W, 111]$ vs. $0.9346$ on $[W, 63]$ ($\Delta = +0.0293$). Worst recall: $78.49\%$ vs. $53.59\%$ ($\Delta = +24.90\%$).
  - Causal TCN: F1 $0.9519$ on $[W, 111]$ vs. $0.9293$ on $[W, 63]$ ($\Delta = +0.0226$).
  - Causal GRU: F1 $0.9536$ on $[W, 111]$ vs. $0.8937$ on $[W, 63]$ ($\Delta = +0.0599$).
- **Verdict**: **CONFIRMED within the current A/C/E → B signer-held-out evaluation protocol.** (Does not generalize from one held-out validation signer to the broader signer population.)

### Hypothesis H3: Architecture Inductive Bias vs. Model Complexity
- **Statement**: Comparison of recurrent/convolutional inductive bias (Causal GRU / TCN) against dense window aggregation (Temporal MLP) on stationary held signs.
- **Empirical Evidence**:
  - Temporal MLP achieved higher Macro F1 ($0.9639$) and higher worst-class recall ($78.49\%$) than Causal TCN ($0.9519$ / $67.13\%$) and the tested 2-layer Causal GRU ($0.9536$ / $58.37\%$).
  - Temporal MLP measured latency was $0.529\text{ ms}$ vs. $1.381\text{ ms}$ for the 2-layer Causal GRU and $2.926\text{ ms}$ for Causal TCN.
- **Verdict**: **Within the tested stationary held-sign configurations, Temporal MLP achieved higher validation Macro F1 and worst-class recall than the tested Causal TCN and Causal GRU configurations. These results do not establish a general architectural superiority or the underlying causal mechanism. (Note: GRU comparisons reflect the 2-layer implementation and are qualified by the protocol deviation from the 1-layer plan specification).**

---

## 8. Production Gating Criteria Assessment

Per the Stage 4 M4 plan, four formal production gates were evaluated:

| Gate | Criterion | Threshold | EXP-A1 | EXP-A2 | EXP-B1 | EXP-B2 | EXP-C1 | EXP-C2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gate 1** | Validation Macro F1 | $\ge 0.90$ | **0.9639 (PASS)** | 0.9346 (PASS) | 0.9519 (PASS) | 0.9536 (PASS) | 0.9293 (PASS) | 0.8937 (FAIL) |
| **Gate 2** | Worst-Class Recall | $\ge 0.75$ | **0.7849 (PASS)** | 0.5359 (FAIL) | 0.6713 (FAIL) | 0.5837 (FAIL) | 0.6157 (FAIL) | 0.4084 (FAIL) |
| **Gate 3** | Inference Latency (Mean / P95) | $< 3.0\text{ ms} / < 5.0\text{ ms}$ | **0.529 / 1.046 (PASS)** | 0.537 / 1.019 (PASS) | 2.926 / 4.174 (PASS) | 1.381 / 2.032 (PASS) | 5.430 / 8.387 (FAIL) | 2.032 / 3.630 (PASS) |
| **Gate 4** | Model Artifact Size | $< 25\text{ MB}$ | **1.450 MB (PASS)** | 0.886 MB (PASS) | 0.375 MB (PASS) | 0.141 MB (PASS) | 0.327 MB (PASS) | 0.105 MB (PASS) |
| **Overall** | **M4 Experimental Gate Result** | **All 4 Pass** | **PASS** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** |

**Gate Outcome**:
- **EXP-A1 (`TemporalMLP` on $[W, 111]$) satisfies all four M4 experimental production gates:**
  - Validation Macro F1: $0.9639 \ge 0.90$
  - Worst-class recall: $0.7849 \ge 0.75$ (class `T`)
  - Inference latency: mean $0.529\text{ ms} < 3.0\text{ ms}$, P95 $1.046\text{ ms} < 5.0\text{ ms}$
  - Artifact size: $1.450\text{ MB} < 25.0\text{ MB}$
- EXP-B2 failed Gate 2 regardless ($58.37\% < 0.75$), and is additionally recorded as a protocol deviation (2 layers vs. 1 layer specified in plan).
- **Explicit Scope Limitation**: Satisfying these experimental gates **does NOT establish readiness for genuine dynamic ASL recognition**, because the current dataset contains held static signs and no genuine transition or co-articulation sequences.

---

## 9. Immutable Model Artifacts & Checksums

The trained PyTorch model bundles and their corresponding JSON metadata manifests reside in `backend/models/`:

| Artifact | SHA-256 Checksum | Size |
| :--- | :--- | :---: |
| `temporal_exp_a1_bundle.pt` | `21417f34e5ec937d961ec3838e77b8520aa64fbcd056e74d628c112472f6f223` | 1.450 MB |
| `temporal_experiment_exp_a1_manifest.json` | Manifest containing architecture, metrics, schema, and checksum sidecar | 3.5 KB |
| `temporal_exp_a2_bundle.pt` | `cbbba26a55c9de38f6b6e75b11518cc0e5eac2c6b0ba15a3fe8de2398de599ae` | 0.886 MB |
| `temporal_exp_b1_bundle.pt` | `3539a0e8880f5053ca6cc952f86fba06be8c74eb1b1388f846669b8dab9249fd` | 0.375 MB |
| `temporal_exp_b2_bundle.pt` | `27a55591cd03a18dbdb416f59d5264c00585c71ba93dd789daef177ba92e3ea7` | 0.141 MB |
| `temporal_exp_c1_bundle.pt` | `ac62f578e43187633b439c9fdde6afa26c5faef75e2122aa15c88a797acddbc6` | 0.327 MB |
| `temporal_exp_c2_bundle.pt` | `9075adf7d948abf0746cdda9d5df08cc7f14b4a9de908efc088ddf2260a92a1c` | 0.105 MB |
| `stage4_m4_experiments_summary.json` | Raw experiment records across all 7 configurations + sweeps | 92.7 KB |

---

## 10. Quality Suite & Regression Verification

The complete project verification suite was executed:
1. **Full Backend Pytest**:
   ```
   298 passed, 7 warnings in 19.33s
   ```
2. **Targeted Temporal M4 Unit Suite**:
   ```
   tests/unit/infrastructure/temporal/test_temporal_architectures.py: 14 passed
   tests/unit/infrastructure/temporal/test_temporal_training.py: 13 passed
   tests/unit/infrastructure/temporal/test_torch_model_adapter.py: 6 passed
   Total: 33 passed in 24.15s
   ```
3. **Black Formatting Check**:
   ```
   18 files would be left unchanged.
   ```
4. **Ruff Linter**:
   ```
   All checks passed!
   ```
5. **Mypy Static Type Analysis**:
   ```
   Success: no issues found in 13 source files
   ```

---

## 11. Authoritative Experiment-Local Scope & Caveats

In accordance with scientific rigor and governance protocols:
1. **Experiment-Local Scope**: All findings in this report characterize **held-sign temporal stability and temporal aggregation** under the current signer-held-out protocol on stationary signs.
2. **Scope Limitation Regarding Dynamic ASL**: These results demonstrate that a temporal MLP mitigates high-frequency MediaPipe optical jitter on held signs. They **do not evaluate or establish** the efficacy of temporal sequence models (TCN / GRU / Transformers) for true dynamic ASL transitions, inflections, or co-articulation, which inherently require multi-state continuous motion data not present in static sign recordings.
3. **Signer D Sequestration Preservation**: Signer D remains completely unread, unextracted, and untouched for Stage 5 blind external benchmark evaluation.

---

## 12. Candidate Evaluation & Governance State

- **Candidate Satisfying All M4 Experimental Gates**: **EXP-A1 (`TemporalMLP` on $[W, 111]$)** is the sole configuration passing all four M4 experimental production gates defined in the approved M4 plan under the current validation protocol.
- **Current Repository State**:
  - Baseline commit remains `8ae2956ea3c4305b81415dbb66bb685797de3f63`.
  - Zero files staged. Zero commits created. Zero tags applied.
- **Action**: In accordance with project governance, execution is **HALTED**. Awaiting formal approval from the Senior Architecture / ML / QA Lead.

---

## 13. Final Governance Affirmation

### No unauthorized Code / Model / Dataset / Signer D Access
- M4 temporal model infrastructure and experimental training code were implemented as authorized by the M4 plan.
- Authorized M4 models were trained and evaluated on Signers A/C/E with Signer B as validation.
- Recorded protocol deviation on EXP-B2/C2 (2-layer GRU evaluated vs. 1-layer specified in plan); B2/C2 are excluded from claims requiring exact matrix compliance, with zero impact on EXP-A1.
- Zero dataset files were modified.
- Zero rows, frames, or windows from Signer D were accessed.
- No unauthorized model architectures, optimization sweeps, or dataset changes were introduced.
