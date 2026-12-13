# Stage 4 Milestone 5: Temporal Translation & Sequence-to-Text Architecture Plan

**Document Version:** 1.1.3  
**Milestone:** Stage 4 Milestone 5 (M5) — Architecture & Design Specification  
**Status:** PLANNING ONLY — PENDING SENIOR LEAD REVIEW (ZERO IMPLEMENTATION AUTHORIZED)  
**Parent Architecture:** [`docs/STAGE_04_TEMPORAL_ARCHITECTURE.md`](file:///G:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_TEMPORAL_ARCHITECTURE.md)  
**Baseline Implementation:** Stage 4 M4 Approved Commit `227d7a51d49a7e40bc2baefd04c7657a889d815b` (Tag: `stage4-m4`)  
**Author:** Antigravity (Implementation Engineer)  
**Reviewer:** Senior Architecture / ML / QA Lead  
**Operator / Approver:** User  

---

## 1. Document Control & Governance

### 1.1 Document History
| Version | Date | Status | Description |
|---|---|---|---|
| **1.0.0** | 2026-09-17 | Initial Architectural Design | Comprehensive design specification for Stage 4 Milestone 5: temporal decoding, sign segmentation, immutable sequence representations, translation layer boundaries, future dataset protocols, and streaming pipeline architecture. Zero implementation authorized. |
| **1.1.0** | 2026-09-17 | Architecture Plan Revision | Applied Senior Architecture / ML / QA Lead review corrections: translation architecture neutrality, parameter categorization (Defaults / Held-sign calibratable / Dataset C required), qualified artificial dropout, qualified M5 architectural latency estimates, 6 explicit LLM boundary invariants, translation confidence semantics refactor (`validation_state` + `metadata`), sign-sequence repeated-sign handling vs accidental duplicates, scoped ASL grammar to fingerspelling/lexicon, sharpened implementation boundary to deterministic baseline, and standardized deterministic domain-level Signer D sequestration terminology. Planning only. Zero code, zero models, zero experiments authorized. |
| **1.1.1** | 2026-09-17 | Architecture Plan Cleanup | Removed stale duplicated v1.0.0 material and resolved interface/document consistency issues: eliminated architecture-ranking wording in candidate evaluation table, confirmed single authoritative TranslationResult definition without scalar confidence, confirmed six LLM boundary invariants without automated traceability guarantees, verified three-category parameter categorization, unified failure-mode table rows, and strictly enforced deterministic domain-level Signer D sequestration invariant throughout. Planning only. Zero code, zero models, zero experiments authorized. |
| **1.1.2** | 2026-09-17 | Final Architecture Plan Cleanup | Authoritative v1.1.2 cleanup: verified single active version header, unified documented Stage 4 TemporalSignPrediction contract with single confidence field (`confidence: float | None = None`), verified singular 10-criterion candidate translation architecture table without architecture-ranking or target commitment, enforced singular Section 11.1 with authoritative 6 LLM invariants, confirmed singular TranslationResult definition without scalar confidence, confirmed singular Section 8.3 parameter categorization, unified 17 failure-mode table rows, and verified deterministic domain-level Signer D sequestration invariant throughout. Planning only. Zero code, zero models, zero experiments authorized. |
| **1.1.3** | 2026-09-17 | Final Consistency Cleanup | Removed duplicate active version declaration and duplicate Stage 4 TemporalSignPrediction confidence field. Planning only. Zero code, zero models, zero experiments authorized. |

### 1.2 Strict Governance Constraints (Non-Implementation Boundary)
Pursuant to milestone-gated project governance:
- **Planning Only:** No source code, tests, endpoints, adapters, or CLI scripts may be implemented under this milestone.
- **Zero Model Training & Retraining:** No models may be trained, fitted, fine-tuned, or evaluated.
- **Zero Dataset Access or Modification:** No parquet row groups, frame extractions, or dataset files may be touched or created.
- **Zero Signer D Access:** Signer D remains permanently sealed under the deterministic domain-level invariant `SignerSplitDefinition.is_signer_sealed(signer_id)`. Signer D must never be accessed, loaded, evaluated, or inspected.
- **Preservation of Baseline Git State:** Git HEAD remains strictly at `227d7a51d49a7e40bc2baefd04c7657a889d815b` (`stage4-m4`). Zero staging, zero commits, and zero tags are permitted.
- **Preservation of Uncommitted Stage 3 Work:** Pre-existing uncommitted Stage 3 files remain completely untouched.

---

## 2. Baseline Architecture & Milestone Continuity

### 2.1 Approved Git Baseline
- **HEAD Commit:** `227d7a51d49a7e40bc2baefd04c7657a889d815b`
- **Annotated Tag:** `stage4-m4`
- **Preceding Milestone Deliverables:**
  - **M1 (`stage4-m1`):** Immutable temporal domain entities (`TemporalFrameInput`, `TemporalSequence`), domain validation rules, dataset reader contracts, and `SignerSplitDefinition` with deterministic domain-level Signer D sequestration invariant.
  - **M2 (`stage4-m2`):** Causal temporal sliding window pipeline (`TemporalWindow`, `TemporalWindowBuilder`, `TemporalWindowService`), strict missing-hand propagation, and deterministic sliding window generation.
  - **M3 (`stage4-m3`):** Framework-independent temporal representations (`FeatureVectorTemporalRepresentation` $\to [W, 111]$, `LandmarkTemporalRepresentation` $\to [W, 63]$), typed ingress tensor `TemporalModelInput`, and `TemporalModelPort` abstraction.
  - **M4 (`stage4-m4`):** Empirical evaluation of temporal model architectures. Demonstrated that short temporal context ($W=12$, $366.7\text{ ms}$) provides substantial jitter-filtering and stability benefits on stationary held signs under the current signer-held-out protocol (`EXP-A1 TemporalMLP` achieved Val Macro F1 $0.9639$, Worst Recall $0.7849$, Mean Latency $0.529\text{ ms}$, Artifact Size $1.450\text{ MB}$, passing all four experimental production gates).

### 2.2 Crucial Scientific Finding from Milestone 4
The M4 empirical report established that the current static dataset (`fingerspelling5`) contains exclusively held/isolated signs recorded without natural articulatory transitions, co-articulation, words, or continuous sentences. While M4 demonstrated that temporal aggregation acts as an effective spatial-temporal filter for MediaPipe optical jitter on stationary signs, **M4 does NOT establish readiness for dynamic ASL recognition, continuous signing, word-level segmentation, or natural language translation.**

Milestone 5 defines the formal architectural blueprint required to bridge from frame-level temporal predictions to stabilized sign sequences and natural language text, establishing clear interfaces and protocol requirements for when continuous temporal data becomes available.

---

## 3. Precise Problem Definition & Conceptual Taxonomy

To prevent architectural confusion, M5 strictly distinguishes seven distinct concepts that cannot be treated as interchangeable:

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 Seven-Stage Conceptual Taxonomy                             │
├───────────────────────────────┬─────────────────────────────────────────────────────────────┤
│ Level                         │ Mathematical / Architectural Formulation                    │
├───────────────────────────────┼─────────────────────────────────────────────────────────────┤
│ A. Static Sign Classification │ Mapping single-frame geometry: x_t -> y_hat_t (Stage 3)     │
│ B. Temporal Sign Classif.     │ Windowed sequence mapping: [x_{t-W+1}, ..., x_t] -> y_hat_t │
│ C. Temporal Stabilization     │ Causal filtering over prediction stream: y_hat_{1:t} -> s_t │
│ D. Sign Segmentation          │ Detecting boundary events: e_t in {START, ACTIVE, END, IDLE}│
│ E. Continuous Sign Recog.     │ Unsegmented video stream -> sequence of signed intervals    │
│ F. Sign-Sequence Construction │ Collating validated signs into ordered sequence: (S_1, ...,)│
│ G. Natural-Lang. Translation  │ Mapping sign tokens/sequences to reconstructed words/text   │
└───────────────────────────────┴─────────────────────────────────────────────────────────────┘
```

1. **A. Static Sign Classification:** Isolated per-frame classification ($\mathbf{x}_t \in \mathbb{R}^{111} \to \hat{y}_t \in \{A\dots Y\}$) without temporal memory, vulnerable to instantaneous optical jitter and occlusion.
2. **B. Temporal Sign Classification:** Evaluating an ordered window of $W$ consecutive frames ($\mathbf{X}_t \in \mathbb{R}^{W \times D} \to \hat{\mathbf{p}}_t \in [0, 1]^K$) to model local dynamics and filter jitter, as implemented in Stage 4 M3/M4.
3. **C. Temporal Stabilization:** A streaming post-processing operation that consumes raw temporal prediction vectors $\hat{\mathbf{p}}_t$ across time and applies hysteresis, confidence gating, and debounce logic to prevent spurious state toggling.
4. **D. Sign Segmentation:** The temporal delimitation of an utterance into discrete structural phases: identifying when a signer initiates a gesture (`sign_start`), sustains a recognizable shape (`sign_active`), transitions or drops the hand (`sign_end`), or rests in a neutral posture (`idle`).
5. **E. Continuous Sign Recognition (CSR):** End-to-end decoding of an unsegmented continuous video into an unaligned sequence of signs without pre-segmented boundaries (typically requiring CTC or RNN-Transducer architectures).
6. **F. Sign-Sequence Construction:** Deterministically assembling stabilized, segmented sign events into an immutable ordered sequence construction without accidental duplicate emission, preserving deliberate repeated signs with provenance metadata.
7. **G. Natural-Language Translation (SLT):** Transforming a discrete sequence of sign tokens (e.g. fingerspelled letters `['C', 'A', 'T']`) into reconstructed words or phrases (e.g. `"CAT"`). Potentially supports natural-language restructuring when sufficient paired ASL/gloss-English training or evaluation data becomes available.

### 3.1 Current Dataset Boundary & Infeasibility Boundary
- **What Can Be Validated on the Current Dataset:**
  - Stationary sign stabilization and noise-flicker suppression on held signs.
  - Software fault-injection behavior and tracking recovery when the hand disappears from frame.
  - Steady-state duration thresholds on continuous held recordings.
- **What CANNOT Be Validated on the Current Dataset:**
  - True inter-sign transitions and coarticulation boundaries.
  - Multi-letter word segmentation (e.g., distinguishing `'L'` followed by `'L'` from a single held `'L'`).
  - Ballistic motion detection between consecutive distinct signs.
  - Natural hand disappearance distributions and ambient lighting degradation distributions.
  - Sentence-level grammar restructuring or ASL gloss-to-English translation.
- **Authoritative Rule:** M5 must **NOT** claim that an end-to-end sign-to-text pipeline is validated simply because temporal predictions on stationary signs exhibit high accuracy.

---

## 4. Scope and Non-Scope

### 4.1 In Scope for M5 Planning
1. Formal protocol definition for the `TemporalPredictionStream`.
2. Framework-independent design of the `TemporalDecoder` layer and candidate stabilization mechanisms.
3. Structural state-machine design for `SignSegmenter` (`sign_start`, `sign_active`, `sign_end`).
4. Immutable domain definitions for `DecodedSign` and `SignSequence`.
5. Architectural boundary, port contracts, and candidate paradigms for the `TranslationLayer`.
6. Data collection and annotation protocol for future continuous ASL datasets.
7. Multi-level leakage prevention and evaluation methodology (frame, segment, sequence, text).
8. Real-time streaming buffer management, partial hypotheses, and backpressure handling.
9. Comprehensive failure mode taxonomy and mitigation matrix.

### 4.2 Explicitly Out of Scope for M5 Planning
1. Writing Python source code or unit test implementations (deferred to future implementation authorization).
2. Implementing WebSocket or frontend UI changes.
3. Selecting, committing to, or training neural sequence-to-sequence translation models, hybrid pipelines, or integrating external proprietary LLM APIs.
4. Synthesizing artificial multi-letter sequences by splicing static frames.
5. Accessing, inspecting, or evaluating sequestered Signer D.
6. Committing or tagging code in the repository.

---

## 5. Stage 4 to M5 Interface Contract

M5 builds strictly on the verified outputs of Stage 4 M3 and M4. It consumes the standardized `TemporalSignPrediction` emitted by `TemporalModelPort`:

```python
# Authoritative Stage 4 M3/M4 Output Contract (backend/src/asl_translator/domain/temporal/models.py)
@dataclass(frozen=True, slots=True)
class TemporalSignPrediction:
    predicted_label: str
    window_id: str
    signer_id: str
    session_id: str
    sequence_id: str
    start_frame: int
    end_frame: int
    start_timestamp_ns: int
    end_timestamp_ns: int
    temporal_span_ms: float
    feature_schema_version: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
```

### 5.1 Guarantees from Stage 4:
- **Causal Progression:** Every emitted `TemporalSignPrediction` has strictly monotonic `end_frame` and `end_timestamp_ns`.
- **Probabilistic Calibration:** When `probabilities` is populated, $\sum_{k} p_k = 1.0 \pm 10^{-5}$ and $p_k \ge 0$.
- **Strict Sequestration:** Predictions from sealed signers (`SignerSplitDefinition.is_signer_sealed`) are blocked at model ingress; M5 is guaranteed to receive zero predictions from Signer D.

---

## 6. Temporal Prediction Stream Protocol

The input to the M5 subsystem is a continuous stream of prediction packets arriving at the video frame rate (target: 30 Hz, interval $\approx 33.3\text{ ms}$).

```
[ TemporalModelPort ]
        │
        ▼ (emits on each sliding window stride)
[ TemporalPredictionPacket ]
        │
        ├── Case 1: Active Hand Detected ──> Valid label, confidence, class probabilities
        ├── Case 2: Tracking Occlusion    ──> State: NO_HAND, probabilities: None
        └── Case 3: Degraded Landmark     ──> State: LOW_CONFIDENCE, confidence < threshold
```

### 6.1 Proposed Data Structure: `TemporalPredictionPacket`
```python
@dataclass(frozen=True, slots=True)
class TemporalPredictionPacket:
    """Standardized packet consumed by the Temporal Decoder."""
    packet_id: str
    frame_index: int                    # Terminal frame index of the evaluated window
    timestamp_ns: int                   # Terminal timestamp in nanoseconds
    delta_time_ms: float                # Interval since previous packet
    state: TemporalFrameState           # VALID, NO_HAND_DETECTED, LOW_CONFIDENCE, DROPPED
    prediction: TemporalSignPrediction | None  # Populated when state == VALID
```

---

## 7. Temporal Decoder Design & Candidate Mechanisms

The `TemporalDecoder` is a framework-independent streaming filter that accepts a sequence of `TemporalPredictionPacket` instances and produces a stabilized sequence hypothesis. Below is an objective, comparative analysis of candidate stabilization mechanisms.

```
Raw Prediction Stream: [ A, A, B*, A, A, A, T*, T, T, T, T, None, None, S, S, S ]
                                │           │              │
                    Temporal Decoder (Filters Jitter, Applies Hysteresis)
                                │           │              │
Stabilized Stream:     [ A, A, A,  A, A, A, ──, T, T, T, T, IDLE, IDLE, ──, S, S ]
(* denotes single-frame optical jitter / noise)
```

### 7.1 Detailed Evaluation of Stabilization Mechanisms

| Mechanism | Purpose | Input / Output | Key Assumptions | Failure Modes | Latency Impact | Real-Time Suitability | Evidence Required for Production |
|---|---|---|---|---|---|---|---|
| **1. Confidence Thresholding** | Reject ambiguous predictions | Input: $p_{\max} \in [0, 1]$<br>Output: Label or `ABSTAIN` | Model probabilities are well-calibrated across all signers. | Under-confident signers get dropped; overconfident wrong predictions pass through. | $0\text{ ms}$ (instantaneous) | Excellent (stateless) | Brier score $< 0.10$ and reliability diagram calibration across unseen signers. |
| **2. Dual-Threshold Hysteresis** | Prevent rapid flickering between adjacent classes | Input: Current class $c$, candidate $c'$<br>Output: State transition | A sign transition requires stronger evidence than maintaining an active sign. | Can delay transition to a rapid new sign if entry threshold is too high. | Variable: $0\text{ ms}$ on hold; $1–2$ frames on switch ($\sim 33–66\text{ ms}$) | High (standard finite-state machine) | Empirical grid sweep over $(\theta_{\text{enter}}, \theta_{\text{exit}})$ on transition validation data. |
| **3. Temporal Majority Voting** | Filter transient classification spikes | Input: Ring buffer of last $K$ predicted labels<br>Output: Modal label | Optical jitter is zero-mean and uncorrelated across consecutive frames. | Distorts rapid sign transitions; introduces systematic lag equal to $\lfloor K/2 \rfloor$ frames. | Fixed lag: $\approx \lfloor K/2 \rfloor \times 33.3\text{ ms}$ (e.g. $K=5 \to 66.7\text{ ms}$) | High | Verification that minimum sign dwell time strictly exceeds window $K$. |
| **4. Exponential Probability Smoothing (EMA)** | Smooth posterior vectors across time | Input: $\mathbf{p}_t$<br>Output: $\mathbf{s}_t = \alpha \mathbf{p}_t + (1-\alpha)\mathbf{s}_{t-1}$ | Class probability transitions are continuous rather than step functions. | High momentum ($\alpha \ll 1$) creates sluggish response; slow recovery from errors. | Continuous lag depending on smoothing factor $\alpha \in [0.6, 0.8]$. | High | Latency vs. jitter trade-off Pareto analysis on noisy streams. |
| **5. Minimum Duration Debounce** | Ensure a sign is physically held before emitting | Input: Candidate label duration $t_{\text{held}}$<br>Output: Emission event | Valid human signing maintains posture for at least $T_{\min} \approx 100–150\text{ ms}$. | Completely drops fast fingerspelling letters executed in $< 100\text{ ms}$. | Fixed commitment delay: $T_{\min} \approx 100–150\text{ ms}$. | Moderate (delays visual feedback) | Measurement of real-world fingerspelling duration distributions across signing speeds. |
| **6. Margin Gating ($p_{(1)} - p_{(2)}$)** | Suppress visually confusable classes | Input: Top-2 probabilities $p_{(1)}, p_{(2)}$<br>Output: Label if margin $\ge \Delta_{\min}$ | Low margin indicates unresolvable ambiguity (e.g., thumb occlusion in `T` vs `S`). | Induces chronic abstention for inherently close classes on some signers. | $0\text{ ms}$ | High | Margin distribution analysis per confusion pair (`S`/`T`, `U`/`V`). |
| **7. Explicit No-Hand / Gap Reset** | Cleanly terminate signs on hand drop | Input: MediaPipe tracking flag<br>Output: State reset if absent $\ge N$ frames | Hand retraction indicates the end of an utterance or word boundary. | Brief tracking dropouts ($1$ frame) cause premature segmentation cuts. | Tolerance window: $N \times 33.3\text{ ms}$ (typically $N=3 \to 100\text{ ms}$). | Essential | Missing-hand dropout distribution profiling on webcam feeds. |

### 7.2 Candidate Multi-Stage Decoding Strategy
The candidate decoding strategy for M5 combines three complementary mechanisms in series:
1. **Stage 1 (Probability EMA):** Smooth raw posterior vectors using EMA ($\alpha = 0.75$) to suppress frame-to-frame noise while preserving responsiveness.
2. **Stage 2 (Hysteresis & Margin Gating):** Maintain current sign if $p_{\text{current}} \ge 0.60$. Switch to candidate sign $c'$ only if $p_{c'} \ge 0.75$ AND $(p_{c'} - p_{(2)}) \ge 0.20$.
3. **Stage 3 (Debounce Confirmation):** Require candidate sign to remain dominant for at least $D_{\text{min}} = 3$ consecutive frames ($\approx 100\text{ ms}$) before transitioning the active sign state.

---

## 8. Sign Segmentation State Machine Design

Sign segmentation transforms the stabilized frame-level prediction stream into distinct temporal sign intervals characterized by three events: `sign_start`, `sign_active`, and `sign_end`.

```
                    ┌──────────────────────────────────────────────┐
                    │                   IDLE                       │
                    │         (No hand / Hand in rest)             │
                    └───────┬──────────────────────────────▲───────┘
                            │                              │
             Hand detected  │                              │ Hand lost > N frames
             p_max >= enter │                              │ or long neutral pause
                            ▼                              │
                    ┌──────────────────────────────┐       │
                    │          ACTIVATING          │       │
                    │ (Debounce counter < D_min)   ├───────┤
                    └───────┬──────────────────────┘       │
                            │                              │
         Sustained D_min    │                              │
         frames on label L  ▼                              │
                    ┌──────────────────────────────┐       │
                    │         SIGN_ACTIVE          │       │
                    │    (Emitting stabilized L)   │       │
                    └───┬──────────────────────▲───┘       │
                        │                      │           │
     Candidate switch   │                      │ Abort new │
     p_new >= enter     │                      │ candidate │
                        ▼                      │           │
                    ┌──────────────────────────┴───┐       │
                    │         TRANSITIONING        │       │
                    │  (Evaluating next gesture)   ├───────┘
                    └───────┬──────────────────────┘
                            │
                            │ Sustained D_min frames on L'
                            ▼
                    [ Finalize L -> Emit DecodedSign(L) ]
                    [ Begin new sign L' ]
```

### 8.1 State Definitions
1. **`IDLE`:** No active signing detected. Either no hand is present (`NO_HAND_DETECTED`) or the hand posture does not match any recognized sign with sufficient confidence.
2. **`ACTIVATING`:** A candidate sign has exceeded the entry confidence threshold $\theta_{\text{enter}}$, but has not yet met the minimum duration requirement ($D_{\min}$ frames).
3. **`SIGN_ACTIVE`:** The candidate sign has met the minimum duration requirement and is formally recognized as the active sign.
4. **`TRANSITIONING`:** The active sign confidence has dropped below $\theta_{\text{sustain}}$ or a competing sign has exceeded $\theta_{\text{enter}}$. The segmenter monitors whether this is a brief optical perturbation or a genuine transition to a new sign.

### 8.2 Boundary Events
- **`sign_start`:** Triggered when transitioning from `ACTIVATING` to `SIGN_ACTIVE`. The start timestamp is back-dated to the initial frame where the candidate sign first emerged.
- **`sign_active`:** Periodic telemetry emitted on each frame while in the `SIGN_ACTIVE` state.
- **`sign_end`:** Triggered when transitioning from `TRANSITIONING` to either `IDLE` (hand drop) or a new `SIGN_ACTIVE` state (letter-to-letter transition). Finalizes and emits an immutable `DecodedSign`.

### 8.3 Parameter Categorization: Calibration Basis vs. Data Requirements

Parameters governing decoding and segmentation fall into three distinct operational and evidentiary categories.

> [!WARNING]
> **Working defaults must not be mistaken for production-validated thresholds.** Static held-sign validation does not establish transition or segmentation performance.

#### Category A: Working Engineering Defaults (Operational Starting Points — NOT Production-Validated)
These parameters serve as operational starting configurations for architectural testing and software harnesses. They have **not** undergone empirical validation on continuous signing and must be recalibrated when continuous data becomes available.
- **`min_dwell_frames` ($D_{\min}$ starting default):** $3\text{ frames}$ ($\sim 100\text{ ms}$). Serves as initial debounce window.
- **`hand_loss_tolerance_frames` ($N_{\text{loss}}$ starting default):** $3\text{ frames}$ ($\sim 100\text{ ms}$). Serves as tracking loss hysteresis buffer.
- **`word_pause_threshold_ms` ($T_{\text{pause}}$ starting default):** $400.0\text{ ms}$. Serves as initial lexical pause cutoff.

#### Category B: Parameters Calibratable on Currently Available Held-Sign Data
These parameters can be tuned using the existing static held-sign validation partition (Signer B). However, **calibration on held signs validates only steady-state behavior and noise rejection on isolated postures, not transition dynamics.**
- **$\theta_{\text{enter}}$ (Entry Confidence Threshold):** Default $0.75$. Calibratable against held-sign confidence distributions to ensure confident activation without excessive false rejects.
- **$\theta_{\text{sustain}}$ (Sustain Confidence Threshold):** Default $0.55$. Calibratable against intra-clip stability to prevent premature dropping of active postures.
- **$\Delta_{\text{margin}}$ (Top-2 Margin Threshold):** Default $0.20$. Calibratable against static confusion pairs (e.g. `S`/`T`, `U`/`V`) to suppress ambiguous classifications.
- **Held-Sign Tremor Tolerance:** Calibratable against intra-clip landmark jitter on stationary recordings.

#### Category C: Parameters Requiring Future Continuous Data (Dataset C)
These parameters govern inter-sign dynamics and **strictly require continuous signing data for empirical calibration and validation.**
- **$D_{\min}$ for Natural Signing Speeds:** Minimum dwell time across varying signing cadences. Cannot be validated on static held clips where postures are maintained for $>1000\text{ ms}$.
- **Inter-Sign Transition Durations:** Physical time required for the hand to transition between distinct phonemes/letters.
- **$T_{\text{pause}}$ (Word Pause Duration Distribution):** Natural inter-word vs. intra-word pause distributions.
- **Ballistic Bounce & Repeated-Sign Thresholds:** Kinematic velocity profiles required to detect double letters (e.g. `'LL'`) without an intervening rest posture.
- **Natural Hand-Loss Distributions ($N_{\text{loss}}$):** Controlled fault injection can test implementation robustness, but it does not establish the natural distribution of hand disappearance. Natural hand-loss behavior requires continuous validation data.

---

## 9. Sign Sequence Domain Model

The output of the sign segmenter is an immutable domain object representing a finalized sign event, which is then collated into an immutable sign sequence.

```python
# Pure Standard-Library Domain Model (backend/src/asl_translator/domain/translation/models.py)
from dataclasses import dataclass
from typing import Sequence

@dataclass(frozen=True, slots=True)
class DecodedSign:
    """An immutable, finalized sign event extracted from the video stream."""
    sign_id: str                        # UUID uniquely identifying this decoded event
    label: str                          # Recognized sign class (e.g., 'A', 'B', 'SPACE')
    start_timestamp_ns: int             # Monotonic capture timestamp at sign start
    end_timestamp_ns: int               # Monotonic capture timestamp at sign finalization
    start_frame: int                    # Initial video frame index
    end_frame: int                      # Terminal video frame index
    mean_probability: float             # Mean probability score across active frames
    min_probability: float              # Minimum probability score during active interval
    frame_count: int                    # Total video frames spanned by this sign
    model_version: str                  # Provenance: model bundle used for inference
    schema_version: str                 # Provenance: feature schema version (e.g., "4.0.0")

    @property
    def duration_ms(self) -> float:
        """Physical duration of the sign gesture in milliseconds."""
        return max(0.0, (self.end_timestamp_ns - self.start_timestamp_ns) / 1_000_000.0)


@dataclass(frozen=True, slots=True)
class SignSequence:
    """An immutable, chronologically ordered sequence of decoded sign events."""
    sequence_id: str                    # Unique identifier for the signing session/utterance
    signer_id: str                      # Signer identifier for provenance
    signs: tuple[DecodedSign, ...]      # Strictly ordered sequence of decoded signs
    is_final: bool                      # True if sequence has terminated (e.g. hand dropped)

    @property
    def token_sequence(self) -> tuple[str, ...]:
        """Convenience accessor for token strings."""
        return tuple(s.label for s in self.signs)

    @property
    def total_duration_ms(self) -> float:
        """Total duration spanned from start of first sign to end of last sign."""
        if not self.signs:
            return 0.0
        return max(0.0, (self.signs[-1].end_timestamp_ns - self.signs[0].start_timestamp_ns) / 1_000_000.0)
```

### 9.1 Handling Repeated Signs vs. Accidental Duplicate Emissions
A critical responsibility of sequence construction is distinguishing between two fundamentally different phenomena:
1. **Accidental Duplicate Emission:** Spurious consecutive emissions of the identical sign token caused by decoder instability, brief optical tracking jitter, or noisy boundary transitions. These are software defects and must be suppressed by hysteresis sustain thresholds ($\theta_{\text{sustain}}$), debounce windows ($D_{\min}$), and transition gap requirements.
2. **Legitimate Repeated Signs:** Consecutive identical signs intentionally articulated by the signer (e.g. fingerspelling double letters like `'LL'` in `'HELLO'`). These represent genuine linguistic information and must be preserved. They are detected via physical articulation cues such as lateral displacement, vertical ballistic bounce (velocity dip and re-acceleration), or an intervening relaxation gap.

### 9.2 Invariants Enforced by Domain Constructors
1. **Strict Monotonicity & Ordered Construction:** For all $i \in [0, N-2]$, $\text{signs}[i].\text{end\_timestamp\_ns} \le \text{signs}[i+1].\text{start\_timestamp\_ns}$. Overlapping sign events are structurally prohibited. Accidental duplicate emissions are prevented by the decoder state machine, while legitimate repeated signs are preserved with distinct timestamps.
2. **Strict Positivity:** `duration_ms` $\ge 0.0$ and `frame_count` $\ge 1$.
3. **Label Integrity:** `label` must belong to the approved project vocabulary ($\{A\dots Y\} \setminus \{J, Z\} \cup \{\text{SPACE}\}$).
4. **Deterministic Hashability & Immutability:** Uses `frozen=True` and `slots=True`, ensuring value-object semantics and hashability for memoization.
5. **Decoupled Semantics:** Contains zero natural language text, linguistic assumptions, or grammatical tokens.

---

## 10. Translation Layer & Architectural Boundaries

The `TranslationLayer` represents the boundary between discrete computer-vision sign tokens and natural language text. It consumes an immutable `SignSequence` and produces a `TranslationResult`.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Hexagonal Layering Boundary                      │
├─────────────────────────────────────────────────────────────────────────────┤
│  [ Domain: SignSequence ] ──(tuple of DecodedSigns)                         │
│             │                                                               │
│             ▼                                                               │
│  [ Application Port: TranslationPort ]                                      │
│             │                                                               │
│             ▼                                                               │
│  [ Infrastructure Adapter: RuleBased / Statistical / Neural / LLM Adapter ] │
│             │                                                               │
│             ▼                                                               │
│  [ Domain: TranslationResult ] (Target text, validation_state, latency)      │
└─────────────────────────────────────────────────────────────────────────────┘
```

> [!IMPORTANT]
> **Translation Architecture Neutrality:** The current held-sign dataset and Stage 4 M4 empirical results do **NOT** provide empirical support for selecting any one translation architecture. The first future implementation must establish a deterministic baseline through `TranslationPort`. Statistical (N-gram / noisy-channel), neural seq2seq, LLM-based, and hybrid architectures remain candidate approaches for future evaluation once continuous sequence data is available. An LLM component is an optional future enhancement requiring separate empirical justification (cost, latency, hallucination risk vs. accuracy gain).

### 10.1 Application Port Definition: `TranslationPort`
```python
# backend/src/asl_translator/application/ports/translation.py
from typing import Protocol, runtime_checkable
from asl_translator.domain.translation.models import SignSequence, TranslationResult

@runtime_checkable
class TranslationPort(Protocol):
    """Abstract port for sign-sequence to natural language text translation."""

    def translate(self, sequence: SignSequence) -> TranslationResult:
        """Translate a validated SignSequence into natural language text."""
        ...
```

### 10.2 Domain Output Entity: `TranslationResult`
```python
@dataclass(frozen=True, slots=True)
class TranslationResult:
    """Immutable result of translating a SignSequence."""
    translation_id: str                 # Unique translation event ID
    sequence_id: str                    # ID of the source SignSequence
    text: str                           # Translated natural language text
    is_partial: bool                    # True if translation is streaming/incomplete
    engine_name: str                    # Name of translation engine (e.g., "RuleBasedAssembler")
    latency_ms: float                   # Execution latency in milliseconds
    validation_state: str               # Structural/semantic validation state (e.g., "VALIDATED", "FALLBACK", "UNVALIDATED")
    metadata: dict[str, str]            # Provenance & engine-specific metrics (e.g., dictionary_match, token_count)
```

#### Architectural Rationale for Confidence Semantics
A generic scalar float confidence score across heterogeneous translation engines (rule-based dictionary lookup, statistical n-gram, neural seq2seq, LLM) is semantically ill-defined and misleading. Rule-based engines produce binary dictionary matches, statistical models produce sequence probabilities, neural models produce beam scores, and LLMs produce no standardized confidence metric. Therefore, confidence semantics must be engine-specific and carried in `metadata` or represented via explicit `validation_state` (e.g. `"VALIDATED"`, `"FALLBACK"`, `"UNVALIDATED"`).

---

## 11. Comparative Evaluation of Candidate Translation Architectures

Below is an objective comparison of five candidate translation architectures across ten engineering criteria. No architecture is chosen a priori based on hype; selection must be grounded in dataset characteristics and latency budgets.

> [!NOTE]
> M5 translation architecture planning is strictly centered on fingerspelling sequence assembly, word reconstruction, and basic lexical mapping. Full ASL grammatical restructuring is explicitly deferred to future stages when paired continuous ASL corpora become available.

| Evaluation Criterion | A. Rule-Based Fingerspelling Assembler | B. Statistical N-Gram / Noisy-Channel Model | C. Neural Seq2Seq (Encoder-Decoder Transformer) | D. Constrained LLM Translation (Few-Shot Prompted) | E. Hybrid Architecture (Rule Assembler + LLM Polish) |
|---|---|---|---|---|---|
| **1. Primary Domain Fit** | Fingerspelled words & characters | Fingerspelling with optical character error correction | Continuous gloss-to-sentence translation | ASL gloss syntax to fluent English sentences | Fingerspelling word assembly with downstream grammatical expansion |
| **2. Training Data Requirement** | Zero parallel data (lexicon / dictionary only) | Moderate ($10\text{k} - 50\text{k}$ text sentences) | Massive parallel corpus ($100\text{k}+$ paired ASL-English sentences) | Zero domain training data (requires prompt engineering & examples) | Dictionary for Level 1; minimal prompt engineering for Level 2 |
| **3. Grammar Handling** | None (direct concatenation) | Limited (local n-gram transitions) | Potential for end-to-end alignment (requires continuous parallel corpus) | Potentially supports natural-language restructuring when sufficient paired ASL/gloss-English training or evaluation data becomes available; unverified on current fingerspelling domain | Separates character/word assembly from downstream sentence restructuring if grammatical gloss data is provided |
| **4. Error Robustness** | Low (single letter typo breaks dictionary lookup) | High (Levenshtein distance / Viterbi beam search fixes typos) | Moderate (can hallucinate fluent completions from noisy tokens) | High (naturally corrects minor spelling slips in context) | High (Levenshtein candidate generation fed into LLM) |
| **5. CPU Latency** | $< 0.1\text{ ms}$ (architectural estimate) | $1.0 - 5.0\text{ ms}$ (architectural estimate) | $20.0 - 100.0\text{ ms}$ (architectural estimate) | $200.0 - 1000.0\text{ ms}+$ (network / GPU bound estimate) | Level 1: $<1\text{ ms}$; Level 2: Async background ($\sim 500\text{ ms}$, architectural estimate) |
| **6. Determinism & Traceability** | Deterministic | Deterministic (beam search) | Deterministic (greedy / beam search) | Non-deterministic (temperature $> 0$) | Level 1 is deterministic; Level 2 is bounded |
| **7. Hallucination Risk** | Zero (cannot invent words) | Low (bounded by lexicon) | Moderate (generates fluent falsehoods) | High (invents entities not signed without strict constraints) | Guarded (LLM restricted to phrasing recognized tokens) |
| **8. Deployment Complexity** | Low (pure Python / trie structure) | Moderate (SymSpell / KenLM library) | High (ONNX / PyTorch runtime, model weights $100\text{MB}+$) | Very High (external API key, network dependency, cost per token) | Moderate (local rule engine + optional decoupled cloud adapter) |
| **9. Real-Time Streaming** | Instant character-by-character update | Instant word-by-word update | Poor (requires complete sentence boundary) | Poor (sentence completion required; high latency per call) | Instant partial text (Level 1); async sentence refinement (Level 2) |
| **10. Status in Milestone Planning** | Candidate baseline for deterministic fingerspelling assembly | Candidate for statistical spelling correction | Infeasible on current data (deferred pending continuous parallel corpus) | Candidate for contextual text post-processing (optional future evaluation) | Candidate Architecture for Future Evaluation |

### 11.1 The Role and Six Architectural Invariants for LLMs in Sign Translation
If an LLM component is evaluated or integrated into the translation pipeline as an optional adapter, it must be governed by six strict architectural invariants:
1. **`SignSequence` is Authoritative:** The LLM never sees, receives, or processes raw landmarks, sliding windows, or frame probabilities. Recognition belongs exclusively to upstream vision and temporal layers.
2. **Bounded Token Input Only:** Input to the LLM consists solely of bounded, recognized token sequences with posterior probability metadata from finalized `DecodedSign` events.
3. **No Recognition Manipulation:** The LLM cannot create, delete, modify, or reinterpret recognition events. It cannot overturn the computer vision classifier.
4. **Structural Output Validation:** The LLM's output must pass structural validation (strict JSON schema, bounded vocabulary, entity check) before being accepted.
5. **Preserved Provenance:** Provenance must be retained: both raw tokens and translated text are preserved, logged, and exposed to consumers for complete auditability.
6. **Deterministic Fallback / Abstention:** On validation failure, network timeout, schema mismatch, or hallucination detection, the system MUST automatically fall back to deterministic rule-based assembly or abstain per adapter policy.

---

## 12. Minimum Future Dataset Protocol for M5 Validation

Because the current dataset is strictly static, genuine empirical validation of the M5 temporal decoding and translation pipeline requires the collection of a new **Continuous ASL Dataset (Dataset C)**.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    Future Continuous ASL Dataset Specification              │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1. Video Modality      │ Native RGB video >= 30 FPS, >= 1080p, fixed camera │
│ 2. Hardware Timestamps │ Monotonic hardware capture clock (timestamp_ns)     │
│ 3. Participant Cohort  │ >= 10 fluent Deaf/ASL signers (diverse hand sizes) │
│ 4. Utterance Corpus    │ Continuous fingerspelling: single words, pangrams, │
│                        │ numbers, and common ASL conversational phrases     │
│ 5. Speed Variation     │ Natural signing, rapid fingerspelling, slow/careful│
│ 6. Pause Distributions │ Explicit natural pauses between words (300-1000ms) │
│ 7. Ground-Truth Labels │ Micro-annotations: (start_ms, end_ms, sign_label)  │
│                        │ Transition intervals: (start_ms, end_ms, TRANSITION│
│                        │ Neutral intervals: (start_ms, end_ms, NEUTRAL)     │
│ 8. Signer Sequestration│ Train: Signers S1-S6; Val: S7-S8; Test: S9-S10     │
│                        │ (Signer D remains permanently sealed in vault)     │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 13. Multi-Level Leakage Prevention Controls

Cross-signer and temporal leakage are catastrophic failure modes in sequence translation pipelines. M5 establishes five explicit leakage barriers:

```
[ Ingestion Level ]  ──> Barrier 1: Signer Cohort Isolation (Split by Signer ID)
          │
[ Video Clip Level ] ──> Barrier 2: Whole-Clip Boundary Isolation (Zero cross-clip windows)
          │
[ Feature Level ]    ──> Barrier 3: Causal-Only Normalization (Zero future statistics)
          │
[ Sequence Level ]   ──> Barrier 4: Window Boundary Quarantine (No overlap across pauses)
          │
[ Translation Level ]──> Barrier 5: Target Text Decoupling (No target text in model ingress)
```

1. **Signer Leakage Barrier:** Complete sequence clips from a signer belong exclusively to that signer's partition. Signer D remains permanently sealed under the deterministic domain-level invariant.
2. **Overlapping-Window Leakage Barrier:** Sliding windows ($W=12$, stride $S=1$) generated from video clips must never cross split boundaries. Windows from validation clips are strictly isolated from training batches.
3. **Temporal Normalization Leakage Barrier:** All normalization operations (landmark centering, scaling, velocity EMA) must be strictly causal ($t \le T_{\text{current}}$). Global normalization computed over an entire video clip is strictly prohibited.
4. **Transition Leakage Barrier:** Boundary ground truth annotations cannot be fed into the model during inference. The segmenter must determine transitions solely from causal predictions.
5. **Translation-Target Leakage Barrier:** Vocabulary frequency priors or language model training corpora must not be fitted on the test partition's reference translations.

---

## 14. Evaluation Methodology

M5 evaluation operates across five distinct abstraction layers. Frame-level accuracy must never be substituted for sequence-level translation fidelity.

```
Level 1: Frame-Level Telemetry    ──> Optical jitter, tracking confidence, latency
Level 2: Window-Level Inference   ──> Macro F1, worst-class recall, Brier score (M4 scope)
Level 3: Segment-Level Detection  ──> Boundary IoU, start/end error, over-segmentation
Level 4: Sequence-Level Tokens    ──> Edit distance, Sign Error Rate (SER), exact match
Level 5: Text Translation        ──> Word Error Rate (WER), BLEU, chrF, semantic accuracy
```

### 14.1 Bootstrap Uncertainty Estimation
All sequence and translation metrics must be reported with 95% confidence intervals derived from **paired, stratified clip-level bootstrapping** (minimum 1,000 resamples). Resampling must occur at the whole-utterance level, preserving the internal correlation structure of temporal windows.

---

## 15. Candidate Evaluation Metrics

Below is the candidate metrics catalog for M5. Metrics are strictly separated into **Diagnostic**, **Experimental**, and **Proposed Production Gates**.

| Level | Metric Name | Mathematical Definition | Role | Acceptance Target (Proposed) |
|---|---|---|---|---|
| **Segmentation** | **Boundary Temporal Jitter** | $\sigma(t_{\text{detected}} - t_{\text{ground\_truth}})$ across sign transitions | Diagnostic | $\le 45.0\text{ ms}$ ($\approx 1.5\text{ frames}$) |
| | **Over-Segmentation Rate** | $\frac{\text{Spurious Splits (Insertions)}}{\text{True Sign Count}}$ | Experimental | $\le 3.0\%$ |
| | **Under-Segmentation Rate** | $\frac{\text{Merged Signs (Deletions)}}{\text{True Sign Count}}$ | Experimental | $\le 2.0\%$ |
| | **Boundary IoU** | $\frac{|T_{\text{pred}} \cap T_{\text{true}}|}{|T_{\text{pred}} \cup T_{\text{true}}|}$ for active sign intervals | Experimental | $\ge 0.75$ |
| **Sequence** | **Sign Error Rate (SER)** | $\frac{S + D + I}{N_{\text{reference}}}$ (Substitutions, Deletions, Insertions) | **Proposed Gate 1** | $\mathbf{\le 10.0\%}$ on unseen validation signers |
| | **Sequence Exact Match** | $\frac{1}{M}\sum_{m=1}^M \mathbb{I}(\hat{\mathbf{s}}_m = \mathbf{s}_m)$ | Experimental | Informational (context-dependent) |
| | **False Transition Trigger Rate** | $\frac{\text{Spurious Emissions in Transitions}}{\text{Total Transition Intervals}}$ | **Proposed Gate 2** | $\mathbf{\le 5.0\%}$ |
| **Translation** | **Word Error Rate (WER)** | $\frac{S_{\text{word}} + D_{\text{word}} + I_{\text{word}}}{N_{\text{words}}}$ against reference English | **Proposed Gate 3** | $\mathbf{\le 15.0\%}$ (for fingerspelled text) |
| | **Character-Level chrF** | Character n-gram F-score on translated text | Experimental | $\ge 0.85$ |
| | **BLEU-4** | Modified n-gram precision with brevity penalty | Experimental | Informational for fingerspelling |
| **Engineering** | **Streaming Frame Latency** | $L_{\text{feat}} + L_{\text{inf}} + L_{\text{dec}} + L_{\text{seg}}$ | **Proposed Gate 4** | **$< 5.0\text{ ms}$ (P95)** on single-thread CPU *(Architectural target — not experimentally validated; incorporates M4 validated model latency $0.529\text{ ms}$ + estimated feature/decoder/segmenter overhead)* |
| | **Translation Step Latency** | Latency to emit partial/final text from sequence | Proposed Gate 5 | $< 10.0\text{ ms}$ (Rule) / $< 500\text{ ms}$ (LLM Async) *(Architectural target — not experimentally validated)* |
| | **Memory Footprint** | Peak RAM consumption of temporal buffer & decoder | Proposed Gate 6 | $< 50.0\text{ MB}$ above baseline |

---

## 16. Real-Time Streaming Architecture

The real-time streaming pipeline integrates with the existing FastAPI WebSocket server without blocking the async event loop.

```
[ Camera Stream (Browser / Client) ]
        │  WebSocket Frame Packet (JPEG / Binary Landmarks)
        ▼
[ FastAPI WebSocket Endpoint (/ws/recognition/temporal) ]
        │
        ▼
[ Stage 2: MediaPipe Hand Landmarker ] (< 15 ms, measured upstream reference)
        │
        ▼
[ Stage 3: Geometric Feature Extractor (111-D) ] (< 0.1 ms, measured Stage 3 reference)
        │
        ▼
[ Stage 4: Temporal Sliding Window Buffer (W=12) ] (Ring Buffer, O(1))
        │
        ▼
[ Stage 4: TemporalMLP Inference Adapter ] (0.529 ms mean, experimentally validated in M4)
        │
        ▼ (TemporalSignPrediction Stream)
[ Stage 4 M5: Temporal Decoder (EMA + Hysteresis) ] (< 0.05 ms, architectural estimate — not experimentally validated)
        │
        ▼ (Stabilized State Stream)
[ Stage 4 M5: Sign Segmenter (State Machine) ] (< 0.05 ms, architectural estimate — not experimentally validated)
        │
        ├── Event A: sign_active ──> Emit Partial Token Telemetry to Client
        │
        └── Event B: sign_end    ──> Append to SignSequence Buffer
                                             │
                                             ▼
                                  [ M5: Translation Assembler ] (< 0.5 ms, architectural estimate — not experimentally validated)
                                             │
                                             ▼
                                  [ WebSocket Outbound Message ]
                                  {
                                    "type": "translation_update",
                                    "partial_tokens": ["C", "A"],
                                    "stable_text": "CAT",
                                    "latency_ms": 1.2
                                  }
```

### 16.1 Streaming Concurrency & Backpressure Policy
1. **Zero Thread-Blocking:** Feature extraction, temporal inference, decoding, and rule-based translation execute synchronously within the async worker thread because total CPU execution time is estimated at $< 2.0\text{ ms}$ (*architectural estimate — not experimentally validated*; incorporates M4 validated model latency $0.529\text{ ms}$; well below the $33.3\text{ ms}$ inter-frame budget).
2. **Decoupled LLM Translation:** If an external neural or LLM translation engine is evaluated, it must be dispatched to a background `asyncio.Task` with a sequence revision counter. If a new sign arrives while the background task is processing, the prior task is cancelled or superseded, preventing pipeline stalls.
3. **Frame Drop Handling:** If network transport or camera capture stalls such that $\Delta t > 200\text{ ms}$, the temporal window buffer and segmenter state are automatically flushed to prevent computing corrupted velocity spikes.

---

## 17. Comprehensive Failure Modes & Engineering Mitigations

The table below catalogs 17 critical failure modes across detection signals, system responses, user-visible behaviors, recovery strategies, and testability status.

| # | Failure Mode | Detection Signal | System Response | User-Visible Behavior | Recovery Strategy | Testable on Current Data? |
|---|---|---|---|---|---|---|
| **1** | **False Sign Activation** | Spurious high confidence during random hand motion | Gated by hysteresis $\theta_{\text{enter}}$ and margin check | UI displays no letter or displays brief transient | Require minimum dwell time $D_{\min} \ge 3$ frames | **Partial** (can test on noise frames) |
| **2** | **Missed Sign** | Rapid fingerspelling letter held for $< D_{\min}$ | Segmenter treats letter as transient noise | Letter omitted from sequence | Adaptive debounce: lower $D_{\min}$ if optical velocity is high | **No** (requires fast continuous data) |
| **3** | **Repeated Sign Collapse** | Double letters (e.g. `'LL'` in `"HELLO"`) have no gap | Continuous high confidence on single class | Single letter emitted (`"HELO"`) | Ballistic bounce detector: segment on brief velocity dip or lateral shift | **No** (requires double-letter data) |
| **4** | **Premature Finalization** | Hand twitches slightly during held sign | Segmenter emits `sign_end` prematurely | Duplicate letter emitted (`"CCAATT"`) | Hysteresis sustain threshold $\theta_{\text{sustain}} = 0.55$; bridge dropouts $< 2$ frames | **Yes** (testable on held-sign tremor) |
| **5** | **Delayed Finalization** | Transition to next sign requires $>150\text{ ms}$ to register | Segmenter delays emitting previous sign | Sluggish UI responsiveness | Asymmetric hysteresis: aggressive transition trigger on high velocity | **No** (requires transition data) |
| **6** | **Unstable Prediction** | Rapid oscillation between close classes (`S`/`T`) | Top-2 margin $< \Delta_{\text{margin}}$ | UI displays amber "Uncertain" state | Emit explicit `ABSTAIN("AMBIGUOUS_GESTURE")` | **Yes** (testable on `S`/`T` static data) |
| **7** | **Hand Disappearance** | MediaPipe reports `is_hand_detected == False` | Retain state for $N_{\text{loss}}=2$ frames, then flush | UI displays "Hand Lost"; finalizes current word | Graceful finalization; auto-insert space after $500\text{ ms}$ absence | **Partial** (fault injection tests software robustness; natural hand-loss distribution requires continuous data) |
| **8** | **Low-Confidence Stream** | Ambient lighting degrades landmark detection | Landmark confidence $< 0.5$ | UI prompts user: "Improve lighting / reposition hand" | Temporal buffer freezes state update; prevents corrupted inferences | **Partial** (synthetic noise tests fallback paths; natural lighting variations require continuous multi-signer data) |
| **9** | **Unknown Sign** | Signer executes gesture outside 24-letter vocabulary | All class posteriors $< 0.40$ | UI displays neutral dot `•` | Explicit null/background state; abstain from sequence emission | **Partial** (testable on numbers/J/Z) |
| **10** | **Transition Confusion** | Hand passes through intermediate shape (e.g. `O` $\to$ `E` passes `C`) | Intermediate class peaks for 1 frame | Transient flicker on intermediate letter | Debounce $D_{\min} = 3$ filters all single-frame transit shapes | **No** (requires transition video) |
| **11** | **Signer Hand-Size Variation** | Small/large hands shift relative coordinates | Feature norms deviate from training signers | Systematic recall drop on specific signs | Scale-invariant normalization in Stage 2/3 eliminates hand-span bias | **Yes** (tested on cross-signer B) |
| **12** | **Rapid Signing** | Signing rate $> 5\text{ signs/sec}$ | Sign dwell time drops to $\sim 66\text{ ms}$ | Dropped letters | Stride reduction ($S=1$); multi-scale temporal pooling | **No** (requires rapid continuous data) |
| **13** | **Slow / Hesitant Signing** | Signer pauses mid-word while thinking | Hand held stationary for $> 2000\text{ ms}$ | System does not know if word has ended | Extended pause timeout ($T_{\text{pause}} = 800\text{ ms}$) before word cut | **Yes** (testable on held clips) |
| **14** | **Pause Between Signs** | Signer drops hand between words | Hand velocity drops or moves to rest position | Automatic space `' '` token emitted | Space token emitted when hand rests in neutral region for $400\text{ ms}$ | **No** (requires natural sentence video) |
| **15** | **Translation Ambiguity** | Sequence of letters matches multiple words (`"THN"`) | Trie search identifies multiple completions | UI displays top completion with low confidence | Beam search over lexicon with character n-gram prior | **Yes** (testable on simulated text) |
| **16** | **LLM Hallucination** | LLM invents facts not present in sign sequence | Output semantic validation check fails | Discrepancy between raw tokens and English text | Strict prompt grounding; fallback to deterministic rule assembler | **Yes** (testable via unit tests) |
| **17** | **Retroactive Correction** | New letter disambiguates prior ambiguous word | Translation engine revises partial hypothesis | UI updates live text dynamically with subtle animation | Sequence revision counter (`revision_id`); client replaces partial line | **Yes** (testable on streaming harness) |

---

## 18. Configuration Strategy

All decoder, segmenter, and translation parameters must be managed via a centralized, immutable Pydantic configuration class adhering to existing project settings conventions (`backend/src/asl_translator/config/`):

```python
# Proposed Configuration Schema (backend/src/asl_translator/config/settings.py)
class TemporalDecoderSettings(BaseSettings):
    """Configuration for temporal decoding and stabilization."""
    ema_alpha: float = Field(0.75, ge=0.1, le=1.0, description="Posterior EMA smoothing weight")
    enter_threshold: float = Field(0.75, ge=0.5, le=1.0, description="Confidence threshold to enter a sign")
    sustain_threshold: float = Field(0.55, ge=0.3, le=0.9, description="Confidence threshold to sustain active sign")
    margin_threshold: float = Field(0.20, ge=0.0, le=0.5, description="Min margin between top-2 class probabilities")
    min_dwell_frames: int = Field(3, ge=1, le=10, description="Debounce confirmation window in frames")
    hand_loss_tolerance_frames: int = Field(3, ge=1, le=10, description="Frames before tracking loss triggers IDLE")
    word_pause_threshold_ms: float = Field(400.0, ge=100.0, le=2000.0, description="Pause duration triggering word boundary")
    translation_engine: str = Field("rule_based", regex="^(rule_based|statistical|hybrid)$")
```

---

## 19. Architectural Compatibility Matrix

| Project Subsystem | Interface Point | Compatibility Guarantees |
|---|---|---|
| **Stage 2 Computer Vision** | `NormalizedHand` Stream | 100% compatible. Consumes existing landmark validation and handedness attributes without modification. |
| **Stage 3 Static ML** | `GeometricFeatureExtractorV4` | 100% compatible. Reuses 111-D feature vector; preserves existing static classifiers untouched. |
| **Stage 4 M1/M2 Windowing** | `TemporalWindow` & `TemporalFrameInput` | 100% compatible. Consumes validated causal window stream directly. |
| **Stage 4 M3/M4 Temporal Models** | `TemporalModelPort` & `TemporalSignPrediction` | 100% compatible. Extends `TemporalSignPrediction` outputs with decoder state machine. |
| **FastAPI WebSocket Layer** | `/ws/recognition/temporal` | 100% compatible. Transports structured JSON payloads containing token hypotheses and latency telemetry. |
| **Frontend UI (React 19 / Vite)** | `useHandLandmarkDetection` / WebSocket client | 100% compatible. Client renders streaming tokens and translated text in real time. |

---

## 20. Security, Safety & Governance Protocols

1. **Deterministic Domain-Level Sequestration Invariant:** Signer D remains sequestered under `SignerSplitDefinition.is_signer_sealed(signer_id)`. The decoder and translation layer inherit this check; any sequence bearing `signer_id == "D"` triggers an immediate hard exception (`SignerSequestrationError`).
2. **Zero In-Memory Credential Leakage:** No API keys, cloud tokens, or external credentials are baked into translation adapters. All external adapters use environment-variable injection with strict null-fallbacks.
3. **Traceable Model Provenance:** Every `DecodedSign` and `TranslationResult` carries immutable provenance fields (`model_version`, `schema_version`, `engine_name`, `timestamp_ns`), enabling complete auditability.
4. **Input Sanitation & Injection Defense:** When translation adapters pass tokens to external language models, input strings are strictly validated against an approved vocabulary regex (`^[A-Y ]+$`), completely preventing prompt injection or jailbreak payloads.

---

## 21. Open Architectural & Empirical Questions

1. **Question 1 (Double-Letter Ballistics):** In natural continuous fingerspelling, Deaf signers execute repeated letters (e.g. `'LL'`, `'EE'`) via a slight lateral displacement or subtle vertical bounce without fully relaxing the hand. Can landmark velocity peaks reliably segment double letters, or is an explicit duration threshold required?
2. **Question 2 (Optimal Inter-Word Pause):** What physical pause duration ($T_{\text{pause}}$) best distinguishes a natural between-word boundary from a signer hesitating mid-word while thinking? (Requires empirical distribution analysis on future Dataset C).
3. **Question 3 (Translation Engine Trade-off):** For fingerspelled ASL, does a statistical n-gram model with Levenshtein fuzzy matching provide sufficient accuracy to eliminate the latency and cost of an LLM altogether?
4. **Question 4 (Partial Hypothesis Revocation):** How should the WebSocket API communicate retroactive sequence corrections to the frontend (e.g. when letter $t+1$ disambiguates word $t$) without causing jarring visual jitter in the user interface?

---

## 22. Milestone Implementation Boundaries

To preserve strict governance, M5 is divided into clear milestone boundaries:

### M5 Planning (Current Milestone — This Document)
- Architectural design, interface definitions, candidate comparisons, dataset specifications, failure mode analysis.
- **Zero code, zero models, zero experiments, zero tags.**

### Future M5 Implementation (Requires Explicit Lead Authorization)
- Focus strictly on establishing the deterministic baseline pipeline:
  - Implement `TemporalPredictionPacket` contract.
  - Implement `TemporalDecoder` (EMA smoothing, dual-threshold hysteresis, debounce).
  - Implement `SignSegmenter` state machine (`IDLE`, `ACTIVATING`, `SIGN_ACTIVE`, `TRANSITIONING`).
  - Implement `DecodedSign` and `SignSequence` immutable domain models.
  - Implement `TranslationPort` application port.
  - Implement deterministic `RuleBasedTranslationAdapter` (lexicon/dictionary lookup and word assembler).
  - Implement unit and regression tests for decoding, segmentation, and translation on synthetic streams and held-sign validation data.
- **Explicit Boundary:** Future M5 implementation will **NOT** commit to an LLM, hybrid, or neural translation architecture. No training of continuous neural translation models; no continuous dataset collection.

### Future Stage 5 / Stage 6 Milestones (Deferred)
- Continuous ASL video collection (Dataset C) and annotation.
- Continuous validation of segmentation algorithms ($D_{\min}$, $T_{\text{pause}}$, ballistic bounce).
- Continuous sequence recognition (CSR) experiments.
- Empirical evaluation of candidate translation adapters (statistical n-gram, neural seq2seq, constrained LLM).
- Optional statistical, neural, or LLM adapter selection grounded in empirical evidence.
- Blind external benchmark on sequestered Signer D.

---

## 23. Milestone Entry & Completion Gate Checklist

- [x] **Hexagonal Architecture Preserved:** Pure domain value objects, explicit application ports, decoupled infrastructure adapters.
- [x] **Conceptual Taxonomy Clarified:** Distinct definitions for static classification, temporal classification, stabilization, segmentation, sequence construction, and translation.
- [x] **Empirical Scope Explicitly Bounded:** Explicitly acknowledges that current dataset is stationary and cannot validate continuous transitions or natural translation.
- [x] **Candidate Mechanisms Evaluated:** Detailed analysis of 7 decoder mechanisms and 5 translation architectures without premature selection.
- [x] **State Machine Formulated:** Complete specification of `IDLE`, `ACTIVATING`, `SIGN_ACTIVE`, `TRANSITIONING` and boundary events.
- [x] **Future Dataset Protocol Specified:** Rigorous specifications for continuous video, hardware clocks, micro-annotations, and signer separation.
- [x] **Multi-Level Leakage Addressed:** Signer, clip, window, sequence, and target text leakage barriers established.
- [x] **Metrics Categorized:** Diagnostic, experimental, and proposed production gates delineated.
- [x] **Streaming Architecture Mapped:** Real-time streaming latency budget mapped with explicit distinction between M4 validated inference latency ($0.529\text{ ms}$) and M5 architectural estimates.
- [x] **Failure Modes Cataloged:** 17 failure modes analyzed with concrete detection and recovery strategies, qualifying software robustness testing vs continuous validation requirements.
- [x] **Signer D Sequestration Maintained:** Unbroken deterministic domain-level Signer D sequestration invariant.
- [x] **Zero Code / Commits / Tags:** Strict planning-only boundary respected.
