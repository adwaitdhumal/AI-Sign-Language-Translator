# Continuous Dataset C: Physical Collection & Controlled Intake Instructions

**Protocol Reference:** [`docs/STAGE_04_M7_DATA_COLLECTION_ANNOTATION_PROTOCOL.md`](../../docs/STAGE_04_M7_DATA_COLLECTION_ANNOTATION_PROTOCOL.md) (v1.1.0)  
**Milestone:** Stage 4 Milestone 8 — Dataset C Physical Acquisition & Intake Gate  
**Status:** ACTIVE COLLECTION INSTRUCTIONS  

---

## 1. Objective & Governance Principles

Dataset C is designed to provide the first genuine, human-recorded continuous American Sign Language (ASL) fingerspelling and sign sequence corpus for the ASL Translator project.

### 1.1 Strict Governance Constraints
1. **Zero Signer D Contamination:** Under the *deterministic domain-level Signer D sequestration invariant*, Stage 3 sealed-test participant Signer D is strictly barred from recruitment, recording, inspection, or reference.
2. **Zero PII Exposure:** Signers are identified solely by anonymized tokens (`C-S001`, `C-S002`, etc.). No names, dates of birth, or contact information may appear in filenames, directory paths, or metadata manifests.
3. **Raw Immutability:** Raw captured video files placed in `data/dataset_c/raw/` must never be edited, cropped, compressed in-place, or overwritten. Every raw file must have an immutable SHA-256 cryptographic checksum recorded at intake.
4. **Leakage Hierarchy:** Data partitioning strictly respects:
   $$\mathbf{SIGNER} \to \mathbf{SESSION} \to \mathbf{CLIP} \to \mathbf{WINDOW}$$
   No temporal windowing or cross-validation assignment may occur across signers or sessions.
5. **Separation of Gates:** Collection of data does NOT constitute admission. Dataset C remains in `candidate` status until formal Senior Lead admission review.

---

## 2. Directory Layout

The physical intake tree is arranged as follows:

```text
data/
└── dataset_c/
    ├── raw/                  # Immutable original recordings
    │   └── {signer_id}/
    │       └── {session_id}/
    │           └── {clip_id}.mp4
    ├── annotations/          # Multi-tier annotation records (Tier 1-4)
    ├── manifests/            # Intake and provenance manifests
    └── qc/                   # Integrity and quality control audit logs
```

---

## 3. Optical, Framing & Hardware Guidelines

### 3.1 Video Capture Targets (M7 Proposed)
* **Frame Rate:** Target **60.0 FPS** (Nominal minimum acceptable: **30.0 FPS**).
* **Resolution:** Target **1080p** ($1920 \times 1080$), minimum **720p** ($1280 \times 720$).
* **Shutter Speed:** Minimum $1/120\text{ s}$ (preferably $1/240\text{ s}$) to minimize hand motion blur during fast transitions.
* **Timestamps:** Hardware or container timestamps must be strictly monotonic without clock drift or dropped frame jitter.

### 3.2 Physical Environment
* **Background:** Solid, neutral, non-distracting background (matte grey or blue preferred).
* **Lighting:** Diffuse, high-CRI frontal illumination eliminating harsh hand shadows on the torso or face.
* **Framing:** Camera positioned at upper chest / eye level. Framing must include the entire torso, head, and full 3D signing perimeter with at least $15\%$ boundary margins.

---

## 4. Signer Cohort & Session Protocol

### 4.1 Proposed Signer Cohort Target
* **Target Cohort:** Minimum 8 distinct signers (anonymized `C-S001` through `C-S008`).
* **Diversity:** Range of hand morphologies, signing experience, and left/right hand dominance.
* **Actual Tracking:** Record actual participant counts. If fewer than 8 are captured initially, record the true count and mark the cohort target as `INCOMPLETE` without fabricating data.

### 4.2 Proposed Session Separation Target
* **Target Sessions:** $\ge 3$ distinct recording sessions per signer.
* **Temporal Interval:** Separated by $> 24\text{ hours}$ to introduce natural variation in clothing, fatigue, lighting, and sensor drift.
* **Session Coding:** `SES01`, `SES02`, `SES03`.

---

## 5. Continuous Signing Recording Repertoire

Each clip must contain fluid continuous signing, not isolated static held letters. Recordings should cover the 11 M7 categories:

1. **Continuous Words & Phrases:** Natural lexical fingerspelling sequences (e.g., words with fluent coarticulation).
2. **Repeated Sign Sequences:** Words with double letters (e.g., "APPLE", "BOOK", "BUTTER", "LITTLE") to record:
   - Continuous physical holds ($\to$ single sign event);
   - Genuine repeated articulations with separating pulses ($\to$ separate sign events with Tier 3 transition).
3. **Speed Tiers:**
   - *Comfortable / Normal* (habitual signing tempo);
   - *Brisk / Rapid* (fast conversational signing);
   - *Deliberate / Slow* (careful, didactic articulation).
4. **Resting Postures & Pauses:** Natural resting position (hands on lap/table) before and after signing.
5. **Ingress & Egress:** Hands entering the optical field from rest, transitioning into signing, and returning to rest.
6. **Controlled Occlusions:** Hand-hand proximity, finger overlap, and natural rotational self-occlusions.
7. **Confusable Character Sets:** Targeted sequences containing phonologically similar signs (e.g., $\{A, S, E, T\}$, $\{D, 1\}$, $\{K, V\}$, $\{M, N, O\}$).

---

## 6. Clip Naming & Identification Standards

Every clip identifier must be globally unique and deterministic:

$$\mathbf{C}\text{-}\mathbf{S}\{\text{XXX}\}\text{-}\mathbf{SES}\{\text{YY}\}\text{-}\mathbf{CLIP}\{\text{ZZZ}\}$$

* Example clip ID: `C-S001-SES01-CLIP001`
* Corresponding raw file path: `data/dataset_c/raw/C-S001/SES01/C-S001-SES01-CLIP001.mp4`

---

## 7. Controlled Intake Procedure

When raw recording files are received from capture hardware:

1. **Placement:** Move raw files into `data/dataset_c/raw/{signer_id}/{session_id}/`.
2. **Readability & Decodability Verification:** Confirm video file opens, has non-zero bytes, and decodes audio/video streams without container errors.
3. **Cryptographic Checksum:** Compute SHA-256 for each raw file:
   ```bash
   certutil -hashfile data/dataset_c/raw/C-S001/SES01/C-S001-SES01-CLIP001.mp4 SHA256
   ```
4. **Metadata Logging:** Record actual video duration, total frame count, frame width, frame height, and container FPS.
5. **Initial Manifest Emission:** Generate `dataset_c_manifest.json` under `data/dataset_c/manifests/` with initial status `candidate` and `qc_state = PENDING_AUDIT`.
6. **No Benchmarking:** Do NOT pass unadmitted recordings into M8 temporal benchmark harnesses until formal admission approval.

