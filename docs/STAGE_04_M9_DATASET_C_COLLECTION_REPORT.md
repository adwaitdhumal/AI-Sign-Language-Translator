# STAGE 4 — M9 DATASET C COLLECTION REPORT
**Governance Authority:** `M9-OPTION-B-2-SIGNER-GOVERNANCE-DECISION` & `M9-GOVERNANCE-AMENDMENT-SESSION-SEPARATION-01`  
**Execution Timestamp:** `2026-09-30T19:40:00Z` (Local: `2026-10-01T01:10:00+05:30`)  
**Repository State:** Branch `master` at HEAD `5f383b46a6127cd9a6e6555a99ab66055adbffe9`  
**Dataset C Manifest State:** `PENDING_ADMISSION` (SHA-256: `7BD8AC1EF2B1258A625F332340FE6FC118596B3D2BC5E1587EF06CD660514A4C` — Strictly Unmodified)  
**Milestone 9 State:** `NOT_STARTED` (Strictly Blocked Pending Admission Review)  

---

## 1. Executive Summary

Under explicit Project Owner authorization and the approved governance amendment `M9-GOVERNANCE-AMENDMENT-SESSION-SEPARATION-01`, all **three remaining required static calibration takes (Category C1)** have been successfully recorded, passed automated technical QC, cryptographically bound in the prompt ledger, semantically verified against canonical ASL phonemic definitions, and transitioned to `TARGET_VERIFIED`.

```text
====================================================================================================
STAGE 4 / M9 DATASET C COLLECTION STATUS: THREE REQUIRED TAKES COMPLETE
====================================================================================================
Take 1: C-S009 SES04 TK001-E  -> Technical QC: PASS | Semantic: TARGET_VERIFIED | Clip: CLIP001
Take 2: C-S010 SES02 TK001-G  -> Technical QC: PASS | Semantic: TARGET_VERIFIED | Clip: CLIP001
Take 3: C-S010 SES03 TK001-H  -> Technical QC: PASS | Semantic: TARGET_VERIFIED | Clip: CLIP001
====================================================================================================
```

---

## 2. Detailed Take Reports

### Take 1: `C-S009 / SES04 / TK001` (Training Signer / Within-Train Validation Point 2)

* **Signer:** `C-S009` (Training cohort)
* **Session:** `SES04` (Fresh cross-session setup-variation session)
* **Take ID:** `TK001`
* **Clip ID:** `C-S009-SES04-CLIP001`
* **Prompt ID:** `PRM-C-S009-SES04-TK001-E`
* **Assigned Target:** `E` (Static ASL Letter, Category C1)
* **Raw Video Path:** [data/dataset_c/raw/C-S009/SES04/C-S009-SES04-CLIP001.mp4](file:///g:/asl-translator-stage2fixed/asl-translator/data/dataset_c/raw/C-S009/SES04/C-S009-SES04-CLIP001.mp4)
* **Raw Video SHA-256:** `63080dc07bc9769efe592579f2e4eaff4224457c0edcbe6c2d5cf9f05dd5d1aa`
* **Resolution:** 1280×720 H.264 MP4
* **Frame Rate:** 30.0 fps nominal
* **Total Frame Count:** 114 frames (~3.8 seconds)
* **Tracking Coverage:** 100.0% (114/114 active frames) [Threshold: $\ge 95.0\%$]
* **Confidence Statistics:**
  * Frames with confidence $\ge 0.80$: 113/114 (99.1%) [Threshold: $\ge 95.0\%$]
  * Mean active hand confidence: `0.9786`
* **Dropped Frames:** 0 (0.0% drop rate) [Threshold: $\le 1.0\%$]
* **Illumination:** `75.25 lux` [Threshold: $\ge 50.0$ lux]
* **Setup Variation Actually Performed:**
  * Optical reframing: camera angle slightly tilted and distance re-aligned from SES03.
  * Lighting variation: adjusted to 75.25 lux (compared to 82.7 lux in SES01).
  * Signer posture/attire: fresh session initialization, single-handed execution.
* **Technical QC Verdict:** **PASS**
* **Semantic Verification:** **VERIFIED**
  * Inspection of extracted keyframes ([frame_045.jpg](file:///g:/asl-translator-stage2fixed/asl-translator/scratch/c_s009_ses04_frames/frame_045.jpg), [frame_075.jpg](file:///g:/asl-translator-stage2fixed/asl-translator/scratch/c_s009_ses04_frames/frame_075.jpg)) confirms canonical ASL letter **`E`** (four fingers curled down tightly touching thumb tip resting across front; contralateral hand resting completely down out of frame; steady static hold across all 114 frames).
* **Ledger State Transition:** `TARGET_ASSIGNED` $\to$ `TARGET_PERFORMED` $\to$ `TARGET_VERIFIED`
* **Manifest Impact:** None (`dataset_c_manifest.json` remains strictly unadmitted).

---

### Take 2: `C-S010 / SES02 / TK001` (Held-Out Test Signer Point 2)

* **Signer:** `C-S010` (Held-out test cohort)
* **Session:** `SES02` (Second test session)
* **Take ID:** `TK001`
* **Clip ID:** `C-S010-SES02-CLIP001`
* **Prompt ID:** `PRM-C-S010-SES02-TK001-G`
* **Assigned Target:** `G` (Static ASL Letter, Category C1)
* **Raw Video Path:** [data/dataset_c/raw/C-S010/SES02/C-S010-SES02-CLIP001.mp4](file:///g:/asl-translator-stage2fixed/asl-translator/data/dataset_c/raw/C-S010/SES02/C-S010-SES02-CLIP001.mp4)
* **Raw Video SHA-256:** `52d0a6925e6cf1b71a2fff89e8d6bcbe0b7ef9d590e6325caef360716fd0de2f`
* **Resolution:** 1280×720 H.264 MP4
* **Frame Rate:** 30.0 fps nominal
* **Total Frame Count:** 111 frames (~3.7 seconds)
* **Tracking Coverage:** 100.0% (111/111 active frames) [Threshold: $\ge 95.0\%$]
* **Confidence Statistics:**
  * Frames with confidence $\ge 0.80$: 111/111 (100.0%) [Threshold: $\ge 95.0\%$]
  * Mean active hand confidence: `0.9963`
* **Dropped Frames:** 0 (0.0% drop rate) [Threshold: $\le 1.0\%$]
* **Illumination:** `78.75 lux` [Threshold: $\ge 50.0$ lux]
* **Setup Variation Actually Performed:**
  * Optical reframing: camera angle shifted horizontally, distance adjusted from SES01.
  * Lighting variation: 78.75 lux.
  * Attire/physical variation: adjusted posture and positioning, single-handed execution.
* **Technical QC Verdict:** **PASS**
* **Semantic Verification:** **VERIFIED**
  * Inspection of extracted keyframes ([frame_045.jpg](file:///g:/asl-translator-stage2fixed/asl-translator/scratch/c_s010_ses02_frames/frame_045.jpg), [frame_075.jpg](file:///g:/asl-translator-stage2fixed/asl-translator/scratch/c_s010_ses02_frames/frame_075.jpg)) confirms canonical ASL letter **`G`** (index finger extended horizontally, thumb parallel and pointing in same direction, remaining three fingers closed into palm; contralateral hand completely out of frame; steady static hold across all 111 frames).
* **Ledger State Transition:** `TARGET_ASSIGNED` $\to$ `TARGET_PERFORMED` $\to$ `TARGET_VERIFIED`
* **Manifest Impact:** None (`dataset_c_manifest.json` remains strictly unadmitted).

---

### Take 3: `C-S010 / SES03 / TK001` (Held-Out Test Signer Point 3)

* **Signer:** `C-S010` (Held-out test cohort)
* **Session:** `SES03` (Third test session)
* **Take ID:** `TK001`
* **Clip ID:** `C-S010-SES03-CLIP001`
* **Prompt ID:** `PRM-C-S010-SES03-TK001-H`
* **Assigned Target:** `H` (Static ASL Letter, Category C1)
* **Raw Video Path:** [data/dataset_c/raw/C-S010/SES03/C-S010-SES03-CLIP001.mp4](file:///g:/asl-translator-stage2fixed/asl-translator/data/dataset_c/raw/C-S010/SES03/C-S010-SES03-CLIP001.mp4)
* **Raw Video SHA-256:** `fe84336210e6b6407df2e569c5761ec0e5a9eaf36d0c2fff2af34837778ed207`
* **Resolution:** 1280×720 H.264 MP4
* **Frame Rate:** 30.0 fps nominal
* **Total Frame Count:** 105 frames (~3.5 seconds)
* **Tracking Coverage:** 100.0% (105/105 active frames) [Threshold: $\ge 95.0\%$]
* **Confidence Statistics:**
  * Frames with confidence $\ge 0.80$: 105/105 (100.0%) [Threshold: $\ge 95.0\%$]
  * Mean active hand confidence: `0.9939`
* **Dropped Frames:** 0 (0.0% drop rate) [Threshold: $\le 1.0\%$]
* **Illumination:** `77.16 lux` [Threshold: $\ge 50.0$ lux]
* **Setup Variation Actually Performed:**
  * Optical reframing: camera height and distance reframed from SES02.
  * Lighting variation: 77.16 lux.
  * Setup variation: distinct session initialization, single-handed execution.
* **Technical QC Verdict:** **PASS**
* **Semantic Verification:** **VERIFIED**
  * Inspection of extracted keyframes ([frame_045.jpg](file:///g:/asl-translator-stage2fixed/asl-translator/scratch/c_s010_ses03_frames/frame_045.jpg), [frame_075.jpg](file:///g:/asl-translator-stage2fixed/asl-translator/scratch/c_s010_ses03_frames/frame_075.jpg)) confirms canonical ASL letter **`H`** (index and middle fingers extended together horizontally, thumb tucked against the hand, ring and pinky fingers curled in; contralateral hand completely out of frame; steady static hold across all 105 frames).
* **Ledger State Transition:** `TARGET_ASSIGNED` $\to$ `TARGET_PERFORMED` $\to$ `TARGET_VERIFIED`
* **Manifest Impact:** None (`dataset_c_manifest.json` remains strictly unadmitted).

---

## 3. Dataset C Option B Verified Cohort Summary

Following completion of these three takes, the active Dataset C cohort has complete verified evidence for the defined cross-session robustness evaluation under controlled setup variations.

| Signer | Session | Take ID | Target | Role / Partition | Verification State | Clip ID | SHA-256 Prefix |
| :--- | :--- | :--- | :---: | :--- | :---: | :--- | :---: |
| **C-S009** | **SES01** | `TK007` | `D` | Train (Session 1) | `TARGET_VERIFIED` | `C-S009-SES01-CLIP007` | `ef00c19ad632...` |
| **C-S009** | **SES04** | `TK001` | `E` | Within-Train Val (Session 2) | **`TARGET_VERIFIED`** | `C-S009-SES04-CLIP001` | `63080dc07bc9...` |
| **C-S010** | **SES01** | `TK001` | `F` | Held-Out Test (Session 1) | `TARGET_VERIFIED` | `C-S010-SES01-CLIP001` | `b6226763989e...` |
| **C-S010** | **SES02** | `TK001` | `G` | Held-Out Test (Session 2) | **`TARGET_VERIFIED`** | `C-S010-SES02-CLIP001` | `52d0a6925e6c...` |
| **C-S010** | **SES03** | `TK001` | `H` | Held-Out Test (Session 3) | **`TARGET_VERIFIED`** | `C-S010-SES03-CLIP001` | `fe84336210e6...` |

*(Note: C-S009 SES01 pilot takes `TK001-A`, `TK002-B`, `TK004-C` also remain `TARGET_VERIFIED` in the prompt ledger as pilot calibration evidence).*

---

## 4. Hard Stop Enforcement

In strict compliance with governance directives:
1. **Dataset C Admission:** **NOT PERFORMED**. `dataset_c_manifest.json` remains in `PENDING_ADMISSION` with invariant SHA-256 `7BD8AC1EF2B1258A625F332340FE6FC118596B3D2BC5E1587EF06CD660514A4C`.
2. **Benchmark Execution:** **NOT PERFORMED**. Zero continuous benchmarks or training pipelines have been launched.
3. **Model Promotion / M10:** **NOT PERFORMED**. Zero model artifacts promoted; M10 not started.
4. **Git State:** **ZERO COMMITS / TAGS / PUSHES**. HEAD remains at `5f383b46a6127cd9a6e6555a99ab66055adbffe9`.

**HARD STOP ENFORCED. Awaiting Project Owner review and formal instruction for Dataset C admission and next steps.**