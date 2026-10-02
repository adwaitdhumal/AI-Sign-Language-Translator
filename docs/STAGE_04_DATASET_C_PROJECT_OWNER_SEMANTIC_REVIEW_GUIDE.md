# Stage 4: Dataset C Project Owner Semantic Review Guide

**Document Version:** 1.0.0  
**Milestone:** Stage 4 — Dataset C Human Semantic Ground-Truth Verification  
**Target Audience:** Project Owner / Final Approver / Authorized Human Reviewer  
**Senior Governance Reviewer:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Implementation Engineer:** Antigravity (Implementation / Data-Engineering Engineer)  
**Date Prepared:** 2026-09-21  
**Artifact Role:** Evidence-Entry Interface & Review Guide (Zero Automated Label Inference)  

---

## Executive Governance Invariant

> [!CRITICAL]
> **MANDATORY HUMAN SEMANTIC GROUND-TRUTH RULE:**  
> Semantic labels must come from authoritative human knowledge/evidence. Visual inspection alone, model prediction, handshape similarity, collection category, filename, event ID, or any automated inference is not sufficient evidence of intended ground truth.

---

## 1. Current State

```text
================================================================================
Dataset C Semantic Verification Status

Total Candidate Clips:         11 clips (1,232 total frames)
Total Candidate Sign Events:   29 events
Verified Semantic Labels:      0 / 29 (0%)
Unverified Events:             29 / 29 (100%)
Rejected Events:               0
Conflict Events:               0
Current Event Label State:     [UNASSIGNED]
Current Lexical Target State:  [UNVERIFIED_PILOT_SEQUENCE]

Dataset C Admission State:     PENDING_ADMISSION
Cohort Partition State:        UNPARTITIONED EXPANSION SIGNERS (No Train/Val/Test)
Milestone M9 Evaluation State: NOT STARTED
Signer D Sequestration State:  SEALED
Manifest Mutation State:       NOT AUTHORIZED (SHA-256 Intact)
================================================================================
```

All 29 candidate sign events currently possess validated temporal boundaries (121/121 frame accounting, tIoU $\ge 0.85$, Cohen's $\kappa \ge 0.90$, 104/104 unit tests passed), but have **zero verified semantic ground truth**. They cannot be admitted to Dataset C or evaluated in Milestone 9 until authoritative human evidence is supplied.

---

## 2. Reviewer Instructions

The Project Owner or designated authorized human reviewer should use this guide in conjunction with the master fillable worksheet:

- **Master Fillable Worksheet:** [`docs/STAGE_04_DATASET_C_HUMAN_SEMANTIC_VERIFICATION_WORKSHEET.md`](file:///g:/asl-translator-stage2fixed/asl-translator/docs/STAGE_04_DATASET_C_HUMAN_SEMANTIC_VERIFICATION_WORKSHEET.md)

For each of the 29 candidate events, the reviewer must provide:
1. **Candidate Semantic Class:** The intended static ASL letter (`A..Y`, excluding `J` and `Z`).
2. **Lexical Target Sequence:** The intended word or sequence context (if established by evidence).
3. **Evidence Source:** The authoritative human source establishing the sign.
4. **Evidence Reference / ID:** Prompt card identifier, physical session worksheet number, or log entry.
5. **Reviewer ID & Name:** Formal identifier of the human reviewer.
6. **Reviewer Role:** Professional role (`Project Owner`, `Operator`, `Certified Linguist`, `Native Signer`).
7. **Verification Timestamp:** ISO-8601 UTC timestamp of the review.
8. **Reviewer Notes:** Observations regarding execution, clarity, or transition context.

---

## 3. Approved Static ASL Vocabulary ($K=24$)

Reviewers may select ONLY from the 24 static fingerspelling alphabet classes approved in Stage 3:

```text
A   B   C   D   E   F   G   H   I   K   L   M   N   O   P   Q   R   S   T   U   V   W   X   Y
```

> [!NOTE]
> **EXCLUDED CLASSES:** Letters **J** and **Z** are strictly excluded from the static vocabulary because their execution requires dynamic motion trajectories (tracing letter paths in 3D space). Any candidate event attempting to introduce J or Z must be marked `VERIFICATION_REJECTED`.

---

## 4. Evidence Guidance: Authoritative vs. Non-Authoritative

### 4.1 Authoritative Evidence (Acceptable for Ground Truth)
An event may be marked `VERIFIED_GROUND_TRUTH` **only** when supported by one of the following authoritative human evidence sources:
- **OPERATOR_PROMPT_RECORD:** Contemporaneous prompt card or digital cue presented to the signer during recording.
- **SIGNED_WORKSHEET:** Physical or digital intake worksheet signed by the recording operator at session time.
- **SIGNER_DECLARATION:** Explicit post-capture declaration by the signer stating the exact letters performed.
- **QUALIFIED_LINGUIST_REVIEW:** Authoritative linguistic evaluation performed by a certified ASL interpreter or native signer.
- **CONTROLLED_SESSION_LOG:** Controlled laboratory capture log explicitly binding take IDs to prompt sequences.
- **PROJECT_OWNER_CERTIFICATION:** Explicitly documented authoritative human source approved by the Project Owner.

### 4.2 Non-Authoritative Evidence (Strictly Forbidden for Ground Truth)
The following do **NOT** constitute ground truth and must **NEVER** be used to assign an ASL semantic class:
- Model predictions or inferences (e.g. Stage 3 classifier predictions, neural embeddings).
- Landmark geometry, handshape resemblance, or visual similarity to known letters.
- MediaPipe hand tracking outputs or confidence scores.
- Collection category metadata (e.g. `continuous_words`, `confusable_sequences`, `repeated_signs`).
- Video filenames, clip IDs, or sequential event indices.
- Event duration, hold stability, or kinematic speed.
- Guessed or assumed interpretations without supporting documentation.

---

## 5. Event Decision States

Reviewers must assign each candidate event to exactly one of the four controlled states:

| Decision State | Operational Definition | Action Required |
| :--- | :--- | :--- |
| `VERIFIED_GROUND_TRUTH` | Authoritative human evidence explicitly confirms the intended ASL sign. | Record letter, evidence source, and reviewer credentials. |
| `UNVERIFIED` | Authoritative evidence is unavailable, missing, or insufficient to establish intent. | Retain blank class; keep event in unverified state. |
| `VERIFICATION_REJECTED` | Authoritative reviewer explicitly determines the sign is invalid, corrupted, or violates protocol. | Record rejection rationale; exclude from semantic evaluation. |
| `VERIFICATION_CONFLICT` | Two independent authorized reviewers provide conflicting semantic labels. | Preserve both reviews; DO NOT resolve algorithmically. |

---

## 6. Master Candidate Event Review Table (29 Events)

The 29 candidate sign events are inventoried below. All fields are initially blank or `UNVERIFIED`:

| # | Clip | Signer | Session | Event | Frames | Semantic Class | Lexical Target | Evidence Reference | Reviewer | Verification State |
| :-: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 01 | `C-S001-SES03-CLIP001` | `C-S001` | `SES03` | `sign_0001` | 21–44 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 02 | `C-S001-SES03-CLIP001` | `C-S001` | `SES03` | `sign_0002` | 55–83 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 03 | `C-S001-SES03-CLIP002` | `C-S001` | `SES03` | `sign_0001` | 15–31 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 04 | `C-S001-SES03-CLIP002` | `C-S001` | `SES03` | `sign_0002` | 39–58 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 05 | `C-S001-SES03-CLIP003` | `C-S001` | `SES03` | `sign_0001` | 20–32 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 06 | `C-S001-SES03-CLIP003` | `C-S001` | `SES03` | `sign_0002` | 44–67 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 07 | `C-S001-SES04-CLIP001` | `C-S001` | `SES04` | `sign_0001` | 16–54 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 08 | `C-S001-SES04-CLIP001` | `C-S001` | `SES04` | `sign_0002` | 65–103 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 09 | `C-S001-SES04-CLIP002` | `C-S001` | `SES04` | `sign_0001` | 20–24 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 10 | `C-S001-SES04-CLIP002` | `C-S001` | `SES04` | `sign_0002` | 35–48 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 11 | `C-S001-SES04-CLIP002` | `C-S001` | `SES04` | `sign_0003` | 85–111 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 12 | `C-S001-SES04-CLIP003` | `C-S001` | `SES04` | `sign_0001` | 16–40 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 13 | `C-S001-SES04-CLIP003` | `C-S001` | `SES04` | `sign_0002` | 50–83 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 14 | `C-S001-SES04-CLIP003` | `C-S001` | `SES04` | `sign_0003` | 100–108 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 15 | `C-S002-SES01-CLIP001` | `C-S002` | `SES01` | `sign_0001` | 19–44 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 16 | `C-S002-SES01-CLIP001` | `C-S002` | `SES01` | `sign_0002` | 61–87 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 17 | `C-S003-SES01-CLIP001` | `C-S003` | `SES01` | `sign_0001` | 40–50 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 18 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0001` | 10–24 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 19 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0002` | 28–34 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 20 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0003` | 44–52 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 21 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0004` | 64–70 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 22 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0005` | 76–83 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 23 | `C-S007-SES01-CLIP001` | `C-S007` | `SES01` | `sign_0001` | 10–24 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 24 | `C-S007-SES01-CLIP001` | `C-S007` | `SES01` | `sign_0002` | 31–44 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 25 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0001` | 15–27 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 26 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0002` | 31–42 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 27 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0003` | 50–55 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 28 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0004` | 71–75 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |
| 29 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0005` | 79–82 | `[   ]` | `[   ]` | `[   ]` | `[   ]` | `UNVERIFIED` |

---

## 7. Per-Event Compact Review Blocks

Reviewers may copy or complete each compact block below into the verification record:

### Clip: `C-S001-SES03-CLIP001` (2 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP001.mp4`](file:///data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 01: `C-S001-SES03-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S001-SES03-CLIP001
Signer ID:               C-S001
Session ID:              SES03
Sign Event ID:           sign_0001
Frame Range:             Frames 21–44 (766.7 ms | Timestamps 700.0–1466.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 02: `C-S001-SES03-CLIP001` / `sign_0002`
```text
Clip ID:                 C-S001-SES03-CLIP001
Signer ID:               C-S001
Session ID:              SES03
Sign Event ID:           sign_0002
Frame Range:             Frames 55–83 (933.3 ms | Timestamps 1833.3–2766.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S001-SES03-CLIP002` (2 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP002.mp4`](file:///data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP002.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 03: `C-S001-SES03-CLIP002` / `sign_0001`
```text
Clip ID:                 C-S001-SES03-CLIP002
Signer ID:               C-S001
Session ID:              SES03
Sign Event ID:           sign_0001
Frame Range:             Frames 15–31 (533.3 ms | Timestamps 500.0–1033.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 04: `C-S001-SES03-CLIP002` / `sign_0002`
```text
Clip ID:                 C-S001-SES03-CLIP002
Signer ID:               C-S001
Session ID:              SES03
Sign Event ID:           sign_0002
Frame Range:             Frames 39–58 (633.3 ms | Timestamps 1300.0–1933.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S001-SES03-CLIP003` (2 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP003.mp4`](file:///data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP003.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 05: `C-S001-SES03-CLIP003` / `sign_0001`
```text
Clip ID:                 C-S001-SES03-CLIP003
Signer ID:               C-S001
Session ID:              SES03
Sign Event ID:           sign_0001
Frame Range:             Frames 20–32 (400.0 ms | Timestamps 666.7–1066.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 06: `C-S001-SES03-CLIP003` / `sign_0002`
```text
Clip ID:                 C-S001-SES03-CLIP003
Signer ID:               C-S001
Session ID:              SES03
Sign Event ID:           sign_0002
Frame Range:             Frames 44–67 (766.7 ms | Timestamps 1466.7–2233.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S001-SES04-CLIP001` (2 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP001.mp4`](file:///data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 07: `C-S001-SES04-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S001-SES04-CLIP001
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0001
Frame Range:             Frames 16–54 (1266.7 ms | Timestamps 533.3–1800.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 08: `C-S001-SES04-CLIP001` / `sign_0002`
```text
Clip ID:                 C-S001-SES04-CLIP001
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0002
Frame Range:             Frames 65–103 (1266.7 ms | Timestamps 2166.7–3433.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S001-SES04-CLIP002` (3 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP002.mp4`](file:///data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP002.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 09: `C-S001-SES04-CLIP002` / `sign_0001`
```text
Clip ID:                 C-S001-SES04-CLIP002
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0001
Frame Range:             Frames 20–24 (133.3 ms | Timestamps 666.7–800.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 10: `C-S001-SES04-CLIP002` / `sign_0002`
```text
Clip ID:                 C-S001-SES04-CLIP002
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0002
Frame Range:             Frames 35–48 (433.3 ms | Timestamps 1166.7–1600.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 11: `C-S001-SES04-CLIP002` / `sign_0003`
```text
Clip ID:                 C-S001-SES04-CLIP002
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0003
Frame Range:             Frames 85–111 (866.7 ms | Timestamps 2833.3–3700.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S001-SES04-CLIP003` (3 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP003.mp4`](file:///data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP003.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 12: `C-S001-SES04-CLIP003` / `sign_0001`
```text
Clip ID:                 C-S001-SES04-CLIP003
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0001
Frame Range:             Frames 16–40 (800.0 ms | Timestamps 533.3–1333.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 13: `C-S001-SES04-CLIP003` / `sign_0002`
```text
Clip ID:                 C-S001-SES04-CLIP003
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0002
Frame Range:             Frames 50–83 (1100.0 ms | Timestamps 1666.7–2766.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 14: `C-S001-SES04-CLIP003` / `sign_0003`
```text
Clip ID:                 C-S001-SES04-CLIP003
Signer ID:               C-S001
Session ID:              SES04
Sign Event ID:           sign_0003
Frame Range:             Frames 100–108 (266.7 ms | Timestamps 3333.3–3600.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S002-SES01-CLIP001` (2 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S002/SES01/C-S002-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S002/SES01/C-S002-SES01-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 15: `C-S002-SES01-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S002-SES01-CLIP001
Signer ID:               C-S002
Session ID:              SES01
Sign Event ID:           sign_0001
Frame Range:             Frames 19–44 (866.7 ms | Timestamps 633.3–1466.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 16: `C-S002-SES01-CLIP001` / `sign_0002`
```text
Clip ID:                 C-S002-SES01-CLIP001
Signer ID:               C-S002
Session ID:              SES01
Sign Event ID:           sign_0002
Frame Range:             Frames 61–87 (900.0 ms | Timestamps 2033.3–2900.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S003-SES01-CLIP001` (1 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S003/SES01/C-S003-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S003/SES01/C-S003-SES01-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 17: `C-S003-SES01-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S003-SES01-CLIP001
Signer ID:               C-S003
Session ID:              SES01
Sign Event ID:           sign_0001
Frame Range:             Frames 40–50 (366.7 ms | Timestamps 1333.3–1666.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S006-SES01-CLIP001` (5 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S006/SES01/C-S006-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S006/SES01/C-S006-SES01-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 18: `C-S006-SES01-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S006-SES01-CLIP001
Signer ID:               C-S006
Session ID:              SES01
Sign Event ID:           sign_0001
Frame Range:             Frames 10–24 (500.0 ms | Timestamps 333.3–800.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 19: `C-S006-SES01-CLIP001` / `sign_0002`
```text
Clip ID:                 C-S006-SES01-CLIP001
Signer ID:               C-S006
Session ID:              SES01
Sign Event ID:           sign_0002
Frame Range:             Frames 28–34 (233.3 ms | Timestamps 933.3–1133.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 20: `C-S006-SES01-CLIP001` / `sign_0003`
```text
Clip ID:                 C-S006-SES01-CLIP001
Signer ID:               C-S006
Session ID:              SES01
Sign Event ID:           sign_0003
Frame Range:             Frames 44–52 (300.0 ms | Timestamps 1466.7–1733.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 21: `C-S006-SES01-CLIP001` / `sign_0004`
```text
Clip ID:                 C-S006-SES01-CLIP001
Signer ID:               C-S006
Session ID:              SES01
Sign Event ID:           sign_0004
Frame Range:             Frames 64–70 (233.3 ms | Timestamps 2133.3–2333.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 22: `C-S006-SES01-CLIP001` / `sign_0005`
```text
Clip ID:                 C-S006-SES01-CLIP001
Signer ID:               C-S006
Session ID:              SES01
Sign Event ID:           sign_0005
Frame Range:             Frames 76–83 (266.7 ms | Timestamps 2533.3–2766.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S007-SES01-CLIP001` (2 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S007/SES01/C-S007-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S007/SES01/C-S007-SES01-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 23: `C-S007-SES01-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S007-SES01-CLIP001
Signer ID:               C-S007
Session ID:              SES01
Sign Event ID:           sign_0001
Frame Range:             Frames 10–24 (500.0 ms | Timestamps 333.3–800.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 24: `C-S007-SES01-CLIP001` / `sign_0002`
```text
Clip ID:                 C-S007-SES01-CLIP001
Signer ID:               C-S007
Session ID:              SES01
Sign Event ID:           sign_0002
Frame Range:             Frames 31–44 (466.7 ms | Timestamps 1033.3–1466.7 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

### Clip: `C-S008-SES01-CLIP001` (5 Events)
- **Raw Video:** [`data/dataset_c/raw/C-S008/SES01/C-S008-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S008/SES01/C-S008-SES01-CLIP001.mp4)
- **Declared Sequence Target:** `[ UNVERIFIED_PILOT_SEQUENCE ]`

#### Review Block 25: `C-S008-SES01-CLIP001` / `sign_0001`
```text
Clip ID:                 C-S008-SES01-CLIP001
Signer ID:               C-S008
Session ID:              SES01
Sign Event ID:           sign_0001
Frame Range:             Frames 15–27 (433.3 ms | Timestamps 500.0–900.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 26: `C-S008-SES01-CLIP001` / `sign_0002`
```text
Clip ID:                 C-S008-SES01-CLIP001
Signer ID:               C-S008
Session ID:              SES01
Sign Event ID:           sign_0002
Frame Range:             Frames 31–42 (400.0 ms | Timestamps 1033.3–1400.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 27: `C-S008-SES01-CLIP001` / `sign_0003`
```text
Clip ID:                 C-S008-SES01-CLIP001
Signer ID:               C-S008
Session ID:              SES01
Sign Event ID:           sign_0003
Frame Range:             Frames 50–55 (200.0 ms | Timestamps 1666.7–1833.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 28: `C-S008-SES01-CLIP001` / `sign_0004`
```text
Clip ID:                 C-S008-SES01-CLIP001
Signer ID:               C-S008
Session ID:              SES01
Sign Event ID:           sign_0004
Frame Range:             Frames 71–75 (166.7 ms | Timestamps 2366.7–2500.0 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

#### Review Block 29: `C-S008-SES01-CLIP001` / `sign_0005`
```text
Clip ID:                 C-S008-SES01-CLIP001
Signer ID:               C-S008
Session ID:              SES01
Sign Event ID:           sign_0005
Frame Range:             Frames 79–82 (133.3 ms | Timestamps 2633.3–2733.3 ms)
Current Semantic State:  [UNASSIGNED]
--------------------------------------------------------------------------------
Semantic Class:          [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target:          [   ]  (Optional word/sequence context)
Evidence Source:         [   ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference:      [   ]  (Prompt card ID, session sheet ID, or log timestamp)
Reviewer ID:             [   ]
Reviewer Role:           [   ]  (Project Owner | Operator | Certified Linguist | Native Signer)
Verification Timestamp:  [   ]  (ISO-8601 UTC)
Reviewer Notes:          [   ]
Verification State:      [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
```

---

## 8. Reviewer Step-by-Step Workflow

When reviewing an event, follow this 9-step procedure:
1. **Open Raw Video:** Open the raw video file under `data/dataset_c/raw/{signer_id}/{session_id}/{clip_id}.mp4`.
2. **Locate Target Frames:** Seek to the designated frame interval `[start_frame, end_frame]`.
3. **Consult Authoritative Evidence:** Review contemporaneous prompt records, session logs, or signer declarations for that take.
4. **Establish Intended Class:** Determine the intended static ASL letter solely from legitimate human evidence.
5. **Record Evidence Reference:** Record the specific document ID, prompt card number, or session log reference.
6. **Record Reviewer Credentials:** Enter your reviewer identity and professional role.
7. **Record Timestamp:** Record the date and time of review in UTC ISO-8601 format.
8. **Select Verification State:** Select `VERIFIED_GROUND_TRUTH` only if authoritative evidence is conclusive.
9. **Preserve Unverified Status:** If authoritative evidence is unavailable, leave the event `UNVERIFIED`. Never guess.

---

## 9. Important Notice: Collection Categories vs. Lexical Targets

> [!WARNING]
> **COLLECTION REPERTOIRES ARE NOT SEMANTIC GROUND TRUTH:**  
> Category designations such as `continuous_words`, `repeated_signs`, `confusable_sequences`, `coarticulation`, and `ingress_egress` are operational data-collection categories. They do not represent linguistic ground truth. Reviewers must not assume the sequence represents a specific word merely because it was collected under a category named `continuous_words`. A lexical target may only be recorded if established by contemporaneous prompt records or signer declarations.

---

## 10. Conflict Handling Protocol

In the event of a dual review or independent secondary review:
- If two authorized human reviewers independently assign different semantic classes to the same event, the event state MUST be set to `VERIFICATION_CONFLICT`.
- Both reviewer records, rationale, and credentials must be preserved.
- The conflict must **never** be resolved algorithmically, by automated majority voting, or by model inference.
- The conflict must remain pending until resolved by explicit Project Owner and Senior Lead governance adjudication.

---

## 11. Admission Warning & Governance Boundary

> [!IMPORTANT]
> **COMPLETION OF SEMANTIC REVIEW DOES NOT ADMIT DATASET C:**  
> Establishing semantic ground truth is a mandatory prerequisite for Dataset C admission, but it does not constitute admission itself. Admission remains a separate, controlled governance milestone requiring formal Senior Architecture / QA Lead concurrence and Project Owner authorization.  
>  
> During this review:  
> - Do NOT mutate `data/dataset_c/manifests/dataset_c_manifest.json`.  
> - Do NOT change clip disposition from `candidate` to `admitted`.  
> - Do NOT assign train, validation, or test partitions to any expansion signer.  
> - Do NOT initiate Milestone M9 continuous temporal evaluation.  
> - Do NOT access or unseal Signer D.
