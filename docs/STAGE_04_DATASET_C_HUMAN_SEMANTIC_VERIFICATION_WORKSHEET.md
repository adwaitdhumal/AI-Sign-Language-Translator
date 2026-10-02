# Stage 4: Dataset C Human Semantic-Ground-Truth Verification Worksheet

**Document Version:** 1.0.0  
**Milestone:** Stage 4 — Dataset C Human Semantic Ground-Truth Verification  
**Prepared By:** Antigravity (Implementation / Data-Engineering Engineer)  
**Senior Reviewer:** ChatGPT (Senior Architecture / QA / Governance Lead)  
**Final Approver:** User (Project Owner / Final Approver)  
**Date Prepared:** 2026-09-21  
**Worksheet Role:** Authoritative Evidence Collection Artifact Only (No Label Inference)  

---

```text
================================================================================
Dataset C Semantic Verification

Total candidate events: 29
Verified: 0 initially
Unverified: 29 initially
Conflicts: 0 initially

Dataset C admission: PENDING_ADMISSION
M9: NOT STARTED
Signer D: SEALED
Manifest mutation: NOT AUTHORIZED
================================================================================
```

> [!IMPORTANT]
> **INITIAL STATE NOTICE:** The initial counts above represent the unverified pre-review baseline. All 29 candidate sign events remain strictly `UNVERIFIED` with zero semantic classes preselected. This worksheet is an evidence-collection tool to allow an authorized human reviewer to review physical footage and declare intended ASL classes from authoritative evidence.

---

## 1. Governance Rules & Constraints

### 1.1 Non-Negotiable Review Principles
1. **No Label Inference:** Do NOT derive or propose an ASL letter from visual handshape resemblance, MediaPipe landmarks, classifier predictions, Stage 3 models, collection repertoire categories (e.g. `continuous_words`, `confusable_sequences`, `repeated_signs`), clip IDs, event counts, or operator assumptions. These do not constitute semantic ground truth.
2. **No Fabrication:** Do not assign a letter merely because it appears "visually obvious." If the authorized human reviewer cannot establish the intended class from authoritative human evidence, the event state must remain `UNVERIFIED`.
3. **No Repository Mutation:** Completing or signing this worksheet does NOT mutate `dataset_c_manifest.json`, existing Parquet frame tables, existing JSON sequence annotations, or raw video files. Manifest status remains strictly `PENDING_ADMISSION`.
4. **No Partitioning:** Zero train, validation, or test partitions are assigned. Signers `C-S001` through `C-S008` remain unpartitioned expansion signers.
5. **No Milestone 9:** Milestone M9 continuous temporal evaluation remains `NOT STARTED`.
6. **Signer D Sequestration:** Signer D remains 100% sealed. Zero access to Stage 3 sealed test footage.

### 1.2 Approved Static ASL Vocabulary ($K=24$)
Reviewers may select ONLY from the 24 static fingerspelling alphabet classes approved in Stage 3:

```text
A   B   C   D   E   F   G   H   I   K   L   M   N   O   P   Q   R   S   T   U   V   W   X   Y
```

> [!NOTE]
> **EXCLUDED CLASSES:** Letters **J** and **Z** are strictly excluded from the static vocabulary because their execution requires dynamic motion trajectories (tracing letter shapes in the air). Any clip or event attempting to introduce J or Z must be rejected.

### 1.3 Permitted Verification States
Reviewers must classify each event into exactly one of four controlled states:

| Verification State | Definition & Operational Condition |
| :--- | :--- |
| `UNVERIFIED` | **Initial state.** Authoritative evidence establishing the intended ASL sign has not yet been verified. Default for all events. |
| `VERIFIED_GROUND_TRUTH` | An authoritative human source (e.g., operator prompt card, signer statement, contemporaneous worksheet) confirms the intended class. |
| `VERIFICATION_REJECTED` | The physical recording is corrupt, ambiguous, contains a false start, or contradicts all available evidence. |
| `VERIFICATION_CONFLICT` | Two independent authorized reviewers or conflicting contemporaneous records disagree on the intended class. Must NOT be resolved algorithmically. |

### 1.4 Evidence Standard
The reviewer must explicitly cite the evidence source. Acceptable evidence includes:
- **OPERATOR_PROMPT_RECORD:** Contemporaneous prompt presentation log displayed to signer.
- **SIGNED_WORKSHEET:** Contemporaneous physical or digital intake worksheet signed by collection operator.
- **SIGNER_DECLARATION:** Explicit post-capture declaration by the human signer confirming intended letters.
- **QUALIFIED_LINGUIST_REVIEW:** Authoritative visual and contextual analysis by a certified ASL linguist/native signer.
- **CONTROLLED_SESSION_LOG:** Controlled laboratory session record binding clip timestamps to lexical targets.

> [!CAUTION]
> **FORBIDDEN EVIDENCE:** "Evidence inferred from video" or "model predicted label" is **NOT** acceptable evidence and cannot be used to declare `VERIFIED_GROUND_TRUTH`.

---

## 2. Human Reviewer Instructions (10-Step Workflow)

Reviewers must execute the following protocol for each candidate clip and event:

1. **Locate Raw Video:** Open the raw recording under `data/dataset_c/raw/{signer_id}/{session_id}/{clip_id}.mp4`.
2. **Locate Target Sign Event:** Seek to the designated frame interval `[start_frame, end_frame]` (timestamp interval `[start_ms, end_ms]`).
3. **Contextual Evaluation:** Observe the event in context, including lead-in transition, physical hold phase, and exit transition.
4. **Consult Authoritative Evidence:** Review contemporaneous prompt records, session logs, or signer declarations for that take.
5. **Verify Vocabulary Conformity:** Confirm the intended sign belongs to the approved 24-class vocabulary (`A..Y`, excluding `J`/`Z`).
6. **Record Verified Semantic Class:** Enter the exact uppercase letter into `Candidate Semantic Class`.
7. **Record Lexical Target:** Enter the full word or sequence string (e.g. `"WATER"`, `"APPLE"`) into `Lexical Target`.
8. **Record Evidence & Credentials:** Record the specific `Evidence Source`, your `Reviewer ID`, `Reviewer Role`, and ISO-8601 `Timestamp`.
9. **Set Verification State:** Set state to `VERIFIED_GROUND_TRUTH` only if evidence is authoritative. Otherwise retain `UNVERIFIED`.
10. **Dual-Review / Conflicts:** If a secondary review is required or a conflict arises, record the secondary reviewer credentials and set state to `VERIFICATION_CONFLICT`.

---

## 3. Master Candidate Event Inventory (29 Events)

The 29 candidate sign events are grouped below by recording clip:

| Event # | Clip ID | Signer | Session | Sign ID | Frame Interval | Duration | Current Label | Semantic Class | Lexical Target | Verification State | Evidence Source | Reviewer |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| 01 | `C-S001-SES03-CLIP001` | `C-S001` | `SES03` | `sign_0001` | 21–44 | 766.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 02 | `C-S001-SES03-CLIP001` | `C-S001` | `SES03` | `sign_0002` | 55–83 | 933.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 03 | `C-S001-SES03-CLIP002` | `C-S001` | `SES03` | `sign_0001` | 15–31 | 533.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 04 | `C-S001-SES03-CLIP002` | `C-S001` | `SES03` | `sign_0002` | 39–58 | 633.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 05 | `C-S001-SES03-CLIP003` | `C-S001` | `SES03` | `sign_0001` | 20–32 | 400.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 06 | `C-S001-SES03-CLIP003` | `C-S001` | `SES03` | `sign_0002` | 44–67 | 766.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 07 | `C-S001-SES04-CLIP001` | `C-S001` | `SES04` | `sign_0001` | 16–54 | 1266.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 08 | `C-S001-SES04-CLIP001` | `C-S001` | `SES04` | `sign_0002` | 65–103 | 1266.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 09 | `C-S001-SES04-CLIP002` | `C-S001` | `SES04` | `sign_0001` | 20–24 | 133.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 10 | `C-S001-SES04-CLIP002` | `C-S001` | `SES04` | `sign_0002` | 35–48 | 433.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 11 | `C-S001-SES04-CLIP002` | `C-S001` | `SES04` | `sign_0003` | 85–111 | 866.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 12 | `C-S001-SES04-CLIP003` | `C-S001` | `SES04` | `sign_0001` | 16–40 | 800.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 13 | `C-S001-SES04-CLIP003` | `C-S001` | `SES04` | `sign_0002` | 50–83 | 1100.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 14 | `C-S001-SES04-CLIP003` | `C-S001` | `SES04` | `sign_0003` | 100–108 | 266.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 15 | `C-S002-SES01-CLIP001` | `C-S002` | `SES01` | `sign_0001` | 19–44 | 866.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 16 | `C-S002-SES01-CLIP001` | `C-S002` | `SES01` | `sign_0002` | 61–87 | 900.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 17 | `C-S003-SES01-CLIP001` | `C-S003` | `SES01` | `sign_0001` | 40–50 | 366.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 18 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0001` | 10–24 | 500.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 19 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0002` | 28–34 | 233.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 20 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0003` | 44–52 | 300.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 21 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0004` | 64–70 | 233.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 22 | `C-S006-SES01-CLIP001` | `C-S006` | `SES01` | `sign_0005` | 76–83 | 266.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 23 | `C-S007-SES01-CLIP001` | `C-S007` | `SES01` | `sign_0001` | 10–24 | 500.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 24 | `C-S007-SES01-CLIP001` | `C-S007` | `SES01` | `sign_0002` | 31–44 | 466.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 25 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0001` | 15–27 | 433.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 26 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0002` | 31–42 | 400.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 27 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0003` | 50–55 | 200.0 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 28 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0004` | 71–75 | 166.7 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |
| 29 | `C-S008-SES01-CLIP001` | `C-S008` | `SES01` | `sign_0005` | 79–82 | 133.3 ms | `[UNASSIGNED]` | `[   ]` | `[   ]` | `UNVERIFIED` | `[ PENDING_REVIEW ]` | `[   ]` |

---

## 4. Per-Clip Fillable Verification Worksheets

Authorized reviewers must complete the structured fields for each candidate clip:

### Clip: `C-S001-SES03-CLIP001`
- **Signer ID:** `C-S001`
- **Session ID:** `SES03`
- **Raw Video Path:** [`data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP001.mp4`](file:///data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP001.mp4)
- **Total Sign Events:** 2
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 01: `C-S001-SES03-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 21–44 (766.7 ms | Timestamp 700.0–1466.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 02: `C-S001-SES03-CLIP001` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 55–83 (933.3 ms | Timestamp 1833.3–2766.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S001-SES03-CLIP002`
- **Signer ID:** `C-S001`
- **Session ID:** `SES03`
- **Raw Video Path:** [`data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP002.mp4`](file:///data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP002.mp4)
- **Total Sign Events:** 2
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 03: `C-S001-SES03-CLIP002` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 15–31 (533.3 ms | Timestamp 500.0–1033.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 04: `C-S001-SES03-CLIP002` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 39–58 (633.3 ms | Timestamp 1300.0–1933.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S001-SES03-CLIP003`
- **Signer ID:** `C-S001`
- **Session ID:** `SES03`
- **Raw Video Path:** [`data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP003.mp4`](file:///data/dataset_c/raw/C-S001/SES03/C-S001-SES03-CLIP003.mp4)
- **Total Sign Events:** 2
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 05: `C-S001-SES03-CLIP003` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 20–32 (400.0 ms | Timestamp 666.7–1066.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 06: `C-S001-SES03-CLIP003` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 44–67 (766.7 ms | Timestamp 1466.7–2233.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S001-SES04-CLIP001`
- **Signer ID:** `C-S001`
- **Session ID:** `SES04`
- **Raw Video Path:** [`data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP001.mp4`](file:///data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP001.mp4)
- **Total Sign Events:** 2
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 07: `C-S001-SES04-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 16–54 (1266.7 ms | Timestamp 533.3–1800.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 08: `C-S001-SES04-CLIP001` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 65–103 (1266.7 ms | Timestamp 2166.7–3433.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S001-SES04-CLIP002`
- **Signer ID:** `C-S001`
- **Session ID:** `SES04`
- **Raw Video Path:** [`data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP002.mp4`](file:///data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP002.mp4)
- **Total Sign Events:** 3
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 09: `C-S001-SES04-CLIP002` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 20–24 (133.3 ms | Timestamp 666.7–800.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 10: `C-S001-SES04-CLIP002` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 35–48 (433.3 ms | Timestamp 1166.7–1600.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 11: `C-S001-SES04-CLIP002` / `sign_0003`
```text
Sign Event ID:            sign_0003
Temporal Boundaries:      Frame 85–111 (866.7 ms | Timestamp 2833.3–3700.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S001-SES04-CLIP003`
- **Signer ID:** `C-S001`
- **Session ID:** `SES04`
- **Raw Video Path:** [`data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP003.mp4`](file:///data/dataset_c/raw/C-S001/SES04/C-S001-SES04-CLIP003.mp4)
- **Total Sign Events:** 3
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 12: `C-S001-SES04-CLIP003` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 16–40 (800.0 ms | Timestamp 533.3–1333.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 13: `C-S001-SES04-CLIP003` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 50–83 (1100.0 ms | Timestamp 1666.7–2766.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 14: `C-S001-SES04-CLIP003` / `sign_0003`
```text
Sign Event ID:            sign_0003
Temporal Boundaries:      Frame 100–108 (266.7 ms | Timestamp 3333.3–3600.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S002-SES01-CLIP001`
- **Signer ID:** `C-S002`
- **Session ID:** `SES01`
- **Raw Video Path:** [`data/dataset_c/raw/C-S002/SES01/C-S002-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S002/SES01/C-S002-SES01-CLIP001.mp4)
- **Total Sign Events:** 2
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 15: `C-S002-SES01-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 19–44 (866.7 ms | Timestamp 633.3–1466.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 16: `C-S002-SES01-CLIP001` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 61–87 (900.0 ms | Timestamp 2033.3–2900.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S003-SES01-CLIP001`
- **Signer ID:** `C-S003`
- **Session ID:** `SES01`
- **Raw Video Path:** [`data/dataset_c/raw/C-S003/SES01/C-S003-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S003/SES01/C-S003-SES01-CLIP001.mp4)
- **Total Sign Events:** 1
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 17: `C-S003-SES01-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 40–50 (366.7 ms | Timestamp 1333.3–1666.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S006-SES01-CLIP001`
- **Signer ID:** `C-S006`
- **Session ID:** `SES01`
- **Raw Video Path:** [`data/dataset_c/raw/C-S006/SES01/C-S006-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S006/SES01/C-S006-SES01-CLIP001.mp4)
- **Total Sign Events:** 5
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 18: `C-S006-SES01-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 10–24 (500.0 ms | Timestamp 333.3–800.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 19: `C-S006-SES01-CLIP001` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 28–34 (233.3 ms | Timestamp 933.3–1133.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 20: `C-S006-SES01-CLIP001` / `sign_0003`
```text
Sign Event ID:            sign_0003
Temporal Boundaries:      Frame 44–52 (300.0 ms | Timestamp 1466.7–1733.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 21: `C-S006-SES01-CLIP001` / `sign_0004`
```text
Sign Event ID:            sign_0004
Temporal Boundaries:      Frame 64–70 (233.3 ms | Timestamp 2133.3–2333.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 22: `C-S006-SES01-CLIP001` / `sign_0005`
```text
Sign Event ID:            sign_0005
Temporal Boundaries:      Frame 76–83 (266.7 ms | Timestamp 2533.3–2766.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S007-SES01-CLIP001`
- **Signer ID:** `C-S007`
- **Session ID:** `SES01`
- **Raw Video Path:** [`data/dataset_c/raw/C-S007/SES01/C-S007-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S007/SES01/C-S007-SES01-CLIP001.mp4)
- **Total Sign Events:** 2
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 23: `C-S007-SES01-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 10–24 (500.0 ms | Timestamp 333.3–800.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 24: `C-S007-SES01-CLIP001` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 31–44 (466.7 ms | Timestamp 1033.3–1466.7 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

### Clip: `C-S008-SES01-CLIP001`
- **Signer ID:** `C-S008`
- **Session ID:** `SES01`
- **Raw Video Path:** [`data/dataset_c/raw/C-S008/SES01/C-S008-SES01-CLIP001.mp4`](file:///data/dataset_c/raw/C-S008/SES01/C-S008-SES01-CLIP001.mp4)
- **Total Sign Events:** 5
- **Declared Lexical Target (Fillable):** `[                                       ]`

#### Event 25: `C-S008-SES01-CLIP001` / `sign_0001`
```text
Sign Event ID:            sign_0001
Temporal Boundaries:      Frame 15–27 (433.3 ms | Timestamp 500.0–900.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 26: `C-S008-SES01-CLIP001` / `sign_0002`
```text
Sign Event ID:            sign_0002
Temporal Boundaries:      Frame 31–42 (400.0 ms | Timestamp 1033.3–1400.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 27: `C-S008-SES01-CLIP001` / `sign_0003`
```text
Sign Event ID:            sign_0003
Temporal Boundaries:      Frame 50–55 (200.0 ms | Timestamp 1666.7–1833.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 28: `C-S008-SES01-CLIP001` / `sign_0004`
```text
Sign Event ID:            sign_0004
Temporal Boundaries:      Frame 71–75 (166.7 ms | Timestamp 2366.7–2500.0 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

#### Event 29: `C-S008-SES01-CLIP001` / `sign_0005`
```text
Sign Event ID:            sign_0005
Temporal Boundaries:      Frame 79–82 (133.3 ms | Timestamp 2633.3–2733.3 ms)
Current Repository Label: [UNASSIGNED]
--------------------------------------------------------------------------------
Candidate Semantic Class: [   ]  (Must be in: A B C D E F G H I K L M N O P Q R S T U V W X Y)
Lexical Target Sequence:  [   ]  (Full word / sequence context)
Verification State:       [ UNVERIFIED ]  (UNVERIFIED | VERIFIED_GROUND_TRUTH | REJECTED | CONFLICT)
Evidence Source:          [            ]  (OPERATOR_PROMPT_RECORD | SIGNED_WORKSHEET | SIGNER_DECLARATION | LINGUIST_REVIEW)
Evidence Reference / ID:  [            ]  (Document ID, physical card number, or log reference)
Primary Reviewer ID:      [            ]
Primary Reviewer Role:    [            ]  (Operator | Certified Linguist | Native Signer | Lead)
Verification Timestamp:   [            ]  (ISO-8601 UTC)
Reviewer Notes:           [            ]
--------------------------------------------------------------------------------
Secondary Reviewer ID:    [            ]  (Required for arbitration or dual-audit)
Secondary Reviewer Role:  [            ]
Secondary Status:         [            ]  (CONCUR | DISPUTE)
Secondary Notes:          [            ]
```

---

## 5. Reviewer Sign-Off & Governance Certification

Once all candidate clips have undergone independent review, the Primary Reviewer and Senior Lead must complete and sign this certification block:

```text
================================================================================
HUMAN REVIEW SIGN-OFF CERTIFICATION
================================================================================
Primary Reviewer Signature:       _______________________________________________
Primary Reviewer Name & Title:    _______________________________________________
Review Date (UTC):                _______________________________________________
Total Events Evaluated:           29
Total Events Marked VERIFIED:     [   ]
Total Events Marked UNVERIFIED:   [   ]
Total Events in CONFLICT:         [   ]

Senior Architecture / QA Lead:    _______________________________________________
QA Concurrence Date (UTC):        _______________________________________________

Project Owner Final Approval:     _______________________________________________
Approval Date (UTC):              _______________________________________________
================================================================================
```

---

## 6. Technical Ingestion Procedure (Post-Review)

Upon completion of human review and formal Project Owner sign-off:
1. **Worksheet Archival:** The signed worksheet will be saved in `docs/` and cryptographically hashed.
2. **Automated Ingestion:** Antigravity will use `SemanticAnnotationService` to:
   - Read the authorized letters from this worksheet;
   - Validate every assigned letter against `VALID_ASL_ALPHABET` ($K=24$);
   - Update `Tier2SignEvent.label` in `data/dataset_c/annotations/{signer_id}/{session_id}/{clip_id}.json`;
   - Update `Tier4SequenceAnnotation.lexical_target` and `ordered_sign_labels`;
   - Regenerate `Tier1FrameRecord.frame_class_label` in corresponding Parquet tables;
   - Re-assert that temporal boundaries, transitions, raw video hashes, and manifest SHA-256 remain bit-for-bit identical;
   - Execute full test suite (`pytest`) to confirm zero regressions.
