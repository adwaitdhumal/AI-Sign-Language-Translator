# ASL Translator — Project Master Document

## 1. Executive Summary

A real-time AI Sign Language Translator: camera video is processed through
hand detection and landmark extraction, a trained classifier recognizes
signs, a translation engine aggregates recognized signs into text, and a
speech layer converts finalized text to audio. The project is built in six
stages, each ending with a review gate requiring explicit approval before
the next stage begins. This document is the single consolidated reference
for architecture, status, and decisions - updated at the end of every
stage rather than scattered across many small files.

## 2. Current Stage

**Stage 3 of 6 — Static Sign & Fingerspelling Recognition — Candidate Evaluation Complete (Review Gate: Rejection Policy Enforced).**

## 3. Project Status

| Stage | Name | Status |
|---|---|---|
| 1 | Foundation + Architecture | Approved |
| 2 | Computer Vision Pipeline | Approved |
| 3 | Sign Recognition | Candidate Evaluation Complete (Rejection Policy Enforced) |
| 4 | Translation Engine | Not started |
| 5 | Real-Time Product Experience | Not started |
| 6 | Production Release | Not started |

Stage 2 delivers: a hand-landmark domain model and normalization pipeline
(pure Python, framework-independent), a MediaPipe Tasks Vision adapter
behind a port interface, OpenCV-based frame decoding, a minimal WebSocket
endpoint for transport benchmarking, a benchmark-stats calculator, a
client-side (browser) MediaPipe path for comparison, and a Stage 2
demonstration UI (camera capture, live states, basic landmark overlay).
It deliberately contains no sign classification, translation, or speech
code. See Section 17 for full Stage 2 details, including what could and
could not be executed in the sandbox this was built in.

## 4. Architecture

**Backend:** hexagonal (ports & adapters), scoped pragmatically rather than
ceremonially.

- `domain/` — pure business rules. No framework imports. `vision/`
  populated in Stage 2 (models, validation, normalization - all pure
  stdlib, no MediaPipe/OpenCV/NumPy imports anywhere in this package).
  `recognition/`, `translation/`, `speech/` remain empty, for later stages.
- `application/` — `ports/vision.py` (the `HandLandmarkExtractorPort`
  Protocol) and `services/` (`ExtractHandLandmarksUseCase`,
  `benchmark_stats.py`) populated in Stage 2. `application/errors.py` is
  new - the contract every adapter must translate its own library
  exceptions into.
- `infrastructure/` — concrete adapters (MediaPipe, the trained model,
  a TTS engine, persistence). The only layer allowed to import third-party
  ML/vision/speech libraries. `vision/` populated in Stage 2
  (`mediapipe_hand_landmarker.py`, `frame_codec.py`).
- `api/` — FastAPI transport layer only (HTTP routes, WebSocket endpoints,
  Pydantic request/response schemas). Calls into `application/services`;
  never contains business logic itself. Stage 2 adds
  `/ws/vision-benchmark` (Part 8's intentionally minimal protocol) and
  `api/schemas/vision_ws.py`.
- `config/` — environment-driven settings via `pydantic-settings`
  (`BaseSettings` now lives in that separate package under Pydantic v2, not
  in core `pydantic`). Stage 2 adds hand-landmarker configuration
  (`hand_landmarker_model_path` and confidence/max-hands settings) - the
  model path is never hard-coded anywhere else in the codebase.

**Frontend:** feature-folder React.

- `app/` — global providers, app shell.
- `features/camera/` — populated in Stage 2: camera capture
  (`useCameraStream.ts`), client-side MediaPipe Tasks Vision JS
  (`handLandmarker.ts`, `useHandLandmarkDetection.ts`), landmark
  visualization (`LandmarkOverlay.tsx`), the demo UI
  (`CameraPreview.tsx`), and the benchmark debug panel
  (`BenchmarkPanel.tsx`). `features/recognition|translation|speech/`
  remain empty placeholders.
- `shared/design-system/` — token source of truth (`tokens.css`, consumed
  by Tailwind v4's CSS-first `@theme`; `theme.ts` for values JS/motion code
  needs as numbers rather than CSS custom properties).
- `shared/lib/` — Stage 2 adds `visionBenchmarkSocket.ts` (minimal
  WebSocket client) and `latencyStats.ts` (mirrors the backend's
  benchmark-stats math; intentionally duplicated, not shared, since
  frontend/backend are separate deployables).
- `shared/components/`, `types/` — still placeholders for Stage 5+.

**Communication architecture (HTTP + a minimal benchmark WebSocket):**
Stage 2 adds `/ws/vision-benchmark` - deliberately minimal (Part 8): no
recognition/translation/speech messages, no auth, no session persistence
beyond the connection's lifetime. The frame-vs-landmark transport question
(does the browser or the server run MediaPipe) is **still not decided** -
the benchmark mechanism now exists (Part 7: `scripts/benchmark_transport.py`
on the backend, `BenchmarkPanel.tsx` on the frontend) but producing real
measurements requires a running server, a real model file, and a real
camera/browser, none of which exist in the sandbox this was built in. See
Section 17.

## 5. Folder Structure

```
asl-translator/
├── .gitignore
├── README.md
├── docker-compose.yml        # placeholder stub only - Stage 6
├── docs/
│   └── PROJECT_MASTER.md
├── backend/
│   ├── pyproject.toml
│   ├── .env.example
│   ├── scripts/benchmark_transport.py       # Stage 2 (Part 7)
│   ├── src/asl_translator/
│   │   ├── domain/vision/{models,errors,validation,normalization}.py   # Stage 2
│   │   ├── domain/{recognition,translation,speech}/  (empty)
│   │   ├── application/errors.py, ports/vision.py,                     # Stage 2
│   │   │   services/{extract_hand_landmarks,benchmark_stats}.py
│   │   ├── infrastructure/vision/{frame_codec,                         # Stage 2
│   │   │   mediapipe_hand_landmarker}.py
│   │   ├── api/{routes,websocket,schemas}/, main.py                    # + vision_ws
│   │   └── config/settings.py
│   └── tests/{unit,integration,fixtures,performance}/                  # + performance
└── frontend/
    ├── package.json, tsconfig*.json, vite.config.ts, eslint.config.js
    ├── index.html
    ├── src/
    │   ├── main.tsx, app/App.tsx, app/providers/
    │   ├── features/camera/{types,useCameraStream,handLandmarker,       # Stage 2
    │   │   useHandLandmarkDetection,LandmarkOverlay,CameraPreview,
    │   │   BenchmarkPanel}
    │   ├── features/{recognition,translation,speech}/  (empty)
    │   ├── shared/design-system/{tokens.css,theme.ts}
    │   ├── shared/lib/{visionBenchmarkSocket,latencyStats}.ts           # Stage 2
    │   ├── shared/components/  (empty)
    │   └── types/  (empty)
    └── tests/{setup.ts,App.test.tsx,latencyStats.test.ts}
```

## 6. Technology Stack

Versions below were verified against current official sources immediately
before implementation (see Section 8 for notable corrections found during
that check).

**Backend:** Python 3.11, FastAPI 0.136.x, Pydantic 2.13.x,
pydantic-settings 2.7.x, Uvicorn 0.34.x, uv (dependency/environment
management). As of Stage 2, **OpenCV, MediaPipe 0.10.x, and NumPy moved
from an optional extra into core `dependencies`** - `api/main.py` now
imports the vision-benchmark WebSocket router unconditionally, which
imports the MediaPipe adapter, so these are load-bearing at app-startup
time, not optional (this was caught and fixed during Stage 2
implementation - see Section 17). Dev: pytest 8.3.x, pytest-cov, httpx2
(for FastAPI's `TestClient` - see Stage 1's Design Decisions),
`websockets` (new in Stage 2, for `scripts/benchmark_transport.py`),
Ruff 0.9.x, Black 24.10.x, isort 5.13.x, mypy 1.14.x (strict).
scikit-learn 1.8+ remains in the separate `ml` extra - still unused
until Stage 3.

**Frontend:** React 19.2.x, Vite 8.x (Rolldown-based bundler - an
architectural change from Vite's historical esbuild+Rollup pairing),
TypeScript 6.0.x (see Section 8 for why not 7.0), Tailwind CSS 4.3.x
(CSS-first, no `tailwind.config.ts`), Zustand 5.0.x (declared, not yet
used - Stage 2's UI state is local `useState`/hooks, not cross-feature
enough to need it), Motion 13.x (the package is `motion`, imported via
`motion/react` - it is the rebrand of Framer Motion; also not yet used -
Stage 2's UI has plain CSS transitions only, per Part 12's "restrained"
instruction), Vitest 4.1.x, React Testing Library 16.3.x, ESLint 9.x
(flat config). New in Stage 2: `@mediapipe/tasks-vision` 1.0.1 (browser-
side hand landmark detection - verified as current against npm and
Google's official Web/JS sample code, not the older `@mediapipe/hands`
Solutions-API package).

**Not yet added:** shadcn/ui components (no screen needs one yet), a
speech provider (deferred to Stage 5), PyTorch/TensorFlow (not justified
until/unless dynamic-sign temporal modeling is approved).

## 7. Design System

Tokens are defined in `frontend/src/shared/design-system/tokens.css` via
Tailwind v4's `@theme` directive - colors, typography, radius, elevation,
and motion duration/easing scales, all consumed as Tailwind utilities.

- **Palette:** a single near-black neutral base (`#0a0b0d`, not pure black)
  with one primary accent (`#4fd1ff`, cyan-leaning) and one AI-state color
  family (idle/analyzing/success/error) - not a color per feature.
- **Typography:** Inter (UI text) / JetBrains Mono (recognition/confidence
  readouts, once built) as the intended font stack; not yet loaded as
  actual web fonts in Stage 1 (falls back to system sans/mono).
- **Elevation:** soft, layered shadows (three-step scale) rather than harsh
  drop shadows, for depth without visual clutter.
- **Motion:** duration and easing tokens exist now so Stage 5's animation
  work has one source of truth to build on; no components use them yet
  beyond the placeholder shell.

Actual screens, states (idle/hover/press/loading/error), and AI-state-driven
animations are Stage 5 work, per the project's "tokens before
implementation" process.

## 8. Design Decisions

- **Hexagonal architecture, minimally applied:** ports exist only at real
  swap points (vision, ML inference, speech), not invented per-class.
- **Classical ML for Stage 3, scoped to static signs/fingerspelling:**
  landmark + scikit-learn classification is well-suited to a small,
  low-latency, low-data vocabulary. Dynamic/motion signs need temporal
  modeling and are explicitly out of scope until a separate decision.
- **Frame-vs-landmark transport left open:** a real Stage 2 benchmark
  decides this; no architecture is built around an unverified guess.
- **TypeScript pinned to 6.0.x, not 7.0.x:** TypeScript 7.0 (a Go-based
  compiler rewrite) became stable in August 2026, but its own release
  announcement states it will not have a stable *programmatic* API until
  "several months" after release, and ecosystem tooling (ESLint plugins,
  editor integrations) was still catching up as of this project's start.
  6.0.x is the last release on the mature JS-based implementation and is
  fully ecosystem-compatible. This is a call worth revisiting once 7.x
  tooling support matures.
- **shadcn/ui defaults accepted (Base UI, not Radix):** per your decision,
  the current CLI default is used as-is; no components are installed yet
  in Stage 1.
- **No `readme` field in `backend/pyproject.toml`:** the backend is an
  internal application package, never published to PyPI, so package
  metadata's long-description field serves no real purpose. It was
  initially set to `readme = "README.md"`, but Hatchling resolves that
  path relative to `pyproject.toml`'s own directory (`backend/`), not the
  repo root where the actual `README.md` lives - this broke `uv sync`.
  Pointing it at `readme = "../README.md"` was considered and rejected:
  current Hatchling versions (1.32.0+) treat readme paths outside the
  project directory as a hard error (confirmed via Hatchling's own
  GitHub issue tracker), so that pattern is unreliable even though it
  worked in older versions. Removing the field entirely is the cleanest
  fix - it doesn't require duplicating `README.md` into `backend/`, and
  it accurately reflects that this package has no publish-time need for
  one.
- **Explicit `declare module "*.css" {}` added to `vite-env.d.ts`:**
  investigated with a real TypeScript 6.0.3 compiler (`--traceResolution`)
  rather than guessing. Root mechanism confirmed: the `*.css` ambient
  module declaration that makes `import "@/index.css"` satisfy
  `noUncheckedSideEffectImports` comes entirely from the
  `/// <reference types="vite/client" />` line - if that reference
  doesn't resolve for any reason, the declaration never loads and
  `TS2882` is the correct, expected result, not a false positive. This
  was verified empirically (isolated repro + a live run against the
  real project) by fetching Vite's actual current `client.d.ts` source
  and reproducing the exact failure via an unresolved reference. Adding
  the same declaration directly, alongside the existing reference (not
  replacing it), removes the dependency on that single resolution path
  without touching `noUncheckedSideEffectImports`, `strict`, or the
  alias. Full trace-level investigation notes were shared with the user
  directly rather than duplicated here.
- **Added `src/vite-env.d.ts`:** this file was missing entirely - it was
  never generated in this scaffold, and its absence was the actual root
  cause of the `TS2882` CSS side-effect import error. TypeScript 6.0
  enabled `noUncheckedSideEffectImports` behavior more strictly, which
  requires a source file or ambient module declaration for every
  side-effect import (`import "@/index.css"`); Vite's own client types
  (`/// <reference types="vite/client" />`) supply the wildcard ambient
  declarations for CSS/asset imports and are exactly what every official
  Vite scaffold generates into this conventional file. Since `src` is
  already in `tsconfig.app.json`'s `include`, TypeScript picks it up with
  no further config changes - the fix is the one missing file, not a
  suppression.
- **`baseUrl` removed from `tsconfig.app.json`:** TypeScript 6.0 deprecated
  `baseUrl` (removal planned for 7.0). It was never required for the `@/*`
  alias in the first place - with `moduleResolution: "bundler"`, `paths`
  entries resolve relative to the tsconfig file itself once prefixed with
  `./` (`"@/*": ["./src/*"]`), which is the currently documented migration.
  No `ignoreDeprecations` suppression was used.
- **`import.meta.dirname` instead of `__dirname` in `vite.config.ts`:**
  `__dirname` is a CommonJS global and doesn't exist in this ESM config
  file; Vite's own native config loader (`configLoader: 'native'`, planned
  to become Vite's default) explicitly flags `__dirname` as unsupported
  and recommends `import.meta.dirname` - a standard ESM/Node API available
  since Node 20.11 (the project targets Node 20+). Added `@types/node` as
  a devDependency so both `node:path`'s types and `import.meta.dirname`'s
  type resolve - it wasn't declared before, which was the actual root
  cause of the `node:path`/`__dirname` type errors, not a tsconfig
  omission.
- **`Annotated[Settings, Depends(get_settings)]` instead of a default-value
  `Depends()`:** the original `settings: Settings = Depends(get_settings)`
  signature triggers Ruff's B008 (no function calls in argument defaults),
  because `Depends()` is evaluated as a literal default value at that
  position. Moving it into `Annotated[...]` metadata is FastAPI's own
  documented preferred dependency-injection style (not a workaround we
  invented), and it resolves B008 as a side effect since the call is no
  longer sitting in the default-argument slot the rule inspects. This
  changes syntax only - request/response behavior is identical. Rejected
  alternatives: disabling B008 globally (loses real protection elsewhere),
  a bare `# noqa` (masks the pattern instead of fixing it), and Ruff's
  `extend-immutable-calls` allowlist option (a valid, narrower alternative
  we considered, but `Annotated` fixes the actual code pattern rather than
  telling the linter to tolerate it).
- **`httpx2` instead of `httpx` as the test-client dependency:** verified
  this is a real, current ecosystem change, not something to silence
  blindly. httpx's original maintainer stopped active development in 2025;
  Pydantic Services forked it as `httpx2` in May 2026 (same API, same
  code, new steward), and Starlette's `TestClient` - which FastAPI's
  `TestClient` wraps - now prefers `httpx2`, emitting
  `StarletteDeprecationWarning` when only plain `httpx` is present
  (confirmed against Starlette's current docs and a FastAPI maintainer's
  guidance in a project discussion thread). Swapping the dev dependency is
  the documented fix, not a cosmetic warning-suppression.
- **`pydantic-settings` used explicitly:** Pydantic v2 moved `BaseSettings`
  out of core `pydantic` into this separate package - using the old
  `from pydantic import BaseSettings` would fail on the pinned version.
- **uv / Astral-OpenAI acquisition:** noted for awareness (Astral, uv's
  maker, was acquired by OpenAI in March 2026); uv remains open source and
  unchanged for users so far. Not a blocker.

## 9. ML Approach
 
Implemented in Stage 3: A 107-dimensional deterministic geometric feature extractor
(`infrastructure/ml/geometric_feature_extractor.py`) processes 21 normalized hand
landmarks from Stage 2. It canonicalizes handedness (reflects $x$-coordinates for
`LEFT` hands), computes 26 key pairwise Euclidean bone distances, 15 joint angle cosines
(flexion joints + wrist-origin inter-finger MCP spreads), and 3 palm normal vector
coordinates with degenerate fallback to $[0, 0, 1]$.
 
A reproducible training and evaluation pipeline (`scripts/train_recognition_model.py`)
supports four candidate architectures (Logistic Regression, SVC with RBF kernel and
Platt calibration, Random Forest, and HistGradientBoosting), evaluated via 5-fold cross
validation and scored against mandatory production thresholds (Macro F1 $\ge 0.90$, Worst
Recall $\ge 0.80$, Latency $< 3.0\text{ ms}$, Size $< 25\text{ MB}$, Multiclass Brier
Score $\le 0.15$). The Stage 3 Rejection Policy is strictly implemented.
 
At inference time, `SklearnSignClassifierAdapter` evaluates calibrated confidence and
ambiguity margins (`Settings.recognition_min_confidence = 0.70`, `recognition_min_margin = 0.15`),
streaming predictions over `/ws/recognition`.
 
## 10. Dataset
 
Dataset ingestion, schema validation, and signer-aware / stratified splitting are fully
implemented in `infrastructure/ml/dataset.py`.
 
Physical Dataset Status: In strict compliance with the Critical Dataset Rule, training
data was not fabricated. The pipeline awaits a physical dataset CSV/Parquet file
(e.g., public ASL static fingerspelling dataset placed at `data/asl_static_landmarks.parquet`
or specified via `--dataset-path`). Synthetic fixtures are strictly isolated to automated tests.

## 11. Testing Strategy

**Backend (Stage 1):** `tests/integration/test_health_endpoint.py` exercises
the real FastAPI app - written but not executed in the sandbox this repo
was built in (no `fastapi` installed there).

**Backend (Stage 2):** unlike Stage 1, most of this stage's backend code
**was genuinely executed**, not just syntax-checked - the sandbox
unexpectedly had real `numpy`/`opencv-python`/`mediapipe` installed
(though still not `fastapi`/`pytest`). 49 real test-function executions
pass (domain validation/normalization, the use case with a fake port,
benchmark-stats math, real OpenCV JPEG encode/decode round-trips, and
real MediaPipe model-load failure handling against genuine `FileNotFoundError`/
`RuntimeError`s). `pytest` itself was not installed, so these ran through
a small local shim that executes the real `pytest`-decorated test
function bodies directly - see Section 17 for exactly what that means and
its limits. The WebSocket integration tests and anything needing a real
`.task` model file remain written-but-unexecuted.

**Frontend (Stage 1):** `tests/App.test.tsx` - written but not executed
(no `node_modules` in that sandbox).

**Frontend (Stage 2):** `tests/App.test.tsx` updated for the new UI;
`tests/latencyStats.test.ts` added. Neither executed via `vitest` itself
(still not installed), but `latencyStats.ts`'s logic was independently
verified for real via the sandbox's global `tsx` runtime - see Section 17.

## 12. Performance

Stage 1 had no real workload to measure. Stage 2 adds a genuine (if
narrow) performance sanity test -
`tests/performance/test_landmark_processing_sanity.py` - which asserts
decode+normalize stays under a generous 50ms sanity ceiling over 100 runs
of synthetic data. **This was actually executed and passes** (see Section
17), but it is explicitly a regression sanity check, not a real-world
performance or accuracy claim - it doesn't touch actual MediaPipe
inference (which needs a real model file this repo doesn't bundle) or
real camera/network conditions. Real end-to-end latency numbers require
the Stage 2 transport benchmark to actually be run - see Section 17's
"Benchmark Results" subsection for why that's still pending.

## 13. Deployment

Not yet implemented (Stage 6). `docker-compose.yml` exists only as a
placeholder stub with no services defined, since no Dockerfiles exist yet -
an early functional-looking compose file would misrepresent what's
actually deployable.

## 14. Known Issues

- No `uv.lock` or `node_modules/` exist in this scaffold - dependencies
  have not been installed anywhere (see README's "provenance" note).
- Exact patch versions for several frontend dev dependencies (e.g.
  `@vitejs/plugin-react`, `typescript-eslint`, ESLint plugins) are
  specified as caret ranges based on verified major/minor versions rather
  than a single verified exact patch, since real-time registry lookups
  were not possible during implementation. Run `npm outdated` after
  `npm install` to confirm.
- Web fonts (Inter, JetBrains Mono) are referenced in `tokens.css` but not
  yet loaded via an actual `@font-face`/link - falls back to system fonts
  until Stage 5.
- **No Hand Landmarker `.task` model file is bundled with this repo** (by
  design - Part 2 requires the model path be configurable, not
  hard-coded). The backend's `HAND_LANDMARKER_MODEL_PATH` must be
  downloaded and set locally before `/ws/vision-benchmark` can do
  anything beyond report `ModelLoadError`. See README.md's Stage 2 setup.
- **The Part 7 transport benchmark has not actually been run.** The
  mechanism exists on both sides (`scripts/benchmark_transport.py`,
  `BenchmarkPanel.tsx`) and was reasoned through carefully, but producing
  real latency/bandwidth/FPS numbers needs a running backend with a real
  model file, and a real browser with camera access - none of which
  exist in the sandbox this was built in. **No numbers have been
  fabricated; none are reported.** This is a genuine open item, not an
  oversight - see Section 17.
- The WebSocket integration tests
  (`tests/integration/test_vision_benchmark_websocket.py`) and the
  end-to-end MediaPipe detection path could not be executed - the former
  needs `fastapi`, the latter needs a real model file. Both were written
  to the same standard as everything else and are ready to run once
  dependencies/model are in place.
- `MediaPipeHandLandmarkerAdapter` uses MediaPipe's IMAGE running mode
  (each frame treated independently) rather than VIDEO/LIVE_STREAM (which
  track state across frames) - a deliberate Stage 2 scoping choice, not
  an oversight; revisit once the transport benchmark concludes whether
  the backend even remains in the real-time detection path.

## 15. Future Improvements

- Stage 2 (this stage) → Stage 3: **run the transport benchmark for
  real** (Part 7) before starting Stage 3 - the recommendation in
  Section 17 is explicitly provisional pending that. Also: download a
  real Hand Landmarker model file and run the currently-unexecuted
  WebSocket/end-to-end tests against it.
- Stage 3: collect/select a static-sign dataset; train and evaluate a
  classifier; wire real inference into `infrastructure/ml/`.
- Stage 4: temporal aggregation/debouncing logic for sign → text.
- Stage 5: WebSocket streaming (the real recognition/translation
  protocol - `/ws/vision-benchmark` from Stage 2 is not that protocol
  and should likely be retired once the transport decision is made),
  live UI, AI-state-driven animations, speech provider selection
  (verified against current docs at that time), Zustand/Motion actually
  put to use (both are dependencies already but idle since Stage 1).
- Stage 6: Dockerfiles, real `docker-compose.yml`, CI/CD, production
  hardening.
- Longer-term, separately-approved scope: dynamic/motion sign support via
  temporal modeling (would justify introducing a deep learning framework).

## 16. Stage 2 — Computer Vision Pipeline (Detail)

### Dependency verification (Part 1)

Checked against current official sources/introspection of the actually
installed packages (not assumed from training data):

- **MediaPipe Tasks Vision, Python:** `mediapipe` 0.10.33 (genuinely
  installed in the sandbox this was built in - see "What was actually
  executed" below). Confirmed via introspection that
  `mediapipe.tasks.python.vision.HandLandmarker` /
  `HandLandmarkerOptions` / `RunningMode` exist with the expected
  fields (`min_hand_detection_confidence`, `min_hand_presence_confidence`,
  `min_tracking_confidence`, `num_hands`, `running_mode`,
  `result_callback`) - the current Tasks API, not the legacy, deprecated
  `mp.solutions.hands` Solutions API.
- **MediaPipe Tasks Vision, JS/browser:** `@mediapipe/tasks-vision`
  1.0.1 (current on npm), API pattern confirmed against Google's own
  current Web/JS sample code (`FilesetResolver.forVisionTasks`,
  `HandLandmarker.createFromOptions`, `.detectForVideo`).
- **OpenCV:** `opencv-python` (installed, `cv2` 4.13.0 in the sandbox).
- **NumPy:** installed, 2.4.4 in the sandbox.
- **FastAPI WebSocket support:** native (`fastapi.WebSocket`,
  `WebSocketDisconnect`) - no extra dependency beyond FastAPI itself.
- **Browser camera API:** `navigator.mediaDevices.getUserMedia` - a
  long-stable Web API, not re-verified via search (no indication of
  recent change); `DOMException.name` values (`NotAllowedError`,
  `NotFoundError`, `NotReadableError`) used for error-state mapping are
  part of the same stable spec.

### MediaPipe integration (Part 2)

`infrastructure/vision/mediapipe_hand_landmarker.py` is the only module
allowed to import `mediapipe`. Configurable via
`MediaPipeHandLandmarkerConfig` (model path, max hands, three confidence
thresholds - all sourced from `Settings`, never hard-coded). Model
load failures are handled explicitly: **empirically confirmed** (not
assumed) that MediaPipe raises `FileNotFoundError` for a missing model
file and `RuntimeError` ("Unable to open zip archive") for a corrupt
one - both are caught and translated into the application's own
`ModelLoadError`, confirmed by test to not leak the original MediaPipe/
Python exception type. Uses IMAGE running mode (each `extract()` call
independent) - see Known Issues for why VIDEO/LIVE_STREAM wasn't chosen.

### Landmark representation (Part 3)

`domain/vision/models.py`: `Landmark` (raw x/y/z), `NormalizedLandmark`
(distinct type so raw and normalized coordinates can't be mixed up),
`Handedness` enum (`LEFT`/`RIGHT`/`UNKNOWN` - `UNKNOWN` exists for
defensive handling of any unrecognized upstream label), `FrameMetadata`
(width/height/timestamp), `DetectedHand` (landmarks + handedness +
confidence + optional world landmarks), `HandDetectionResult` (a tuple
of hands - **empty is a valid result, not an error**: "no hand
detected" is expected, not exceptional). All pure dataclasses, zero
framework imports.

### Normalization (Part 4)

`domain/vision/normalization.py`: translates every landmark relative to
the wrist (landmark index 0), then scales by the wrist-to-middle-finger-
MCP distance (landmark index 9) - chosen over a bounding-box-diagonal
approach because a single skeletal distance stays roughly constant
regardless of finger pose, whereas a bounding box changes shape (and
therefore scale) as fingers curl, which would make the same static
handshape normalize inconsistently depending on framing. Degenerate
geometry (wrist and scale-reference landmark numerically coincident)
raises `DegenerateHandGeometryError` rather than dividing by
near-zero. **Mathematically proven, not just asserted**, via real test
execution: translating or scaling the same hand shape produces
identical normalized output (see "What was actually executed" below).

### Validation (Part 5)

`domain/vision/validation.py`: landmark count (must be exactly 21),
finite coordinates (rejects NaN/Inf), confidence range (`[0, 1]`),
handedness label (must be `"Left"` or `"Right"` from MediaPipe - an
unrecognized label is treated as `Handedness.UNKNOWN` by the adapter
rather than raised, since it's plausible future-MediaPipe-version
behavior, not necessarily corrupt data). Each raises
`InvalidLandmarkDataError` with a specific message rather than
returning a bool.

### Camera implementation (Part 6)

`frontend/src/features/camera/useCameraStream.ts`: wraps
`getUserMedia`, exposes `idle` / `requesting_permission` /
`camera_active` / `error` states with specific messages for permission
denial, no camera device, and camera-in-use. Deliberately minimal per
Part 6 - no recording, no device selection UI, no resolution
negotiation beyond an ideal-640x480 hint.

### WebSocket implementation (Part 8)

`/ws/vision-benchmark` (`api/websocket/vision_benchmark.py`): accepts a
connection, constructs the MediaPipe adapter once (not per-frame), then
loops handling two message types - `frame` (binary frame follows;
backend runs MediaPipe: Option B) and `landmarks_ping` (no frame; just
measures round-trip: Option A simulation). A malformed message or a
per-frame processing failure sends an `ErrorMessage` and keeps the
connection open; only a real disconnect or an unrecoverable model-load
failure at connection time ends the session. No recognition/
translation/speech messages, no auth, no session persistence - exactly
Part 8's restriction.

### Benchmark methodology (Part 7)

Two matched tools: `backend/scripts/benchmark_transport.py` (Python,
`websockets` client, `--mode landmarks` or `--mode frames`, reports
mean/median/p95/min/max round-trip over N samples) and
`frontend/src/features/camera/BenchmarkPanel.tsx` (browser debug panel,
Option A ping round-trips against a live backend, using the same
mean/median/p95 math independently reimplemented in
`shared/lib/latencyStats.ts`). Both are real, runnable tools - not
production infrastructure, per Part 7's explicit allowance.

### Benchmark results (Part 7) — NOT YET AVAILABLE

**Honestly: no benchmark has actually been run.** Producing real
latency/bandwidth/FPS numbers requires a running backend (with a real
downloaded model file), a real browser, and a real camera - none of
which exist in the sandbox this repository was built in (no network to
install `fastapi`/`websockets`/frontend `node_modules`, no camera
device, no browser). Fabricating plausible-looking numbers here would
violate this project's explicit "never claim a check passed unless it
was actually executed" rule applied to measurements, not just tests.
**This is the single largest open item in Stage 2** - see "Final
transport recommendation" below.

### Final transport recommendation — PROVISIONAL, PENDING REAL DATA

No recommendation can be responsibly made without the Part 7 benchmark
actually running. Once you run `scripts/benchmark_transport.py` against
a real backend (both `--mode landmarks` and `--mode frames`) and the
`BenchmarkPanel` in a real browser, record the results in this section
and the decision can be finalized. Until then, treat the transport
architecture as genuinely undecided, exactly as Stage 1 left it.

### What was actually executed (and what wasn't)

This sandbox unexpectedly had `numpy`, `opencv-python`, and `mediapipe`
genuinely installed (though still not `fastapi`, `pydantic`, `pytest`,
`ruff`, `black`, `isort`, `mypy`, or any frontend `node_modules`). This
changed what could be honestly verified this stage:

- **Genuinely executed, real pass results:** all of `domain/vision/`
  (validation + normalization - 28 test-function passes, including
  mathematical proof of translation/scale invariance), the
  `ExtractHandLandmarksUseCase` against a fake port (7 passes),
  `benchmark_stats.py` (5 passes), `frame_codec.py` against real
  OpenCV-encoded JPEG bytes including a genuine BGR→RGB channel-order
  check (5 passes), `MediaPipeHandLandmarkerAdapter`'s model-load error
  handling against a real missing file and a real corrupt file (3
  passes), and the performance sanity test (1 pass) - **49 total**.
  `pytest` itself is not installed, so these ran through a small local
  shim (`/tmp/pytest_shim` in that session, not part of this
  repository) that directly calls the real `pytest`-decorated test
  function bodies with `raises`/`approx`/`parametrize`/`fail`
  equivalents - genuine execution of the real assertions, not pytest
  the tool.
- **Genuinely executed on the frontend:** `latencyStats.ts`'s logic,
  run for real via the sandbox's globally available `tsx` runtime
  (independent of `npm install`), confirming its math matches the
  backend's Python implementation.
- **A real bug was found and fixed via this verification:** two
  frontend hooks referenced `React.RefObject` without importing
  `React`, which fails under `verbatimModuleSyntax` regardless of
  which packages are installed - caught by running the real global
  TypeScript compiler (`tsc`) against the actual project files and
  filtering out the expected "package not installed" noise. Also
  caught during this stage: `mediapipe`/`opencv-python`/`numpy` had
  been left in an *optional* extra in `pyproject.toml` from Stage 1,
  but `api/main.py` now imports them unconditionally at startup - moved
  to core `dependencies` (see Section 6).
- **Written but not executed:** the WebSocket integration tests (need
  `fastapi`), the end-to-end MediaPipe detection path (needs a real
  `.task` model file, not bundled with this repo by design), all
  frontend component/UI tests via `vitest` (needs `npm install`), and -
  most importantly - the actual Part 7 benchmark measurements (needs a
  running server, real camera, real browser).

### Files added

Backend: `domain/vision/{errors,models,validation,normalization}.py`;
`application/errors.py`, `application/ports/vision.py`,
`application/services/{extract_hand_landmarks,benchmark_stats}.py`;
`infrastructure/vision/{frame_codec,mediapipe_hand_landmarker}.py`;
`api/schemas/vision_ws.py`, `api/websocket/vision_benchmark.py`;
`scripts/benchmark_transport.py`; nine test files across
`tests/unit/domain/vision/`, `tests/unit/application/`,
`tests/unit/infrastructure/vision/`, `tests/integration/`,
`tests/performance/`, plus `tests/fixtures/{fake_hand_landmark_extractor,
sample_landmarks}.py`.

Frontend: `features/camera/{types,useCameraStream,handLandmarker,
useHandLandmarkDetection,LandmarkOverlay,CameraPreview,
BenchmarkPanel}.{ts,tsx}`; `shared/lib/{visionBenchmarkSocket,
latencyStats}.ts`; `tests/latencyStats.test.ts`.

### Files modified

`config/settings.py` (+ hand-landmarker fields), `.env.example` (+
Stage 2 vars), `api/main.py` (+ WebSocket router), `pyproject.toml`
(vision deps moved to core; `websockets` added to dev),
`domain/vision/__init__.py`, `application/{ports,services}/__init__.py`,
`infrastructure/vision/__init__.py` (all updated re-exports),
`frontend/package.json` (+ `@mediapipe/tasks-vision`), `App.tsx` (Stage
2 demo UI), `tests/App.test.tsx` (updated assertions).

### Technical debt

- The WebSocket message-handling loop
  (`api/websocket/vision_benchmark.py`) is a single `while True` with
  if/elif dispatch - fine at two message types, will need restructuring
  (e.g. a small dispatch table) if Stage 5's real protocol grows it.
- `latencyStats.ts` and `benchmark_stats.py` duplicate the same math in
  two languages - acceptable for now (no shared runtime package exists
  between frontend/backend), but worth a second look if more shared
  logic accumulates.
- The Stage 2 demo UI (`CameraPreview.tsx`) uses plain Tailwind
  transition utilities, not `motion`/Zustand (both already
  dependencies) - intentional restraint per Part 12, but means those
  two packages are still unused two stages in.

## 17. Stage 3 Delivery & Evaluation Details

### What Stage 3 delivers
- **Domain Layer (`domain/recognition/`):** Pure Python domain entities (`SignPrediction`, `RecognitionResult`) and domain errors (`RecognitionDomainError`, `InvalidFeatureVectorError`, `EmptyLandmarksError`, `InsufficientSignersError`).
- **Feature Extractor:** 107-dimensional geometric feature extractor (`infrastructure/ml/geometric_feature_extractor.py`) implementing handedness canonicalization, pairwise bone distances, joint angle cosines with zero-norm fallbacks, and palm normal vector calculation.
- **Dataset Ingestion & Extraction:** Complete processing of the Pugeault & Bowden ASL Finger Spelling Dataset (`fingerspelling5`, Dataset A) producing 60,000 samples across 24 classes (A-Y excl. J/Z) and 5 signers (A-E) saved to `data/asl_static_landmarks.parquet` (67 columns, 0 detection/normalization failures).
- **Vocabulary-Constrained Signer-Aware Split:** Dynamic coverage classification routing partial-coverage Signer E to Train and partitioning full-coverage Signers A, B, C, D with 0 signer overlap: Train = {A, C, E} (33,357 samples, 55.60%), Val = {B} (13,809 samples, 23.02%), Test = {D} (12,834 samples, 21.39%, strictly sequestered). All partitions have all 24 classes.
- **Candidate Evaluation:** 5 model architectures evaluated with corrected 2-fold symmetrical full-coverage signer-grouped CV on Train (Fold 1: Train C+E, Val A; Fold 2: Train A+E, Val C; 0 signer overlap, 24/24 classes) and evaluated on unseen Signer B (Validation).
- **Rejection Policy Enforcement:** No candidate met all 6 production thresholds simultaneously. No `sign_classifier.joblib` artifact was created, test set was kept pristine, and pipeline halted with status `BLOCKED_THRESHOLDS_UNMET`.
- **Quality Gates:** All backend pytest tests passing, all frontend Vitest tests passing, 0 Ruff/Black/isort/Mypy errors, 0 ESLint/TypeScript errors.

### Candidate Evaluation Summary Matrix:
| Candidate | 2-Fold Grouped CV F1 (Train) | Val Macro F1 | Val Worst Recall | Val Brier | Latency Mean (p95) | Artifact Size | Thresholds Passed? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Target Thresholds** | — | $\ge 0.90$ | $\ge 0.80$ | $\le 0.15$ | $< 3.0\text{ ms}$ | $< 5.0\text{ ms}$ | $< 25.0\text{ MB}$ | **All 6 Req.** |
| **Logistic Regression (V1 107-D)** | $0.8696 \pm 0.0066$ | $0.8884$ | $0.4932$ (T) | $0.1609$ | **0.92 ms** (1.64 ms) | **0.02 MB** | **NO** |
| **Logistic Regression (V2 111-D)** | $0.8704 \pm 0.0063$ | $0.8885$ | $0.5107$ (T) | $0.1631$ | **1.07 ms** (1.76 ms) | **0.02 MB** | **NO** |
| **Linear SVC (V1 107-D)** | $0.8659 \pm 0.0039$ | **0.9062** | $0.6161$ (R) | **0.1437** | 12.30 ms (13.76 ms) | **0.06 MB** | **NO** |
| **Linear SVC (V2 111-D)** | $0.8686 \pm 0.0041$ | **0.9066** | $0.5631$ (R) | **0.1403** | 12.45 ms (13.92 ms) | **0.06 MB** | **NO** |
| **SVC RBF (V2 111-D)** | $0.8237 \pm 0.0035$ | $0.8560$ | $0.1326$ (T) | $0.2136$ | 20.12 ms (22.45 ms) | 4.60 MB | **NO** |
| **Random Forest (V2 111-D)** | $0.8233 \pm 0.0082$ | $0.8956$ | $0.2008$ (T) | $0.1655$ | 33.50 ms (45.10 ms) | 4.15 MB | **NO** |
| **HistGradientBoosting (V2 111-D)** | $0.8292 \pm 0.0080$ | $0.8983$ | $0.3665$ (T) | $0.1631$ | 58.20 ms (79.40 ms) | 2.48 MB | **NO** |

## 18. Stage 4 Delivery Details (Milestone 1: Temporal Data Contract & Ingestion)

### What Stage 4 Milestone 1 Delivers
- **Architecture & Infeasibility Analysis (`STAGE_04_TEMPORAL_ARCHITECTURE.md`):** Formal Milestone 0 finding documenting that Dataset A (`fingerspelling5`) lacks natural articulatory movement, coarticulation, and inter-sign transitions, rendering it unfeasible for training continuous temporal models without synthetic concatenation.
- **Domain Layer (`domain/temporal/`):** Pure Python immutable domain models (`TemporalFrameState`, `TemporalSegmentType`, `SignerPartition`, `TemporalSegment`, `TemporalFrameInput`, `TemporalSequenceMetadata`, `TemporalSequence`, `SignerSplitDefinition`) and domain error hierarchy (`TemporalDomainError`, `TemporalMonotonicityError`, `TemporalSchemaInconsistencyError`, `TemporalSegmentBoundaryError`, `SignerSequestrationError`, `DuplicateSignerPartitionError`).
- **Safety & Sequestration Invariants (`domain/temporal/validation.py`):** Strictly enforced monotonic timestamps/frame indices, uniform feature schema versions, boundary constraints, and complete cryptographic-grade isolation of sealed signers (Signer D).
- **Application Services & Ports (`application/ports/temporal_dataset.py`, `application/services/`):** Clean port contracts (`TemporalDatasetReaderPort`, `TemporalSplitterPort`), `TemporalSplitService` verifying signer disjointness and blocking sealed signers, and `InspectTemporalDatasetService` calculating structural feasibility metrics.
- **Infrastructure Adapter (`infrastructure/temporal/local_dataset_adapter.py`):** Production JSON filesystem adapter supporting single-sequence and multi-sequence manifests with domain validation and bidirectional serialization.
- **Inspection CLI Tool (`scripts/inspect_temporal_dataset.py`):** CLI utility generating structured reports on frame rate, missing hand rate, interval distributions, transition pairs, and feasibility verdicts (`FEASIBLE_FOR_TEMPORAL_MODELING`, `UNFEASIBLE_MISSING_TRANSITIONS`). Includes `--synthetic-demo` mode for offline verification.
- **Verification & Quality Assurance:** 21 new unit tests (208 total unit and integration tests passing across backend), 0 Ruff errors, 0 Black format errors, 0 Mypy strict errors. Stage 3 static recognition components and sequestered Signer D remain 100% untouched.

## 19. Stage 5.2 Delivery Details (Real-Time Client-Side Vertical Slice & Speech)

### Status
`IMPLEMENTED & AUTOMATED VERIFICATION PASSED`
*(Physical browser/device E2E pending environment availability)*

### What Stage 5.2 Delivers
- **WebSocket Client (`features/translation/liveWebSocketClient.ts`):** Focused TypeScript client implementing the full `/ws/live` protocol (`stream_input`, `session_control`, `ping`, `live_state`, `session_control_ack`, `pong`, `error`).
- **Live Translation Session Hook (`features/translation/useLiveTranslationSession.ts`):** React hook orchestrating frame pacing (100 ms / 10 FPS), async in-flight overlap guard, connection lifecycle, landmark schema validation (21-point requirement), and error recovery.
- **State Machine Resolver (`features/translation/stateResolver.ts`):** Deterministic presentation state resolver mapping stream events into the 8 required Stage 5.2 states (`IDLE`, `CAMERA_ACTIVE`, `HAND_DETECTED`, `ANALYZING`, `SIGN_RECOGNIZED`, `TRANSLATION_UPDATED`, `SPEAKING`, `ERROR`) with strict precedence.
- **Translation Display (`features/translation/TranslationDisplay.tsx`):** UI component displaying translation text, partial/final indicators, validation states, active prediction labels, server turnaround latency, recent sign tokens, speaking indicator, and session reset.
- **Live Session View (`features/translation/LiveSessionView.tsx`):** Integrated vertical slice component combining camera stream, landmark overlay, WebSocket live session, and translation display.
- **Speech Service (`features/speech/`):** Decoupled `SpeechService` abstraction and `WebSpeechAdapter` implementing browser-native Web Speech API synthesis with consecutive duplicate suppression, utterance cancellation, and support detection.

### Model Dependency & Known Limitations
- The `/ws/live` backend runtime expects a trained static sign classifier artifact at `models/sign_classifier.joblib` (or `backend/models/sign_classifier.joblib`), configured via `Settings.recognition_model_path`.
- In Stage 3, the Rejection Policy was enforced (`BLOCKED_THRESHOLDS_UNMET`), so no production classifier artifact was committed to Git (and `models/` is gitignored).
- In a pristine checkout without this artifact on disk, the backend cleanly closes `/ws/live` with WebSocket code 1011 (`MODEL_UNAVAILABLE`). The frontend catches code 1011 and displays a user-friendly error banner without crashing.
- Automated tests mock or inject `FakeClassifierAdapter`, ensuring 100% test reproducibility.

### Verification Summary
- **Frontend Automated Tests:** 8 test files, 49 tests passed (Vitest).
- **Frontend Typecheck & Lint:** 0 TypeScript errors (`tsc -b --noEmit`), 0 ESLint errors/warnings (`eslint .`).
- **Frontend Build:** Production bundle built successfully (`vite build`).
- **Backend Regression Suite:** 19 Stage 4 temporal tests passed; 46 Stage 3 & Stage 5.1 tests passed (65 passed total).
- **Backend Lint:** Ruff clean on live session endpoints and services.
- **Physical Verification:** Physical webcam and audio verification NOT PERFORMED due to headless CI sandbox environment limitations.

### Technical Debt
- `LiveSessionView` is modularized in `features/translation/` and tested in isolation; the root `App.tsx` retains the Stage 2 demonstration shell to preserve baseline tests until Stage 5.3 UI integration.
- Speech synthesis currently supports browser-native Web Speech API only; remote cloud TTS fallback is deferred.
- Visual animations and motion transitions for presentation state changes are deferred to Stage 5.3 UI Polish & Motion Design.

## 20. Changelog

- **Stage 5.2** — Real-Time Client-Side Vertical Slice & Speech: Implemented frontend `/ws/live` WebSocket client, `useLiveTranslationSession` hook with 100 ms frame pacing and in-flight guard, deterministic 8-state presentation resolver, `TranslationDisplay` UI, `LiveSessionView` vertical slice, and `WebSpeechAdapter` with duplicate speech suppression. Automated verification: 49 frontend tests pass, 65 backend regression tests pass, TypeScript/ESLint/Ruff 0 errors. Physical E2E verification pending environment hardware availability. Model artifact dependency documented as existing Stage 3 limitation.
- **Stage 5.1** — Unified Real-Time Session Engine: Implemented `/ws/live` WebSocket endpoint, per-client session isolation, Pydantic message schemas, and session lifecycle management.

- **Stage 4** — Milestone 8-G (Dataset C Expansion & Collection Readiness Planning): Established comprehensive operational readiness plan (cohort expansion, session independence, 11-category repertoire matrix, capture standards, four-tier semantic annotation workflow, repeated-sign invariants, rest-buffer comparison, leakage-safe evaluation design, failure protocols, operator checklists, and admission readiness checklist). Zero data collected, zero annotations created, manifest bit-for-bit preserved (606a1348...), Dataset C strictly UNADMITTED; M9 not authorized.
- **Stage 4** — Milestone 8-F (Dataset C Collection Protocol & Multi-Tier Annotation Tooling): Implemented CollectionWorkflowService (11 M7 continuous categories, speed/pause tiers, Signer D exclusion, duplicate SHA-256 detection), DatasetCDispositionService (SES01 quarantine, SES02 reject, SES03 candidate proposals; decoupled safety-locked manifest mutation), SemanticAnnotationService (4-tier multi-pass annotation, K=24 static manual alphabet, consensus arbitration, Parquet export), and CLI inspection tools. 188 unit/integration/governance tests pass. Dataset C remains strictly UNADMITTED; manifest bit-for-bit preserved (606a1348...); M9 not authorized.
- **Stage 4** — Milestone 8-E (Dataset C Governance Resolution & Expansion Plan): Formally approved and committed governance and expansion plan (tag: `stage4-m8-e`, commit: `db2f721c...`) defining explicit conditions for multi-tier annotation, disposition proposal generation, and non-blocking provisional consensus calibration.
- **Stage 4** — Milestone 1 (Temporal Data Ingestion & Sequence Data Contract): Established immutable temporal domain entities, validation invariants, local filesystem adapters, signer split service with strict Signer D sequestration enforcement, and dataset inspection tooling with feasibility verdict reporting. All 21 new M1 tests passing; 208 total unit/integration tests passing. Zero model training performed. Git HEAD preserved.
- **Stage 4** — Milestone 0 (Temporal Architecture & Data Feasibility Design): Authored `docs/STAGE_04_TEMPORAL_ARCHITECTURE.md` establishing dual-branch sliding window + CTC/Transducer temporal architecture, latency budget, transition class formulation ($K=24$ static + 1 transition + 1 blank = 26 logits), and dataset feasibility findings. Formally approved by Lead.
- **Stage 3** — Feature Representation V2 & Controlled Ablation: Designed, implemented, and verified `GeometricFeatureExtractorV2` (111 features, schema v2.0.0) with 4 targeted invariant geometric descriptors ($d(4,5)$, $d(4,6)$, $d(4,10)$, and signed lateral crossing metric $f_{\text{crossing}}$) to address $T$ vs $A/S$ and $R$ vs $U/V$ cross-signer bottlenecks. All 137 unit/integration tests pass. Controlled V1 vs V2 ablation showed significant gains in tree models (HistGradientBoosting $T$ recall $+8.00\%$, Random Forest $R$ recall $+3.11\%$ to $89.76\%$, $U$ recall to $90.19\%$), but worst recall across all models remains below mandatory 70.0%/80.0% acceptance gate. Rejection policy enforced (`BLOCKED_THRESHOLDS_UNMET`). Sequestered Signer D remains untouched.
- **Stage 3** — Candidate Model Training & Rejection Policy Enforcement: Full real dataset extraction (60,000 samples, 24 static letters, 5 signers) to Parquet; vocabulary-constrained signer-aware splits; methodological correction to 2-fold symmetrical signer-grouped CV eliminating signer leakage; evaluation of 5 candidate architectures; Rejection Policy enforced (`BLOCKED_THRESHOLDS_UNMET`) due to cross-signer generalization bottlenecks on visually similar letters (T, R) and ensemble inference latency.
- **Stage 2** — Computer vision pipeline: hand-landmark domain model,
  normalization, and validation (pure Python, 28 real test passes);
  MediaPipe Tasks Vision adapter and OpenCV frame decoding (real
  execution, 8 more passes); `ExtractHandLandmarksUseCase` and
  benchmark-stats math (12 more passes); minimal `/ws/vision-benchmark`
  WebSocket endpoint; benchmark client tooling (Python script + browser
  panel) - mechanism only, real measurements still pending; frontend
  camera capture, client-side MediaPipe detection, landmark overlay,
  and Stage 2 demo UI. 49 total real test-function passes this stage;
  full detail and honest execution-vs-not breakdown in Section 16.
- **Stage 1 fix** — Added an explicit `declare module "*.css" {}` fallback
  to `vite-env.d.ts` after tracing the exact cause of a persistent
  `TS2882` error with a real compiler run. See Section 8.
- **Stage 1 fix** — Added the missing `src/vite-env.d.ts` (standard Vite
  client type reference), resolving a `TS2882` error on the CSS
  side-effect import. See Section 8.

- **Stage 1** — Repository scaffolding: hexagonal backend structure with a
  working `/health` endpoint and integration tests; feature-folder frontend
  structure with Tailwind v4 design tokens and a placeholder app shell with
  a smoke test; full tooling configuration (Ruff/Black/isort/mypy,
  ESLint/TypeScript strict mode, Vitest); documentation established.
- **Stage 1 fix** — Removed the invalid `readme = "README.md"` field from
  `backend/pyproject.toml`, which pointed at a nonexistent
  `backend/README.md` and broke `uv sync`'s editable install build. See
  Section 8 for the reasoning.
- **Stage 1 fix** — Fixed a Ruff B008 violation in `api/routes/health.py`
  by switching to `Annotated[Settings, Depends(get_settings)]`; swapped
  the `httpx` dev dependency for `httpx2` to resolve a genuine
  `StarletteDeprecationWarning` from `TestClient`. See Section 8.
- **Stage 1 fix** — Removed deprecated `baseUrl` from `tsconfig.app.json`;
  replaced `__dirname` with `import.meta.dirname` in `vite.config.ts`;
  added the missing `@types/node` devDependency. See Section 8.
