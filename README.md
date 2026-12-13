# ASL Translator

A real-time AI Sign Language Translator: camera → hand detection → landmarks
→ sign recognition → translation → text → speech.

**Current status: Stage 3 of 6 - Static Sign & Fingerspelling Recognition (Review Gate: Candidate Evaluation Complete — Rejection Policy Enforced).**
Stage 1 (Foundation + Architecture) and Stage 2 (Computer Vision Pipeline) are approved.
Stage 3 implementation (recognition domain, 107-D geometric feature extractor, WebSocket
`/ws/recognition`, frontend badge, offline dataset ingestion, and candidate model training) is complete.
The full 60,000-sample Pugeault & Bowden real dataset was extracted and partitioned using a
vocabulary-constrained signer-aware split. Five candidate model families were evaluated; none
satisfied all six mandatory production criteria simultaneously. Per the Stage 3 Rejection Policy,
no production model artifact was promoted and the pipeline halted at `BLOCKED_THRESHOLDS_UNMET`.
See `docs/PROJECT_MASTER.md` and `docs/STAGE_03_ENGINEERING_REPORT.md` for full metrics and architecture details.

**Recognition scope (once built, Stages 3+): static signs and fingerspelling
only.** Dynamic/motion-based signs require temporal modeling that is not
part of the current plan and would need a separate, explicit decision to
add.

## Repository layout

```
backend/     FastAPI application (hexagonal architecture - see below)
frontend/    React + TypeScript + Vite + Tailwind CSS v4 application
docs/        Project documentation (PROJECT_MASTER.md)
```

## Prerequisites

- Python 3.11
- [uv](https://docs.astral.sh/uv/) for Python dependency/environment management
- Node.js 20+ and npm (this project uses **npm** specifically, not pnpm or bun)

## Backend setup

```bash
cd backend
uv sync --all-extras   # installs runtime + dev dependency groups
```

This creates `.venv/` and `uv.lock` (not present in this scaffold - `uv sync`
generates it from `pyproject.toml` on first run, since it requires network
access to resolve and download packages).

### Download the Hand Landmarker model (required for Stage 2)

This repo does not bundle a MediaPipe model file (the model path must be
configurable, not hard-coded - see `docs/PROJECT_MASTER.md` Section 16).
Download one and point `HAND_LANDMARKER_MODEL_PATH` at it:

```bash
mkdir -p backend/models
curl -L -o backend/models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

Then set `HAND_LANDMARKER_MODEL_PATH=models/hand_landmarker.task` in
`backend/.env` (copy from `.env.example` if you haven't already). Without
this, `/ws/vision-benchmark` will connect but immediately report a
`ModelLoadError` and close - that's the expected, correct behavior for a
missing model, not a bug.

Run the dev server:

```bash
uv run uvicorn asl_translator.api.main:app --reload
```

Then visit `http://127.0.0.1:8000/health` - it should return:

```json
{"status": "ok", "app_name": "ASL Translator API", "environment": "development", "version": "0.1.0"}
```

### Running the Stage 2 transport benchmark

With the server running and a real model file configured:

```bash
# Option A: client-side landmarks simulation (ping-only round trip)
uv run python scripts/benchmark_transport.py --mode landmarks --count 200

# Option B: server-side MediaPipe (send a real frame)
uv run python scripts/benchmark_transport.py --mode frames --count 200 --image path/to/sample.jpg
```

This produces real numbers - none are included in this repo's docs yet,
since it could not be run in the sandbox this was built in (no server, no
camera, no browser). See `docs/PROJECT_MASTER.md` Section 16 for the full
methodology and why the transport decision is still pending. The
frontend's live-browser equivalent (Option A against a real camera) is the
"Run 30 pings" button in the app's benchmark panel.

### Backend quality gates

```bash
uv run pytest                     # tests
uv run pytest --cov=asl_translator # tests with coverage
uv run ruff check .                # lint
uv run black --check .             # format check
uv run isort --check-only .        # import order check
uv run mypy src                    # type check
```

## Frontend setup

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173` - you should see a dark "ASL Translator"
screen with a "Stage 2 - Computer Vision" badge and a "Start camera"
button. Clicking it will prompt for camera permission; once granted you
should see your camera feed with a live hand-landmark overlay (via
client-side MediaPipe) once you hold a hand in frame.

### Frontend quality gates

```bash
npm run test        # Vitest
npm run typecheck   # tsc -b --noEmit
npm run lint         # ESLint
npm run build        # production build (also type-checks)
```

### shadcn/ui components

Not yet initialized in Stage 1. When a UI screen genuinely needs a shadcn
primitive (starting Stage 5, per the project's "define tokens, then
implement" process), run:

```bash
npx shadcn@latest init
```

This requires network access and was not run in this scaffold. shadcn's
current CLI defaults new projects to Base UI primitives (not Radix UI) -
see `docs/PROJECT_MASTER.md` for the reasoning.

## A note on this repository's provenance

Stage 1 was built in a sandboxed environment with no network access at all -
nothing could be installed, so nothing could be executed; every dependency
version was checked against current official sources but `uv sync`/
`npm install` were never run there.

Stage 2 was built in a similarly network-less sandbox, but that one
unexpectedly had `numpy`, `opencv-python`, and `mediapipe` genuinely
pre-installed (though still not `fastapi`, `pydantic`, `pytest`, or any
frontend `node_modules`). That made it possible to **actually execute** a
meaningful slice of Stage 2 for real - 49 real test-function passes across
the domain/application/infrastructure vision layers, including genuine
OpenCV image encode/decode round-trips and real MediaPipe model-load
failure handling - not merely syntax-checked. `pytest` itself still isn't
installed anywhere this was built, so those ran through a small local
verification shim that executes the real test bodies directly; see
`docs/PROJECT_MASTER.md` Section 16 for exactly what that means and its
limits.

What remains genuinely unverified end-to-end: the WebSocket layer (needs
`fastapi`), anything needing a real downloaded `.task` model file, all
frontend tooling via `npm`/`vitest`/`tsc` proper (a global `tsc` was used
opportunistically to catch real bugs, but that is not the same as a real
`npm install` + `npm run build`), and - most importantly - the actual
Stage 2 transport benchmark measurements, which need a running server, a
real camera, and a real browser that don't exist in either sandbox. No
numbers have been fabricated for any of this.

Run the commands in this README locally to install and verify everything
yourself. See each stage's delivery notes in the conversation history for
the exact commands that were and weren't run, and their results.

## License

Proprietary - portfolio project.
