# ASL Translator — System Architecture

This document serves as the authoritative architectural specification for the ASL Translator project, detailing the Pragmatic Hexagonal Architecture, layer boundaries, dependency rules, and cross-cutting design decisions.

---

## 1. Architectural Style: Pragmatic Hexagonal Architecture

The backend follows the **Hexagonal Architecture** (also known as Ports and Adapters). The core business logic and domain rules remain completely decoupled from external frameworks, third-party libraries, databases, and network transports.

```
                           +-------------------------------------+
                           |            API / Transport          |
                           |   FastAPI, WebSockets, Schemas     |
                           +------------------+------------------+
                                              |
                                              v
                           +------------------+------------------+
                           |          Application Layer          |
                           |    Use Cases, Ports (Protocols),    |
                           |       Application-Level Errors      |
                           +--------+-------------------+--------+
                                    |                   |
                     (implements)   |                   |  (calls)
                                    v                   v
+-----------------------------------+---+   +-----------+---------------------+
|        Infrastructure Adapters        |   |         Domain Layer            |
|   MediaPipe, OpenCV, scikit-learn,    |   | Pure Data Models, Invariants,   |
|     File Persistence, Hardware        |   |  Normalization, Domain Errors   |
+---------------------------------------+   +---------------------------------+
```

### Dependency Inversion Rule
Dependencies strictly flow **inward**:
$$\text{API} \longrightarrow \text{APPLICATION} \longrightarrow \text{DOMAIN}$$
$$\text{INFRASTRUCTURE} \longrightarrow \text{APPLICATION}$$

- **Domain** does NOT import: FastAPI, MediaPipe, OpenCV, scikit-learn, NumPy (where avoidable), HTTP clients, or database drivers.
- **Application** defines abstract interfaces (**Ports** via `typing.Protocol`) and orchestrates business flow (**Use Cases**). It depends only on Domain.
- **Infrastructure** provides concrete implementations of Application Ports. This is the **only** layer permitted to import external ML, vision, or I/O packages.
- **API** is a thin transport adapter exposing HTTP and WebSocket interfaces. It performs schema validation and dispatches commands directly to Application Use Cases.

---

## 2. Layer Responsibilities & Directory Layout

```
backend/src/asl_translator/
├── domain/                         # Pure business rules & models
│   ├── vision/                     # Hand landmarks, normalization, validation
│   ├── recognition/                # Sign predictions, classification results
│   ├── translation/                # [Stage 4] Token buffering, word assembly
│   └── speech/                     # [Stage 5] Utterance models
├── application/                    # Application orchestration & contracts
│   ├── ports/                      # Abstract Protocols (e.g. HandLandmarkExtractorPort, SignClassifierPort)
│   ├── services/                   # Application Use Cases
│   └── errors.py                   # Application-level error definitions
├── infrastructure/                 # External library adapters
│   ├── vision/                     # MediaPipe Tasks Vision, OpenCV frame codec
│   ├── ml/                         # scikit-learn classifiers, feature extractors
│   ├── persistence/                # Model bundle loading, dataset serialization
│   └── speech/                     # [Stage 5] Speech synthesis providers
├── api/                            # Transport layer (FastAPI)
│   ├── routes/                     # HTTP endpoints (e.g. /health)
│   ├── websocket/                  # WebSockets (e.g. /ws/vision-benchmark, /ws/recognition)
│   └── schemas/                    # Pydantic request/response schemas
└── config/                         # Centralized configuration
    └── settings.py                 # Pydantic-settings BaseSettings
```

---

## 3. Approved Stage 2 Architecture: Landmark Transport

In Stage 2, empirical transport benchmarking compared two fundamental real-time architectures:

| Parameter | Option A (Client MediaPipe + Landmark Transport) | Option B (Server MediaPipe + Frame Transport) |
|---|---|---|
| **Edge Compute** | Browser executes MediaPipe via WebAssembly/WebGL | Browser merely streams camera frames |
| **Payload Size** | **858 bytes / msg** (21 3D landmarks + metadata) | **9,607 bytes / frame** (JPEG 640x480) |
| **Network Bandwidth (30 FPS)** | **~25.7 KB/s (~0.2 Mbps)** | **~288 KB/s (~2.3 Mbps)** |
| **Server CPU Cost** | **0.04 ms** (JSON decode + validation) | **28.66 ms** (decode + MediaPipe inference) |
| **End-to-End Latency** | **0.74 ms** | **29.80 ms** |
| **Single-Core Server Capacity**| **> 600 clients/sec** | **~33 frames/sec (1 client saturates 1 core)** |

**Decision:** Option A (client-side landmark extraction with lightweight WebSocket landmark transport) was formally selected. This eliminates server GPU/CPU bottlenecks, ensures low latency over mobile connections, and keeps backend compute available for machine learning classification.

---

## 4. Stage 3 Recognition Architecture

Stage 3 introduces static sign and fingerspelling recognition without modifying the established Stage 1 or Stage 2 foundations.

```
[ Frontend: MediaPipe Landmark Detection ]
                   |
                   | (858 bytes JSON: 21 3D Normalized Landmarks)
                   v
[ API: /ws/recognition ]
                   |
                   v
[ Application: RecognizeSignUseCase ]
                   |
        +----------+----------+
        |                     |
        v                     v
[ FeatureExtractorPort ]  [ SignClassifierPort ]
        ^                     ^
        | (implements)        | (implements)
[ GeometricFeatureExtractor ] [ SklearnSignClassifierAdapter ]
        |                     |
   (107 Features)        (Trained scikit-learn Pipeline)
```

### Key Stage 3 Ports & Boundary Guarantees
1. **`FeatureExtractorPort` (`application/ports/recognition.py`)**:
   - Contract: `extract_features(hand: NormalizedHand) -> list[float]`
   - Pure, stateless transformation mapping 21 normalized landmarks to a deterministic 107-dimensional vector.
2. **`SignClassifierPort` (`application/ports/recognition.py`)**:
   - Contract: `predict(features: list[float]) -> SignPrediction`
   - Encapsulates model inference, probability calibration, and exception translation.
3. **`RecognizeSignUseCase` (`application/services/recognize_sign.py`)**:
   - Orchestrates feature extraction, classification, and confidence thresholding (`min_confidence`, `min_margin`).
   - Produces `RecognitionResult` domain model.

---

## 5. Frontend Architecture

The frontend follows a **Feature-Oriented Architecture** built with React 19, TypeScript (strict mode), Vite, and Tailwind CSS v4.

```
frontend/src/
├── app/                            # Global shell, providers, routing
├── features/
│   ├── camera/                     # Camera access, canvas overlay, WebAssembly MediaPipe
│   ├── recognition/                # [Stage 3] Recognition state, prediction badges
│   ├── translation/                # [Stage 4] Text accumulator, word cards
│   └── speech/                     # [Stage 5] Audio synthesis controls
└── shared/
    ├── design-system/              # Design tokens (tokens.css, theme.ts)
    ├── lib/                        # WebSocket clients, math utilities
    └── components/                 # Reusable atomic UI primitives
```

---

## 6. Engineering Standards & Quality Gates

Every stage is validated against automated quality gates:

### Backend Quality Gates
- **Unit & Integration Testing:** `uv run pytest` (100% pass)
- **Linting & Code Style:** `uv run ruff check .`
- **Formatting:** `uv run black --check .`
- **Import Ordering:** `uv run isort --check-only .`
- **Static Type Checking:** `uv run mypy src` (strict mode, zero errors)

### Frontend Quality Gates
- **Component & Unit Testing:** `npm run test` (Vitest)
- **TypeScript Verification:** `npm run typecheck` (`tsc -b --noEmit`)
- **Linting:** `npm run lint` (`eslint .`)
- **Production Build:** `npm run build` (`tsc -b && vite build`)
