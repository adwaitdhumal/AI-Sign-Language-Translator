"""Training and evaluation pipeline for Stage 4 Milestone 4 temporal models.

Encapsulates dataset ingestion from parquet, clip-level sliding window generation,
training-only feature normalization, PyTorch optimization, clip-level paired
bootstrap evaluation, and single-thread CPU latency benchmarking.
"""

from __future__ import annotations

import copy
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

from asl_translator.domain.temporal.errors import SignerSequestrationError
from asl_translator.domain.temporal.models import (
    SignerSplitDefinition,
    TemporalModelInput,
)
from asl_translator.domain.vision.models import Handedness, NormalizedHand, NormalizedLandmark
from asl_translator.infrastructure.ml.dataset import PRIMARY_CLASSES
from asl_translator.infrastructure.ml.geometric_feature_extractor import (
    EXPECTED_LANDMARK_COUNT,
    GeometricFeatureExtractorV4,
)
from asl_translator.infrastructure.temporal.torch_model_adapter import (
    TorchTemporalModelAdapter,
)

logger = logging.getLogger("asl_translator.infrastructure.temporal.training")


class WindowTensorDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """PyTorch Dataset wrapping sliding window tensors and integer class labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.from_numpy(features).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


def row_to_normalized_hand(row: dict[str, Any]) -> NormalizedHand:
    """Convert flat parquet row dict into domain NormalizedHand."""
    landmarks: list[NormalizedLandmark] = []
    for i in range(EXPECTED_LANDMARK_COUNT):
        landmarks.append(
            NormalizedLandmark(
                x=float(row[f"landmark_{i}_x"]),
                y=float(row[f"landmark_{i}_y"]),
                z=float(row[f"landmark_{i}_z"]),
            )
        )

    handedness_str = str(row.get("handedness", "Unknown")).strip().lower()
    if handedness_str == "left":
        handedness = Handedness.LEFT
    elif handedness_str == "right":
        handedness = Handedness.RIGHT
    else:
        handedness = Handedness.UNKNOWN

    return NormalizedHand(landmarks=tuple(landmarks), handedness=handedness)


def row_to_raw_landmarks_array(row: dict[str, Any]) -> np.ndarray:
    """Extract flat 63-D array of 3D landmark coordinates from parquet row."""
    coords: list[float] = []
    for i in range(EXPECTED_LANDMARK_COUNT):
        coords.extend(
            [
                float(row[f"landmark_{i}_x"]),
                float(row[f"landmark_{i}_y"]),
                float(row[f"landmark_{i}_z"]),
            ]
        )
    return np.array(coords, dtype=np.float32)


def load_and_window_dataset(
    parquet_path: Path | str,
    window_size: int = 12,
    stride: int = 1,
    split_def: SignerSplitDefinition | None = None,
) -> dict[str, Any]:
    """Load parquet dataset, extract V4 features, and construct sliding windows per clip.

    Strictly enforces:
    - Zero loading of Signer D (raises SignerSequestrationError).
    - Windows are generated strictly within each clip (never cross clip boundaries).
    - Training signers: A, C, E. Validation signer: B.
    """
    split = split_def if split_def is not None else SignerSplitDefinition()
    path = Path(parquet_path)
    if not path.exists():
        raise FileNotFoundError(f"Parquet file not found at {path}")

    logger.info("Reading parquet table excluding sealed signers...")
    # Ingest candidate unsealed signers A, B, C, E
    table = pq.read_table(
        str(path),
        filters=[("signer_id", "in", ["A", "B", "C", "E"])],
    )
    loaded_signers = set(table.column("signer_id").to_pylist())

    # Sequestration invariant checks strictly via domain model
    if any(split.is_signer_sealed(s) for s in loaded_signers):
        raise SignerSequestrationError(
            "Sealed signer detected in loaded parquet table! "
            "Evaluation or extraction on sealed signers is strictly prohibited."
        )

    rows: list[dict[str, Any]] = table.to_pylist()
    logger.info(f"Loaded {len(rows)} raw rows for signers {sorted(loaded_signers)}.")

    # Group into continuous clips: sample_id format is <signer>_<label>_color_<seq>_<frame>
    clips: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        sid = str(r["sample_id"])
        parts = sid.split("_")
        clip_id = "_".join(parts[:-1])
        frame_num = int(parts[-1])
        r["_frame_num"] = frame_num
        r["_clip_id"] = clip_id
        clips[clip_id].append(r)

    logger.info(f"Identified {len(clips)} total contiguous clips across loaded signers.")

    fe_v4 = GeometricFeatureExtractorV4()
    classes = sorted(PRIMARY_CLASSES)
    label_to_idx = {lbl: i for i, lbl in enumerate(classes)}

    train_v4_wins: list[np.ndarray] = []
    train_raw_wins: list[np.ndarray] = []
    train_labels: list[int] = []
    train_clip_ids: list[str] = []
    train_signer_ids: list[str] = []

    val_v4_wins: list[np.ndarray] = []
    val_raw_wins: list[np.ndarray] = []
    val_labels: list[int] = []
    val_clip_ids: list[str] = []
    val_signer_ids: list[str] = []

    # Store individual frame features for Stage 3 evaluation parity
    train_frame_v4: list[np.ndarray] = []
    train_frame_labels: list[str] = []
    val_frame_v4: list[np.ndarray] = []
    val_frame_labels: list[str] = []
    val_frame_clip_ids: list[str] = []

    for clip_id, clip_rows in clips.items():
        # Sort rows strictly by frame number
        clip_rows.sort(key=lambda x: x["_frame_num"])
        signer_id = str(clip_rows[0]["signer_id"]).strip()
        label_str = str(clip_rows[0]["label"]).strip().upper()

        if label_str not in label_to_idx:
            continue  # Skip dynamic classes if any

        label_idx = label_to_idx[label_str]

        # Extract features for each frame in the clip
        clip_v4_frames: list[np.ndarray] = []
        clip_raw_frames: list[np.ndarray] = []

        for r in clip_rows:
            hand = row_to_normalized_hand(r)
            v4_feat = fe_v4.extract_features_array(hand).astype(np.float32)
            raw_feat = row_to_raw_landmarks_array(r)

            clip_v4_frames.append(v4_feat)
            clip_raw_frames.append(raw_feat)

            if signer_id in ("A", "C", "E"):
                train_frame_v4.append(v4_feat)
                train_frame_labels.append(label_str)
            elif signer_id == "B":
                val_frame_v4.append(v4_feat)
                val_frame_labels.append(label_str)
                val_frame_clip_ids.append(clip_id)

        # Slice sliding windows of length W strictly within this clip
        n_frames = len(clip_rows)
        if n_frames < window_size:
            continue

        for start_idx in range(0, n_frames - window_size + 1, stride):
            end_idx = start_idx + window_size
            v4_window = np.stack(clip_v4_frames[start_idx:end_idx], axis=0)  # [W, 111]
            raw_window = np.stack(clip_raw_frames[start_idx:end_idx], axis=0)  # [W, 63]

            if signer_id in ("A", "C", "E"):
                train_v4_wins.append(v4_window)
                train_raw_wins.append(raw_window)
                train_labels.append(label_idx)
                train_clip_ids.append(clip_id)
                train_signer_ids.append(signer_id)
            elif signer_id == "B":
                val_v4_wins.append(v4_window)
                val_raw_wins.append(raw_window)
                val_labels.append(label_idx)
                val_clip_ids.append(clip_id)
                val_signer_ids.append(signer_id)

    logger.info(
        f"Generated {len(train_v4_wins)} train windows (signers A, C, E) and "
        f"{len(val_v4_wins)} val windows (signer B)."
    )

    return {
        "train": {
            "v4": np.array(train_v4_wins, dtype=np.float32),
            "raw": np.array(train_raw_wins, dtype=np.float32),
            "labels": np.array(train_labels, dtype=np.int64),
            "clip_ids": train_clip_ids,
            "signer_ids": train_signer_ids,
            "frame_v4": np.array(train_frame_v4, dtype=np.float64),
            "frame_labels": train_frame_labels,
        },
        "val": {
            "v4": np.array(val_v4_wins, dtype=np.float32),
            "raw": np.array(val_raw_wins, dtype=np.float32),
            "labels": np.array(val_labels, dtype=np.int64),
            "clip_ids": val_clip_ids,
            "signer_ids": val_signer_ids,
            "frame_v4": np.array(val_frame_v4, dtype=np.float64),
            "frame_labels": val_frame_labels,
            "frame_clip_ids": val_frame_clip_ids,
        },
        "classes": classes,
        "label_to_idx": label_to_idx,
        "idx_to_label": {i: lbl for lbl, i in label_to_idx.items()},
    }


def compute_feature_scaler(
    train_windows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit feature-wise mean and standard deviation strictly on training windows.

    Args:
        train_windows: Array of shape [N, W, D].
    Returns:
        mean: Array of shape [D].
        scale: Array of shape [D].
    """
    mean = np.asarray(np.mean(train_windows, axis=(0, 1), dtype=np.float64), dtype=np.float32)
    std = np.asarray(np.std(train_windows, axis=(0, 1), dtype=np.float64), dtype=np.float32)
    scale = np.asarray(np.where(std < 1e-7, 1.0, std), dtype=np.float32)
    return mean, scale


def normalize_windows(windows: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Normalize windows using training mean and scale: (x - mean) / scale."""
    return np.asarray(((windows - mean) / scale), dtype=np.float32)


def train_temporal_model(
    model: nn.Module,
    model_type: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int = 24,
    batch_size: int = 64,
    max_epochs: int = 50,
    patience: int = 10,
    lr: float = 0.001,
    weight_decay: float = 0.0001,
    seed: int = 42,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train temporal PyTorch model with early stopping on validation Macro F1."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_ds = WindowTensorDataset(train_features, train_labels)
    val_ds = WindowTensorDataset(val_features, val_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_macro_f1 = -1.0
    best_epoch = -1
    best_weights: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    history: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_samples = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_total += loss.item() * len(batch_y)
            train_samples += len(batch_y)

        scheduler.step()
        train_loss = train_loss_total / max(1, train_samples)

        # Validation evaluation
        model.eval()
        val_preds: list[int] = []
        val_targets: list[int] = []

        with torch.no_grad():
            for val_x, val_y in val_loader:
                v_logits = model(val_x)
                v_preds = torch.argmax(v_logits, dim=-1)
                val_preds.extend(v_preds.cpu().tolist())
                val_targets.extend(val_y.cpu().tolist())

        val_f1 = float(
            f1_score(
                val_targets,
                val_preds,
                average="macro",
                zero_division=0,
            )
        )
        val_acc = float(np.mean(np.array(val_preds) == np.array(val_targets)))

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": val_acc,
            "val_macro_f1": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(epoch_record)

        logger.info(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Acc: {val_acc:.4f} | "
            f"Val Macro F1: {val_f1:.4f}"
        )

        if val_f1 > best_macro_f1 + 1e-4:
            best_macro_f1 = val_f1
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch} (patience {patience}).")
                break

    training_time = time.perf_counter() - t_start

    # Restore best weights
    if best_weights is not None:
        model.load_state_dict(best_weights)
    model.eval()

    meta = {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_macro_f1,
        "training_time_sec": training_time,
        "history": history,
    }
    return model, meta


def evaluate_temporal_model_full(
    model: nn.Module,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    val_clip_ids: list[str],
    classes: list[str],
    batch_size: int = 64,
) -> dict[str, Any]:
    """Perform comprehensive evaluation on validation partition."""
    model.eval()
    val_ds = WindowTensorDataset(val_features, val_labels)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    all_preds: list[int] = []
    all_probs: list[np.ndarray] = []

    with torch.no_grad():
        for val_x, _ in val_loader:
            logits = model(val_x)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
            all_probs.append(probs)
            all_preds.extend(preds.tolist())

    probs_arr = np.concatenate(all_probs, axis=0)  # [N, num_classes]
    preds_arr = np.array(all_preds, dtype=np.int64)

    # 1. Primary Classification Metrics
    macro_f1 = float(
        f1_score(
            val_labels,
            preds_arr,
            average="macro",
            zero_division=0,
        )
    )
    macro_prec = float(
        precision_score(
            val_labels,
            preds_arr,
            average="macro",
            zero_division=0,
        )
    )
    macro_rec = float(
        recall_score(
            val_labels,
            preds_arr,
            average="macro",
            zero_division=0,
        )
    )
    accuracy = float(np.mean(preds_arr == val_labels))

    # Per-class metrics
    prec_per_class = precision_score(
        val_labels,
        preds_arr,
        average=None,
        zero_division=0,
    )
    rec_per_class = recall_score(
        val_labels,
        preds_arr,
        average=None,
        zero_division=0,
    )
    f1_per_class = f1_score(
        val_labels,
        preds_arr,
        average=None,
        zero_division=0,
    )

    per_class: dict[str, dict[str, float]] = {}
    for i, cls_name in enumerate(classes):
        per_class[cls_name] = {
            "precision": float(prec_per_class[i]),
            "recall": float(rec_per_class[i]),
            "f1": float(f1_per_class[i]),
            "support": int(np.sum(val_labels == i)),
        }

    worst_idx = int(np.argmin(rec_per_class))
    worst_recall = float(rec_per_class[worst_idx])
    worst_class = classes[worst_idx]

    # 2. Multiclass Brier Score
    n_samples = len(val_labels)
    one_hot = np.zeros_like(probs_arr)
    one_hot[np.arange(n_samples), val_labels] = 1.0
    brier_score = float(np.mean(np.sum((probs_arr - one_hot) ** 2, axis=1)))

    # 3. Temporal Consistency Metric
    clip_transitions = 0
    identical_transitions = 0
    clip_groups: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(val_clip_ids):
        clip_groups[cid].append(idx)

    for _cid, indices in clip_groups.items():
        if len(indices) < 2:
            continue
        clip_preds = preds_arr[indices]
        for t in range(len(clip_preds) - 1):
            clip_transitions += 1
            if clip_preds[t] == clip_preds[t + 1]:
                identical_transitions += 1

    temporal_consistency = (
        float(identical_transitions / clip_transitions) if clip_transitions > 0 else 1.0
    )

    # 4. Confusion Matrix
    cm = confusion_matrix(val_labels, preds_arr, labels=list(range(len(classes))))

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "worst_recall": worst_recall,
        "worst_class": worst_class,
        "brier_score": brier_score,
        "temporal_consistency": temporal_consistency,
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
        "predictions": preds_arr,
        "probabilities": probs_arr,
    }


def compute_clip_level_paired_bootstrap(
    base_preds: np.ndarray,
    cand_preds: np.ndarray,
    val_labels: np.ndarray,
    val_clip_ids: list[str],
    n_classes: int = 24,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute clip-level paired bootstrap resampling (B=1000) for delta F1 and worst recall.

    Resamples entire clips with replacement to respect temporal correlation.
    """
    rng = np.random.default_rng(seed)
    unique_clips = sorted(set(val_clip_ids))
    n_clips = len(unique_clips)

    clip_to_indices: dict[str, np.ndarray] = {
        cid: np.where(np.array(val_clip_ids) == cid)[0] for cid in unique_clips
    }

    delta_f1s: list[float] = []
    delta_worsts: list[float] = []

    for _ in range(n_bootstraps):
        resampled_clips = rng.choice(unique_clips, size=n_clips, replace=True)
        resampled_idx_list = [clip_to_indices[c] for c in resampled_clips]
        boot_indices = np.concatenate(resampled_idx_list)

        b_labels = val_labels[boot_indices]
        b_base = base_preds[boot_indices]
        b_cand = cand_preds[boot_indices]

        # Calculate metrics for baseline
        f1_b = float(
            f1_score(
                b_labels,
                b_base,
                average="macro",
                zero_division=0,
            )
        )
        rec_b_per_class = recall_score(
            b_labels,
            b_base,
            average=None,
            zero_division=0,
        )
        worst_b = float(np.min(rec_b_per_class)) if len(rec_b_per_class) > 0 else 0.0

        # Calculate metrics for candidate
        f1_c = float(
            f1_score(
                b_labels,
                b_cand,
                average="macro",
                zero_division=0,
            )
        )
        rec_c_per_class = recall_score(
            b_labels,
            b_cand,
            average=None,
            zero_division=0,
        )
        worst_c = float(np.min(rec_c_per_class)) if len(rec_c_per_class) > 0 else 0.0

        delta_f1s.append(f1_c - f1_b)
        delta_worsts.append(worst_c - worst_b)

    d_f1_arr = np.array(delta_f1s)
    d_worst_arr = np.array(delta_worsts)

    return {
        "delta_macro_f1_mean": float(np.mean(d_f1_arr)),
        "delta_macro_f1_ci_lower": float(np.percentile(d_f1_arr, 2.5)),
        "delta_macro_f1_ci_upper": float(np.percentile(d_f1_arr, 97.5)),
        "delta_worst_recall_mean": float(np.mean(d_worst_arr)),
        "delta_worst_recall_ci_lower": float(np.percentile(d_worst_arr, 2.5)),
        "delta_worst_recall_ci_upper": float(np.percentile(d_worst_arr, 97.5)),
        "n_bootstraps": n_bootstraps,
        "n_clips": n_clips,
    }


def measure_adapter_latency(
    adapter: TorchTemporalModelAdapter,
    sample_window: np.ndarray,
    representation_name: str = "feature_vector_v4",
    schema_version: str | None = "4.0.0",
    warmup_runs: int = 100,
    measure_runs: int = 1000,
) -> dict[str, float]:
    """Benchmark inference latency on single-thread CPU."""
    torch.set_num_threads(1)

    features_tuple = tuple(tuple(float(v) for v in row) for row in sample_window)
    model_input = TemporalModelInput(
        features=features_tuple,
        window_id="latency_benchmark_window",
        signer_id="B",
        session_id="bench_session",
        sequence_id="bench_seq",
        start_frame=0,
        end_frame=adapter.expected_window_size - 1,
        start_timestamp_ns=0,
        end_timestamp_ns=int((adapter.expected_window_size - 1) * 33.33 * 1_000_000),
        window_size=adapter.expected_window_size,
        feature_dimension=adapter.expected_feature_dim,
        representation_name=representation_name,
        feature_schema_version=schema_version,
    )

    # Warmup
    for _ in range(warmup_runs):
        _ = adapter.predict_temporal(model_input)

    # Measure
    durations_ns: list[int] = []
    for _ in range(measure_runs):
        t0 = time.perf_counter_ns()
        _ = adapter.predict_temporal(model_input)
        t1 = time.perf_counter_ns()
        durations_ns.append(t1 - t0)

    durations_ms = np.array(durations_ns, dtype=np.float64) / 1_000_000.0

    return {
        "mean_ms": float(np.mean(durations_ms)),
        "median_ms": float(np.median(durations_ms)),
        "p95_ms": float(np.percentile(durations_ms, 95)),
        "p99_ms": float(np.percentile(durations_ms, 99)),
        "min_ms": float(np.min(durations_ms)),
        "max_ms": float(np.max(durations_ms)),
    }
