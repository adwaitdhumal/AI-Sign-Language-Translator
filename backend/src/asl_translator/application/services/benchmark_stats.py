"""Latency statistics for the Stage 2 transport benchmark (Part 7).

Pure stdlib - no dependency on how samples were gathered (WebSocket,
a local script, anything). Kept separate from the WebSocket endpoint
so the math is independently testable without a running server.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Summary statistics for a set of latency samples, in milliseconds."""

    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


def compute_latency_stats(samples_ms: Sequence[float]) -> LatencyStats:
    """Compute summary statistics over a non-empty sequence of latencies.

    Raises:
        ValueError: `samples_ms` is empty.
    """

    if not samples_ms:
        raise ValueError("cannot compute latency stats from an empty sample set")

    ordered = sorted(samples_ms)
    return LatencyStats(
        count=len(ordered),
        mean_ms=statistics.fmean(ordered),
        median_ms=statistics.median(ordered),
        p95_ms=_percentile(ordered, 0.95),
        min_ms=ordered[0],
        max_ms=ordered[-1],
    )


def _percentile(ordered: Sequence[float], fraction: float) -> float:
    """Linear-interpolation percentile over an already-sorted sequence."""

    if len(ordered) == 1:
        return ordered[0]

    rank = (len(ordered) - 1) * fraction
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)
