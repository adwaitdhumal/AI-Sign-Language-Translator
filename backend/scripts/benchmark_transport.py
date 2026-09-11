#!/usr/bin/env python3
"""Stage 2 transport benchmark client (Part 7).

Measures round-trip latency, payload size, server processing time, and transport
overhead for candidate transport options against a real running backend:

  Option A (--mode landmarks): sends real normalized 21-landmark payload messages.
    Measures payload size, round-trip latency, server deserialization/validation
    processing time, and transport overhead.

  Option B (--mode frames): sends real encoded frame bytes and lets the backend
    run MediaPipe. Measures payload size, round-trip latency, server-side
    MediaPipe inference time, and transport overhead.

  Baseline (--mode ping): minimal ping-only round trips with no payload.

This is an investigation tool, not production infrastructure (Part 7).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import websockets
except ImportError:  # pragma: no cover - guidance for the operator
    print(
        "The 'websockets' package is required to run this benchmark script.\n"
        "Install it with: uv sync --extra dev",
        file=sys.stderr,
    )
    raise


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def make_sample_landmarks_payload() -> dict[str, Any]:
    """Representative normalized 21-landmark payload matching the domain/schema."""
    landmarks = [
        {
            "x": round(0.02 * i, 4),
            "y": round(0.05 + 0.03 * i, 4),
            "z": round(0.01 * (i % 3), 4),
        }
        for i in range(21)
    ]
    return {
        "type": "landmarks",
        "seq": 0,
        "client_sent_at_ms": 0,
        "hands": [
            {
                "handedness": "Right",
                "handedness_confidence": 0.98,
                "landmarks": landmarks,
            }
        ],
    }


@dataclass
class BenchmarkRunResult:
    label: str
    count: int
    payload_bytes: int
    round_trips_ms: list[float]
    server_proc_ms: list[float]
    transport_overhead_ms: list[float]
    total_elapsed_sec: float

    @property
    def throughput_fps(self) -> float:
        return self.count / self.total_elapsed_sec if self.total_elapsed_sec > 0 else 0.0


def _compute_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, int(round(0.95 * (len(ordered) - 1))))
    return {
        "mean": statistics.fmean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[p95_idx],
        "min": ordered[0],
        "max": ordered[-1],
    }


def print_benchmark_report(result: BenchmarkRunResult) -> None:
    rt = _compute_stats(result.round_trips_ms)
    proc = _compute_stats(result.server_proc_ms)
    trans = _compute_stats(result.transport_overhead_ms)

    print("\n==================================================")
    print(f"BENCHMARK RESULTS: {result.label}")
    print("==================================================")
    print(f"Samples:             {result.count}")
    print(f"Payload size:        {result.payload_bytes} bytes/message")
    print(f"Total time elapsed:  {result.total_elapsed_sec:.2f}s")
    print(f"Throughput:          {result.throughput_fps:.1f} msgs/sec (FPS)")
    print("--------------------------------------------------")
    print(
        f"Round-Trip Latency:  mean={rt['mean']:.2f}ms  median={rt['median']:.2f}ms  "
        f"p95={rt['p95']:.2f}ms  min={rt['min']:.2f}ms  max={rt['max']:.2f}ms"
    )
    print(
        f"Server Processing:   mean={proc['mean']:.2f}ms  median={proc['median']:.2f}ms  "
        f"p95={proc['p95']:.2f}ms  min={proc['min']:.2f}ms  max={proc['max']:.2f}ms"
    )
    print(
        f"Transport Overhead:  mean={trans['mean']:.2f}ms  median={trans['median']:.2f}ms  "
        f"p95={trans['p95']:.2f}ms  min={trans['min']:.2f}ms  max={trans['max']:.2f}ms"
    )
    print("==================================================\n")


async def run_landmarks_mode(uri: str, count: int) -> BenchmarkRunResult:
    """Option A: send real normalized 21-landmark payload messages."""
    payload_template = make_sample_landmarks_payload()
    sample_json = json.dumps(payload_template)
    payload_bytes = len(sample_json.encode("utf-8"))

    round_trips_ms: list[float] = []
    server_proc_ms: list[float] = []
    transport_overhead_ms: list[float] = []

    start_wall = time.perf_counter()
    async with websockets.connect(uri) as ws:
        for seq in range(count):
            sent_at = _now_ms()
            payload_template["seq"] = seq
            payload_template["client_sent_at_ms"] = sent_at
            msg_str = json.dumps(payload_template)
            await ws.send(msg_str)
            raw_reply = await ws.recv()
            rt = float(_now_ms() - sent_at)
            round_trips_ms.append(rt)

            reply = json.loads(raw_reply)
            if reply.get("type") == "error":
                raise RuntimeError(f"backend error: {reply.get('message')}")
            proc = float(reply.get("processing_ms", 0.0))
            server_proc_ms.append(proc)
            transport_overhead_ms.append(max(0.0, rt - proc))

    elapsed = time.perf_counter() - start_wall
    return BenchmarkRunResult(
        label="Option A (client-side landmarks, real 21-landmark payload)",
        count=count,
        payload_bytes=payload_bytes,
        round_trips_ms=round_trips_ms,
        server_proc_ms=server_proc_ms,
        transport_overhead_ms=transport_overhead_ms,
        total_elapsed_sec=elapsed,
    )


async def run_ping_mode(uri: str, count: int) -> BenchmarkRunResult:
    """Baseline: minimal ping-only round trips with no frame or landmark payload."""
    ping_template = {"type": "landmarks_ping", "seq": 0, "client_sent_at_ms": 0, "hand_count": 1}
    payload_bytes = len(json.dumps(ping_template).encode("utf-8"))

    round_trips_ms: list[float] = []
    server_proc_ms: list[float] = []
    transport_overhead_ms: list[float] = []

    start_wall = time.perf_counter()
    async with websockets.connect(uri) as ws:
        for seq in range(count):
            sent_at = _now_ms()
            ping_template["seq"] = seq
            ping_template["client_sent_at_ms"] = sent_at
            await ws.send(json.dumps(ping_template))
            await ws.recv()
            rt = float(_now_ms() - sent_at)
            round_trips_ms.append(rt)
            server_proc_ms.append(0.0)
            transport_overhead_ms.append(rt)

    elapsed = time.perf_counter() - start_wall
    return BenchmarkRunResult(
        label="Baseline Ping (minimal round trip)",
        count=count,
        payload_bytes=payload_bytes,
        round_trips_ms=round_trips_ms,
        server_proc_ms=server_proc_ms,
        transport_overhead_ms=transport_overhead_ms,
        total_elapsed_sec=elapsed,
    )


async def run_frames_mode(uri: str, count: int, image_path: Path) -> BenchmarkRunResult:
    """Option B: real frame bytes sent to the backend for MediaPipe processing."""
    frame_bytes = image_path.read_bytes()
    header_json = json.dumps({"type": "frame", "seq": 0, "client_sent_at_ms": 0})
    payload_bytes = len(header_json.encode("utf-8")) + len(frame_bytes)

    round_trips_ms: list[float] = []
    server_proc_ms: list[float] = []
    transport_overhead_ms: list[float] = []

    start_wall = time.perf_counter()
    async with websockets.connect(uri) as ws:
        for seq in range(count):
            sent_at = _now_ms()
            await ws.send(json.dumps({"type": "frame", "seq": seq, "client_sent_at_ms": sent_at}))
            await ws.send(frame_bytes)
            raw_reply = await ws.recv()
            rt = float(_now_ms() - sent_at)
            round_trips_ms.append(rt)

            reply = json.loads(raw_reply)
            if reply.get("type") == "error":
                raise RuntimeError(f"backend error: {reply.get('message')}")
            proc = float(reply.get("processing_ms", 0.0))
            server_proc_ms.append(proc)
            transport_overhead_ms.append(max(0.0, rt - proc))

    elapsed = time.perf_counter() - start_wall
    return BenchmarkRunResult(
        label="Option B (server-side MediaPipe, full frame round trip)",
        count=count,
        payload_bytes=payload_bytes,
        round_trips_ms=round_trips_ms,
        server_proc_ms=server_proc_ms,
        transport_overhead_ms=transport_overhead_ms,
        total_elapsed_sec=elapsed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uri", default="ws://127.0.0.1:8000/ws/vision-benchmark")
    parser.add_argument("--mode", choices=["landmarks", "frames", "ping"], required=True)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--image", type=Path, help="Required for --mode frames")
    args = parser.parse_args()

    if args.mode == "frames" and args.image is None:
        parser.error("--image is required for --mode frames")

    if args.mode == "landmarks":
        result = asyncio.run(run_landmarks_mode(args.uri, args.count))
    elif args.mode == "ping":
        result = asyncio.run(run_ping_mode(args.uri, args.count))
    else:
        result = asyncio.run(run_frames_mode(args.uri, args.count, args.image))

    print_benchmark_report(result)


if __name__ == "__main__":
    main()
