import { useState } from "react";
import { VisionBenchmarkSocket } from "@/shared/lib/visionBenchmarkSocket";
import { computeLatencyStats, type LatencyStats } from "@/shared/lib/latencyStats";

const BENCHMARK_WS_URL = "ws://127.0.0.1:8000/ws/vision-benchmark";
const SAMPLE_COUNT = 30;

/**
 * Stage 2 Part 7 investigation tool, exposed as a small debug panel -
 * not production UI. Runs Option A (ping-only, simulating client-side
 * MediaPipe having already run) round trips against the real backend
 * and reports real, just-measured stats. Sending real frame bytes
 * (Option B) requires a capture source wired in by the caller; this
 * panel demonstrates the measurement mechanism itself, per Part 7's
 * "does not need to be production infrastructure" allowance.
 */
export function BenchmarkPanel() {
  const [stats, setStats] = useState<LatencyStats | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runOptionAPing = async () => {
    setRunning(true);
    setError(null);
    setStats(null);
    const socket = new VisionBenchmarkSocket(BENCHMARK_WS_URL);
    try {
      await socket.connect();
      const samples: number[] = [];
      for (let seq = 0; seq < SAMPLE_COUNT; seq += 1) {
        const sample = await socket.pingLandmarks(seq, 1);
        samples.push(sample.roundTripMs);
      }
      setStats(computeLatencyStats(samples));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark run failed.");
    } finally {
      socket.close();
      setRunning(false);
    }
  };

  return (
    <div className="flex flex-col gap-2 rounded-lg border border-border bg-surface p-4 text-sm">
      <p className="text-muted-foreground">
        Transport benchmark (Option A: ping-only round trip against{" "}
        <code>/ws/vision-benchmark</code>)
      </p>
      <button
        type="button"
        onClick={() => void runOptionAPing()}
        disabled={running}
        className="w-fit rounded-md border border-border px-3 py-1.5 font-medium text-foreground transition-colors duration-[var(--duration-base)] hover:bg-surface-raised disabled:opacity-50"
      >
        {running ? "Running…" : `Run ${SAMPLE_COUNT} pings`}
      </button>
      {error && <p className="text-[var(--color-state-error)]">{error}</p>}
      {stats && (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-muted-foreground">
          <dt>Mean</dt>
          <dd>{stats.meanMs.toFixed(1)} ms</dd>
          <dt>Median</dt>
          <dd>{stats.medianMs.toFixed(1)} ms</dd>
          <dt>P95</dt>
          <dd>{stats.p95Ms.toFixed(1)} ms</dd>
          <dt>Min / Max</dt>
          <dd>
            {stats.minMs.toFixed(1)} / {stats.maxMs.toFixed(1)} ms
          </dd>
        </dl>
      )}
    </div>
  );
}
