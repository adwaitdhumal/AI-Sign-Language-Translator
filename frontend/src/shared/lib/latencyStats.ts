/**
 * Minimal latency summary stats for the browser-side benchmark panel.
 * Mirrors backend/src/asl_translator/application/services/benchmark_stats.py's
 * math (mean/median/p95) - intentionally duplicated rather than shared,
 * since frontend and backend are separate deployables with no shared
 * runtime package between them.
 */

export interface LatencyStats {
  count: number;
  meanMs: number;
  medianMs: number;
  p95Ms: number;
  minMs: number;
  maxMs: number;
}

export function computeLatencyStats(samplesMs: number[]): LatencyStats {
  if (samplesMs.length === 0) {
    throw new Error("cannot compute latency stats from an empty sample set");
  }
  const ordered = [...samplesMs].sort((a, b) => a - b);
  const sum = ordered.reduce((total, value) => total + value, 0);

  return {
    count: ordered.length,
    meanMs: sum / ordered.length,
    medianMs: _percentile(ordered, 0.5),
    p95Ms: _percentile(ordered, 0.95),
    minMs: ordered[0],
    maxMs: ordered[ordered.length - 1],
  };
}

function _percentile(ordered: number[], fraction: number): number {
  if (ordered.length === 1) return ordered[0];
  const rank = (ordered.length - 1) * fraction;
  const lower = Math.floor(rank);
  const upper = Math.ceil(rank);
  if (lower === upper) return ordered[rank];
  return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower);
}
