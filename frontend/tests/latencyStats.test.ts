import { describe, expect, it } from "vitest";
import { computeLatencyStats } from "@/shared/lib/latencyStats";

describe("computeLatencyStats", () => {
  it("throws on an empty sample set", () => {
    expect(() => computeLatencyStats([])).toThrow();
  });

  it("computes mean and median for a known sample set", () => {
    const stats = computeLatencyStats([10, 20, 30, 40, 50]);
    expect(stats.meanMs).toBeCloseTo(30);
    expect(stats.medianMs).toBeCloseTo(30);
    expect(stats.minMs).toBe(10);
    expect(stats.maxMs).toBe(50);
  });

  it("all stats equal the single value for a one-sample set", () => {
    const stats = computeLatencyStats([42]);
    expect(stats.meanMs).toBe(42);
    expect(stats.medianMs).toBe(42);
    expect(stats.p95Ms).toBe(42);
  });

  it("is order-independent", () => {
    const ascending = computeLatencyStats([1, 2, 3, 4, 5]);
    const shuffled = computeLatencyStats([3, 1, 5, 2, 4]);
    expect(shuffled).toEqual(ascending);
  });
});
