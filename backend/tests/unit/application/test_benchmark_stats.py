"""Unit tests for application/services/benchmark_stats.py."""

import pytest

from asl_translator.application.services.benchmark_stats import compute_latency_stats


def test_empty_samples_raises() -> None:
    with pytest.raises(ValueError):
        compute_latency_stats([])


def test_single_sample_all_stats_equal_that_value() -> None:
    stats = compute_latency_stats([42.0])
    assert stats.count == 1
    assert stats.mean_ms == pytest.approx(42.0)
    assert stats.median_ms == pytest.approx(42.0)
    assert stats.p95_ms == pytest.approx(42.0)
    assert stats.min_ms == pytest.approx(42.0)
    assert stats.max_ms == pytest.approx(42.0)


def test_known_sample_set_produces_correct_mean_and_median() -> None:
    stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats.count == 5
    assert stats.mean_ms == pytest.approx(30.0)
    assert stats.median_ms == pytest.approx(30.0)
    assert stats.min_ms == pytest.approx(10.0)
    assert stats.max_ms == pytest.approx(50.0)


def test_p95_of_uniform_1_to_100_is_near_95() -> None:
    samples = [float(i) for i in range(1, 101)]
    stats = compute_latency_stats(samples)
    assert stats.p95_ms == pytest.approx(95.05, abs=0.5)


def test_stats_are_order_independent() -> None:
    ascending = compute_latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    shuffled = compute_latency_stats([3.0, 1.0, 5.0, 2.0, 4.0])
    assert ascending == shuffled
