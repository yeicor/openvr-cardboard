"""Unit coverage for the shared UDP packet rate limiter."""

import threading

from openvrcardboard.netutil import PacketRateLimiter


def test_burst_is_allowed_then_excess_is_dropped():
    limiter = PacketRateLimiter(rate_hz=100.0, burst=5.0)
    accepted = [limiter.allow("phone", now=10.0) for _ in range(7)]
    assert accepted == [True] * 5 + [False] * 2
    assert limiter.dropped == 2


def test_tokens_refill_at_the_configured_rate():
    limiter = PacketRateLimiter(rate_hz=100.0, burst=2.0)
    assert limiter.allow("phone", now=1.0)
    assert limiter.allow("phone", now=1.0)
    assert not limiter.allow("phone", now=1.0)
    assert limiter.allow("phone", now=1.01)
    assert not limiter.allow("phone", now=1.01)


def test_sources_are_limited_independently():
    limiter = PacketRateLimiter(rate_hz=10.0, burst=1.0)
    assert limiter.allow("a", now=0.0)
    assert not limiter.allow("a", now=0.0)
    assert limiter.allow("b", now=0.0)


def test_bucket_table_is_capped():
    limiter = PacketRateLimiter(rate_hz=10.0, burst=1.0, max_sources=2)
    assert limiter.allow("a", now=0.0)
    assert limiter.allow("b", now=0.0)
    assert limiter.allow("c", now=0.0)
    assert len(limiter._buckets) <= 2
    # The newest source must still be usable after eviction.
    assert limiter.allow("c", now=0.2)


def test_quiet_sources_are_forgotten():
    limiter = PacketRateLimiter(rate_hz=10.0, burst=1.0, max_sources=4)
    assert limiter.allow("old", now=0.0)
    assert limiter.allow("new", now=10.0)
    assert "old" not in limiter._buckets


def test_clock_step_back_does_not_refill_bucket():
    limiter = PacketRateLimiter(rate_hz=100.0, burst=2.0)
    assert limiter.allow("phone", now=10.0)
    assert limiter.allow("phone", now=10.0)
    assert not limiter.allow("phone", now=10.0)
    # An NTP/manual clock step must not manufacture tokens from a negative gap.
    assert not limiter.allow("phone", now=5.0)
    assert limiter.allow("phone", now=10.01)


def test_rejected_packet_is_counted_and_bucket_stays_usable():
    limiter = PacketRateLimiter(rate_hz=10.0, burst=1.0)
    assert limiter.allow("phone", now=1.0)
    assert not limiter.allow("phone", now=1.0)
    assert limiter.allow("phone", now=1.1)
    assert limiter.allow("phone", now=1.3)
    assert limiter.dropped == 1


def test_concurrent_use_preserves_bucket_accounting():
    limiter = PacketRateLimiter(rate_hz=10.0, burst=5.0, max_sources=8)
    sources = [f"source-{index}" for index in range(8)]
    barrier = threading.Barrier(len(sources) + 1)
    results = {source: [] for source in sources}

    def worker(source: str) -> None:
        barrier.wait(timeout=5.0)
        results[source] = [
            limiter.allow(source, now=10.0) for _ in range(100)
        ]

    threads = [
        threading.Thread(target=worker, args=(source,)) for source in sources
    ]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=5.0)
    for thread in threads:
        thread.join(timeout=5.0)

    for source in sources:
        assert results[source] == [True] * 5 + [False] * 95
    assert limiter.dropped == len(sources) * 95
    assert set(limiter._buckets) == set(sources)
