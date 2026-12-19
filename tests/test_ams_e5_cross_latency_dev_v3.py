from observatory.ams_e5_cross_latency_dev import summary


def test_latency_percentiles_convert_units_and_use_nearest_rank_for_p95():
    assert summary([i * 1_000_000 for i in range(1, 21)]) == {"p50_ms": 10.5, "p95_ms": 19}
