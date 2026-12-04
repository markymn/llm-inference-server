from metrics import RequestTiming, percentile, summarize


def test_percentile_nearest_rank():
    xs = [float(i) for i in range(1, 101)]
    assert percentile(xs, 50) == 50
    assert percentile(xs, 99) == 99
    assert percentile(xs, 100) == 100
    assert percentile([7.0], 99) == 7.0


def test_ttft_tpot_and_summary():
    t = RequestTiming(arrival=1.0, token_times=[1.5, 1.7, 1.9])
    assert abs(t.ttft - 0.5) < 1e-9
    assert t.tpot is not None and abs(t.tpot - 0.2) < 1e-9
    assert RequestTiming(arrival=0.0, token_times=[1.0]).tpot is None
    s = summarize([t, RequestTiming(arrival=1.0, token_times=[2.0])], t_start=1.0)
    assert s["output_tokens"] == 4
    assert abs(s["wall_s"] - 1.0) < 1e-9
    assert abs(s["output_tok_per_s"] - 4.0) < 1e-9
