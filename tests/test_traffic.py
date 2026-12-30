"""Mixed prompt/output lengths: the Workload shapes and the queueing model built on them."""

import math

import pytest

from capacity_planner import recommend as rec
from tests.test_recommend import config, results  # noqa: F401  (fixtures)

W = dict(rps=20, ttft_slo_s=1.0, tpot_slo_s=0.05)


def test_uniform_matches_vllm_random_dataset():
    w = rec.Workload.uniform(1024, 256, 0.9, **W)
    lo_p, hi_p = math.floor(1024 * 0.1), math.ceil(1024 * 1.9)
    assert min(p for p, _, _ in w.samples) >= lo_p and max(p for p, _, _ in w.samples) <= hi_p
    assert w.mean_prompt == pytest.approx((lo_p + hi_p) / 2, rel=0.01)
    assert w.mean_output == pytest.approx(256, rel=0.01)
    # integer-uniform CV = width / (sqrt(12) * mean); 16 grid points keep it within 1%
    assert w.cv("prompt") == pytest.approx((hi_p - lo_p + 1) / math.sqrt(12) / ((lo_p + hi_p) / 2), rel=0.01)
    assert len(w.samples) == rec.GRID**2 and sum(q for *_, q in w.samples) == pytest.approx(1)
    assert rec.Workload.uniform(1024, 256, 0.0, **W) == rec.Workload(1024, 256, **W)


def test_lognormal_and_pairs_keep_their_means():
    w = rec.Workload.lognormal(800, 1.0, 300, 0.5, **W)
    assert w.mean_prompt == pytest.approx(800, rel=0.05) and w.mean_output == pytest.approx(300, rel=0.03)
    assert w.cv("prompt") == pytest.approx(1.0, rel=0.25)  # the discretized tail is lighter
    pairs = [(100 + 7 * i % 900, 50 + 13 * i % 400) for i in range(5000)]
    f = rec.Workload.from_pairs(pairs, **W)
    assert len(f.samples) <= rec.GRID**2
    assert f.mean_prompt == pytest.approx(sum(p for p, _ in pairs) / len(pairs), rel=0.01)
    assert f.mean_output == pytest.approx(sum(o for _, o in pairs) / len(pairs), rel=0.01)
    small = rec.Workload.from_pairs([(10, 5), (10, 5), (30, 9)], **W)
    assert sorted(small.samples) == [(10, 5, pytest.approx(2 / 3)), (30, 9, pytest.approx(1 / 3))]


def test_decode_context_is_output_weighted():
    w = rec.Workload.from_lengths(((100, 10, 1), (1000, 1000, 1)), **W)
    # tokens of the long request dominate: (10*(100+5) + 1000*(1000+500)) / 1010
    assert w.decode_context_len == round((10 * 105 + 1000 * 1500) / 1010)


def test_tiny_spread_is_continuous_with_fixed_lengths(config):  # noqa: F811
    fixed = rec.queue_prediction(config, rec.Workload(1024, 256, **W), 64, 10)
    almost = rec.queue_prediction(config, rec.Workload.uniform(1024, 256, 0.01, **W), 64, 10)
    assert almost.ttft_p90_s == pytest.approx(fixed.ttft_p90_s, rel=0.02)
    assert almost.busy.tpot_s == pytest.approx(fixed.busy.tpot_s, rel=0.01)
    assert almost.service_cv2 < 0.01


def test_spread_raises_tail_latency_at_equal_means(config):  # noqa: F811
    fixed = rec.queue_prediction(config, rec.Workload(1024, 256, **W), 64, 10)
    mixed = rec.queue_prediction(config, rec.Workload.uniform(1024, 256, 0.9, **W), 64, 10)
    assert mixed.service_cv2 > 0.2
    assert mixed.ttft_p90_s > fixed.ttft_p90_s
    # the mean TPOT depends on means only
    assert mixed.busy.tpot_s == pytest.approx(fixed.busy.tpot_s, rel=0.05)


def test_prefill_queue_is_pollaczek_khinchine(config):  # noqa: F811
    w = rec.Workload.from_lengths(((128, 256, 1), (4000, 256, 1)), **W)
    q = rec.queue_prediction(config, w, 64, 5)
    step = q.busy.decode_step_s
    x = [config.ttft_s(128) + step, config.ttft_s(4000) + step]
    ex, ex2 = sum(x) / 2, sum(a * a for a in x) / 2
    rho = 5 * ex
    assert q.p_prefill == pytest.approx(rho)
    # mean wait = rho * E[X^2] / (2 E[X] (1 - rho)) = P(wait) / rate
    assert q.p_prefill / q.prefill_rate == pytest.approx(rho * ex2 / (2 * ex * (1 - rho)))


def test_ttft_quantile_over_the_mixture(config):  # noqa: F811
    w = rec.Workload.from_lengths(((128, 256, 9), (4000, 256, 1)), **W)
    q = rec.queue_prediction(config, w, 64, 1)  # light load: TTFT is mostly the request's own prefill
    assert q.ttft_survival(q.ttft_p90_s) <= 0.1 + 1e-9
    assert q.ttft_survival(q.ttft_p90_s * 0.999) > 0.1
    short, long_ = sorted(b for b, _ in q.bases)
    assert short <= q.ttft_quantile(0.5) < long_


def test_recommendation_with_mixed_lengths(config):  # noqa: F811
    fixed = rec.evaluate(config, rec.Workload(1024, 256, **W))
    mixed = rec.evaluate(config, rec.Workload.uniform(1024, 256, 0.9, **W))
    assert fixed.feasible and mixed.feasible
    assert mixed.replicas >= fixed.replicas
    w = rec.Workload.uniform(1024, 256, 0.9, **W)
    assert mixed.cost_per_million_tokens(w) == pytest.approx(
        mixed.cost_per_hour / 3600 / (w.rps * w.mean_seq_len) * 1e6
    )
    longer = rec.evaluate(config, rec.Workload.uniform(2048, 1024, 0.9, **W))  # up to ~5,800 tokens
    assert longer.extrapolated and not mixed.extrapolated
    beyond = rec.Workload.from_lengths(((30000, 4000, 1),), **W)  # past Qwen2.5-7B's 32,768 context
    assert "context" in rec.evaluate(config, beyond).reason


# --- shared prompt prefixes (step 11) ---------------------------------------------------

def test_prefill_with_a_cached_prefix():
    from capacity_planner import roofline as rf
    from capacity_planner.gpus import GPUS
    from capacity_planner.models import load_model

    g, m, q = GPUS["H100"], load_model("Qwen2.5-7B-Instruct"), rf.QUANTIZATIONS["bf16"]
    full, hit = rf.prefill(g, m, q, 2048), rf.prefill(g, m, q, 2048, cached=1536)
    assert rf.prefill(g, m, q, 2048, cached=0) == full
    assert hit.time_s < full.time_s
    # the new tokens attend over the whole prompt, so a hit costs more than a short prompt
    assert hit.flops > rf.prefill(g, m, q, 512).flops
    with pytest.raises(ValueError):
        rf.prefill(g, m, q, 512, cached=512)


def test_prefix_workload_and_cached_prefill():
    from capacity_planner.recommend import EXAMPLES, Workload, cached_tokens, evaluate, prefill_s
    from capacity_planner.transfer import candidate_configs

    with pytest.raises(ValueError):
        Workload(1024, 256, 5, 0.5, 0.05, prefix_len=1024)
    w = Workload.uniform(1024, 256, 0.5, 5, 0.5, 0.05, prefix=768)
    assert w.prefix_len == 768 and min(p for p, _, _ in w.samples) > 768
    assert w.per_replica(1).prefix_len == 768
    assert cached_tokens("vllm", 2048, 1540) == 1536 and cached_tokens("sglang", 2048, 1540) == 1540
    c = next(c for c in candidate_configs("Qwen2.5-7B-Instruct") if c.key == ("H100", "bf16", 1) and c.engine == "vllm")
    assert prefill_s(c, 2048, 0) == c.ttft_s(2048)
    assert c.ttft_s(512) <= prefill_s(c, 2048, 1536) < c.ttft_s(2048)
    long_ctx = dict(EXAMPLES)["Long-context interactive"]
    plain, cached = evaluate(c, long_ctx), evaluate(c, long_ctx.with_prefix(1536))
    assert cached.feasible and cached.prefix_caching and not plain.prefix_caching
    assert cached.replicas <= plain.replicas and cached.max_num_seqs >= plain.max_num_seqs


def test_prefix_cli(capsys):
    from capacity_planner.cli import main

    rc = main(["recommend", "--prompt", "2048", "--output", "256", "--prefix-len", "1536",
               "--rps", "5", "--ttft-ms", "300", "--tpot-ms", "30", "--top", "1", "--engine", "vllm"])
    out = capsys.readouterr().out
    assert rc == 0 and "the first 1536 prompt tokens shared" in out and "enable_prefix_caching=True" in out


# --- bursty arrivals (step 12) ---------------------------------------------------------

def test_wait_probability_gamma_gaps():
    from capacity_planner.recommend import wait_probability

    assert wait_probability(0.4, 1.0) == 0.4  # Poisson: sigma = rho
    assert abs(wait_probability(0.4, 1.0, 1.0 - 1e-9) - 0.4) < 1e-6
    bursty, smooth = wait_probability(0.4, 1.0, 0.25), wait_probability(0.4, 1.0, 4.0)
    assert smooth < 0.4 < bursty < 1
    # sigma solves sigma = (1 + mu (1 - sigma) / (k lambda)) ** -k
    assert abs(bursty - (1 + (1 - bursty) / (0.25 * 0.4)) ** -0.25) < 1e-9
    with pytest.raises(ValueError):
        wait_probability(1.0, 1.0, 0.5)


def test_bursts_lengthen_ttft_not_tpot():
    from capacity_planner.recommend import EXAMPLES, Workload, predict
    from capacity_planner.transfer import candidate_configs

    c = next(c for c in candidate_configs("Qwen2.5-7B-Instruct") if c.key == ("A100-80GB", "bf16", 1) and c.engine == "vllm")
    w = dict(EXAMPLES)["Chat assistant"]
    calm, bursty = predict(c, w, 105), predict(c, w.with_burstiness(0.25), 105)
    assert bursty.ttft_p90_s > calm.ttft_p90_s and bursty.ttft_p50_s >= calm.ttft_p50_s
    assert bursty.busy.tpot_s == calm.busy.tpot_s and bursty.busy.batch == calm.busy.batch
    mixed = Workload.uniform(1024, 256, 0.5, 5, 0.5, 0.05)
    assert predict(c, mixed.with_burstiness(0.25), 105).ttft_p90_s > predict(c, mixed, 105).ttft_p90_s
    with pytest.raises(ValueError):
        w.with_burstiness(0)


def test_burst_cli_and_runs(capsys):
    from bench import runs
    from capacity_planner.cli import main

    rc = main(["recommend", "--prompt", "1024", "--output", "256", "--burstiness", "0.25",
               "--rps", "5", "--ttft-ms", "500", "--tpot-ms", "50", "--top", "1"])
    assert rc == 0 and "bursty arrivals (burstiness 0.25)" in capsys.readouterr().out
    r = runs.Run(id="b", gpu="H100", suite="serve", quant="bf16",
                 serve={"prompt": 1024, "output": 256, "rps": 5, "max_num_seqs": 64, "burstiness": 0.25})
    assert r.serve["burstiness"] == 0.25
    with pytest.raises(ValueError):
        runs.Run(id="b", gpu="H100", suite="sglang-serve", quant="bf16",
                 serve={"prompt": 1024, "output": 256, "rps": 5, "max_num_seqs": 64, "burstiness": 0.25})
