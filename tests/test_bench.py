import json

import pytest

from bench import runs
from bench.parse import parse_vllm_log
from capacity_planner.gpus import GPUS


def _run(id="r1", gpu="L4", suite="vllm", quant="bf16"):
    return runs.Run(id=id, gpu=gpu, suite=suite, quant=quant)


def test_run_validation():
    with pytest.raises(ValueError):
        _run(gpu="V100")
    with pytest.raises(ValueError):
        _run(suite="trtllm")
    with pytest.raises(ValueError):
        _run(quant="int3")
    with pytest.raises(ValueError):
        _run(id="has space")


def test_worst_case_cost_is_timeout_times_price_with_margin():
    r = _run(gpu="H100", suite="vllm")
    assert r.worst_case_usd == pytest.approx(GPUS["H100"].price_per_hour * 0.5 * 1.1)


def test_plan_skips_ledger_ids_and_enforces_budget():
    rs = [_run("a"), _run("b"), _run("c", gpu="H100")]
    ledger = [{"id": "a", "cost_usd_upper_bound": 1.0}]
    pending = runs.plan(40, rs, ledger)
    assert [r.id for r in pending] == ["b", "c"]
    # Budget just below spent + worst case -> refuse.
    need = 1.0 + rs[1].worst_case_usd + rs[2].worst_case_usd
    with pytest.raises(SystemExit, match="budget guard"):
        runs.plan(need - 0.01, rs, ledger)
    assert runs.plan(need, rs, ledger)


def test_failed_runs_count_as_done_and_as_spend():
    ledger = [{"id": "a", "status": "error", "cost_usd_upper_bound": 0.5}]
    assert runs.plan(40, [_run("a")], ledger) == []
    assert runs.spent_usd(ledger) == 0.5


def test_load_requests_rejects_duplicates(tmp_path):
    p = tmp_path / "req.json"
    p.write_text(json.dumps({"budget_usd": 40, "runs": [{"id": "x", "gpu": "L4", "suite": "micro"}] * 2}))
    with pytest.raises(ValueError, match="duplicate"):
        runs.load_requests(p)


def test_repo_requests_fit_budget():
    budget, rs = runs.load_requests()
    assert budget <= 40
    runs.plan(budget, rs, runs.load_ledger())


def test_collect_files_results_and_appends_ledger(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    rec = {
        "id": "r1", "gpu": "L4", "suite": "micro", "quant": "bf16", "status": "ok",
        "wall_s": 100.0, "cost_usd_upper_bound": 0.02, "finished_at": "2026-10-19T00:00:00+00:00",
        "github_run_url": "https://example/run/1",
    }
    (out / "r1.json").write_text(json.dumps(rec))
    res = tmp_path / "results"
    assert [e["id"] for e in runs.collect(out, res)] == ["r1"]
    assert json.loads((res / "r1.json").read_text())["status"] == "ok"
    # Collecting again doesn't duplicate the ledger line.
    assert runs.collect(out, res) == []
    assert len(runs.load_ledger(res / "ledger.jsonl")) == 1


def test_parse_vllm_log():
    log = """
INFO 10-19 01:02:03 [gpu_model_runner.py:5417] Model loading took 14.25 GiB memory and 5.123456 seconds
INFO 10-19 01:02:30 [gpu_worker.py:641] Available KV cache memory: 5.31 GiB
INFO 10-19 01:02:31 [kv_cache_utils.py:2396] GPU KV cache size: 99,456 tokens, Maximum concurrency for 4,096 tokens per request: 24.28x
"""
    assert parse_vllm_log(log) == {
        "model_loading_gib": 14.25,
        "available_kv_cache_gib": 5.31,
        "kv_cache_size_tokens": 99456,
    }
    assert parse_vllm_log("nothing here") == {}


def test_runs_that_never_reached_modal_can_retry_but_still_count_as_spend():
    ledger = [
        {"id": "a", "status": "error", "reached_modal": False, "cost_usd_upper_bound": 0.0001},
        {"id": "b", "status": "error", "reached_modal": True, "cost_usd_upper_bound": 0.2},
    ]
    assert [r.id for r in runs.plan(40, [_run("a"), _run("b")], ledger)] == ["a"]
    assert runs.spent_usd(ledger) == pytest.approx(0.2001)


def test_collect_records_a_retry_of_a_run_that_never_reached_modal(tmp_path):
    out, res = tmp_path / "out", tmp_path / "results"
    out.mkdir()
    base = {
        "id": "r1", "gpu": "L4", "suite": "micro", "quant": "bf16", "wall_s": 1.0,
        "cost_usd_upper_bound": 0.0001, "finished_at": "2026-10-19T00:00:00+00:00",
    }
    (out / "r1.json").write_text(json.dumps({**base, "status": "error", "reached_modal": False}))
    runs.collect(out, res)
    (out / "r1.json").write_text(json.dumps({**base, "status": "ok", "reached_modal": True}))
    assert [e["status"] for e in runs.collect(out, res)] == ["ok"]
    assert json.loads((res / "r1.json").read_text())["status"] == "ok"
    ledger = runs.load_ledger(res / "ledger.jsonl")
    assert [(e["status"], e["reached_modal"]) for e in ledger] == [("error", False), ("ok", True)]
    # Now final: a further collect of the same id is ignored.
    assert runs.collect(out, res) == []


def test_model_and_tp_runs():
    r = runs.Run(id="g", gpu="H100", suite="vllm", quant="bf16", model="Qwen2.5-32B-Instruct", tp=2)
    assert r.modal_gpu == "H100!:2"
    assert r.worst_case_usd == pytest.approx(2 * _run(gpu="H100").worst_case_usd)
    assert _run(gpu="H100").modal_gpu == "H100!"
    with pytest.raises(ValueError, match="unknown model"):
        runs.Run(id="x", gpu="L4", suite="vllm", model="Llama-9000")
    with pytest.raises(ValueError, match="AWQ"):
        runs.Run(id="x", gpu="L4", suite="vllm", quant="awq-int4", model="Granite-3.1-8B-Instruct")
    with pytest.raises(ValueError, match="NVLink"):
        runs.Run(id="x", gpu="L4", suite="vllm", tp=2)
    with pytest.raises(ValueError, match="tp"):
        runs.Run(id="x", gpu="H100", suite="vllm", tp=0)


def test_hf_model_mapping():
    from bench.vllm_bench import hf_model

    assert hf_model("Qwen2.5-7B-Instruct", "bf16") == ("Qwen/Qwen2.5-7B-Instruct", None)
    assert hf_model("Granite-3.1-8B-Instruct", "fp8") == ("ibm-granite/granite-3.1-8b-instruct", "fp8")
    assert hf_model("Qwen2.5-32B-Instruct", "awq-int4") == ("Qwen/Qwen2.5-32B-Instruct-AWQ", None)
    with pytest.raises(ValueError):
        hf_model("Granite-3.1-8B-Instruct", "awq-int4")


def test_collect_records_model_and_tp(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    base = {"suite": "vllm", "quant": "bf16", "status": "ok", "wall_s": 1.0, "cost_usd_upper_bound": 0.01,
            "finished_at": "2026-10-19T00:00:00+00:00"}
    (out / "old.json").write_text(json.dumps({**base, "id": "old", "gpu": "L4"}))
    (out / "new.json").write_text(json.dumps({**base, "id": "new", "gpu": "H100", "model": "Qwen2.5-32B-Instruct", "tp": 2}))
    got = {e["id"]: (e["model"], e["tp"]) for e in runs.collect(out, tmp_path / "res")}
    assert got == {"old": ("Qwen2.5-7B-Instruct", 1), "new": ("Qwen2.5-32B-Instruct", 2)}


def test_sglang_suite():
    r = runs.Run(id="s", gpu="H100", suite="sglang", quant="fp8", model="Qwen2.5-32B-Instruct", tp=2)
    assert r.worst_case_usd == pytest.approx(2 * _run(gpu="H100").worst_case_usd)
    from bench import sglang_bench, vllm_bench

    # Same measurement grid as the vLLM bench, so the two engines compare point by point.
    assert sglang_bench.TTFT_PROMPT_LENS == vllm_bench.TTFT_PROMPT_LENS
    assert sglang_bench.DECODE_BATCHES == vllm_bench.DECODE_BATCHES
    prompts = sglang_bench.random_prompts(3, 10, vocab=49_155)
    assert len(prompts) == 3 and all(len(p) == 10 and max(p) < 49_155 for p in prompts)


def test_sglang_serve_suite_needs_serve_parameters():
    serve = {"prompt": 1024, "output": 256, "rps": 2.0, "max_num_seqs": 32}
    assert runs.Run(id="x", gpu="H100", suite="sglang-serve", serve=serve).timeout_min == 30
    with pytest.raises(ValueError, match="serve"):
        runs.Run(id="x", gpu="H100", suite="sglang-serve")
    with pytest.raises(ValueError, match="serve"):
        runs.Run(id="x", gpu="H100", suite="sglang", serve=serve)


def test_serve_range_ratio():
    serve = {"prompt": 1024, "output": 256, "rps": 2.0, "max_num_seqs": 32, "range_ratio": 0.9}
    assert runs.Run(id="x", gpu="L4", suite="serve", serve=serve).serve["range_ratio"] == 0.9
    with pytest.raises(ValueError, match="range_ratio"):
        runs.Run(id="x", gpu="L4", suite="serve", serve={**serve, "range_ratio": 1.0})


def test_sglang_span_matches_vllm_range():
    import math

    from bench.serve_bench import length_stats, sglang_span

    for length, r in ((1024, 0.9), (256, 0.9), (2048, 0.5), (512, 0.0)):
        full, ratio = sglang_span(length, r)
        lo, hi = math.floor(length * (1 - r)), math.ceil(length * (1 + r))
        assert full == hi and max(int(full * ratio), 1) == max(lo, 1) or r == 0
    s = length_stats({"input_lens": [100, 300], "output_lens": [10, 10]})
    assert s["prompt"] == {"mean": 200, "cv": 0.5, "min": 100, "max": 300}
    assert s["output"]["cv"] == 0


def test_prefetch_downloads_each_repo_once():
    from bench.prefetch import repos

    matrix = [
        {"suite": "micro", "quant": "bf16", "model": "Qwen2.5-7B-Instruct"},
        {"suite": "vllm", "quant": "bf16", "model": "Qwen3-30B-A3B-Instruct"},
        {"suite": "vllm", "quant": "fp8", "model": "Qwen3-30B-A3B-Instruct"},  # same weights
        {"suite": "serve", "quant": "awq-int4", "model": "Qwen2.5-7B-Instruct"},
        {"suite": "sglang", "quant": "bf16", "model": None},
    ]
    assert repos(matrix) == [
        "Qwen/Qwen3-30B-A3B-Instruct-2507", "Qwen/Qwen2.5-7B-Instruct-AWQ", "Qwen/Qwen2.5-7B-Instruct",
    ]


def test_text_prompts_are_windows_of_the_pinned_text(monkeypatch):
    import bench.vllm_bench as vb
    from bench.runs import Run

    monkeypatch.setattr(vb, "_text_ids", list(range(10_000)))
    p = vb.random_prompt(512)["prompt_token_ids"]
    assert len(p) == 512 and p == list(range(p[0], p[0] + 512))
    assert len(vb.TINY_STORIES[2]) == 40  # pinned to a full revision sha
    assert Run(id="x", gpu="H100", suite="vllm-text", model="Qwen3-30B-A3B-Instruct").timeout_min == 30


def test_serve_prefix_runs():
    ok = runs.Run(id="p", gpu="H100", suite="serve", quant="bf16",
                  serve={"prompt": 2048, "output": 256, "rps": 5, "max_num_seqs": 64, "prefix": 1536})
    assert ok.serve["prefix"] == 1536
    with pytest.raises(ValueError):  # no prompt tokens of its own at the low end of the spread
        runs.Run(id="p", gpu="H100", suite="serve", quant="bf16",
                 serve={"prompt": 1024, "output": 256, "rps": 5, "max_num_seqs": 64, "prefix": 1023, "range_ratio": 0.5})
    with pytest.raises(ValueError):
        runs.Run(id="p", gpu="H100", suite="sglang-serve", quant="bf16",
                 serve={"prompt": 2048, "output": 256, "rps": 5, "max_num_seqs": 64, "prefix": 1536})


def test_parse_prefix_cache_hit_rate():
    log = ("Engine 000: Avg prompt throughput: 1.0 tokens/s, GPU KV cache usage: 3.0%, Prefix cache hit rate: 12.5%\n"
           "Engine 000: Avg prompt throughput: 9.0 tokens/s, GPU KV cache usage: 9.0%, Prefix cache hit rate: 74.0%\n")
    assert parse_vllm_log(log)["prefix_cache_hit_rate_pct"] == {"last": 74.0, "max": 74.0, "samples": 2}
    assert "prefix_cache_hit_rate_pct" not in parse_vllm_log("GPU KV cache size: 1,000 tokens")
