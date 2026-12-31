"""End-to-end check of recommendations for models the planner was never tuned on.

Step 4 showed the transferred curves (TTFT, decode step, KV cache) hold for new models.
This checks what a user actually gets: the recommender's whole answer (replicas,
max_num_seqs, and the queueing, serving overhead and p90 margins learned from Qwen-7B
serve runs) under real `vllm serve` load with Poisson arrivals.

For each target the recommender picks replicas and max_num_seqs for the workload; one
replica is then load-tested at its share of the traffic. Predictions for those runs are
frozen by `python -m capacity_planner.serve_check --write PATH` and committed before the
runs. The comparison reads only that file.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from .recommend import EXAMPLES, Workload, engine_calibrations, evaluate, predict
from .transfer import candidate_configs
from .validation import load_results

PREDICTIONS_DIR = Path(__file__).resolve().parents[2] / "predictions"
PREDICTIONS = PREDICTIONS_DIR / "serve.json"
WORKLOADS = dict(EXAMPLES)


@dataclass(frozen=True)
class ServeTarget:
    model: str
    workload: str  # a name from recommend.EXAMPLES
    gpu: str
    quant: str
    tp: int = 1
    engine: str = "vllm"
    range_ratio: float = 0.0  # mixed lengths: uniform in [L (1 - r), L (1 + r)] around the workload's
    prompts: str = "random"  # "text": English-text prompts (the serve-text suite)
    prefix: int = 0  # leading prompt tokens shared by every request, prefix caching on
    burstiness: float = 1.0  # gamma gaps between arrivals (vllm bench serve --burstiness); 1: Poisson

    @property
    def key(self) -> str:
        base = f"{self.model}|{self.workload}|{self.gpu}|{self.quant}|tp{self.tp}"
        base = base if self.engine == "vllm" else f"{base}|{self.engine}"
        base = base if not self.range_ratio else f"{base}|mixed{self.range_ratio:g}"
        base = base if not self.prefix else f"{base}|prefix{self.prefix}"
        base = base if self.burstiness == 1.0 else f"{base}|burst{self.burstiness:g}"
        return base if self.prompts == "random" else f"{base}|{self.prompts}"


# The recommender's first or second choice for each, mixing configs vLLM ran for the model
# with ones only transferred from Qwen-7B, and one and two GPUs per replica.
TARGETS = (
    ServeTarget("Granite-3.1-8B-Instruct", "Chat assistant", "A100-40GB", "bf16"),
    ServeTarget("Granite-3.1-8B-Instruct", "Chat assistant", "A100-80GB", "bf16"),  # transferred
    ServeTarget("Granite-3.1-8B-Instruct", "Long-context interactive", "H100", "fp8"),
    ServeTarget("Qwen2.5-32B-Instruct", "Chat assistant", "H100", "fp8"),
    ServeTarget("Qwen2.5-32B-Instruct", "Long-context interactive", "H100", "fp8", tp=2),  # transferred
)


# After step 5 the per-GPU p90 margins learn from every model's serve runs (H100: x1.00
# -> x1.28). One run the margin wasn't fitted on checks it: Qwen-32B on a single H100 at a
# workload where p90 x margin lands just under the target.
MARGIN_CHECK = (ServeTarget("Qwen2.5-32B-Instruct", "Long-context interactive", "H100", "fp8"),)
MARGIN_CHECK_PREDICTIONS = PREDICTIONS_DIR / "serve-h100-margin.json"

# SGLang's own recommendations (step 6), before SGLang has any serve run: its curves are
# measured (or, for Granite, transferred from Qwen-7B), but the serving overhead and p90
# margins are borrowed from vLLM. These runs test both.
SGLANG_CHECK = (
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A100-40GB", "bf16", engine="sglang"),
    ServeTarget("Qwen2.5-7B-Instruct", "Long-context interactive", "H100", "bf16", engine="sglang"),
    ServeTarget("Qwen2.5-7B-Instruct", "Offline batch generation", "H100", "fp8", engine="sglang"),
    ServeTarget("Granite-3.1-8B-Instruct", "Chat assistant", "A100-40GB", "bf16", engine="sglang"),
)
SGLANG_CHECK_PREDICTIONS = PREDICTIONS_DIR / "serve-sglang.json"

# Mixed prompt and output lengths (uniform, as vllm bench serve draws them): the recommender's
# answer for each config, with the spread modelled, next to what a fixed-length planner would
# predict for the same replica and load. One SGLang target adds SGLang evidence off the H100.
MIXED_CHECK = (
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A100-40GB", "bf16", range_ratio=0.9),
    ServeTarget("Qwen2.5-7B-Instruct", "Long-context interactive", "H100", "bf16", range_ratio=0.75),
    ServeTarget("Qwen2.5-7B-Instruct", "Offline batch generation", "A100-40GB", "bf16", range_ratio=0.9),
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A100-80GB", "bf16", engine="sglang", range_ratio=0.9),
)
MIXED_CHECK_PREDICTIONS = PREDICTIONS_DIR / "serve-mixed.json"

# After run 070 (overloaded at 93% utilization, TPOT 36% over) the planner sizes queues with
# TPOT x a per-GPU margin. Two checks it wasn't fitted on: that workload on the A100-40GB at
# the new replica count, and the planner's top pick for it.
MIXED_HOLDOUT = (
    ServeTarget("Qwen2.5-7B-Instruct", "Offline batch generation", "A100-40GB", "bf16", range_ratio=0.9),
    ServeTarget("Qwen2.5-7B-Instruct", "Offline batch generation", "H100", "bf16", range_ratio=0.9),
)
MIXED_HOLDOUT_PREDICTIONS = PREDICTIONS_DIR / "serve-mixed-holdout.json"

# Mixture-of-experts recommendations under load (step 10), with English-text prompts: the
# planner's top single-GPU pick for each workload. Their curves come from the MoE correction
# and carry its leave-one-out safety factors on top of the per-GPU serve margins.
MOE_CHECK = (
    ServeTarget("Qwen3-30B-A3B-Instruct", "Chat assistant", "H100", "fp8", prompts="text"),
    ServeTarget("Qwen3-30B-A3B-Instruct", "Long-context interactive", "H100", "fp8", prompts="text"),
    ServeTarget("OLMoE-1B-7B-Instruct", "Chat assistant", "A100-80GB", "bf16", prompts="text"),
    ServeTarget("OLMoE-1B-7B-Instruct", "Offline batch generation", "A100-80GB", "bf16", prompts="text"),
)
MOE_CHECK_PREDICTIONS = PREDICTIONS_DIR / "serve-moe.json"

# After step 10 dropped the offline MoE factors, the cheapest Qwen3-30B-A3B plans split each
# replica over two H100s. No MoE model had run tensor-parallel: these check those picks.
MOE_TP2_CHECK = (
    ServeTarget("Qwen3-30B-A3B-Instruct", "Long-context interactive", "H100", "fp8", tp=2, prompts="text"),
    ServeTarget("Qwen3-30B-A3B-Instruct", "Offline batch generation", "H100", "fp8", tp=2, prompts="text"),
)
MOE_TP2_PREDICTIONS = PREDICTIONS_DIR / "serve-moe-tp2.json"

# With tensor-parallel MoE dropped, the offline pick for Qwen3-30B-A3B runs one H100 at a
# heavy load (12.5 req/s, 256 slots), the regime where the 2-GPU replica (094) fell behind.
MOE_OFFLINE_CHECK = (
    ServeTarget("Qwen3-30B-A3B-Instruct", "Offline batch generation", "H100", "fp8", prompts="text"),
)
MOE_OFFLINE_PREDICTIONS = PREDICTIONS_DIR / "serve-moe-offline.json"

# Shared prompt prefixes (step 11): every prompt starts with the same tokens, served with
# prefix caching on. The recommender's top pick for two workloads with a long shared prefix
# (where the cache changes the answer), and one with mixed lengths on top.
PREFIX_CHECK = (
    ServeTarget("Qwen2.5-7B-Instruct", "Long-context interactive", "H100", "bf16", prefix=1536),
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A10G", "awq-int4", prefix=768),
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A100-40GB", "bf16", range_ratio=0.5, prefix=768),
)
PREFIX_CHECK_PREDICTIONS = PREDICTIONS_DIR / "serve-prefix.json"

# Run 097 (A10G AWQ) fell behind with every slot full; the serve calibration now treats a
# saturated run's TPOT at max_num_seqs (A10G TPOT margin x1.00 -> x1.19). Two checks it was not
# fitted on: the recommender's new top pick for that workload (2 x L4 AWQ, a GPU and quant with
# no serve run) and its A10G answer (2 replicas instead of 1).
PREFIX_HOLDOUT = (
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "L4", "awq-int4", prefix=768),
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A10G", "awq-int4", prefix=768),
)
PREFIX_HOLDOUT_PREDICTIONS = PREDICTIONS_DIR / "serve-prefix-holdout.json"

# Bursty arrivals (step 12): gamma gaps between requests (vllm bench serve --burstiness). The
# recommender's top pick for chat and long-context traffic in clumps (gaps' CV^2 4), and for
# chat in tighter clumps (CV^2 10).
BURST_CHECK = (
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A100-80GB", "bf16", burstiness=0.25),
    ServeTarget("Qwen2.5-7B-Instruct", "Long-context interactive", "H100", "fp8", burstiness=0.25),
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "H100", "bf16", burstiness=0.1),
)
BURST_CHECK_PREDICTIONS = PREDICTIONS_DIR / "serve-burst.json"

# The frozen predictions for runs 101-103 were 21-40% below the measured p90 TTFT: the Poisson halving for
# fixed-length service was kept under bursts, where Kingman / Allen-Cunneen give (ca2 + 1) /
# (ca2 + cs2) instead (recommend.service_factor). Two checks the corrected model wasn't fitted
# on: the failed setup (A100-80GB chat) at its new answer, and the tight long-context pick.
BURST_HOLDOUT = (
    ServeTarget("Qwen2.5-7B-Instruct", "Chat assistant", "A100-80GB", "bf16", burstiness=0.25),
    ServeTarget("Qwen2.5-7B-Instruct", "Long-context interactive", "H100", "fp8", burstiness=0.25),
)
BURST_HOLDOUT_PREDICTIONS = PREDICTIONS_DIR / "serve-burst-holdout.json"

SETS = {
    "step5": (TARGETS, PREDICTIONS),
    "h100-margin": (MARGIN_CHECK, MARGIN_CHECK_PREDICTIONS),
    "sglang": (SGLANG_CHECK, SGLANG_CHECK_PREDICTIONS),
    "mixed": (MIXED_CHECK, MIXED_CHECK_PREDICTIONS),
    "mixed-holdout": (MIXED_HOLDOUT, MIXED_HOLDOUT_PREDICTIONS),
    "moe": (MOE_CHECK, MOE_CHECK_PREDICTIONS),
    "moe-tp2": (MOE_TP2_CHECK, MOE_TP2_PREDICTIONS),
    "moe-offline": (MOE_OFFLINE_CHECK, MOE_OFFLINE_PREDICTIONS),
    "prefix": (PREFIX_CHECK, PREFIX_CHECK_PREDICTIONS),
    "prefix-holdout": (PREFIX_HOLDOUT, PREFIX_HOLDOUT_PREDICTIONS),
    "burst": (BURST_CHECK, BURST_CHECK_PREDICTIONS),
    "burst-holdout": (BURST_HOLDOUT, BURST_HOLDOUT_PREDICTIONS),
}
SERVE_SUITE = {"vllm": "serve", "sglang": "sglang-serve"}
TEXT_SUITE = "serve-text"


def suite_of(p: dict) -> str:
    return p.get("suite") or SERVE_SUITE[p.get("engine", "vllm")]


def serve_prediction(t: ServeTarget, results: list[dict] | None = None) -> dict:
    results = load_results() if results is None else results
    cal, load_tested = engine_calibrations(results)[t.engine]
    fixed = WORKLOADS[t.workload]
    w = Workload.uniform(fixed.prompt_len, fixed.output_len, t.range_ratio, fixed.rps, fixed.ttft_slo_s, fixed.tpot_slo_s,
                         prefix=t.prefix).with_burstiness(t.burstiness)
    configs = {c.key: c for c in candidate_configs(t.model, results) if c.engine == t.engine}
    c = configs[(t.gpu, t.quant, t.tp)]
    if t.prompts != "random" and t.engine != "vllm":
        raise ValueError(f"{t.key}: English-text serve runs are vLLM only")
    rec = evaluate(c, w, cal(t.gpu), cal.overhead_s, cal.tpot(t.gpu))
    if not rec.feasible:
        raise ValueError(f"{t.key}: recommender finds it infeasible ({rec.reason})")
    rps = round(w.rps / rec.replicas, 3)
    q = predict(c, w.per_replica(rps), rec.max_num_seqs, cal.overhead_s)
    serve = {"prompt": fixed.prompt_len, "output": fixed.output_len, "rps": rps, "max_num_seqs": rec.max_num_seqs}
    out = {
        "model": t.model, "gpu": t.gpu, "quant": t.quant, "tp": t.tp,
        "workload": t.workload,
        "slo": {"ttft_p90_s": w.ttft_slo_s, "tpot_s": w.tpot_slo_s},
        "total_rps": w.rps,
        "replicas": rec.replicas,
        "curves": f"predicted from {c.source}" if c.predicted else c.source,
        # what one replica is run with (bench/runs.py serve parameters)
        "serve": {**serve, **({"range_ratio": t.range_ratio} if t.range_ratio else {}),
                  **({"prefix": t.prefix} if t.prefix else {}),
                  **({"burstiness": t.burstiness} if t.burstiness != 1.0 else {})},
        "ttft_p50_s": q.ttft_p50_s,
        "ttft_p90_s": q.ttft_p90_s,
        "ttft_margin": rec.ttft_margin,
        "tpot_s": q.busy.tpot_s,
        "busy_batch": q.busy.batch,
    }
    if rec.tpot_margin != 1.0:  # what the recommender sized the replica with
        m = predict(c, w.per_replica(rps), rec.max_num_seqs, cal.overhead_s, rec.tpot_margin)
        out["tpot_margin"] = rec.tpot_margin
        out["with_tpot_margin"] = {"ttft_p90_s": m.ttft_p90_s, "tpot_s": m.busy.tpot_s, "utilization": m.utilization}
    if t.range_ratio:
        # The same replica and load as a fixed-length planner would see them: the means only.
        b = predict(c, fixed.per_replica(rps), rec.max_num_seqs, cal.overhead_s)
        out["lengths"] = {"prompt_mean": w.mean_prompt, "prompt_cv": w.cv("prompt"),
                          "output_mean": w.mean_output, "output_cv": w.cv("output")}
        out["fixed_length_baseline"] = {"ttft_p50_s": b.ttft_p50_s, "ttft_p90_s": b.ttft_p90_s, "tpot_s": b.busy.tpot_s}
    if t.prefix:
        # The same replica and load as a planner without prefix caching sees them (None: it
        # would call the replica overloaded).
        n = predict(c, w.with_prefix(0).per_replica(rps), rec.max_num_seqs, cal.overhead_s)
        out["no_cache_baseline"] = None if n is None else {
            "ttft_p50_s": n.ttft_p50_s, "ttft_p90_s": n.ttft_p90_s, "tpot_s": n.busy.tpot_s}
        # What the planner would have recommended without the cache, for the cost comparison.
        plain = evaluate(c, w.with_prefix(0), cal(t.gpu), cal.overhead_s, cal.tpot(t.gpu))
        out["replicas_without_cache"] = plain.replicas if plain.feasible else None
    if t.burstiness != 1.0:
        # The same replica and load with Poisson arrivals, as a planner ignoring bursts sees it.
        n = predict(c, w.with_burstiness(1.0).per_replica(rps), rec.max_num_seqs, cal.overhead_s)
        out["poisson_baseline"] = {"ttft_p50_s": n.ttft_p50_s, "ttft_p90_s": n.ttft_p90_s, "tpot_s": n.busy.tpot_s}
        plain = evaluate(c, w.with_burstiness(1.0), cal(t.gpu), cal.overhead_s, cal.tpot(t.gpu))
        out["replicas_if_poisson"] = plain.replicas if plain.feasible else None
    if t.prompts != "random":
        out["suite"] = TEXT_SUITE
    if t.engine != "vllm":  # the step 5 files predate engines: no key means vLLM
        out["engine"] = t.engine
        out["calibration"] = "own serve runs" if load_tested else "borrowed from vLLM (no serve runs on this engine)"
    return out


def predictions(targets=TARGETS, results: list[dict] | None = None) -> dict:
    results = load_results() if results is None else results
    cal = engine_calibrations(results)["vllm"][0]
    return {
        "method": "capacity_planner.serve_check: recommender output for one replica at its share of the load",
        "serving_overhead_s": cal.overhead_s,
        "predictions": {t.key: serve_prediction(t, results) for t in targets},
    }


def load_predictions(path: Path = PREDICTIONS) -> dict:
    return json.loads(path.read_text())["predictions"] if path.exists() else {}


def measured_run(results: list[dict], p: dict) -> dict | None:
    """Newest serve run with exactly this model, GPU setup and load."""
    found = None
    for r in results:
        if (
            r["suite"] == suite_of(p) and r.get("model") == p["model"] and r["gpu"] == p["gpu"]
            and r["quant"] == p["quant"] and r.get("tp", 1) == p["tp"] and r["serve"] == p["serve"]
        ):
            found = r
    return found


def _err(pred: float, meas: float) -> str:
    return f"{pred / meas - 1:+.0%}"


def comparison_table(results: list[dict] | None = None, preds: dict | None = None) -> str:
    results = load_results() if results is None else results
    preds = load_predictions() if preds is None else preds
    if not preds:
        return "_No frozen serve predictions yet._"
    rows = [
        "| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) "
        "| TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) "
        "| p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |",
        "|---|---|---|---|---|---:|---:|---|---|---:|---|---|",
    ]
    p50_errs, p90_errs, tpot_errs = [], [], []
    for p in preds.values():
        s = p["serve"]
        gpus = p["gpu"] if p["tp"] == 1 else f"{p['tp']}× {p['gpu']}"
        burst = f", burstiness {s['burstiness']:g}" if s.get("burstiness", 1.0) != 1.0 else ""
        head = (
            f"| {p['model']} | {p['workload']}{burst} ({p['replicas']} replica{'s' if p['replicas'] > 1 else ''}) "
            f"| {gpus} {p['quant']}{' (SGLang)' if p.get('engine') == 'sglang' else ''} | {p['curves']} | {s['rps']:g}, {s['max_num_seqs']} "
        )
        safe = p["ttft_p90_s"] * p["ttft_margin"]
        slo_ttft, slo_tpot = p["slo"]["ttft_p90_s"], p["slo"]["tpot_s"]
        r = measured_run(results, p)
        if r is None:
            rows.append(
                head + f"| {p['ttft_p50_s'] * 1e3:.0f} / – | {p['ttft_p90_s'] * 1e3:.0f} / – "
                f"| {safe * 1e3:.0f} vs {slo_ttft * 1e3:.0f} | – | {p['tpot_s'] * 1e3:.1f} / – ({slo_tpot * 1e3:.0f}) "
                f"| – | not run yet |"
            )
            continue
        res = r["result"]["serve"]["result"]
        m50, m90, mtpot = res["median_ttft_ms"] / 1e3, res["p90_ttft_ms"] / 1e3, res["median_tpot_ms"] / 1e3
        p50_errs.append(abs(p["ttft_p50_s"] / m50 - 1))
        p90_errs.append(abs(p["ttft_p90_s"] / m90 - 1))
        tpot_errs.append(abs(p["tpot_s"] / mtpot - 1))
        met = "yes" if m90 <= slo_ttft and mtpot <= slo_tpot else "**no**"
        rows.append(
            head + f"| {p['ttft_p50_s'] * 1e3:.0f} / {m50 * 1e3:.0f} "
            f"| {p['ttft_p90_s'] * 1e3:.0f} / {m90 * 1e3:.0f} ({_err(p['ttft_p90_s'], m90)}) "
            f"| {safe * 1e3:.0f} vs {slo_ttft * 1e3:.0f} | {'yes' if safe >= m90 else '**no**'} "
            f"| {p['tpot_s'] * 1e3:.1f} / {mtpot * 1e3:.1f} ({slo_tpot * 1e3:.0f}) "
            f"| {met} | [{r['id']}]({r['github_run_url']}) |"
        )
    out = "\n".join(rows)
    if p90_errs:
        med = statistics.median
        out += (
            f"\n\nOver {len(p90_errs)} run{'s' if len(p90_errs) > 1 else ''}, the median |error| is {med(p50_errs):.0%} for p50 TTFT, "
            f"{med(p90_errs):.0%} for p90 TTFT and {med(tpot_errs):.0%} for TPOT."
        )
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="step5")
    ap.add_argument("--write", action="store_true", help="freeze this set's predictions to its file")
    args = ap.parse_args(argv)
    targets, path = SETS[args.set]
    if args.write and path.exists():
        raise SystemExit(f"{path} exists; predictions are frozen once committed")
    data = predictions(targets)
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
    for k, p in data["predictions"].items():
        print(
            f"{k}: {p['replicas']} replicas; one at {p['serve']} -> TTFT p50 {p['ttft_p50_s'] * 1e3:.0f} ms, "
            f"p90 {p['ttft_p90_s'] * 1e3:.0f} ms (x{p['ttft_margin']:.2f}), TPOT {p['tpot_s'] * 1e3:.1f} ms; {p['curves']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())


def outcomes(results: list[dict] | None = None) -> list[dict]:
    """Every frozen load-test prediction that has a run: did the run meet the workload's
    targets, and did p90 x margin cover the measured p90?"""
    results = load_results() if results is None else results
    out = []
    for set_name, (_, path) in SETS.items():
        for key, p in load_predictions(path).items():
            r = measured_run(results, p)
            if r is None:
                continue
            res = r["result"]["serve"]["result"]
            m90, mtpot = res["p90_ttft_ms"] / 1e3, res["median_tpot_ms"] / 1e3
            out.append({
                "set": set_name, "key": key, "run": r["id"], "model": p["model"],
                "engine": p.get("engine", "vllm"),
                "met": m90 <= p["slo"]["ttft_p90_s"] and mtpot <= p["slo"]["tpot_s"],
                "covered": p["ttft_p90_s"] * p["ttft_margin"] >= m90,
            })
    return out


def prefix_table(results: list[dict] | None = None, preds: dict | None = None) -> str:
    """Shared-prefix load tests: what the run saved, the no-cache baseline, the cache hit rate."""
    results = load_results() if results is None else results
    preds = load_predictions(PREFIX_CHECK_PREDICTIONS) if preds is None else preds
    if not preds:
        return "_No frozen prefix predictions yet._"
    rows = [
        "| Workload | Shared prefix / prompt | Replica | Replicas with cache (without) "
        "| p90 TTFT ms: with cache predicted / without cache predicted / measured "
        "| TPOT ms: predicted / measured | Prefix cache hit rate (vLLM log) | Run |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in preds.values():
        s = p["serve"]
        base = p.get("no_cache_baseline")
        nocache = "overloaded" if base is None else f"{base['ttft_p90_s'] * 1e3:.0f}"
        without = p.get("replicas_without_cache") or "none feasible"
        r = measured_run(results, p)
        meas, mtpot, hit, run = "–", "–", "–", "not run yet"
        if r is not None:
            res = r["result"]["serve"]["result"]
            meas, mtpot = f"{res['p90_ttft_ms']:.0f}", f"{res['median_tpot_ms']:.1f}"
            h = r["result"]["serve"].get("log_summary", {}).get("prefix_cache_hit_rate_pct")
            hit = f"{h['last']:.0f}% (max {h['max']:.0f}%)" if h else "not logged"
            run = f"[{r['id']}]({r['github_run_url']})"
        rows.append(
            f"| {p['workload']}{' (lengths ±' + format(s['range_ratio'], 'g') + ')' if s.get('range_ratio') else ''} "
            f"| {s['prefix']} / {s['prompt']} | {p['gpu']} {p['quant']} | {p['replicas']} ({without}) "
            f"| {p['ttft_p90_s'] * 1e3:.0f} / {nocache} / {meas} | {p['tpot_s'] * 1e3:.1f} / {mtpot} | {hit} | {run} |"
        )
    return "\n".join(rows)


def burst_refit_table(results: list[dict] | None = None) -> str:
    """Runs 101-103 under the corrected burst model (fitted after seeing them): not a test."""
    from .recommend import predict as _predict

    results = load_results() if results is None else results
    preds = load_predictions(BURST_CHECK_PREDICTIONS)
    cal = engine_calibrations(results)["vllm"][0]
    rows = ["| Run | p90 TTFT ms: frozen / corrected model / measured | p50 TTFT ms: frozen / corrected / measured |",
            "|---|---|---|"]
    for t in BURST_CHECK:
        p = preds.get(t.key)
        r = measured_run(results, p) if p else None
        if r is None:
            continue
        s = p["serve"]
        c = {c.key: c for c in candidate_configs(t.model, results) if c.engine == t.engine}[(t.gpu, t.quant, t.tp)]
        w = Workload(s["prompt"], s["output"], s["rps"], 1e9, 1e9).with_burstiness(s["burstiness"])
        q = _predict(c, w, s["max_num_seqs"], cal.overhead_s)
        res = r["result"]["serve"]["result"]
        rows.append(
            f"| {r['id']} | {p['ttft_p90_s'] * 1e3:.0f} / {q.ttft_p90_s * 1e3:.0f} / {res['p90_ttft_ms']:.0f} "
            f"| {p['ttft_p50_s'] * 1e3:.0f} / {q.ttft_p50_s * 1e3:.0f} / {res['median_ttft_ms']:.0f} |"
        )
    return "\n".join(rows)


def burst_table(results: list[dict] | None = None, preds: dict | None = None) -> str:
    """Bursty-arrival load tests: the burst-aware prediction, the Poisson one, measured."""
    results = load_results() if results is None else results
    preds = load_predictions(BURST_CHECK_PREDICTIONS) if preds is None else preds
    if not preds:
        return "_No frozen burst predictions yet._"
    rows = [
        "| Workload | Burstiness (gaps' CV²) | Replica | Replicas (if Poisson) "
        "| p50 TTFT ms: bursty predicted / Poisson predicted / measured "
        "| p90 TTFT ms: bursty predicted / Poisson predicted / measured | Run |",
        "|---|---|---|---|---|---|---|",
    ]
    for p in preds.values():
        s, b = p["serve"], p["poisson_baseline"]
        r = measured_run(results, p)
        m50 = m90 = "–"
        run = "not run yet"
        if r is not None:
            res = r["result"]["serve"]["result"]
            m50, m90 = f"{res['median_ttft_ms']:.0f}", f"{res['p90_ttft_ms']:.0f}"
            run = f"[{r['id']}]({r['github_run_url']})"
        rows.append(
            f"| {p['workload']} | {s['burstiness']:g} ({1 / s['burstiness']:g}) | {p['gpu']} {p['quant']} "
            f"| {p['replicas']} ({p.get('replicas_if_poisson') or 'none feasible'}) "
            f"| {p['ttft_p50_s'] * 1e3:.0f} / {b['ttft_p50_s'] * 1e3:.0f} / {m50} "
            f"| {p['ttft_p90_s'] * 1e3:.0f} / {b['ttft_p90_s'] * 1e3:.0f} / {m90} | {run} |"
        )
    return "\n".join(rows)


def mixed_table(results: list[dict] | None = None, preds: dict | None = None) -> str:
    """Mixed-length load tests: spread-aware prediction, fixed-length baseline, measured."""
    results = load_results() if results is None else results
    preds = load_predictions(MIXED_CHECK_PREDICTIONS) if preds is None else preds
    if not preds:
        return "_No frozen predictions yet._"
    rows = [
        "| Workload | Replica | Lengths sent: prompt mean (CV) / output mean (CV) | Load (req/s, max_num_seqs) "
        "| TTFT ms p50: spread-aware / fixed-length / measured | TTFT ms p90: spread-aware / fixed-length / measured "
        "| TPOT ms: spread-aware / fixed-length / measured | Targets met | Run |",
        "|---|---|---|---|---:|---:|---:|---|---|",
    ]
    ms = lambda x: f"{x * 1e3:.0f}"  # noqa: E731
    for p in preds.values():
        s, b = p["serve"], p["fixed_length_baseline"]
        engine = " (SGLang)" if p.get("engine") == "sglang" else ""
        head = f"| {p['workload']} ±{s['range_ratio']:.0%} | {p['gpu']} {p['quant']}{engine} "
        r = measured_run(results, p)
        if r is None:
            ln = p["lengths"]
            rows.append(
                head + f"| planned {ln['prompt_mean']:.0f} ({ln['prompt_cv']:.2f}) / {ln['output_mean']:.0f} "
                f"({ln['output_cv']:.2f}) | {s['rps']:g}, {s['max_num_seqs']} "
                f"| {ms(p['ttft_p50_s'])} / {ms(b['ttft_p50_s'])} / – | {ms(p['ttft_p90_s'])} / {ms(b['ttft_p90_s'])} / – "
                f"| {p['tpot_s'] * 1e3:.1f} / {b['tpot_s'] * 1e3:.1f} / – | – | not run yet |"
            )
            continue
        res = r["result"]["serve"]["result"]
        sent = res.get("length_stats") or {}
        if sent:
            sent_txt = " / ".join(f"{sent[k]['mean']:.0f} ({sent[k]['cv']:.2f})" for k in ("prompt", "output"))
        else:  # runs before --save-detailed: means from the totals, no spread
            n = res["completed"]
            sent_txt = f"{res['total_input_tokens'] / n:.0f} (–) / {res['total_output_tokens'] / n:.0f} (–)"
        m50, m90, mtpot = res["median_ttft_ms"] / 1e3, res["p90_ttft_ms"] / 1e3, res["median_tpot_ms"] / 1e3
        met = "yes" if m90 <= p["slo"]["ttft_p90_s"] and mtpot <= p["slo"]["tpot_s"] else "**no**"
        rows.append(
            head + f"| {sent_txt} | {s['rps']:g}, {s['max_num_seqs']} "
            f"| {ms(p['ttft_p50_s'])} / {ms(b['ttft_p50_s'])} / {ms(m50)} "
            f"| {ms(p['ttft_p90_s'])} / {ms(b['ttft_p90_s'])} / {ms(m90)} "
            f"| {p['tpot_s'] * 1e3:.1f} / {b['tpot_s'] * 1e3:.1f} / {mtpot * 1e3:.1f} | {met} "
            f"| [{r['id']}]({r['github_run_url']}) |"
        )
    return "\n".join(rows)
