"""capacity-planner: pick a GPU and serving config for an LLM, its latency targets and traffic.

    capacity-planner recommend --model Qwen/Qwen2.5-7B-Instruct --prompt 1024 --output 256 \\
        --rps 5 --ttft-ms 500 --tpot-ms 50
    capacity-planner models     # models with benchmark runs (any Hugging Face repo id also works)
    capacity-planner gpus       # GPUs, specs and prices
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .gpus import GPUS
from .models import DEFAULT_MODEL, HubError, UnsupportedModel, is_benchmarked, load_model, registry, resolve_model
from .recommend import (
    ENGINE_LABELS,
    QUANT_PREFERENCE,
    Recommendation,
    Workload,
    describe,
    engine_args,
    recommend,
    table,
)


def _gpu_label(r: Recommendation) -> str:
    return r.gpu if r.gpus_per_replica == 1 else f"{r.gpus_per_replica}x {r.gpu}"


def as_dict(r: Recommendation, w: Workload) -> dict:
    """One recommendation as plain JSON-able values."""
    out = {
        "feasible": r.feasible,
        "engine": r.engine,
        "gpu": r.gpu,
        "gpus_per_replica": r.gpus_per_replica,
        "quant": r.quant,
        "kv_cache_tokens": r.kv_cache_tokens,
        "source_run": r.run_id,
        "predicted": r.predicted,  # curves transferred from Qwen2.5-7B, not measured for this model
        "load_tested": r.load_tested,  # the engine has its own serve runs (overhead and margins)
    }
    if not r.feasible:
        return {**out, "reason": r.reason}
    q = r.queue
    return {
        **out,
        "replicas": r.replicas,
        "max_num_seqs": r.max_num_seqs,
        "busy_slots": q.busy.batch,
        "cost_per_hour_usd": round(r.cost_per_hour, 4),
        "cost_per_million_tokens_usd": round(r.cost_per_million_tokens(w), 4),
        "cost_per_million_output_tokens_usd": round(r.cost_per_million_tokens(w, output_only=True), 4),
        "ttft_p50_ms": round(q.ttft_p50_s * 1e3, 1),
        "ttft_p90_ms": round(q.ttft_p90_s * 1e3, 1),
        "ttft_margin": round(r.ttft_margin, 3),
        "tpot_ms": round(q.busy.tpot_s * 1e3, 2),
        "launch": engine_args(r),
    }


def cmd_recommend(a: argparse.Namespace) -> int:
    w = Workload(a.prompt, a.output, a.rps, a.ttft_ms / 1e3, a.tpot_ms / 1e3)
    entry = resolve_model(a.model)
    load_model(entry.name)  # fail early on an unknown, gated or unsupported model
    recs = recommend(
        w, set(a.quant) if a.quant else None, model=entry.name, engines=set(a.engine) if a.engine else None
    )
    if a.gpu:
        recs = [r for r in recs if r.gpu in a.gpu]
    if a.json:
        json.dump(
            {
                "model": entry.name,
                "benchmarked": is_benchmarked(entry.name),
                "workload": {
                    "prompt_tokens": w.prompt_len, "output_tokens": w.output_len, "requests_per_s": w.rps,
                    "ttft_p90_target_ms": a.ttft_ms, "tpot_target_ms": a.tpot_ms,
                },
                "recommendations": [as_dict(r, w) for r in recs],
            },
            sys.stdout,
            indent=2,
        )
        print()
        return 0
    print(f"{entry.name}: {describe(w)}\n")
    if not is_benchmarked(entry.name):
        print(
            "Not benchmarked here: every row is predicted from this model's config with corrections "
            "learned on Qwen2.5-7B. The README shows how close such predictions came on models we then ran.\n"
        )
    print(table(w, recs, a.top))
    best = next((r for r in recs if r.feasible), None)
    if best is None:
        print("\nNo configuration meets these targets.")
        return 1
    print(
        f"\nRecommended{' (predicted)' if best.predicted else ''}: {best.replicas} x {_gpu_label(best)}, "
        f"{ENGINE_LABELS[best.engine]}, quant={best.quant}, {engine_args(best)}; "
        f"KV cache {best.kv_cache_tokens:,} tokens/replica; ${best.cost_per_hour:.2f}/hr, "
        f"${best.cost_per_million_tokens(w):.3f} per 1M tokens"
    )
    return 0


def cmd_models(a: argparse.Namespace) -> int:
    print("Benchmarked models (curves measured on GPUs):\n")
    for e in registry().values():
        m = load_model(e.name)
        awq = f", AWQ: {e.awq_repo}" if e.awq_repo else ""
        print(f"  {e.name:<26} {e.repo}  ({m.total_params / 1e9:.2f}B params{awq})")
    print(
        "\nAny other Hugging Face repo id works too (e.g. meta-llama/Llama-3.1-8B-Instruct): its "
        "config.json is fetched, and the plan is predicted from it. Gated repos need HF_TOKEN. "
        "Dense decoder-only models only; mixture-of-experts and multimodal configs are refused."
    )
    return 0


def cmd_gpus(a: argparse.Namespace) -> int:
    print(f"{'GPU':<10} {'Memory':>8} {'BW GB/s':>8} {'BF16 TFLOPS':>12} {'FP8 TFLOPS':>11} {'$/hr':>6}  NVLink")
    for g in GPUS.values():
        fp8 = f"{g.fp8_tflops:g}" if g.fp8_tflops else "-"
        nv = f"{g.nvlink_gbs:g} GB/s" if g.nvlink_gbs else "-"
        print(
            f"{g.name:<10} {g.memory_gib:>6g}GB {g.mem_bw_gbs:>8g} {g.bf16_tflops:>12g} {fp8:>11} "
            f"{g.price_per_hour:>6.2f}  {nv}"
        )
    print("\nPrices: Modal on-demand. Throughput: dense datasheet peaks; the planner corrects them with measurements.")
    return 0


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="capacity-planner", description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recommend", help="cheapest GPU + serving config that meets the targets")
    r.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo id or a benchmarked model's name")
    r.add_argument("--prompt", type=int, required=True, help="prompt tokens per request")
    r.add_argument("--output", type=int, required=True, help="output tokens per request")
    r.add_argument("--rps", type=float, required=True, help="requests per second, all replicas together")
    r.add_argument("--ttft-ms", type=float, required=True, help="p90 time-to-first-token target")
    r.add_argument("--tpot-ms", type=float, required=True, help="time-per-output-token target")
    r.add_argument("--quant", action="append", choices=sorted(QUANT_PREFERENCE), help="allow only these")
    r.add_argument("--engine", action="append", choices=sorted(ENGINE_LABELS), help="allow only these")
    r.add_argument("--gpu", action="append", choices=list(GPUS), help="allow only these")
    r.add_argument("--top", type=int, default=5, help="rows to show")
    r.add_argument("--json", action="store_true", help="machine-readable output")
    r.set_defaults(fn=cmd_recommend)
    sub.add_parser("models", help="models with benchmark runs").set_defaults(fn=cmd_models)
    sub.add_parser("gpus", help="GPUs, specs and prices").set_defaults(fn=cmd_gpus)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        return a.fn(a)
    except BrokenPipeError:  # e.g. piped into `head`
        sys.stdout = open(os.devnull, "w")
        return 0
    except (KeyError, PermissionError, UnsupportedModel, HubError) as e:
        msg = e.args[0] if e.args else str(e)
        print(f"capacity-planner: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
