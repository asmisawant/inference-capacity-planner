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
from .models import (
    DEFAULT_MODEL,
    HubError,
    UnsupportedModel,
    architecture_note,
    is_benchmarked,
    load_model,
    registry,
    resolve_model,
)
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
        "extrapolated": r.extrapolated,  # some requests longer than the benchmarked 4,096-token context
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
        "tpot_margin": round(r.tpot_margin, 3),  # tpot_ms already includes it
        "tpot_ms": round(q.busy.tpot_s * 1e3, 2),
        "launch": engine_args(r),
    }


PROMPT_KEYS = ("prompt", "prompt_tokens", "input", "input_tokens", "prompt_len")
OUTPUT_KEYS = ("output", "output_tokens", "completion_tokens", "output_len")


def read_length_pairs(path: str) -> list[tuple[int, int]]:
    """(prompt, output) token counts from a CSV with a header, or JSON lines. Columns or keys:
    prompt (or prompt_tokens, input_tokens, ...) and output (or output_tokens,
    completion_tokens, ...), in any case."""
    import csv

    def pick(i: int, row: dict, keys: tuple[str, ...]) -> int:
        for k in keys:
            if k in row and str(row[k]).strip() != "":
                try:
                    n = int(float(row[k]))
                except (TypeError, ValueError, OverflowError):
                    n = 0
                if n < 1:
                    raise ValueError(f"{path}: row {i}: {k} must be a positive number of tokens, not {row[k]!r}")
                return n
        raise ValueError(f"{path}: row {i} has none of {', '.join(keys)}")

    with open(path, encoding="utf-8-sig") as fh:  # -sig: spreadsheets export CSV with a BOM
        text = fh.read()
    try:
        if text.lstrip().startswith("["):
            rows = json.loads(text)
        elif text.lstrip().startswith("{"):
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            rows = list(csv.DictReader(text.splitlines()))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: not valid JSON lines ({e})") from None
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path}: every row must be an object with prompt and output token counts")
    rows = [{str(k).strip().lower(): v for k, v in r.items()} for r in rows]
    pairs = [(pick(i, r, PROMPT_KEYS), pick(i, r, OUTPUT_KEYS)) for i, r in enumerate(rows, 1)]
    if not pairs:
        raise ValueError(f"{path}: no rows")
    return pairs


def workload(a: argparse.Namespace) -> Workload:
    slo = dict(rps=a.rps, ttft_slo_s=a.ttft_ms / 1e3, tpot_slo_s=a.tpot_ms / 1e3)
    cv = a.prompt_cv or a.output_cv
    if a.lengths and (a.prompt is not None or a.output is not None or cv):
        raise ValueError("--lengths replaces --prompt, --output, --prompt-cv and --output-cv: give one or the other")
    if a.range_ratio and cv:
        raise ValueError("--range-ratio and --prompt-cv/--output-cv are two ways to spread lengths: give one")
    if a.lengths:
        w = Workload.from_pairs(read_length_pairs(a.lengths), **slo)
    elif a.prompt is None or a.output is None:
        raise ValueError("give --prompt and --output (means, with an optional spread), or --lengths FILE")
    elif a.range_ratio:
        w = Workload.uniform(a.prompt, a.output, a.range_ratio, **slo, prefix=a.prefix_len)
        return w.with_burstiness(a.burstiness) if a.burstiness != 1.0 else w
    elif cv:
        w = Workload.lognormal(a.prompt, a.prompt_cv, a.output, a.output_cv, **slo)
    else:
        w = Workload(a.prompt, a.output, **slo)
    w = w.with_prefix(a.prefix_len) if a.prefix_len else w
    return w.with_burstiness(a.burstiness) if a.burstiness != 1.0 else w


def cmd_recommend(a: argparse.Namespace) -> int:
    w = workload(a)
    entry = resolve_model(a.model)
    load_model(entry.name)  # fail early on an unknown, gated or unsupported model
    recs = recommend(
        w, set(a.quant) if a.quant else None, model=entry.name, engines=set(a.engine) if a.engine else None
    )
    if a.gpu:
        recs = [r for r in recs if r.gpu in a.gpu]
    note = architecture_note(entry.name)
    if a.json:
        json.dump(
            {
                "model": entry.name,
                "benchmarked": is_benchmarked(entry.name),
                "note": note,
                "workload": {
                    "prompt_tokens_mean": round(w.mean_prompt, 1), "output_tokens_mean": round(w.mean_output, 1),
                    "prompt_tokens_cv": round(w.cv("prompt"), 3), "output_tokens_cv": round(w.cv("output"), 3),
                    "shared_prefix_tokens": w.prefix_len, "burstiness": w.burstiness,
                    "requests_per_s": w.rps, "ttft_p90_target_ms": a.ttft_ms, "tpot_target_ms": a.tpot_ms,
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
    if note:
        print(f"Warning: {note}\n")
    if not recs:
        print(
            "No setup to plan with: with these filters, the model's weights fit no benchmarked GPU and "
            "quantization on 1 GPU per replica (or 2, for dense models), or the engine isn't planned for "
            "this model (mixture-of-experts models are vLLM-only)."
        )
        return 1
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
        "Dense and mixture-of-experts decoder-only models; multimodal and other architectures the "
        "formulas don't cover are refused."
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


def _positive_int(text: str) -> int:
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="capacity-planner", description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    from . import __version__

    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recommend", help="cheapest GPU + serving config that meets the targets")
    r.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo id or a benchmarked model's name (default: %(default)s)")
    r.add_argument("--prompt", type=int, help="prompt tokens per request (the mean, with a spread below)")
    r.add_argument("--output", type=int, help="output tokens per request (the mean, with a spread below)")
    spread = r.add_mutually_exclusive_group()
    spread.add_argument("--lengths", metavar="FILE",
                        help="observed (prompt, output) token counts, CSV with a header or JSON lines; "
                        "replaces --prompt/--output")
    spread.add_argument("--range-ratio", type=float, default=0.0, metavar="R",
                        help="lengths uniform in [L(1-R), L(1+R)], like vllm bench serve's random dataset")
    r.add_argument("--prompt-cv", type=float, default=0.0, metavar="CV",
                   help="log-normal prompt lengths with this coefficient of variation (std / mean)")
    r.add_argument("--output-cv", type=float, default=0.0, metavar="CV",
                   help="log-normal output lengths with this coefficient of variation")
    r.add_argument("--prefix-len", type=int, default=0, metavar="N",
                   help="the first N prompt tokens are the same in every request (a shared system prompt), "
                   "served with prefix caching on")
    r.add_argument("--burstiness", type=float, default=1.0, metavar="B",
                   help="requests arrive in clumps: gamma-distributed gaps with shape B (1: random/Poisson, "
                   "0.25: gaps with 4x a Poisson stream's variance), as vllm bench serve's --burstiness")
    r.add_argument("--rps", type=float, required=True,
                   help="requests per second, all replicas together (plan for your peak rate)")
    r.add_argument("--ttft-ms", type=float, required=True, help="p90 time-to-first-token target")
    r.add_argument("--tpot-ms", type=float, required=True, help="time-per-output-token target (a typical request's)")
    r.add_argument("--quant", action="append", choices=sorted(QUANT_PREFERENCE), help="allow only these")
    r.add_argument("--engine", action="append", choices=sorted(ENGINE_LABELS), help="allow only these")
    r.add_argument("--gpu", action="append", choices=list(GPUS), help="allow only these")
    r.add_argument("--top", type=_positive_int, default=5, help="rows to show (default: %(default)s)")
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
    except OSError as e:
        what = f"{e.filename}: {e.strerror}" if e.filename and e.strerror else (e.strerror or e)
        print(f"capacity-planner: {what}", file=sys.stderr)
        return 2
    except (KeyError, UnsupportedModel, HubError, ValueError) as e:
        msg = e.args[0] if e.args else str(e)
        print(f"capacity-planner: {msg}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
