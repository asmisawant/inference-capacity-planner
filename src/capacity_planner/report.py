"""Generate the tables in README.md and docs/benchmarks.md from code and results/.

    python -m capacity_planner.report                 # print every section
    python -m capacity_planner.report --update-readme # rewrite the generated sections of both
                                                      # files and the packaged results snapshot

A test fails if either file drifts from this output, so every number in those sections
comes from code or a committed result in this repo.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
from pathlib import Path

from . import roofline as rf
from . import calibration, engines, recommend, serve_check, transfer, validation
from .gpus import GPUS
from .models import load_model

# Example workload for the README table. Change it here, not in the README.
PROMPT_LEN = 1024
OUTPUT_LEN = 256
REPORT_QUANTS = ("bf16", "fp8", "awq-int4")


def gpu_table() -> str:
    rows = [
        "| GPU | Memory (GiB) | Bandwidth (GB/s) | BF16 dense TFLOPS | FP8 dense TFLOPS | Ridge point (FLOP/byte, BF16) | Modal $/hr |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in GPUS.values():
        fp8 = "–" if g.fp8_tflops is None else f"{g.fp8_tflops:g}"
        rows.append(
            f"| {g.name} | {g.memory_gib:g} | {g.mem_bw_gbs:g} | {g.bf16_tflops:g} | {fp8} "
            f"| {g.ridge_point('bf16'):.0f} | {g.price_per_hour:.2f} |"
        )
    return "\n".join(rows)


def model_table() -> str:
    m = load_model()
    return "\n".join(
        [
            "| Quantity | Value |",
            "|---|---:|",
            f"| Total parameters | {m.total_params:,} |",
            f"| Non-embedding parameters | {m.non_embedding_params:,} |",
            f"| KV cache per token (BF16) | {m.kv_bytes_per_token('bf16'):,.0f} bytes |",
            *(
                f"| Weights, {q} | {rf.weight_bytes(m, rf.QUANTIZATIONS[q]) / 2**30:.2f} GiB |"
                for q in REPORT_QUANTS
            ),
        ]
    )


def roofline_table() -> str:
    m = load_model()
    ctx = PROMPT_LEN + OUTPUT_LEN
    rows = [
        "| GPU | Quant | Compute dtype | KV capacity (tokens) | Max concurrent seqs | TTFT (ms) | TPOT @ batch 1 (ms) | Decode tok/s @ max seqs | Decode-only $/1M output tokens |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in GPUS.values():
        for qname in REPORT_QUANTS:
            q = rf.QUANTIZATIONS[qname]
            cap = rf.kv_cache_capacity_tokens(g, m, q)
            seqs = rf.max_concurrent_sequences(cap, ctx)
            dtype = rf.effective_compute_dtype(g, q)
            if seqs == 0:
                rows.append(f"| {g.name} | {qname} | {dtype} | {cap:,} | 0 | – | – | – | – |")
                continue
            ttft = rf.ttft_s(g, m, q, PROMPT_LEN) * 1e3
            tpot1 = rf.decode_step(g, m, q, 1, ctx).time_s * 1e3
            step = rf.decode_step(g, m, q, seqs, ctx)
            tps = rf.decode_throughput_tokens_per_s(step, seqs)
            cost = rf.cost_per_million_tokens(g.price_per_hour, tps)
            rows.append(
                f"| {g.name} | {qname} | {dtype} | {cap:,} | {seqs} | {ttft:.1f} | {tpot1:.2f} "
                f"| {tps:,.0f} | {cost:.3f} |"
            )
    return "\n".join(rows)


QUICKSTART = ["--prompt", "1024", "--output", "256", "--rps", "5", "--ttft-ms", "500", "--tpot-ms", "50"]


def quickstart() -> str:
    """The CLI's real output for the README's example command."""
    from .cli import main as cli_main

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cli_main(["recommend", "--model", "Qwen/Qwen2.5-7B-Instruct", *QUICKSTART, "--top", "3"])
    cmd = "capacity-planner recommend --model Qwen/Qwen2.5-7B-Instruct \\\n    " + " ".join(QUICKSTART)
    return f"```console\n$ {cmd}\n{buf.getvalue().rstrip()}\n```"


def accuracy_summary() -> str:
    """Headline accuracy, from the frozen predictions and the runs that tested them."""
    parts = []
    t = transfer.error_stats()
    if t:
        parts.append(
            f"- **Models it was never tuned on** (Granite-8B, Qwen-32B, including 2-GPU setups): over "
            f"{t['runs']} benchmark runs and {t['points']} measured points, the median error of the "
            f"predicted time to first token is {t['ttft']:.0%} and of the decode step {t['step']:.0%}. "
            f"The roofline alone, with GPU efficiencies from microbenchmarks, is off by {t['ttft_roof']:.0%} "
            f"and {t['step_roof']:.0%}."
        )
    o = serve_check.outcomes()
    if o:
        met = [x for x in o if x["met"]]
        covered = [x for x in o if x["covered"]]
        missed = ", ".join(x["run"].split("-")[0] for x in o if not x["met"])
        parts.append(
            f"- **Recommendations under real load**: {len(o)} recommended setups were load-tested with "
            f"`vllm serve` or SGLang's server after their predictions were committed. {len(met)} met their "
            f"p90 TTFT and TPOT targets"
            + (f"; the misses (runs {missed}) led to fixes in the planner, described in the benchmark log." if missed else ".")
            + f" The predicted p90 TTFT, with its safety margin, was at or above the measured one in "
            f"{len(covered)} of {len(o)}."
        )
    return "\n".join(parts) or "_No checks run yet._"


SECTIONS = {
    "quickstart": quickstart,
    "accuracy_summary": accuracy_summary,
    "gpu_table": gpu_table,
    "model_table": model_table,
    "roofline_table": roofline_table,
    "measured_gpu": lambda: validation.gpu_measured_table(validation.load_results()),
    "measured_vllm_memory": lambda: validation.vllm_memory_table(validation.load_results()),
    "measured_ttft": lambda: validation.ttft_table(validation.load_results()),
    "measured_decode": lambda: validation.decode_table(validation.load_results()),
    "bench_spend": validation.spend_summary,
    "calibration_efficiency": lambda: calibration.efficiency_table(),
    "calibration_fits": lambda: calibration.fit_table(),
    "recommend_examples": lambda: recommend.examples_markdown(),
    "serve_validation": lambda: validation.serve_table(validation.load_results()),
    "ttft_margins": lambda: validation.margin_table(validation.load_results()),
    "serve_holdout": lambda: validation.holdout_table(validation.load_results()),
    "transfer_check": lambda: transfer.comparison_table(),
    "transfer_check_moe": lambda: transfer.comparison_table(preds=transfer.load_predictions(transfer.MOE_PREDICTIONS)),
    "transfer_check_moe_text": lambda: transfer.comparison_table(preds=transfer.load_predictions(transfer.MOE_TEXT_PREDICTIONS)),
    "recommend_other_models": lambda: recommend.other_models_markdown(),
    "serve_check": lambda: serve_check.comparison_table(),
    "engine_comparison": lambda: engines.comparison_table(),
    "serve_sglang_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.SGLANG_CHECK_PREDICTIONS)
    ),
    "calibration_fits_sglang": lambda: calibration.fit_table(engine="sglang"),
    "sglang_calibration": lambda: engines.sglang_calibration_summary(),
    "serve_mixed_check": lambda: serve_check.mixed_table(),
    "serve_moe_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.MOE_CHECK_PREDICTIONS)
    ),
    "serve_moe_tp2_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.MOE_TP2_PREDICTIONS)
    ),
    "serve_moe_offline_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.MOE_OFFLINE_PREDICTIONS)
    ),
    "serve_prefix_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.PREFIX_CHECK_PREDICTIONS)
    ),
    "serve_prefix_savings": lambda: serve_check.prefix_table(),
    "serve_prefix_holdout": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.PREFIX_HOLDOUT_PREDICTIONS)
    ),
    "serve_burst_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.BURST_CHECK_PREDICTIONS)
    ),
    "serve_burst_vs_poisson": lambda: serve_check.burst_table(),
    "serve_burst_refit": lambda: serve_check.burst_refit_table(),
    "serve_burst_holdout": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.BURST_HOLDOUT_PREDICTIONS)
    ),
    "serve_mixed_holdout": lambda: serve_check.mixed_table(
        preds=serve_check.load_predictions(serve_check.MIXED_HOLDOUT_PREDICTIONS)
    ),
    "serve_margin_check": lambda: serve_check.comparison_table(
        preds=serve_check.load_predictions(serve_check.MARGIN_CHECK_PREDICTIONS)
    ),
}


ROOT = Path(__file__).resolve().parents[2]
README_KEYS = ("quickstart", "accuracy_summary")
DOCS = {
    "README.md": README_KEYS,
    "docs/benchmarks.md": tuple(k for k in SECTIONS if k not in README_KEYS),
}


def render(text: str, keys) -> str:
    for key in keys:
        fn = SECTIONS[key]
        pattern = re.compile(
            rf"(<!-- BEGIN GENERATED: {key} -->).*?(<!-- END GENERATED: {key} -->)", re.S
        )
        if not pattern.search(text):
            raise ValueError(f"missing the generated section {key!r}")
        text = pattern.sub(lambda mt: f"{mt.group(1)}\n{fn()}\n{mt.group(2)}", text)
    return text



def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update-readme", action="store_true", help="rewrite README.md and docs/benchmarks.md")
    args = parser.parse_args(argv)
    if args.update_readme:
        for name, keys in DOCS.items():
            path = ROOT / name
            path.write_text(render(path.read_text(), keys))
            print(f"updated {name}")
        if validation.write_snapshot():
            print(f"updated capacity_planner/data/{validation.SNAPSHOT}")
    else:
        for key, fn in SECTIONS.items():
            print(f"## {key}\n\n{fn()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
