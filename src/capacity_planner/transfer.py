"""Predict vLLM behaviour for a model (or GPU count) that was never benchmarked.

Everything learned from the Qwen2.5-7B runs is a per-(GPU, quant) correction to the
roofline; the roofline itself already knows the new model's shape and the tensor-parallel
split. So for a new model M on the same GPU and quant, from that Qwen-7B vllm run:

    TTFT(p)         = c0 + c1 * roofline_ttft_M(p)          (c0, c1: Qwen-7B TTFT fit)
    decode step(B)  = a * roofline_step_M(B, ctx) + b * B   (a, b: Qwen-7B decode fit)
    KV cache bytes  = memory.total * 0.92 - weights_M / tp - overhead
                      (overhead: Qwen-7B's derived non-KV memory, which absorbs its small
                       weight-size difference to the roofline)

Rooflines use the GPU efficiencies from the micro suite. The baseline next to it is that
efficiency-corrected roofline alone, to show what the transferred fit adds.

`python -m capacity_planner.transfer --write PATH` freezes the predictions for TARGETS.
That file is committed before the runs, and the comparison table reads it, never this
code, so later changes here can't move the goalposts.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from . import roofline as rf
from .calibration import Fit, fits, gpu_efficiency, sglang_graph_max_bs
from .gpus import GPUS, GPUSpec
from .models import DEFAULT_MODEL, ModelSpec, load_model, resolve_model
from .validation import latest, load_results

# Mirror bench/vllm_bench.py (tests check they agree).
TTFT_PROMPT_LENS = (128, 512, 1024, 2048, 4000)
DECODE_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
DECODE_SEQ_TOKENS = 512 + 192  # prompt + long output: the bench skips batches whose KV doesn't fit
DECODE_CONTEXT_LEN = 512 + (64 + 192) // 2
MAX_NUM_SEQS = 256

PREDICTIONS = Path(__file__).resolve().parents[2] / "predictions" / "transfer.json"


@dataclass(frozen=True)
class Target:
    model: str
    gpu: str
    quant: str
    tp: int = 1
    engine: str = "vllm"

    @property
    def key(self) -> str:
        base = f"{self.model}|{self.gpu}|{self.quant}|tp{self.tp}"
        return base if self.engine == "vllm" else f"{base}|{self.engine}"


# Unmeasured setups to predict and then run: a dense 8B model with a different shape
# (more layers, 2x KV heads per layer, small vocab), and a 32B model that needs FP8, AWQ
# or two GPUs. Only (GPU, quant) pairs with a Qwen-7B fit can be transferred.
TARGETS = (
    Target("Granite-3.1-8B-Instruct", "L4", "bf16"),
    Target("Granite-3.1-8B-Instruct", "L4", "fp8"),
    Target("Granite-3.1-8B-Instruct", "A100-40GB", "bf16"),
    Target("Granite-3.1-8B-Instruct", "H100", "bf16"),
    Target("Granite-3.1-8B-Instruct", "H100", "fp8"),
    Target("Qwen2.5-32B-Instruct", "H100", "fp8"),
    Target("Qwen2.5-32B-Instruct", "A100-80GB", "awq-int4"),
    Target("Qwen2.5-32B-Instruct", "H100", "bf16", tp=2),
    Target("Qwen2.5-32B-Instruct", "A100-80GB", "bf16", tp=2),
)


# Mixture-of-experts correction (step 9), fitted on the English-text ("vllm-text") runs of MoE
# models. The dense Qwen-7B corrections fit MoE poorly: decode had a fixed cost the dense fit
# lacks, and prefill above 512 tokens jumped by a step dense models don't show. A guess at
# why, not checked: 512 tokens is vLLM's largest CUDA-graph capture size, and an MoE layer
# launches more kernels, so running uncaptured costs it more. Forms, shared by every GPU:
#     TTFT(p)        = roofline memory + c1 * roofline compute + c0 + step * [p > 512]
#     decode step(B) = roofline(B) + c      (experts read under uniform routing)
MOE_GRAPH_TOKENS = 512
MOE_SUITE = "vllm-text"


@dataclass(frozen=True)
class MoEFit:
    ttft_c0_s: float
    ttft_c1: float
    ttft_step_s: float
    decode_c_s: float
    runs: tuple[str, ...]
    # The worst under-prediction when each run is predicted by a fit of the others
    # (leave-one-out), max(measured / predicted), >= 1; 1.0 until 3 runs. Step 9 planned MoE
    # with these as extra safety factors; step 10's load tests showed the per-GPU serve
    # margins cover MoE plans, so they are reported, not applied.
    ttft_margin: float = 1.0
    decode_margin: float = 1.0

    def ttft(self, pf, prompt_len: int) -> float:
        jump = self.ttft_step_s if prompt_len > MOE_GRAPH_TOKENS else 0.0
        return pf.memory_s + self.ttft_c1 * pf.compute_s + self.ttft_c0_s + jump

    def decode(self, roof_s: float) -> float:
        return roof_s + self.decode_c_s


def _moe_points(results: list[dict]):
    eff = gpu_efficiency(results)
    for r in results:
        if r["suite"] != MOE_SUITE or r.get("tp", 1) != 1 or r["gpu"] not in eff:
            continue
        m = load_model(r["model"])
        if not m.is_moe:
            continue
        g, q, e, v = GPUS[r["gpu"]], rf.QUANTIZATIONS[r["quant"]], eff[r["gpu"]], r["result"][r["suite"]]
        tt = [(t["prompt_len"], t["ttft_s_median"], rf.prefill(g, m, q, t["prompt_len"], 1, eff=e)) for t in v["ttft"]]
        dec = [
            (d["batch"], d["decode_step_s"], rf.decode_step(g, m, q, d["batch"], d["decode_context_len"], eff=e))
            for d in v["decode"] if "decode_step_s" in d
        ]
        yield r, tt, dec


def moe_fit(results: list[dict] | None = None) -> MoEFit | None:
    results = load_results() if results is None else results
    points = list(_moe_points(results))
    fit = _moe_fit_points(points)
    if fit is None or len(points) < 3:
        return fit
    worst = {"ttft": 1.0, "decode": 1.0}
    for i, (r, tt, dec) in enumerate(points):
        f = _moe_fit_points(points[:i] + points[i + 1:])
        worst["ttft"] = max([worst["ttft"]] + [meas / f.ttft(pf, p) for p, meas, pf in tt])
        worst["decode"] = max([worst["decode"]] + [meas / f.decode(d.time_s) for b, meas, d in dec])
    return replace(fit, ttft_margin=worst["ttft"], decode_margin=worst["decode"])


def _moe_fit_points(points) -> MoEFit | None:
    """Least squares over every English-text MoE run: TTFT minus roofline memory time against
    (1, roofline compute, [p > 512]); the decode constant is the median gap at batch <= 4,
    where routing touches the fewest experts and the uniform-routing roofline is tightest."""
    X: list[list[float]] = []
    y: list[float] = []
    gaps: list[float] = []
    ids: list[str] = []
    for r, tt, dec in points:
        ids.append(r["id"])
        for p, meas, pf in tt:
            X.append([1.0, pf.compute_s, 1.0 if p > MOE_GRAPH_TOKENS else 0.0])
            y.append(meas - pf.memory_s)
        gaps += [meas - d.time_s for b, meas, d in dec if b <= 4]
    if not ids:
        return None
    c0, c1, step = _lsq(X, y)
    return MoEFit(c0, c1, step, statistics.median(gaps), tuple(ids))


def _lsq(X: list[list[float]], y: list[float]) -> list[float]:
    """Ordinary least squares via the normal equations (small, well-conditioned systems)."""
    n = len(X[0])
    a = [[sum(r[i] * r[j] for r in X) for j in range(n)] + [sum(r[i] * t for r, t in zip(X, y))] for i in range(n)]
    for i in range(n):  # Gauss-Jordan
        piv = max(range(i, n), key=lambda k: abs(a[k][i]))
        a[i], a[piv] = a[piv], a[i]
        for k in range(n):
            if k != i:
                f = a[k][i] / a[i][i]
                a[k] = [x - f * z for x, z in zip(a[k], a[i])]
    return [a[i][n] / a[i][i] for i in range(n)]


@dataclass
class TransferredConfig:
    """Predicted vLLM curves for `model` on `tp` x `gpu`, from a Qwen-7B (gpu, quant) run."""

    gpu: GPUSpec
    quant: rf.Quantization
    model: ModelSpec
    tp: int
    eff: rf.Efficiency
    fit: Fit
    memory_total_gib: float  # nvidia-smi memory.total on the source run
    overhead_gib: float  # non-KV, non-weight memory per GPU on the source run
    gpu_memory_utilization: float = rf.DEFAULT_GPU_MEMORY_UTILIZATION
    compile_fallback: bool = False  # the source run needed vLLM's eager compile backend
    engine: str = "vllm"
    moe: MoEFit | None = None  # MoE models: replaces the dense TTFT and decode corrections

    # Same interface as calibration.MeasuredConfig, for the recommender.
    predicted = True
    max_model_len = 4096  # what the bench (and so the fits) used
    max_num_seqs = MAX_NUM_SEQS

    @property
    def max_measured_batch(self) -> int:
        """Batches the transferred curves are trusted for: SGLang's CUDA-graph limit (see
        calibration.sglang_graph_max_bs), or the bench's largest batch."""
        if self.engine == "sglang":
            return min(MAX_NUM_SEQS, sglang_graph_max_bs(self.gpu, self.tp))
        return MAX_NUM_SEQS

    @property
    def source_run(self) -> str:
        return self.fit.run_id

    source = source_run

    @property
    def key(self) -> tuple[str, str, int]:
        return self.gpu.name, self.quant.name, self.tp

    def roofline_ttft_s(self, prompt_len: int) -> float:
        return rf.ttft_s(self.gpu, self.model, self.quant, prompt_len, eff=self.eff, tp=self.tp)

    def roofline_step_s(self, batch: int, context_len: int = DECODE_CONTEXT_LEN) -> float:
        return rf.decode_step(self.gpu, self.model, self.quant, batch, context_len, eff=self.eff, tp=self.tp).time_s

    def ttft_s(self, prompt_len: int) -> float:
        if self.moe:
            return self.moe.ttft(rf.prefill(self.gpu, self.model, self.quant, prompt_len, 1, eff=self.eff, tp=self.tp), prompt_len)
        return self.fit.ttft_c0_s + self.fit.ttft_c1 * self.roofline_ttft_s(prompt_len)

    def decode_step_s(self, batch: int, context_len: int = DECODE_CONTEXT_LEN) -> float:
        if self.moe:
            return self.moe.decode(self.roofline_step_s(batch, context_len))
        return self.fit.decode_a * self.roofline_step_s(batch, context_len) + self.fit.decode_b_s * batch

    @property
    def weights_gib(self) -> float:
        return rf.weight_bytes(self.model, self.quant) / self.tp / 2**30

    @property
    def kv_cache_gib(self) -> float:
        return self.memory_total_gib * self.gpu_memory_utilization - self.weights_gib - self.overhead_gib

    @property
    def kv_cache_tokens(self) -> int:
        return max(0, int(self.kv_cache_gib * 2**30 // self.model.kv_bytes_per_token(tp=self.tp)))

    def bench_batches(self) -> list[int]:
        """Decode batches the vllm suite would run, given the predicted KV cache."""
        return [b for b in DECODE_BATCHES if b <= MAX_NUM_SEQS and b * DECODE_SEQ_TOKENS <= self.kv_cache_tokens]


def source_memory(run: dict) -> tuple[float, float, float]:
    """(memory.total GiB, memory fraction for weights + KV, derived non-KV overhead GiB) of a
    Qwen-7B offline run, where the overhead is measured against the roofline weight size.

    vLLM logs its KV cache in GiB; for SGLang it follows from the token count."""
    v = run["result"][run["suite"]]
    total = float(run["result"]["gpu_info"]["memory.total"]) / 1024
    w = rf.weight_bytes(load_model(DEFAULT_MODEL), rf.QUANTIZATIONS[run["quant"]]) / 2**30
    if run["suite"] == "vllm":
        frac = v["engine"]["gpu_memory_utilization"]
        kv = v["log_summary"]["available_kv_cache_gib"]
    else:
        frac = v["engine"]["mem_fraction_static"]
        kv = v["engine"]["kv_cache_size_tokens"] * load_model(DEFAULT_MODEL).kv_bytes_per_token() / 2**30
    return total, frac, total * frac - w - kv


def transfer(target: Target, results: list[dict] | None = None) -> TransferredConfig:
    results = load_results() if results is None else results
    fit = {(f.gpu, f.quant): f for f in fits(results, engine=target.engine)}.get((target.gpu, target.quant))
    if fit is None:
        raise ValueError(f"no Qwen-7B {target.engine} fit for {target.gpu} {target.quant}")
    run = latest(results, target.engine)[(target.gpu, target.quant)]
    total, frac, overhead = source_memory(run)
    return TransferredConfig(
        gpu=GPUS[target.gpu],
        quant=rf.QUANTIZATIONS[target.quant],
        model=load_model(target.model),
        tp=target.tp,
        eff=gpu_efficiency(results)[target.gpu],
        fit=fit,
        memory_total_gib=total,
        overhead_gib=overhead,
        gpu_memory_utilization=frac,
        compile_fallback=bool(run["result"][run["suite"]].get("compile_fallback")),
        engine=target.engine,
        moe=moe_fit(results) if load_model(target.model).is_moe else None,
    )


TRANSFER_TPS = (1, 2)  # GPU counts the recommender considers for unmeasured setups


def candidate_configs(model: str = DEFAULT_MODEL, results: list[dict] | None = None) -> list:
    """What the recommender may choose from for `model`, for each engine: every config the
    engine ran for it, plus, for any other model, every Qwen-7B-calibrated (GPU, quant)
    transferred to it on 1 or 2 GPUs (NVLink GPUs only for 2) where the weights fit."""
    from .calibration import ENGINES, TP_DEGREES, measured_configs

    results = load_results() if results is None else results
    entry = resolve_model(model)
    model = entry.name  # registry name for a repo id of a benchmarked model
    spec = load_model(model)
    configs: list = []
    for engine in ENGINES:
        if spec.is_moe and engine != "vllm":
            continue  # MoE corrections come from vLLM runs only
        # An MoE model's offline vllm runs used random-token prompts, which route to too few
        # experts (step 9): plan it from the MoE-corrected transfer instead.
        measured = [] if spec.is_moe else measured_configs(results, spec, TP_DEGREES, engine=engine)
        configs += measured
        if model == DEFAULT_MODEL:
            continue
        have = {c.key for c in measured}
        awq_ok = entry.awq_repo is not None
        for f in fits(results, engine=engine):
            for tp in TRANSFER_TPS:
                if (f.gpu, f.quant, tp) in have or (tp > 1 and GPUS[f.gpu].nvlink_gbs is None):
                    continue
                # Tensor-parallel MoE replicas ran far slower than modelled (step 10, runs
                # 093-094: 2x H100 decoded slower than the one-GPU prediction), so MoE models
                # are planned on one GPU per replica until that is benchmarked and modelled.
                if tp > 1 and spec.is_moe:
                    continue
                if f.quant == "awq-int4" and not awq_ok:
                    continue
                c = transfer(Target(model, f.gpu, f.quant, tp, engine), results)
                if c.kv_cache_gib > 0:
                    configs.append(c)
    return configs


def prediction(target: Target, results: list[dict] | None = None, suite: str = "vllm") -> dict:
    c = transfer(target, results)
    extra = {"suite": suite} if suite != "vllm" else {}
    if c.moe:
        extra["moe_fit"] = {"runs": list(c.moe.runs), "ttft_c0_s": c.moe.ttft_c0_s, "ttft_c1": c.moe.ttft_c1,
                            "ttft_step_s": c.moe.ttft_step_s, "decode_c_s": c.moe.decode_c_s}
    return {
        **extra,
        "model": target.model,
        "gpu": target.gpu,
        "quant": target.quant,
        "tp": target.tp,
        "source_run": c.source_run,
        "weights_gib": round(c.weights_gib, 3),
        "kv_cache_tokens": c.kv_cache_tokens,
        "ttft_s": {str(p): c.ttft_s(p) for p in TTFT_PROMPT_LENS},
        "ttft_s_roofline": {str(p): c.roofline_ttft_s(p) for p in TTFT_PROMPT_LENS},
        "decode_step_s": {str(b): c.decode_step_s(b) for b in c.bench_batches()},
        "decode_step_s_roofline": {str(b): c.roofline_step_s(b) for b in c.bench_batches()},
    }


# Step 9, mixture of experts: two MoE models, predicted from their configs with the same
# dense-model (Qwen2.5-7B) corrections. Qwen3-30B-A3B (128 experts, 8 per token) tests how
# decode cost grows with the batch as more experts are touched; OLMoE-1B-7B (64, 8) fits a 24 GB L4.
MOE_TARGETS = (
    Target("Qwen3-30B-A3B-Instruct", "H100", "bf16"),
    Target("Qwen3-30B-A3B-Instruct", "H100", "fp8"),
    Target("Qwen3-30B-A3B-Instruct", "A100-80GB", "bf16"),
    Target("OLMoE-1B-7B-Instruct", "L4", "bf16"),
    Target("OLMoE-1B-7B-Instruct", "A100-80GB", "bf16"),
)
MOE_PREDICTIONS = PREDICTIONS.parent / "transfer-moe.json"
# Hold-out check of the MoE correction: setups with no English-text run, predicted from the
# correction fitted on runs 080-081 and checked against new English-text runs.
MOE_TEXT_TARGETS = (
    Target("Qwen3-30B-A3B-Instruct", "H100", "fp8"),
    Target("Qwen3-30B-A3B-Instruct", "A100-80GB", "bf16"),
    Target("OLMoE-1B-7B-Instruct", "L4", "bf16"),
)
MOE_TEXT_PREDICTIONS = PREDICTIONS.parent / "transfer-moe-text.json"
SETS = {
    "step4": (TARGETS, PREDICTIONS, "vllm"),
    "moe": (MOE_TARGETS, MOE_PREDICTIONS, "vllm"),
    "moe-text": (MOE_TEXT_TARGETS, MOE_TEXT_PREDICTIONS, MOE_SUITE),
}


def predictions(targets=TARGETS, results: list[dict] | None = None, suite: str = "vllm") -> dict:
    results = load_results() if results is None else results
    return {
        "method": "capacity_planner.transfer: Qwen2.5-7B per-(GPU, quant) fits applied to the target's roofline",
        "decode_context_len": DECODE_CONTEXT_LEN,
        "predictions": {t.key: prediction(t, results, suite) for t in targets},
    }


def load_predictions(path: Path = PREDICTIONS) -> dict:
    return json.loads(path.read_text())["predictions"] if path.exists() else {}


def _max_err(pred: dict, measured: dict) -> float | None:
    """Signed relative error with the largest magnitude over the points both have."""
    errs = [pred[k] / measured[k] - 1 for k in pred if k in measured]
    return max(errs, key=abs) if errs else None


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x:+.0%}"


def measured_run(results: list[dict], p: dict) -> dict | None:
    runs = latest(results, p.get("suite", "vllm"), p["model"], p["tp"])
    return runs.get((p["gpu"], p["quant"]))


def comparison_table(results: list[dict] | None = None, preds: dict | None = None) -> str:
    results = load_results() if results is None else results
    preds = load_predictions() if preds is None else preds
    if not preds:
        return "_No frozen predictions yet._"
    rows = [
        "| Model | GPUs | Quant | KV tokens: predicted / measured | Non-KV overhead GiB: Qwen-7B / measured "
        "| TTFT ms at 1024: predicted / measured "
        "| TTFT worst error: transfer / roofline | Decode step ms at batch 1: predicted / measured "
        "| Decode worst error: transfer / roofline | Run |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    errs: dict[str, list[float]] = {"ttft": [], "ttft_roof": [], "step": [], "step_roof": []}
    qwen = {(r["gpu"], r["quant"]): r for r in latest(results, "vllm").values()}
    for p in preds.values():
        r = measured_run(results, p)
        gpus = p["gpu"] if p["tp"] == 1 else f"{p['tp']}× {p['gpu']}"
        head = f"| {p['model']} | {gpus} | {p['quant']} "
        if r is None:
            rows.append(
                head + f"| {p['kv_cache_tokens']:,} / – | – | {p['ttft_s']['1024'] * 1e3:.0f} / – | – "
                f"| {p['decode_step_s']['1'] * 1e3:.1f} / – | – | not run yet |"
            )
            continue
        v = r["result"][r["suite"]]
        ttft = {str(t["prompt_len"]): t["ttft_s_median"] for t in v["ttft"]}
        step = {str(d["batch"]): d["decode_step_s"] for d in v["decode"] if d.get("decode_step_s", 0) > 0}
        kv = v["engine"]["kv_cache_size_tokens"]
        for name, pk, meas in (("ttft", "ttft_s", ttft), ("step", "decode_step_s", step)):
            errs[name] += [abs(p[pk][k] / meas[k] - 1) for k in p[pk] if k in meas]
            errs[name + "_roof"] += [abs(p[pk + "_roofline"][k] / meas[k] - 1) for k in p[pk] if k in meas]
        src = qwen.get((p["gpu"], p["quant"]))
        oh = f"{overhead_gib(src):.2f} / {overhead_gib(r):.2f}" if src else "– / –"
        rows.append(
            head + f"| {p['kv_cache_tokens']:,} / {kv:,} | {oh} "
            f"| {p['ttft_s']['1024'] * 1e3:.0f} / {ttft['1024'] * 1e3:.0f} "
            f"| {_pct(_max_err(p['ttft_s'], ttft))} / {_pct(_max_err(p['ttft_s_roofline'], ttft))} "
            f"| {p['decode_step_s']['1'] * 1e3:.1f} / {step['1'] * 1e3:.1f} "
            f"| {_pct(_max_err(p['decode_step_s'], step))} / {_pct(_max_err(p['decode_step_s_roofline'], step))} "
            f"| [{r['id']}]({r['github_run_url']}) |"
        )
    out = "\n".join(rows)
    if errs["ttft"]:
        med = lambda xs: statistics.median(xs)  # noqa: E731
        out += (
            f"\n\nAcross {len(errs['ttft'])} measured TTFT points and {len(errs['step'])} decode-step points, "
            f"the median |error| is {med(errs['ttft']):.0%} (TTFT) and {med(errs['step']):.0%} (decode) for the "
            f"transfer, against {med(errs['ttft_roof']):.0%} and {med(errs['step_roof']):.0%} for the roofline alone."
        )
    return out


def overhead_gib(run: dict) -> float:
    """Memory budget minus what vLLM logged for weights and KV cache, per GPU."""
    v = run["result"][run["suite"]]
    total = float(run["result"]["gpu_info"]["memory.total"]) / 1024
    ls = v["log_summary"]
    return total * v["engine"]["gpu_memory_utilization"] - ls["model_loading_gib"] - ls["available_kv_cache_gib"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=sorted(SETS), default="step4")
    ap.add_argument("--write", action="store_true", help="freeze this set's predictions to its file")
    args = ap.parse_args(argv)
    targets, path, suite = SETS[args.set]
    if args.write and path.exists():
        raise SystemExit(f"{path} exists; predictions are frozen once committed")
    data = predictions(targets, suite=suite)
    if args.write:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
    for k, p in data["predictions"].items():
        ttft = ", ".join(f"{v * 1e3:.0f}" for v in p["ttft_s"].values())
        step = ", ".join(f"{b}:{v * 1e3:.1f}" for b, v in p["decode_step_s"].items())
        print(f"{k}: KV {p['kv_cache_tokens']:,} tok; TTFT ms {ttft}; step ms {step}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


def error_stats(results: list[dict] | None = None, preds: dict | None = None) -> dict | None:
    """Median |predicted / measured - 1| over every measured point of the frozen predictions,
    for the transfer and for the roofline alone. None before any target was run."""
    results = load_results() if results is None else results
    preds = load_predictions() if preds is None else preds
    errs: dict[str, list[float]] = {"ttft": [], "ttft_roof": [], "step": [], "step_roof": []}
    runs = 0
    for p in preds.values():
        r = measured_run(results, p)
        if r is None:
            continue
        runs += 1
        v = r["result"][r["suite"]]
        meas = {
            "ttft": {str(t["prompt_len"]): t["ttft_s_median"] for t in v["ttft"]},
            "step": {str(d["batch"]): d["decode_step_s"] for d in v["decode"] if d.get("decode_step_s", 0) > 0},
        }
        for name, pk in (("ttft", "ttft_s"), ("step", "decode_step_s")):
            m = meas[name]
            errs[name] += [abs(p[pk][k] / m[k] - 1) for k in p[pk] if k in m]
            errs[name + "_roof"] += [abs(p[pk + "_roofline"][k] / m[k] - 1) for k in p[pk] if k in m]
    if not runs:
        return None
    return {"runs": runs, "points": len(errs["ttft"]) + len(errs["step"])} | {
        k: statistics.median(v) for k, v in errs.items()
    }
