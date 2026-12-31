"""Online serving benchmark: a real server under Poisson load from the engine's own load tool.

vLLM: `vllm serve` + `vllm bench serve`. SGLang (--engine sglang, on SGLang's image):
`python -m sglang.launch_server` + `python -m sglang.bench_serving`, which writes the same
metric names (median/p90 TTFT, median TPOT, request throughput).

Runs inside the Modal container (python -m bench.serve_bench). Validates the
recommender: one replica, the recommended max_num_seqs, the per-replica request
rate, random prompts of fixed length with --ignore-eos so outputs are exactly the
requested length.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

from bench.vllm_bench import MAX_MODEL_LEN, QUANTS, hf_model

PORT = 8000
# Scalar keys kept from vLLM's result file; per-request lists (texts, timings) are dropped.
DROP_KEYS = {
    "input_lens", "output_lens", "ttfts", "itls", "latencies", "start_times", "queue_times",
    "generated_texts", "errors",
}


def wait_healthy(proc: subprocess.Popen, timeout_s: float = 1200) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode} before becoming healthy")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(5)
    raise TimeoutError("server did not become healthy")


def length_stats(res: dict) -> dict:
    """Mean, CV, min and max of the prompt and output lengths the load tool actually sent."""
    out = {}
    for key, name in (("input_lens", "prompt"), ("output_lens", "output")):
        xs = [int(x) for x in res.get(key) or []]
        if xs:
            m = sum(xs) / len(xs)
            var = sum((x - m) ** 2 for x in xs) / len(xs)
            out[name] = {"mean": m, "cv": var**0.5 / m if m else 0.0, "min": min(xs), "max": max(xs)}
    return out


def keep(res: dict) -> dict:
    return {**{k: v for k, v in res.items() if k not in DROP_KEYS}, "length_stats": length_stats(res)}


def text_dataset(model: str, prompt: int, output: int, num_prompts: int, range_ratio: float, out_dir: str) -> str:
    """JSONL of English-text prompts for vllm bench serve's custom dataset, from vLLM's own
    create_txt_slices_dataset: windows of the pinned TinyStories text at random offsets, with
    lengths drawn as for its random dataset. Sent as text, a prompt can re-tokenize to a few
    tokens more or less than its window; the detailed results record what was sent."""
    from bench.vllm_bench import fetch_text

    path = os.path.join(out_dir, "prompts.jsonl")
    subprocess.run([
        sys.executable, "-m", "vllm.benchmarks.datasets.create_txt_slices_dataset",
        "--input", fetch_text(), "--output", path, "--tokenizer", model, "--num-prompts", str(num_prompts),
        "--input-len", str(prompt), "--output-len", str(output), "--range-ratio", str(range_ratio), "--seed", "0",
    ], check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    return path


def bench(model: str, prompt: int, output: int, num_prompts: int, rps: float, out_dir: str, name: str,
          range_ratio: float = 0.0, text: bool = False, prefix: int = 0, seed: int = 0,
          burstiness: float = 1.0) -> dict:
    """vLLM's load tool: lengths uniform in [L (1 - r), L (1 + r)] (0: fixed). With text,
    prompts are English text (text_dataset) instead of random token ids. With a prefix, every
    prompt is the same `prefix` random tokens followed by its own prompt - prefix (spread by r)."""
    if text:
        if prefix:
            raise ValueError("shared prefixes are wired for random prompts only")
        data = ["--dataset-name", "custom", "--skip-chat-template", "--custom-output-len", "-1",
                "--dataset-path", text_dataset(model, prompt, output, num_prompts, range_ratio, out_dir)]
    else:
        data = ["--dataset-name", "random", "--random-input-len", str(prompt - prefix),
                "--random-output-len", str(output), "--random-range-ratio", str(range_ratio)]
        if prefix:
            data += ["--random-prefix-len", str(prefix)]
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "vllm", "--model", model, "--port", str(PORT),
        *data, "--num-prompts", str(num_prompts), "--request-rate", str(rps), "--burstiness", str(burstiness),
        "--ignore-eos", "--seed", str(seed), "--disable-tqdm",
        "--percentile-metrics", "ttft,tpot,itl,e2el", "--metric-percentiles", "50,90,99",
        "--save-result", "--save-detailed", "--result-dir", out_dir, "--result-filename", name,
    ]
    subprocess.run(cmd, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    with open(os.path.join(out_dir, name)) as fh:
        res = json.load(fh)
    return keep(res)


def sglang_span(length: int, range_ratio: float) -> tuple[int, float]:
    """(full length, SGLang range ratio) giving vLLM's [floor(L (1 - r)), ceil(L (1 + r))]:
    SGLang draws from [max(int(full * ratio), 1), full]."""
    if range_ratio == 0:
        return length, 1.0
    lo, hi = math.floor(length * (1 - range_ratio)), math.ceil(length * (1 + range_ratio))
    return hi, (max(lo, 1) + 0.5) / hi


def bench_sglang(model: str, prompt: int, output: int, num_prompts: int, rps: float, out_dir: str, name: str,
                 range_ratio: float = 0.0) -> dict:
    """SGLang's load tool. random-ids = random token ids, like vLLM's random dataset (SGLang's
    'random' samples ShareGPT text). Its range ratio is the minimum fraction of the length
    (1.0: fixed), so a vLLM-style ratio is converted with sglang_span. One ratio covers both
    prompt and output, so they are spread together only when their converted ratios agree.
    EOS is ignored by default."""
    path = os.path.join(out_dir, name)
    (prompt, pr), (output, orat) = sglang_span(prompt, range_ratio), sglang_span(output, range_ratio)
    if abs(pr - orat) > 0.02:
        raise ValueError(f"SGLang takes one range ratio; prompt needs {pr:.3f}, output {orat:.3f}")
    cmd = [
        sys.executable, "-m", "sglang.bench_serving",
        "--backend", "sglang", "--model", model, "--port", str(PORT),
        "--dataset-name", "random-ids", "--random-input-len", str(prompt), "--random-output-len", str(output),
        "--random-range-ratio", f"{(pr + orat) / 2:.4f}", "--num-prompts", str(num_prompts),
        "--request-rate", str(rps), "--seed", "0", "--disable-tqdm", "--output-file", path,
    ]
    subprocess.run(cmd, check=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    with open(path) as fh:
        res = json.loads(fh.read().strip().splitlines()[-1])
    return keep(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=("vllm", "sglang"), default="vllm")
    ap.add_argument("--quant", choices=QUANTS, required=True)
    ap.add_argument("--model", default="Qwen2.5-7B-Instruct")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--revision")
    ap.add_argument("--max-num-seqs", type=int, required=True)
    ap.add_argument("--prompt", type=int, required=True)
    ap.add_argument("--output", type=int, required=True)
    ap.add_argument("--rps", type=float, required=True)
    ap.add_argument("--range-ratio", type=float, default=0.0, help="lengths uniform in [L (1 - r), L (1 + r)]")
    ap.add_argument("--prompts", choices=("random", "text"), default="random", help="text: English-text prompts (vLLM only)")
    ap.add_argument("--burstiness", type=float, default=1.0,
                    help="gamma-distributed gaps between arrivals with this shape (1: Poisson; < 1: bursty)")
    ap.add_argument("--prefix-len", type=int, default=0,
                    help="leading prompt tokens shared by every request, with prefix caching on (vLLM, random prompts)")
    ap.add_argument("--duration-s", type=float, default=120, help="target length of the measured load")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, quantization = hf_model(args.model, args.quant)
    if args.engine == "vllm":
        serve = [
            "vllm", "serve", model, "--port", str(PORT), "--max-model-len", str(MAX_MODEL_LEN),
            "--max-num-seqs", str(args.max_num_seqs), "--gpu-memory-utilization", "0.92",
            "--enable-prefix-caching" if args.prefix_len else "--no-enable-prefix-caching",
            "--seed", "0", "--tensor-parallel-size", str(args.tp),
        ]
        load = functools.partial(bench, text=args.prompts == "text", prefix=args.prefix_len,
                                 burstiness=args.burstiness)
    else:
        if args.prompts == "text" or args.prefix_len or args.burstiness != 1.0:
            raise SystemExit("English-text prompts, shared prefixes and bursty arrivals are wired for vLLM only")  # same request settings as bench/sglang_bench.py; memory fraction is SGLang's default
        serve = [
            sys.executable, "-m", "sglang.launch_server", "--model-path", model, "--port", str(PORT),
            "--context-length", str(MAX_MODEL_LEN), "--max-running-requests", str(args.max_num_seqs),
            "--disable-radix-cache", "--random-seed", "0", "--tp-size", str(args.tp),
        ]
        load = bench_sglang
    if args.revision:
        serve += ["--revision", args.revision]
    if quantization:
        serve += ["--quantization", quantization]
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    proc = subprocess.Popen(serve, stdout=sys.stdout, stderr=subprocess.STDOUT, env=env)
    try:
        wait_healthy(proc)
        num_prompts = max(100, min(3000, round(args.rps * args.duration_s)))
        with tempfile.TemporaryDirectory() as tmp:
            # Warm-up at the same rate, not recorded: CUDA graphs, allocator, first requests. With
            # prefix caching on, the warm-up draws other prompts (seed 1), or the measured run would
            # find its first 50 prompts whole in the cache; the shared prefix differs too, so the
            # measured run starts with it uncached, as a fresh replica would.
            warm = {"seed": 1} if args.prefix_len else {}
            load(model, args.prompt, args.output, min(50, num_prompts), args.rps, tmp, "warmup.json", args.range_ratio, **warm)
            result = load(model, args.prompt, args.output, num_prompts, args.rps, tmp, "result.json", args.range_ratio)
        out = {
            "server": {"engine": args.engine, "cmd": serve[1:], "max_num_seqs": args.max_num_seqs},
            "load": {
                "prompt_len": args.prompt, "output_len": args.output, "range_ratio": args.range_ratio,
                "prefix_len": args.prefix_len, "burstiness": args.burstiness,
                "prompts": args.prompts,
                "request_rate": args.rps,
                "num_prompts": num_prompts,
                "arrivals": "poisson" if args.burstiness == 1.0 else f"gamma gaps, shape {args.burstiness:g}",
            },
            "result": result,
        }
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=2)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
