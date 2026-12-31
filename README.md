# inference-capacity-planner

[![PyPI](https://img.shields.io/pypi/v/capacity-planner)](https://pypi.org/project/capacity-planner/)
[![Python](https://img.shields.io/pypi/pyversions/capacity-planner)](https://pypi.org/project/capacity-planner/)
[![tests](https://github.com/asmisawant/inference-capacity-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/asmisawant/inference-capacity-planner/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/asmisawant/inference-capacity-planner/blob/main/LICENSE)

Pick the cheapest GPU setup that serves an LLM within your latency targets, from
benchmarks rather than guesses.

```bash
pip install capacity-planner
capacity-planner recommend --model Qwen/Qwen2.5-7B-Instruct --prompt 1024 --output 256 \
  --rps 5 --ttft-ms 500 --tpot-ms 50
# Recommended: 1 x A100-40GB, vLLM 0.30.0, quant=bf16, max_num_seqs=76 ... $2.19/hr
```

Give it a model, your traffic (requests per second, prompt and output lengths) and your
latency targets: p90 time to first token (TTFT) and time per output token (TPOT). It
recommends:

- the GPU and how many replicas;
- the serving engine (vLLM or SGLang) and quantization (BF16, FP8 or AWQ int4);
- the engine settings: batch size (`max_num_seqs`), context length and GPUs per replica (tensor
  parallelism), and the KV-cache size that leaves;
- the cost per hour and per million tokens.

Its predictions come from a roofline model of each GPU, corrected with real benchmarks:
vLLM and SGLang runs on five GPUs, and load tests of the recommendations themselves. Every
number below is generated from those runs (see [Rule for numbers](https://github.com/asmisawant/inference-capacity-planner#rule-for-numbers)).

## Why trust it

The planner is tested the way you'd test a forecast: for each check, its prediction was committed
to git first, then a real load test ran on Modal and was compared against it. What that found is in the
[benchmark log](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/benchmarks.md),
misses included; the [launch post](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/launch-post.md)
summarizes the surprises (random-token benchmarks can understate mixture-of-experts cost, and
splitting one such model across two GPUs made it slower). The accuracy summary below is generated from
those runs.

## Install

```bash
pip install capacity-planner
# or the latest from GitHub
pip install git+https://github.com/asmisawant/inference-capacity-planner
```

Python 3.10+, no dependencies. The benchmark data it plans from ships with the package.

## Quick start

<!-- BEGIN GENERATED: quickstart -->
```console
$ capacity-planner recommend --model Qwen/Qwen2.5-7B-Instruct \
    --prompt 1024 --output 256 --rps 5 --ttft-ms 500 --tpot-ms 50
Qwen2.5-7B-Instruct: 1024-token prompts, 256-token outputs, 5 requests/s, TTFT ≤ 500 ms, TPOT ≤ 50 ms

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A100-40GB | vLLM | bf16 | 1 | 2.19 | 0.095 | 0.475 | 48 (76) | 291 (×1.25) | 37.1 (×1.28) | 360,528 | 012-a100-40gb-vllm-bf16 |
| A100-80GB | SGLang | bf16 | 1 | 2.69 | 0.117 | 0.584 | 28 (97) | 250 (×1.00) | 21.2 (×1.00) | 956,292 | 052-a100-80gb-sglang-bf16 |
| A100-80GB | vLLM | bf16 | 1 | 2.69 | 0.117 | 0.584 | 29 (99) | 250 (×1.17) | 22.1 (×1.13) | 1,045,408 | 013-a100-80gb-vllm-bf16 |

Not feasible: L4 SGLang bf16 (misses SLO: TPOT 68.3 ms at batch 1); L4 vLLM bf16 (misses SLO: TPOT 59.0 ms at batch 1).

Recommended: 1 x A100-40GB, vLLM 0.30.0, quant=bf16, tensor_parallel_size=1, max_num_seqs=76, gpu_memory_utilization=0.92, max_model_len=4096; KV cache 360,528 tokens/replica; $2.19/hr, $0.095 per 1M tokens
```
<!-- END GENERATED: quickstart -->

The columns, per replica:

- **Busy slots (max_num_seqs)**: requests in flight on average, and the engine's
  concurrency limit to set.
- **TTFT ms p90 (× margin)** and **TPOT ms (× margin)**: predictions under this load, after
  the per-GPU safety margins learned from load tests.
- **Run**: the benchmark run the curves come from.

More options:

```bash
# Any dense or mixture-of-experts model on the Hugging Face Hub: its config.json is fetched
# and the plan is predicted from it (gated models such as Llama need HF_TOKEN)
capacity-planner recommend --model meta-llama/Llama-3.1-8B-Instruct \
    --prompt 2048 --output 256 --rps 20 --ttft-ms 300 --tpot-ms 30

# Real traffic mixes lengths: give the spread, or a file of observed (prompt, output)
# token counts (CSV with a header, or JSON lines)
capacity-planner recommend --prompt 1024 --output 256 --prompt-cv 1.0 --output-cv 0.8 \
    --rps 5 --ttft-ms 500 --tpot-ms 50
capacity-planner recommend --lengths requests.csv --rps 5 --ttft-ms 500 --tpot-ms 50

# Requests come in clumps rather than at random: burstiness below 1 (vllm bench serve's
# --burstiness); for load that changes over the day, plan for the peak --rps
capacity-planner recommend --prompt 1024 --output 256 --burstiness 0.25 \
    --rps 5 --ttft-ms 500 --tpot-ms 50

# Every prompt starts with the same 1,536-token system prompt: plan with prefix caching on
capacity-planner recommend --prompt 2048 --output 256 --prefix-len 1536 \
    --rps 20 --ttft-ms 300 --tpot-ms 30

# Only some GPUs, engines or quantizations; JSON for scripts
capacity-planner recommend --prompt 512 --output 512 --rps 50 --ttft-ms 5000 --tpot-ms 200 \
    --gpu H100 --engine sglang --quant fp8 --json

capacity-planner models   # the benchmarked models
capacity-planner gpus     # GPU specs and prices
```

## How accurate is it?

<!-- BEGIN GENERATED: accuracy_summary -->
- **Models it was never tuned on** (Granite-8B, Qwen-32B, including 2-GPU setups): over 9 benchmark runs and 118 measured points, the median error of the predicted time to first token is 5% and of the decode step 9%. The roofline alone, with GPU efficiencies from microbenchmarks, is off by 31% and 19%.
- **Recommendations under real load**: 33 recommended setups were load-tested with `vllm serve` or SGLang's server after their predictions were committed. 27 met their p90 TTFT and TPOT targets; the misses (runs 045, 065, 070, 094, 097, 101) led to fixes in the planner, described in the benchmark log. The predicted p90 TTFT, with its safety margin, was at or above the measured one in 21 of 33.
<!-- END GENERATED: accuracy_summary -->

All predictions in those checks were committed before the GPU runs that tested them. The
[benchmark log](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/benchmarks.md) has every table, run link and miss.

## How it works

1. **Roofline.** For each GPU, time = max(FLOPs ÷ peak compute, bytes ÷ memory bandwidth),
   plus NVLink all-reduces when a model is split across GPUs. FLOPs, weight bytes and KV
   bytes per token come from the model's `config.json`.
2. **GPU efficiency.** Microbenchmarks measure how much of the datasheet peak each GPU
   actually reaches.
3. **Engine corrections.** For each engine, GPU and quantization, offline runs fit
   TTFT = c0 + c1 × roofline and decode step = a × roofline + b × batch, and measure the
   KV cache the engine leaves.
   - A model that was benchmarked uses its measured curves.
   - Any other model uses its own roofline with these corrections. They were learned on
     Qwen2.5-7B and checked on other models.
4. **Queueing.** Requests arrive at random. Each replica is a queue with `max_num_seqs`
   slots, prompts wait for each other's prefill, and the serving path adds a fixed overhead.
   With mixed lengths, service times vary, which lengthens both waits and spreads TTFT.
   Load tests set the overhead and per-GPU margins on p90 TTFT and on TPOT.
5. **Search.** Every engine × GPU × quantization × GPUs-per-replica is sized: the largest
   batch that meets TPOT, then the fewest replicas whose p90 TTFT meets the target. The
   cheapest wins. On a tie, the planner prefers a measured configuration, then a
   load-tested engine, then less quantization.

## What it covers, and what it doesn't

- **GPUs:** L4, A10G, A100 40/80 GB and H100, at Modal's on-demand prices (`capacity-planner gpus`).
- **Engines:** vLLM 0.30.0 and SGLang 0.5.21, the versions benchmarked. Both release often, and a
  newer version can be faster or slower than planned here. Prefix caching is planned on only for a
  shared prefix you give (`--prefix-len`); its load tests so far are vLLM-only (step 11).
- **Models:** decoder-only transformers with standard attention and gated MLPs, dense (Llama,
  Mistral, Qwen2/3, Gemma 1/2, Phi-3, Granite) or mixture-of-experts (Mixtral, Qwen-MoE,
  OLMoE, Granite-MoE). MoE plans are vLLM-only and use one GPU per replica: splitting an
  MoE model across GPUs ran far slower than modelled (steps 9–10 in
  [docs/benchmarks.md](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/benchmarks.md)). DeepSeek-style latent attention, hybrid
  models with linear-attention or state-space layers (Qwen3-Next, Jamba), already-quantized
  checkpoints (including gpt-oss) and multimodal configs are refused, not guessed. An architecture the
  planner doesn't know, but that looks standard, is planned with a warning.
- **Traffic:** random (Poisson) or bursty (`--burstiness`) arrivals with fixed or mixed prompt
  and output lengths. Load that varies over the day is planned at the peak rate you give.
  A prompt prefix shared by every request is cached and held once (`--prefix-len`); partly
  shared prefixes (several system prompts, multi-turn chat) are not modelled yet.
- **Setups:** up to 2 GPUs per replica (A100 and H100). AWQ is planned only for Qwen2.5-7B and
  Qwen2.5-32B, whose AWQ checkpoints are known. Replies of only a few tokens are planned
  pessimistically, because each prompt's processing time is spread over its output tokens.
- **Quality:** FP8 and AWQ are treated as acceptable when cheaper. Check model quality
  for your task before using them.

## Rule for numbers

Every number in this README and in [docs/benchmarks.md](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/benchmarks.md) comes from
something we ran or derived. The sections between `GENERATED` markers are written by
`python -m capacity_planner.report --update-readme` from the code and `results/`, and
`tests/test_readme.py` fails if they drift.

## Development

```bash
pip install -e ".[dev]"
pytest
python -m capacity_planner.report                  # print every generated section
python -m capacity_planner.report --update-readme  # rewrite them (README, docs, data snapshot)
```

GPU benchmarks run on Modal through GitHub Actions (`.github/workflows/bench.yml`): add a
run to `bench/requests.json`, and the workflow runs it within the budget in that file. It
then commits the result, regenerates the docs and updates the packaged data.
