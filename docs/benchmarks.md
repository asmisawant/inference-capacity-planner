# Benchmark log

How the planner was built, step by step, and every measurement behind it. The
[README](../README.md) is the user guide; this is the evidence. Measured numbers link to the
GitHub Actions run that produced them; roofline numbers are ideal bounds.

## Steps

1. **GPU specs + roofline formulas** (done).
2. **Benchmarks on Modal via GitHub Actions** (vLLM first, then SGLang; Qwen2.5-7B-Instruct; budget < $40) to measure memory overhead and achieved FLOPs/bandwidth (done).
3. **Calibrate the roofline and build the recommender**: model + SLOs + traffic → GPU, engine, quantization, batch size, KV-cache size, $/1M tokens; validated with `vllm serve` under load (done).
4. **Predict unmeasured models and multi-GPU setups**, then check the predictions against new runs (done).
5. **Load-test recommendations for those models** under `vllm serve` (done).
6. **SGLang as a second engine**: benchmark, calibrate, load-test, and let the recommender choose the engine (done).
7. **Usable as a tool**: any Hugging Face model, `pip install`, one CLI (done).
8. **Mixed prompt and output lengths**: model the spread of real traffic, load-test it, and add a TPOT safety margin (done).
9. **Mixture-of-experts models**: model expert weights and reads, benchmark with English text, and fit and hold-out-test an MoE correction (done).
10. **MoE plans under load**: load-test the recommender's MoE answers with English-text prompts, replace the offline MoE safety factors with the serve margins, and stop planning tensor-parallel MoE (done).
11. **Shared prompt prefixes**: plan prefix caching for a prefix every request shares, load-test it, and detect a saturated replica in the serve calibration (done).
12. **Bursty arrivals**: plan for requests that come in clumps, and load-test it (done).


## Rule for numbers

Every number comes from something we ran or derived. The tables between `GENERATED` markers are written by `python -m capacity_planner.report --update-readme`, and `tests/test_readme.py` fails if they drift from the code or from `results/`.

## GPU spec table

Source of each value: `src/capacity_planner/gpus.py`. TFLOPS are dense (no 2:4 sparsity) tensor-core peaks, i.e. half of NVIDIA's with-sparsity datasheet figures.

<!-- BEGIN GENERATED: gpu_table -->
| GPU | Memory (GiB) | Bandwidth (GB/s) | BF16 dense TFLOPS | FP8 dense TFLOPS | Ridge point (FLOP/byte, BF16) | Modal $/hr |
|---|---:|---:|---:|---:|---:|---:|
| L4 | 24 | 300 | 121 | 242.5 | 403 | 0.74 |
| A10G | 24 | 600 | 125 | – | 208 | 0.99 |
| A100-40GB | 40 | 1555 | 312 | – | 201 | 2.19 |
| A100-80GB | 80 | 2039 | 312 | – | 153 | 2.69 |
| H100 | 80 | 3350 | 989.4 | 1978.9 | 295 | 4.29 |
<!-- END GENERATED: gpu_table -->

Caveats on the inputs:
- **Prices** are Modal's per-second on-demand rates read from [modal.com/pricing](https://modal.com/pricing) on 2026-12-31. They are base rates: choosing a region or non-preemptible execution costs more. Every plan and cost below uses them, with two exceptions: tables of measured runs and the spend total keep the rate in force when each run was made, and dollar figures quoted in the text of steps 9–10 are at the earlier rates (H100 at $3.95/hr).
- **A10G**: Modal's `A10G` runs on an NVIDIA **A10** (nvidia-smi in runs 007, 011, 019), so this row uses NVIDIA's A10 datasheet. An earlier third-party A10G figure (70 BF16 TFLOPS) was below what run 007 measured.
- **A100 / H100** are assumed to be the SXM parts on Modal.

## Model: Qwen2.5-7B-Instruct

Derived from the architecture fields of its `config.json` (`src/capacity_planner/data/`). The derived parameter count matches the model card (7.61B total, 6.53B non-embedding), which checks the counting code.

<!-- BEGIN GENERATED: model_table -->
| Quantity | Value |
|---|---:|
| Total parameters | 7,615,616,512 |
| Non-embedding parameters | 6,525,621,760 |
| KV cache per token (BF16) | 57,344 bytes |
| Weights, bf16 | 14.19 GiB |
| Weights, fp8 | 8.11 GiB |
| Weights, awq-int4 | 5.19 GiB |
<!-- END GENERATED: model_table -->

Quantized formats only shrink the decoder-layer linear weights; embeddings, `lm_head`, norms and biases stay in BF16. AWQ int4 counts group-128 scales and zeros (4.156 bits/weight).

## Roofline formulas

Each phase is bounded by `time = max(FLOPs / peak_FLOPs, bytes / peak_bandwidth)` (`src/capacity_planner/roofline.py`). With `L` layers, `d = heads × head_dim`, `P_lin` decoder linear params, `V × h` the lm_head, `kv` bytes of KV per token and `W` weight bytes:

| Quantity | FLOPs | Bytes |
|---|---|---|
| Prefill (TTFT), prompt `T` | `2·P_lin·T + 2·V·h + 2·L·d·T·(T+1)` | `W + T·kv` |
| Decode step, batch `B`, context `C` | `B·(2·(P_lin + V·h) + 4·L·d·C)` | `W + B·(C+1)·kv` |

- **KV-cache capacity (tokens)** = `(GPU memory × 0.92 − W − overhead) / kv`. 0.92 is the default `--gpu-memory-utilization` in vLLM 0.30.0, the version the benchmarks pin; overhead (activations, CUDA graphs) defaults to 0 until step 2 measures it.
- **TPOT** = decode step time. **Decode throughput** = `B / step time`.
- **$/1M tokens** = `$/hr / 3600 / (tokens/s) × 10^6`.
- On GPUs without FP8 tensor cores (A10G, A100), FP8 weights run through weight-only kernels, so matmuls are costed at BF16 peak while weight bytes stay at 1 byte/param.

## Example: ideal roofline bounds

Workload: 1024-token prompt, 256 output tokens; each sequence holds 1280 tokens of BF16 KV. "Max concurrent seqs" is the KV-cache limit; throughput and cost are for a decode step at that batch with every sequence at full 1280-token context. Cost excludes prefill time. These are best-case bounds with 100% of peak FLOPs and bandwidth and zero runtime overhead; real engines will be slower. Step 2 measures by how much.

<!-- BEGIN GENERATED: roofline_table -->
| GPU | Quant | Compute dtype | KV capacity (tokens) | Max concurrent seqs | TTFT (ms) | TPOT @ batch 1 (ms) | Decode tok/s @ max seqs | Decode-only $/1M output tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L4 | bf16 | bf16 | 147,826 | 115 | 112.2 | 51.02 | 1,457 | 0.141 |
| L4 | fp8 | fp8 | 261,618 | 204 | 56.9 | 29.26 | 2,583 | 0.080 |
| L4 | awq-int4 | bf16 | 316,292 | 247 | 112.2 | 18.81 | 3,125 | 0.066 |
| A10G | bf16 | bf16 | 147,826 | 115 | 108.6 | 25.51 | 2,914 | 0.094 |
| A10G | fp8 | bf16 | 261,618 | 204 | 108.6 | 14.63 | 5,166 | 0.053 |
| A10G | awq-int4 | bf16 | 316,292 | 247 | 108.6 | 9.41 | 6,249 | 0.044 |
| A100-40GB | bf16 | bf16 | 423,452 | 330 | 43.5 | 9.84 | 13,000 | 0.047 |
| A100-40GB | fp8 | bf16 | 537,244 | 419 | 43.5 | 5.65 | 16,501 | 0.037 |
| A100-40GB | awq-int4 | bf16 | 591,918 | 462 | 43.5 | 3.63 | 18,184 | 0.033 |
| A100-80GB | bf16 | bf16 | 1,112,516 | 869 | 43.5 | 7.51 | 21,291 | 0.035 |
| A100-80GB | fp8 | bf16 | 1,226,308 | 958 | 43.5 | 4.31 | 21,291 | 0.035 |
| A100-80GB | awq-int4 | bf16 | 1,280,982 | 1000 | 43.5 | 2.77 | 21,291 | 0.035 |
| H100 | bf16 | bf16 | 1,112,516 | 869 | 13.7 | 4.57 | 36,819 | 0.032 |
| H100 | fp8 | fp8 | 1,226,308 | 958 | 7.0 | 2.62 | 40,584 | 0.029 |
| H100 | awq-int4 | bf16 | 1,280,982 | 1000 | 13.7 | 1.68 | 42,390 | 0.028 |
<!-- END GENERATED: roofline_table -->

## Benchmarks (step 2)

GPU runs are launched by GitHub Actions (`.github/workflows/bench.yml`) on [Modal](https://modal.com), with vLLM 0.30.0 and Qwen2.5-7B-Instruct.

- **What runs:** only the runs listed in `bench/requests.json`. Each run has an id; once an id is in `results/ledger.jsonl` it is never launched again.
- **Budget guard:** before launching, the workflow adds the spend so far to each pending run's worst case (container timeout × GPU price × 1.1) and refuses to start if the total exceeds `budget_usd` ($40).
- **Suites:** `micro` measures read bandwidth (a BF16 matrix-vector product, the shape of batch-1 decode), copy bandwidth and dense GEMM throughput with PyTorch. `vllm` measures KV-cache size, TTFT for one request on an idle engine, and decode step time/throughput for batches of 512-token prompts. TTFT and TPOT come from vLLM's own per-request timestamps; prompts are random token ids with prefix caching off.
- **Results:** each run is committed as `results/<id>.json` together with the tables below, which the workflow regenerates.

Spend so far: <!-- BEGIN GENERATED: bench_spend -->
114 runs (94 succeeded), at most **$30.34** of GPU time (runner wall-clock × Modal GPU price × 1.1 for CPU/RAM).
<!-- END GENERATED: bench_spend -->

Configurations that did not run: **FP8 on A100-80GB** fails at vLLM 0.30.0 engine startup twice, in two different places: in torch.compile (run 016, `InductorError: auto_functionalized was not removed`) and, with the eager compile backend, in the CUTLASS FP8 GEMM (run 022, `cutlass_scaled_mm_sm80_epilogue`). The A100 has no FP8 tensor cores, so this is vLLM's weight-only FP8 path. Not retried.

### Measured GPU throughput vs datasheet

<!-- BEGIN GENERATED: measured_gpu -->
| GPU | Device (nvidia-smi) | Memory GiB (measured / spec) | GEMV read GB/s (% of datasheet) | Copy GB/s (%) | BF16 GEMM TFLOPS (%) | FP8 GEMM TFLOPS (%) | INT8 GEMM TOPS (%) | Run |
|---|---|---:|---:|---:|---:|---:|---:|---|
| L4 | NVIDIA L4 | 22.1 / 24 | 259 (86%) | 230 (77%) | 53 (44%) | 92 (38%) | 128 (53%) | [005-l4-micro](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39222305725) |
| A10G | NVIDIA A10 | 22.1 / 24 | 498 (83%) | 484 (81%) | 77 (62%) | unsupported | 147 (59%) | [007-a10g-micro](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |
| A100-40GB | NVIDIA A100-SXM4-40GB | 39.5 / 40 | 1,416 (91%) | 1,381 (89%) | 262 (84%) | unsupported | 408 (65%) | [008-a100-40gb-micro](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |
| A100-80GB | NVIDIA A100-SXM4-80GB | 79.3 / 80 | 1,745 (86%) | 1,752 (86%) | 254 (82%) | unsupported | 408 (65%) | [009-a100-80gb-micro](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223773836) |
| H100 | NVIDIA H100 80GB HBM3 | 79.2 / 80 | 2,863 (85%) | 2,998 (89%) | 791 (80%) | 1431 (72%) | 874 (44%) | [010-h100-micro](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |
<!-- END GENERATED: measured_gpu -->

### vLLM memory: weights, KV cache and overhead

The roofline KV capacity assumes zero overhead. "Non-KV overhead" = GPU memory × utilization − weights − KV cache, using vLLM's own log figures; it covers activations, CUDA graphs and the CUDA context.

<!-- BEGIN GENERATED: measured_vllm_memory -->
| GPU | Quant | Weights GiB (vLLM / roofline) | KV cache GiB (vLLM) | Non-KV overhead GiB (derived) | KV tokens (vLLM / roofline) | Run | Notes |
|---|---|---:|---:|---:|---:|---|---|
| L4 | awq-int4 | 5.29 / 5.19 | 13.17 | 2.23 | 246,528 / 316,292 | [018-l4-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| L4 | bf16 | 14.29 / 14.19 | 3.25 | 3.15 | 60,816 / 147,826 | [006-l4-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39222305725) |  |
| L4 | fp8 | 8.17 / 8.11 | 10.17 | 2.35 | 190,512 / 261,618 | [015-l4-vllm-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| A10G | awq-int4 | 5.29 / 5.19 | 13.16 | 2.24 | 246,480 / 316,292 | [019-a10g-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| A10G | bf16 | 14.29 / 14.19 | 3.23 | 3.17 | 60,512 / 147,826 | [011-a10g-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223773836) |  |
| A100-40GB | bf16 | 14.29 / 14.19 | 19.25 | 3.26 | 360,528 / 423,452 | [012-a100-40gb-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| A100-80GB | awq-int4 | 5.29 / 5.19 | 65.76 | 2.55 | 1,231,408 / 1,280,982 | [020-a100-80gb-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| A100-80GB | bf16 | 14.29 / 14.19 | 55.83 | 3.48 | 1,045,408 / 1,112,516 | [013-a100-80gb-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223773836) |  |
| H100 | awq-int4 | 5.38 / 5.19 | 64.25 | 3.65 | 1,203,072 / 1,280,982 | [021-h100-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| H100 | bf16 | 14.29 / 14.19 | 55.28 | 3.71 | 1,035,104 / 1,112,516 | [014-h100-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
| H100 | fp8 | 8.17 / 8.11 | 61.37 | 3.74 | 1,149,168 / 1,226,308 | [017-h100-vllm-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) |  |
<!-- END GENERATED: measured_vllm_memory -->

### TTFT: vLLM vs roofline

<!-- BEGIN GENERATED: measured_ttft -->
| GPU | Quant | Prompt tokens | TTFT ms (vLLM, median) | TTFT ms (roofline) | vLLM / roofline |
|---|---|---:|---:|---:|---:|
| L4 | awq-int4 | 128 | 41.1 | 18.6 | 2.21 |
| L4 | awq-int4 | 512 | 149.9 | 55.7 | 2.69 |
| L4 | awq-int4 | 1024 | 287.7 | 112.2 | 2.56 |
| L4 | awq-int4 | 2048 | 575.9 | 227.9 | 2.53 |
| L4 | awq-int4 | 4000 | 1193.9 | 458.0 | 2.61 |
| L4 | bf16 | 128 | 71.3 | 50.8 | 1.40 |
| L4 | bf16 | 512 | 143.7 | 55.7 | 2.58 |
| L4 | bf16 | 1024 | 257.2 | 112.2 | 2.29 |
| L4 | bf16 | 2048 | 505.7 | 227.9 | 2.22 |
| L4 | bf16 | 4000 | 1034.3 | 458.0 | 2.26 |
| L4 | fp8 | 128 | 44.2 | 29.0 | 1.52 |
| L4 | fp8 | 512 | 107.9 | 29.1 | 3.71 |
| L4 | fp8 | 1024 | 190.1 | 56.9 | 3.34 |
| L4 | fp8 | 2048 | 403.5 | 117.2 | 3.44 |
| L4 | fp8 | 4000 | 836.0 | 241.8 | 3.46 |
| A10G | awq-int4 | 128 | 32.1 | 13.4 | 2.40 |
| A10G | awq-int4 | 512 | 112.5 | 53.9 | 2.09 |
| A10G | awq-int4 | 1024 | 227.8 | 108.6 | 2.10 |
| A10G | awq-int4 | 2048 | 453.7 | 220.6 | 2.06 |
| A10G | awq-int4 | 4000 | 906.7 | 443.3 | 2.05 |
| A10G | bf16 | 128 | 40.7 | 25.4 | 1.60 |
| A10G | bf16 | 512 | 108.9 | 53.9 | 2.02 |
| A10G | bf16 | 1024 | 211.2 | 108.6 | 1.94 |
| A10G | bf16 | 2048 | 413.7 | 220.6 | 1.88 |
| A10G | bf16 | 4000 | 928.4 | 443.3 | 2.09 |
| A100-40GB | bf16 | 128 | 20.1 | 9.8 | 2.05 |
| A100-40GB | bf16 | 512 | 36.9 | 21.6 | 1.71 |
| A100-40GB | bf16 | 1024 | 67.8 | 43.5 | 1.56 |
| A100-40GB | bf16 | 2048 | 126.9 | 88.4 | 1.44 |
| A100-40GB | bf16 | 4000 | 254.6 | 177.6 | 1.43 |
| A100-80GB | awq-int4 | 128 | 16.1 | 5.4 | 2.99 |
| A100-80GB | awq-int4 | 512 | 48.6 | 21.6 | 2.25 |
| A100-80GB | awq-int4 | 1024 | 91.2 | 43.5 | 2.10 |
| A100-80GB | awq-int4 | 2048 | 181.9 | 88.4 | 2.06 |
| A100-80GB | awq-int4 | 4000 | 358.7 | 177.6 | 2.02 |
| A100-80GB | bf16 | 128 | 15.1 | 7.5 | 2.02 |
| A100-80GB | bf16 | 512 | 36.5 | 21.6 | 1.69 |
| A100-80GB | bf16 | 1024 | 67.7 | 43.5 | 1.56 |
| A100-80GB | bf16 | 2048 | 128.8 | 88.4 | 1.46 |
| A100-80GB | bf16 | 4000 | 259.8 | 177.6 | 1.46 |
| H100 | awq-int4 | 128 | 7.6 | 1.7 | 4.47 |
| H100 | awq-int4 | 512 | 14.4 | 6.8 | 2.11 |
| H100 | awq-int4 | 1024 | 24.8 | 13.7 | 1.81 |
| H100 | awq-int4 | 2048 | 47.4 | 27.9 | 1.70 |
| H100 | awq-int4 | 4000 | 96.1 | 56.0 | 1.72 |
| H100 | bf16 | 128 | 8.8 | 4.5 | 1.93 |
| H100 | bf16 | 512 | 13.2 | 6.8 | 1.94 |
| H100 | bf16 | 1024 | 24.2 | 13.7 | 1.76 |
| H100 | bf16 | 2048 | 47.2 | 27.9 | 1.69 |
| H100 | bf16 | 4000 | 91.3 | 56.0 | 1.63 |
| H100 | fp8 | 128 | 6.8 | 2.6 | 2.62 |
| H100 | fp8 | 512 | 10.4 | 3.4 | 3.03 |
| H100 | fp8 | 1024 | 18.1 | 7.0 | 2.60 |
| H100 | fp8 | 2048 | 33.9 | 14.4 | 2.36 |
| H100 | fp8 | 4000 | 68.2 | 29.6 | 2.30 |
<!-- END GENERATED: measured_ttft -->

### Decode: vLLM vs roofline

Each batch of 512-token prompts runs twice, with 64 and with 192 output tokens. Both runs spend the same time on prefill, so the extra engine time divided by the extra 128 tokens is the clean **decode step** at that batch size; the roofline is evaluated at the mean context over those steps (640 tokens). Decode tok/s and $/1M (output tokens only, at Modal's price when the run was made) follow from it. **TPOT under load** is the median per-request TPOT from vLLM's timestamps, which also includes steps shared with other requests' prefill. Run 004 predates the two-length measurement and only has TPOT under load.

<!-- BEGIN GENERATED: measured_decode -->
| GPU | Quant | Batch | Decode step ms (vLLM) | Decode step ms (roofline) | vLLM / roofline | Decode tok/s (vLLM) | $/1M output tokens | TPOT ms under load (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| L4 | awq-int4 | 1 | 18.97 | 18.69 | 1.02 | 53 | 4.212 | 18.93 |
| L4 | awq-int4 | 2 | 19.11 | 18.81 | 1.02 | 105 | 2.122 | 19.51 |
| L4 | awq-int4 | 4 | 19.42 | 19.06 | 1.02 | 206 | 1.078 | 19.46 |
| L4 | awq-int4 | 8 | 20.22 | 19.55 | 1.03 | 396 | 0.561 | 20.17 |
| L4 | awq-int4 | 16 | 21.82 | 20.53 | 1.06 | 733 | 0.303 | 21.78 |
| L4 | awq-int4 | 32 | 26.32 | 22.49 | 1.17 | 1,216 | 0.183 | 31.88 |
| L4 | awq-int4 | 64 | 37.67 | 26.41 | 1.43 | 1,699 | 0.131 | 54.83 |
| L4 | awq-int4 | 128 | 62.09 | 34.25 | 1.81 | 2,062 | 0.108 | 108.08 |
| L4 | awq-int4 | 256 | 125.31 | 49.94 | 2.51 | 2,043 | 0.109 | 224.04 |
| L4 | bf16 | 1 | 56.51 | 50.89 | 1.11 | 18 | 12.545 | 56.47 |
| L4 | bf16 | 2 | 57.66 | 51.02 | 1.13 | 35 | 6.400 | 57.93 |
| L4 | bf16 | 4 | 58.07 | 51.26 | 1.13 | 69 | 3.223 | 58.05 |
| L4 | bf16 | 8 | 59.03 | 51.75 | 1.14 | 136 | 1.638 | 58.97 |
| L4 | bf16 | 16 | 60.86 | 52.73 | 1.15 | 263 | 0.844 | 60.65 |
| L4 | bf16 | 32 | 67.37 | 54.69 | 1.23 | 475 | 0.467 | 76.59 |
| L4 | bf16 | 64 | 75.03 | 58.61 | 1.28 | 853 | 0.260 | 89.36 |
| L4 | fp8 | 1 | 34.45 | 29.14 | 1.18 | 29 | 7.648 | 34.48 |
| L4 | fp8 | 2 | 34.64 | 29.26 | 1.18 | 58 | 3.845 | 34.90 |
| L4 | fp8 | 4 | 34.81 | 29.51 | 1.18 | 115 | 1.932 | 34.96 |
| L4 | fp8 | 8 | 35.68 | 30.00 | 1.19 | 224 | 0.990 | 35.67 |
| L4 | fp8 | 16 | 36.83 | 30.98 | 1.19 | 434 | 0.511 | 37.11 |
| L4 | fp8 | 32 | 40.82 | 32.94 | 1.24 | 784 | 0.283 | 44.86 |
| L4 | fp8 | 64 | 49.69 | 36.86 | 1.35 | 1,288 | 0.172 | 59.86 |
| L4 | fp8 | 128 | 63.72 | 44.70 | 1.43 | 2,009 | 0.111 | 90.78 |
| L4 | fp8 | 256 | 96.46 | 60.39 | 1.60 | 2,654 | 0.084 | 167.09 |
| A10G | awq-int4 | 1 | 10.77 | 9.35 | 1.15 | 93 | 3.290 | 10.74 |
| A10G | awq-int4 | 2 | 10.76 | 9.41 | 1.14 | 186 | 1.644 | 11.06 |
| A10G | awq-int4 | 4 | 11.02 | 9.53 | 1.16 | 363 | 0.842 | 10.98 |
| A10G | awq-int4 | 8 | 11.49 | 9.77 | 1.18 | 696 | 0.439 | 11.41 |
| A10G | awq-int4 | 16 | 12.49 | 10.26 | 1.22 | 1,281 | 0.239 | 12.49 |
| A10G | awq-int4 | 32 | 14.80 | 11.24 | 1.32 | 2,162 | 0.141 | 22.97 |
| A10G | awq-int4 | 64 | 24.70 | 13.21 | 1.87 | 2,591 | 0.118 | 37.61 |
| A10G | awq-int4 | 128 | 45.93 | 17.13 | 2.68 | 2,787 | 0.110 | 77.27 |
| A10G | awq-int4 | 256 | 90.14 | 29.49 | 3.06 | 2,840 | 0.108 | 165.59 |
| A10G | bf16 | 1 | 32.38 | 25.45 | 1.27 | 31 | 9.893 | 32.39 |
| A10G | bf16 | 2 | 32.56 | 25.51 | 1.28 | 61 | 4.974 | 32.80 |
| A10G | bf16 | 4 | 32.84 | 25.63 | 1.28 | 122 | 2.509 | 32.86 |
| A10G | bf16 | 8 | 33.41 | 25.88 | 1.29 | 239 | 1.276 | 33.46 |
| A10G | bf16 | 16 | 34.78 | 26.37 | 1.32 | 460 | 0.664 | 34.59 |
| A10G | bf16 | 32 | 34.67 | 27.35 | 1.27 | 923 | 0.331 | 38.63 |
| A10G | bf16 | 64 | 39.54 | 29.31 | 1.35 | 1,619 | 0.189 | 51.78 |
| A100-40GB | bf16 | 1 | 12.22 | 9.82 | 1.24 | 82 | 7.121 | 12.23 |
| A100-40GB | bf16 | 2 | 12.02 | 9.84 | 1.22 | 166 | 3.504 | 12.05 |
| A100-40GB | bf16 | 4 | 13.41 | 9.89 | 1.36 | 298 | 1.954 | 13.59 |
| A100-40GB | bf16 | 8 | 12.36 | 9.98 | 1.24 | 647 | 0.901 | 12.36 |
| A100-40GB | bf16 | 16 | 12.80 | 10.17 | 1.26 | 1,250 | 0.466 | 12.78 |
| A100-40GB | bf16 | 32 | 13.83 | 10.55 | 1.31 | 2,314 | 0.252 | 15.85 |
| A100-40GB | bf16 | 64 | 15.98 | 11.31 | 1.41 | 4,005 | 0.146 | 19.34 |
| A100-40GB | bf16 | 128 | 18.45 | 12.82 | 1.44 | 6,936 | 0.084 | 26.64 |
| A100-40GB | bf16 | 256 | 26.50 | 15.85 | 1.67 | 9,659 | 0.060 | 46.01 |
| A100-80GB | awq-int4 | 1 | 4.76 | 2.75 | 1.73 | 210 | 3.307 | 4.82 |
| A100-80GB | awq-int4 | 2 | 4.94 | 2.77 | 1.79 | 404 | 1.716 | 5.03 |
| A100-80GB | awq-int4 | 4 | 4.92 | 2.80 | 1.75 | 813 | 0.853 | 4.95 |
| A100-80GB | awq-int4 | 8 | 5.04 | 2.88 | 1.75 | 1,588 | 0.437 | 5.07 |
| A100-80GB | awq-int4 | 16 | 5.79 | 3.02 | 1.92 | 2,762 | 0.251 | 5.75 |
| A100-80GB | awq-int4 | 32 | 7.07 | 3.31 | 2.14 | 4,528 | 0.153 | 8.76 |
| A100-80GB | awq-int4 | 64 | 11.31 | 3.89 | 2.91 | 5,659 | 0.123 | 14.47 |
| A100-80GB | awq-int4 | 128 | 18.07 | 5.91 | 3.06 | 7,082 | 0.098 | 30.54 |
| A100-80GB | awq-int4 | 256 | 32.99 | 11.81 | 2.79 | 7,759 | 0.089 | 60.44 |
| A100-80GB | bf16 | 1 | 10.08 | 7.49 | 1.35 | 99 | 6.998 | 10.10 |
| A100-80GB | bf16 | 2 | 10.10 | 7.51 | 1.35 | 198 | 3.504 | 10.12 |
| A100-80GB | bf16 | 4 | 10.14 | 7.54 | 1.34 | 395 | 1.759 | 10.13 |
| A100-80GB | bf16 | 8 | 10.42 | 7.61 | 1.37 | 768 | 0.904 | 10.43 |
| A100-80GB | bf16 | 16 | 10.81 | 7.76 | 1.39 | 1,479 | 0.469 | 10.79 |
| A100-80GB | bf16 | 32 | 11.39 | 8.05 | 1.42 | 2,809 | 0.247 | 12.59 |
| A100-80GB | bf16 | 64 | 13.98 | 8.62 | 1.62 | 4,579 | 0.152 | 18.09 |
| A100-80GB | bf16 | 128 | 16.61 | 9.78 | 1.70 | 7,705 | 0.090 | 24.99 |
| A100-80GB | bf16 | 256 | 25.90 | 12.08 | 2.14 | 9,884 | 0.070 | 45.90 |
| H100 | awq-int4 | 1 | 4.25 | 1.67 | 2.54 | 235 | 4.662 | 4.30 |
| H100 | awq-int4 | 2 | 4.39 | 1.68 | 2.60 | 456 | 2.407 | 4.35 |
| H100 | awq-int4 | 4 | 4.36 | 1.71 | 2.55 | 918 | 1.196 | 4.37 |
| H100 | awq-int4 | 8 | 4.43 | 1.75 | 2.53 | 1,806 | 0.607 | 4.45 |
| H100 | awq-int4 | 16 | 4.46 | 1.84 | 2.42 | 3,591 | 0.305 | 4.59 |
| H100 | awq-int4 | 32 | 4.93 | 2.01 | 2.45 | 6,494 | 0.169 | 4.96 |
| H100 | awq-int4 | 64 | 5.88 | 2.37 | 2.49 | 10,889 | 0.101 | 6.90 |
| H100 | awq-int4 | 128 | 7.37 | 3.07 | 2.40 | 17,379 | 0.063 | 11.27 |
| H100 | awq-int4 | 256 | 11.60 | 4.47 | 2.59 | 22,074 | 0.050 | 18.50 |
| H100 | bf16 | 1 | 6.14 | 4.56 | 1.35 | 163 | 6.732 | 6.18 |
| H100 | bf16 | 2 | 6.32 | 4.57 | 1.38 | 317 | 3.464 | 6.21 |
| H100 | bf16 | 4 | 6.24 | 4.59 | 1.36 | 641 | 1.711 | 6.28 |
| H100 | bf16 | 8 | 6.34 | 4.63 | 1.37 | 1,261 | 0.870 | 6.39 |
| H100 | bf16 | 16 | 6.55 | 4.72 | 1.39 | 2,443 | 0.449 | 6.53 |
| H100 | bf16 | 32 | 6.66 | 4.90 | 1.36 | 4,803 | 0.228 | 6.68 |
| H100 | bf16 | 64 | 7.38 | 5.25 | 1.41 | 8,674 | 0.126 | 8.22 |
| H100 | bf16 | 128 | 8.59 | 5.95 | 1.44 | 14,900 | 0.074 | 12.08 |
| H100 | bf16 | 256 | 11.59 | 7.36 | 1.58 | 22,080 | 0.050 | 17.76 |
| H100 | fp8 | 1 | 4.21 | 2.61 | 1.61 | 238 | 4.615 | 4.25 |
| H100 | fp8 | 2 | 4.28 | 2.62 | 1.63 | 467 | 2.347 | 4.29 |
| H100 | fp8 | 4 | 4.37 | 2.64 | 1.65 | 915 | 1.199 | 4.38 |
| H100 | fp8 | 8 | 4.37 | 2.69 | 1.63 | 1,831 | 0.599 | 4.40 |
| H100 | fp8 | 16 | 4.43 | 2.77 | 1.60 | 3,615 | 0.303 | 4.52 |
| H100 | fp8 | 32 | 5.02 | 2.95 | 1.70 | 6,376 | 0.172 | 5.04 |
| H100 | fp8 | 64 | 5.40 | 3.30 | 1.64 | 11,841 | 0.093 | 6.05 |
| H100 | fp8 | 128 | 6.73 | 4.00 | 1.68 | 19,016 | 0.058 | 8.85 |
| H100 | fp8 | 256 | 9.74 | 5.41 | 1.80 | 26,296 | 0.042 | 14.41 |
<!-- END GENERATED: measured_decode -->

## Calibration and recommender (step 3)

### How much of vLLM the roofline explains

First, GPU efficiency from the microbenchmarks replaces datasheet peaks (`src/capacity_planner/calibration.py`):

<!-- BEGIN GENERATED: calibration_efficiency -->
| GPU | Compute efficiency (BF16 GEMM / datasheet) | Memory efficiency (GEMV / datasheet) |
|---|---:|---:|
| L4 | 0.44 | 0.86 |
| A10G | 0.62 | 0.83 |
| A100-40GB | 0.84 | 0.91 |
| A100-80GB | 0.82 | 0.86 |
| H100 | 0.80 | 0.85 |
<!-- END GENERATED: calibration_efficiency -->

With those efficiencies, the remaining gap to vLLM is fitted per configuration as TTFT = c0 + c1 × roofline TTFT and decode step = a × roofline step + b × batch. c1 and a near 1 with small c0 and b mean the efficiency-corrected roofline already explains vLLM. Large values flag where the kernels fall short of the hardware, e.g. AWQ int4 decode on H100 (a ≈ 2). The max error is the worst fitted point.

<!-- BEGIN GENERATED: calibration_fits -->
| GPU | Quant | TTFT c0 (ms) | TTFT c1 | TTFT max error | Decode a | Decode b (µs/seq) | Decode max error | Run |
|---|---|---:|---:|---:|---:|---:|---:|---|
| L4 | awq-int4 | 0.2 | 1.13 | 12% | 0.78 | 268 | 10% | 018-l4-vllm-awq-int4 |
| L4 | bf16 | 12.2 | 0.97 | 6% | 0.97 | 156 | 2% | 006-l4-vllm-bf16 |
| L4 | fp8 | -0.5 | 1.50 | 13% | 1.00 | 101 | 2% | 015-l4-vllm-fp8 |
| A10G | awq-int4 | 4.7 | 1.26 | 2% | 0.83 | 197 | 19% | 019-a10g-vllm-awq-int4 |
| A10G | bf16 | -11.7 | 1.29 | 32% | 1.06 | 28 | 3% | 011-a10g-vllm-bf16 |
| A100-40GB | bf16 | 6.8 | 1.17 | 4% | 1.13 | 25 | 8% | 012-a100-40gb-vllm-bf16 |
| A100-80GB | awq-int4 | 5.3 | 1.62 | 1% | 1.46 | 50 | 13% | 020-a100-80gb-vllm-awq-int4 |
| A100-80GB | bf16 | 4.8 | 1.17 | 2% | 1.13 | 36 | 5% | 013-a100-80gb-vllm-bf16 |
| H100 | awq-int4 | 3.2 | 1.31 | 21% | 2.12 | 1 | 5% | 021-h100-vllm-awq-int4 |
| H100 | bf16 | 2.3 | 1.27 | 4% | 1.15 | 6 | 2% | 014-h100-vllm-bf16 |
| H100 | fp8 | 2.2 | 1.78 | 11% | 1.38 | 4 | 3% | 017-h100-vllm-fp8 |
<!-- END GENERATED: calibration_fits -->

### Recommender

`python -m capacity_planner.recommend --prompt 1024 --output 256 --rps 5 --ttft-ms 500 --tpot-ms 50`

Only (GPU, quant) pairs that vLLM ran are considered. For each, the recommender uses the measured curves: idle TTFT over prompt length, and the decode step over batch size. The calibrated roofline supplies only the shape outside them: prompt lengths outside 128–4,000 tokens, and contexts other than the measured 640 tokens. Per replica with B requests in flight:

- TPOT = decode step(B) + B × prefill / output tokens. Every request's prefill is charged as extra time that doesn't overlap with decode, which is conservative.
- `max_num_seqs` (the slots) = the largest B whose TPOT and idle TTFT (prefill + one decode step) meet the targets.
- **TTFT under load** = TTFT at the busy batch + half a decode step (a new request waits for the running step to finish) + a fixed **serving overhead** + two queueing waits, combined exactly as independent random variables. The serving overhead covers what the offline TTFT measurements skip (HTTP, tokenizing the prompt text, streaming): the median measured − predicted p50 TTFT over the serve runs. The two waits are:
  - **slot wait:** requests arrive at random, so a burst can fill every slot. Each replica is a queue with `max_num_seqs` parallel slots (M/D/c). The service time is TTFT + output tokens × TPOT at the busy batch, and the waiting probability is Erlang C.
  - **prefill wait:** one GPU processes one prompt at a time, so prompts queue behind each other (M/D/1, service time = TTFT).

  Each wait is exponential when it happens, with the M/M/c rate doubled (Allen–Cunneen with deterministic service), because fixed-length requests take nearly constant time.
- Busy slots = the expected number of requests in flight, from Little's law. TPOT is reported at that batch.
- **Safety margin:** the predicted p90 TTFT, overhead included, is multiplied by a per-GPU margin before it is checked against the target. The margin is the largest measured ÷ predicted p90 TTFT among that GPU's serve runs, never below 1. GPUs without a serve run use the largest margin of any GPU. Replicas are added until the margined p90 TTFT meets the target.

How the model got here, one serve run at a time:
1. **Run 023, no queueing model:** with 15 slots at 81% average occupancy, the p90 TTFT was 4.0 s against a predicted 0.23 s. This added the slot queue.
2. **Runs 024–028:** the p90 TTFT came in 2–3× above prediction even where no slot queueing was expected. This added the prefill queue.
3. **Run 026:** the slot queue, costed at full occupancy, predicted 663 ms against 93 ms measured. The service time is now taken at the busy batch.
4. **All six runs:** the step wait was added, and the waits are now summed as distributions rather than as percentiles. Median TTFT was still low by a near-constant 19–70 ms on every run.
5. **Runs 029–031** were new configurations: A100-80GB, H100 FP8, and L4 with shorter prompts. TPOT held up (+1% to +11%), but the p90 TTFT came in up to 32% low. The H100 margin of ×1.00 would not have covered it. The fixed serving overhead explains the near-constant gap from step 4. Fitted on runs 023–028 only, it brought the hold-out runs to within −6% to +10%. The table below repeats the check with every later run in the fit as well.

The overhead and margins the recommender uses, fitted on all serve runs of every model (including the step 5 load tests below):

<!-- BEGIN GENERATED: ttft_margins -->
Serving overhead: **36.7 ms** (median measured − predicted p50 TTFT over 33 serve runs).

| GPU | Measured / predicted p90 TTFT per serve run | Margin applied |
|---|---|---:|
| L4 | 023-l4-serve-fp8-chat ×1.13, 027-l4-serve-fp8-chat ×1.30, 031-l4-serve-fp8-short ×0.90, 099-l4-serve-qwen7b-awq-chat-prefix-holdout ×1.28 | ×1.30 |
| A10G | 028-a10g-serve-awq-chat ×1.05, 100-a10g-serve-qwen7b-awq-chat-prefix-holdout ×1.17 | ×1.17 |
| A100-40GB | 024-a100-40gb-serve-bf16-chat ×0.97, 041-a100-40gb-serve-granite8b-bf16-chat ×1.07, 068-a100-40gb-serve-qwen7b-bf16-chat-mixed ×1.07, 072-a100-40gb-serve-qwen7b-bf16-offline-mixed-holdout ×1.25, 098-a100-40gb-serve-qwen7b-bf16-chat-mixed-prefix ×0.74 | ×1.25 |
| A100-80GB | 029-a100-80gb-serve-bf16-longctx ×1.05, 042-a100-80gb-serve-granite8b-bf16-chat ×1.08, 091-a100-80gb-serve-text-olmoe7b-bf16-chat ×0.53, 092-a100-80gb-serve-text-olmoe7b-bf16-offline ×0.86, 101-a100-80gb-serve-qwen7b-bf16-chat-burst ×1.17, 104-a100-80gb-serve-qwen7b-bf16-chat-burst-holdout ×1.02 | ×1.17 |
| H100 | 025-h100-serve-bf16-longctx ×0.80, 026-h100-serve-bf16-offline ×0.72, 030-h100-serve-fp8-longout ×0.88, 043-h100-serve-granite8b-fp8-longctx ×0.82, 044-h100-serve-qwen32b-fp8-chat ×1.31, 045-h100x2-serve-qwen32b-fp8-longctx ×1.29, 046-h100-serve-qwen32b-fp8-longctx ×1.28, 069-h100-serve-qwen7b-bf16-longctx-mixed ×1.00, 073-h100-serve-qwen7b-bf16-offline-mixed-holdout ×0.66, 090-h100-serve-text-qwen3moe30b-fp8-longctx ×1.13, 089-h100-serve-text-qwen3moe30b-fp8-chat ×1.06, 095-h100-serve-text-qwen3moe30b-fp8-offline ×1.18, 096-h100-serve-qwen7b-bf16-longctx-prefix ×0.68, 102-h100-serve-qwen7b-fp8-longctx-burst ×0.95, 103-h100-serve-qwen7b-bf16-chat-burst10 ×0.82, 105-h100-serve-qwen7b-fp8-longctx-burst-holdout ×0.91 | ×1.31 |
<!-- END GENERATED: ttft_margins -->

**Hold-out check:** the calibration is refitted on every other serve run of Qwen2.5-7B, without runs 029–031, then used to predict them.

<!-- BEGIN GENERATED: serve_holdout -->
Fitted without these runs: overhead 36.6 ms; margins L4 ×1.30, H100 ×1.00, A100-40GB ×1.25, A10G ×1.17, A100-80GB ×1.17, others ×1.30.

| Run | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs measured | TPOT ms: predicted / measured |
|---|---|---|---|---|
| 030-h100-serve-fp8-longout | 65 / 54 | 92 / 81 (+14%) | 92 vs 81: covers | 9.6 / 9.5 |
| 029-a100-80gb-serve-bf16-longctx | 182 / 179 | 281 / 297 (-5%) | 330 vs 297: covers | 14.9 / 14.5 |
| 031-l4-serve-fp8-short | 202 / 208 | 394 / 355 (+11%) | 513 vs 355: covers | 57.6 / 51.8 |
<!-- END GENERATED: serve_holdout -->

The cheapest $/hr wins; ties go to less quantization, then lower TPOT.

<!-- BEGIN GENERATED: recommend_examples -->
**Chat assistant:** 1024-token prompts, 256-token outputs, 5 requests/s, TTFT ≤ 500 ms, TPOT ≤ 50 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A100-40GB | vLLM | bf16 | 1 | 2.19 | 0.095 | 0.475 | 48 (76) | 291 (×1.25) | 37.1 (×1.28) | 360,528 | 012-a100-40gb-vllm-bf16 |
| A100-80GB | SGLang | bf16 | 1 | 2.69 | 0.117 | 0.584 | 28 (97) | 250 (×1.00) | 21.2 (×1.00) | 956,292 | 052-a100-80gb-sglang-bf16 |
| A100-80GB | vLLM | bf16 | 1 | 2.69 | 0.117 | 0.584 | 29 (99) | 250 (×1.17) | 22.1 (×1.13) | 1,045,408 | 013-a100-80gb-vllm-bf16 |

Not feasible: L4 SGLang bf16 (misses SLO: TPOT 68.3 ms at batch 1); L4 vLLM bf16 (misses SLO: TPOT 59.0 ms at batch 1).

**Long-context interactive:** 2048-token prompts, 256-token outputs, 20 requests/s, TTFT ≤ 300 ms, TPOT ≤ 30 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H100 | SGLang | fp8 | 2 | 8.58 | 0.052 | 0.466 | 32 (106) | 102 (×1.00) | 12.2 (×1.19) | 1,062,434 | 056-h100-sglang-fp8 |
| H100 | vLLM | fp8 | 2 | 8.58 | 0.052 | 0.466 | 35 (106) | 168 (×1.31) | 13.4 (×1.19) | 1,149,168 | 017-h100-vllm-fp8 |
| H100 | vLLM | bf16 | 3 | 12.87 | 0.078 | 0.698 | 26 (78) | 198 (×1.31) | 14.7 (×1.19) | 1,035,104 | 014-h100-vllm-bf16 |

Not feasible: A10G SGLang bf16 (misses SLO: TTFT 522 ms at batch 1, TPOT 40.3 ms at batch 1); A10G vLLM bf16 (misses SLO: TTFT 446 ms at batch 1, TPOT 40.6 ms at batch 1); L4 SGLang bf16 (misses SLO: TTFT 592 ms at batch 1, TPOT 69.7 ms at batch 1); L4 vLLM bf16 (misses SLO: TTFT 563 ms at batch 1, TPOT 60.3 ms at batch 1); L4 SGLang fp8 (misses SLO: TTFT 404 ms at batch 1, TPOT 40.0 ms at batch 1); L4 vLLM fp8 (misses SLO: TTFT 438 ms at batch 1, TPOT 37.3 ms at batch 1); A10G SGLang awq-int4 (misses SLO: TTFT 496 ms at batch 1); A10G vLLM awq-int4 (misses SLO: TTFT 465 ms at batch 1); L4 SGLang awq-int4 (misses SLO: TTFT 742 ms at batch 1); L4 vLLM awq-int4 (misses SLO: TTFT 595 ms at batch 1).

**Offline batch generation:** 512-token prompts, 512-token outputs, 50 requests/s, TTFT ≤ 5000 ms, TPOT ≤ 200 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H100 | vLLM | fp8 | 2 | 8.58 | 0.047 | 0.093 | 211 (256) | 122 (×1.31) | 16.4 (×1.19) | 1,149,168 | 017-h100-vllm-fp8 |
| H100 | vLLM | bf16 | 3 | 12.87 | 0.070 | 0.140 | 124 (256) | 113 (×1.31) | 14.4 (×1.19) | 1,035,104 | 014-h100-vllm-bf16 |
| H100 | SGLang | bf16 | 3 | 12.87 | 0.070 | 0.140 | 158 (256) | 84 (×1.00) | 18.4 (×1.19) | 951,951 | 053-h100-sglang-bf16 |
<!-- END GENERATED: recommend_examples -->

### Validation under real load

Each `serve` run starts `vllm serve` with the recommended `max_num_seqs` and drives one replica with `vllm bench serve`: Poisson arrivals at the per-replica rate, random prompts of fixed length, `--ignore-eos`, and a 2-minute measured window after a warm-up. Predictions come from the current calibration.

<!-- BEGIN GENERATED: serve_validation -->
| GPU | Quant | Load (prompt/output tokens, req/s) | max_num_seqs | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured | TPOT ms p50: predicted / measured | Throughput req/s (achieved / offered) | Run |
|---|---|---|---:|---|---|---|---|---|
| L4 | fp8 | 1024/256, 1 | 15 | 307 / 342 | 3541 / 4003 | 47.6 / 48.1 | 0.93 / 1 | [023-l4-serve-fp8-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39226920677) |
| H100 | bf16 | 2048/256, 10 | 98 | 102 / 85 | 202 / 163 | 16.1 / 13.3 | 9.84 / 10 | [025-h100-serve-bf16-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39228376358) |
| A100-40GB | bf16 | 1024/256, 5 | 110 | 124 / 126 | 223 / 218 | 22.0 / 21.6 | 4.86 / 5 | [024-a100-40gb-serve-bf16-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39228376358) |
| H100 | bf16 | 512/512, 25 | 256 | 73 / 69 | 128 / 93 | 17.3 / 14.7 | 24.08 / 25 | [026-h100-serve-bf16-offline](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39228376358) |
| A10G | awq-int4 | 1024/256, 1.667 | 35 | 281 / 273 | 558 / 590 | 20.1 / 19.8 | 1.62 / 1.667 | [028-a10g-serve-awq-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39228376358) |
| L4 | fp8 | 1024/256, 0.714 | 15 | 280 / 290 | 367 / 480 | 42.6 / 42.3 | 0.67 / 0.714 | [027-l4-serve-fp8-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39228376358) |
| H100 | fp8 | 1024/512, 15 | 256 | 64 / 54 | 90 / 81 | 9.6 / 9.5 | 14.63 / 15 | [030-h100-serve-fp8-longout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39321416205) |
| A100-80GB | bf16 | 2048/256, 2 | 48 | 180 / 179 | 280 / 297 | 14.9 / 14.5 | 1.95 / 2 | [029-a100-80gb-serve-bf16-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39321416205) |
| L4 | fp8 | 512/128, 3 | 43 | 200 / 208 | 393 / 355 | 57.6 / 51.8 | 2.88 / 3 | [031-l4-serve-fp8-short](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39321416205) |
| H100 | bf16 | 2048/256, 10 | 98 | 117 / 101 | 220 / 221 | 16.2 / 13.7 | 9.77 / 10 | [069-h100-serve-qwen7b-bf16-longctx-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
| A100-40GB | bf16 | 1024/256, 5 | 109 | 143 / 145 | 243 / 262 | 22.1 / 22.7 | 4.80 / 5 | [068-a100-40gb-serve-qwen7b-bf16-chat-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
| A100-40GB | bf16 | 512/512, 10 | 256 | 172 / 8092 | 672 / 24076 | 46.3 / 63.1 | 7.30 / 10 | [070-a100-40gb-serve-qwen7b-bf16-offline-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
| H100 | bf16 | 512/512, 16.667 | 256 | 65 / 44 | 88 / 60 | 11.1 / 9.0 | 15.88 / 16.667 | [073-h100-serve-qwen7b-bf16-offline-mixed-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52632604508) |
| A100-40GB | bf16 | 512/512, 7.143 | 256 | 111 / 140 | 174 / 220 | 25.0 / 28.5 | 6.44 / 7.143 | [072-a100-40gb-serve-qwen7b-bf16-offline-mixed-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52632604508) |
| A10G | awq-int4 | 1024/256, 5 | 66 | 121 / 3138 | 205 / 8350 | 24.4 / 55.8 | 4.51 / 5 | [097-a10g-serve-qwen7b-awq-chat-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| H100 | bf16 | 2048/256, 20 | 168 | 64 / 54 | 101 / 69 | 14.3 / 9.9 | 19.69 / 20 | [096-h100-serve-qwen7b-bf16-longctx-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| A100-40GB | bf16 | 1024/256, 5 | 135 | 83 / 60 | 100 / 75 | 15.8 / 14.6 | 4.84 / 5 | [098-a100-40gb-serve-qwen7b-bf16-chat-mixed-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| A10G | awq-int4 | 1024/256, 2.5 | 58 | 114 / 105 | 140 / 165 | 14.7 / 15.1 | 2.44 / 2.5 | [100-a10g-serve-qwen7b-awq-chat-prefix-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52840378091) |
| L4 | awq-int4 | 1024/256, 2.5 | 43 | 152 / 175 | 220 / 284 | 32.0 / 32.8 | 2.39 / 2.5 | [099-l4-serve-qwen7b-awq-chat-prefix-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52840378091) |
| H100 | fp8 | 2048/256, 10 | 106 | 116 / 135 | 292 / 277 | 8.7 / 9.0 | 9.89 / 10 | [102-h100-serve-qwen7b-fp8-longctx-burst](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| A100-80GB | bf16 | 1024/256, 5 | 105 | 197 / 297 | 549 / 646 | 17.6 / 20.0 | 4.87 / 5 | [101-a100-80gb-serve-qwen7b-bf16-chat-burst](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| H100 | bf16 | 1024/256, 5 | 256 | 115 / 103 | 297 / 245 | 7.5 / 7.6 | 4.93 / 5 | [103-h100-serve-qwen7b-bf16-chat-burst10](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| H100 | fp8 | 2048/256, 6.667 | 106 | 93 / 108 | 223 / 204 | 6.5 / 6.8 | 6.59 / 6.667 | [105-h100-serve-qwen7b-fp8-longctx-burst-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52862991646) |
| A100-80GB | bf16 | 1024/256, 2.5 | 99 | 136 / 190 | 367 / 377 | 13.0 / 14.2 | 2.43 / 2.5 | [104-a100-80gb-serve-qwen7b-bf16-chat-burst-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52862991646) |
<!-- END GENERATED: serve_validation -->

## Predicting models we never benchmarked

Everything above was measured on Qwen2.5-7B. To test whether the planner works for other
models, `capacity_planner.transfer` predicts vLLM's behaviour for a new model from that
model's config alone. The per-(GPU, quant) corrections learned on Qwen-7B (TTFT
`c0 + c1 × roofline`, decode `a × roofline + b × batch`, non-KV memory overhead) are
applied to the new model's roofline. Tensor parallelism splits weights, FLOPs and KV
heads across GPUs and adds two NVLink all-reduces per layer.

The two test models differ from Qwen-7B in ways the roofline has to get right:

- **IBM Granite-3.1-8B**: 40 layers instead of 28, twice the KV bytes per token, and a 49k vocabulary.
- **Qwen2.5-32B**: needs FP8, AWQ or two GPUs.

The predictions were frozen in `predictions/transfer.json` and committed before any of
these GPU runs. The table reads only that file, so later changes to the code can't move
the goalposts.

"Worst error" is predicted / measured − 1 at the prompt length or batch where it is largest.
"Transfer" is the method above. "Roofline" is the efficiency-corrected roofline alone.

<!-- BEGIN GENERATED: transfer_check -->
| Model | GPUs | Quant | KV tokens: predicted / measured | Non-KV overhead GiB: Qwen-7B / measured | TTFT ms at 1024: predicted / measured | TTFT worst error: transfer / roofline | Decode step ms at batch 1: predicted / measured | Decode worst error: transfer / roofline | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Granite-3.1-8B-Instruct | L4 | bf16 | 14,521 / 23,824 | 3.15 / 1.78 | 318 / 350 | -13% / -23% | 61.4 / 65.0 | -8% / -8% | [032-l4-vllm-granite8b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Granite-3.1-8B-Instruct | L4 | fp8 | 68,685 / 71,760 | 2.35 / 1.88 | 242 / 234 | -11% / -40% | 32.9 / 38.9 | -15% / -19% | [033-l4-vllm-granite8b-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Granite-3.1-8B-Instruct | A100-40GB | bf16 | 119,379 / 128,784 | 3.26 / 1.88 | 81 / 83 | -10% / -49% | 13.2 / 14.2 | -7% / -22% | [034-a100-40gb-vllm-granite8b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Granite-3.1-8B-Instruct | H100 | bf16 | 355,505 / 360,704 | 3.71 / 2.97 | 29 / 29 | -5% / -44% | 6.6 / 7.0 | -6% / -19% | [035-h100-vllm-granite8b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Granite-3.1-8B-Instruct | H100 | fp8 | 404,229 / 409,168 | 3.74 / 2.98 | 21 / 21 | -5% / -62% | 4.1 / 4.7 | -13% / -37% | [036-h100-vllm-granite8b-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Qwen2.5-32B-Instruct | H100 | fp8 | 153,653 / 147,328 | 3.74 / 5.13 | 76 / 70 | +18% / -48% | 16.6 / 14.5 | +16% / -21% | [037-h100-vllm-qwen32b-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Qwen2.5-32B-Instruct | A100-80GB | awq-int4 | 216,870 / 213,408 | 2.55 / 3.36 | 417 / 368 | +13% / -40% | 16.4 / 14.6 | -26% / -55% | [038-a100-80gb-vllm-qwen32b-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Qwen2.5-32B-Instruct | 2× H100 | bf16 | 319,090 / 319,280 | 3.71 / 3.59 | 58 / 61 | -11% / -37% | 13.2 / 13.7 | -12% / -28% | [039-h100x2-vllm-qwen32b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |
| Qwen2.5-32B-Instruct | 2× A100-80GB | bf16 | 323,595 / 331,664 | 3.48 / 2.40 | 158 / 157 | -32% / -52% | 21.3 / 23.6 | -19% / -42% | [040-a100-80gbx2-vllm-qwen32b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39343215885) |

Across 45 measured TTFT points and 73 decode-step points, the median |error| is 5% (TTFT) and 9% (decode) for the transfer, against 31% and 19% for the roofline alone.
<!-- END GENERATED: transfer_check -->

What the nine runs (032–040) show:

- **The transfer works.** At every setup it predicts TTFT better than the
  efficiency-corrected roofline alone, and decode at least as well. Most of the roofline's
  miss is vLLM behaviour (scheduling, sampling, kernel choice) that depends on the GPU and
  quant much more than on the model, so a fit learned on one model carries over.
- **Weights are easy and KV capacity mostly is.** vLLM loaded within 0.2 GiB of the
  roofline weight size everywhere. The exception is Granite on the L4 in BF16: its non-KV
  overhead was far below Qwen-7B's on the same GPU. Granite's 49k vocabulary, against
  Qwen's 152k, is the likely reason, though two models can't prove it. On a GPU where
  weights fill most of the memory, that difference is a large share of the KV cache, and
  the prediction is conservative there.
- **Tensor parallelism holds up.** On two GPUs, KV capacity and the decode step at
  moderate batches land close. The roofline misses a fixed per-all-reduce latency, which
  shows on short prompts: 2× A100 at 128 tokens is the largest TTFT miss.
- **Quantized kernels are the least certain.** For AWQ on the 32B model, the decode step
  was predicted 11–13% too long at small batches and 26% too short at batch 64. The Qwen-7B AWQ fit already
  had the largest decode errors, and the kernels' compute-bound crossover moves with the
  matrix shapes.

Once a model has been run, the recommender uses the measured curves. Every other
(GPU, quant, 1 or 2 GPUs) is transferred from Qwen-7B and marked as predicted:
`python -m capacity_planner.recommend --model Qwen2.5-32B-Instruct --prompt 1024 --output 256 --rps 5 --ttft-ms 500 --tpot-ms 50`

<!-- BEGIN GENERATED: recommend_other_models -->
**Granite-3.1-8B-Instruct, chat assistant:** 1024-token prompts, 256-token outputs, 5 requests/s, TTFT ≤ 500 ms, TPOT ≤ 50 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A100-80GB | SGLang | bf16 | 1 | 2.69 | 0.117 | 0.584 | 47 (72) | 372 (×1.00) | 36.1 (×1.00) | 327,924 | predicted ² from 052-a100-80gb-sglang-bf16 |
| A100-80GB | vLLM | bf16 | 1 | 2.69 | 0.117 | 0.584 | 51 (70) | 363 (×1.17) | 39.4 (×1.13) | 359,109 | predicted ² from 013-a100-80gb-vllm-bf16 |
| A100-80GB | SGLang | fp8 | 1 | 2.69 | 0.117 | 0.584 | 33 (75) | 372 (×1.00) | 25.1 (×1.00) | 373,678 | predicted ² from 055-a100-80gb-sglang-fp8 |

Not feasible: L4 vLLM bf16 (misses SLO: TPOT 68.3 ms at batch 1).

² never run for this model: curves transferred from the named Qwen2.5-7B run (see "Predicting models we never benchmarked" in docs/benchmarks.md).

**Qwen2.5-32B-Instruct, chat assistant:** 1024-token prompts, 256-token outputs, 5 requests/s, TTFT ≤ 500 ms, TPOT ≤ 50 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2× H100 | vLLM | bf16 | 1 | 8.58 | 0.372 | 1.863 | 41 (89) | 274 (×1.31) | 31.4 (×1.19) | 319,280 | 039-h100x2-vllm-qwen32b-bf16 |
| H100 | vLLM | fp8 | 2 | 8.58 | 0.372 | 1.863 | 17 (67) | 229 (×1.31) | 25.5 (×1.19) | 147,328 | 037-h100-vllm-qwen32b-fp8 |
| 2× H100 | SGLang | bf16 | 1 | 8.58 | 0.372 | 1.863 | 39 (92) | 184 (×1.00) | 29.9 (×1.19) | 282,715 | predicted ² from 053-h100-sglang-bf16 |

Not feasible: A100-80GB vLLM awq-int4 (queueing keeps p90 TTFT above target); A10G vLLM awq-int4 (misses SLO: TTFT 1089 ms at batch 1); L4 vLLM awq-int4 (misses SLO: TTFT 1442 ms at batch 1, TPOT 66.0 ms at batch 1).

² never run for this model: curves transferred from the named Qwen2.5-7B run (see "Predicting models we never benchmarked" in docs/benchmarks.md).

**Qwen3-30B-A3B-Instruct, chat assistant:** 1024-token prompts, 256-token outputs, 5 requests/s, TTFT ≤ 500 ms, TPOT ≤ 50 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H100 | vLLM | bf16 | 1 | 4.29 | 0.186 | 0.931 | 57 (76) | 285 (×1.31) | 43.9 (×1.19) | 137,567 | predicted ² from 014-h100-vllm-bf16 |
| H100 | vLLM | fp8 | 1 | 4.29 | 0.186 | 0.931 | 24 (151) | 163 (×1.31) | 18.3 (×1.19) | 441,835 | predicted ² from 017-h100-vllm-fp8 |
| A100-80GB | vLLM | bf16 | 3 | 8.07 | 0.350 | 1.751 | 15 (30) | 228 (×1.17) | 34.1 (×1.13) | 143,574 | predicted ² from 013-a100-80gb-vllm-bf16 |

² never run for this model: curves transferred from the named Qwen2.5-7B run (see "Predicting models we never benchmarked" in docs/benchmarks.md).

**OLMoE-1B-7B-Instruct, chat assistant:** 1024-token prompts, 256-token outputs, 5 requests/s, TTFT ≤ 500 ms, TPOT ≤ 50 ms.

| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A100-40GB | vLLM | bf16 | 1 | 2.19 | 0.095 | 0.475 | 36 (99) | 182 (×1.25) | 27.6 (×1.28) | 168,323 | predicted ² from 012-a100-40gb-vllm-bf16 |
| A100-80GB | vLLM | bf16 | 1 | 2.69 | 0.117 | 0.584 | 22 (139) | 150 (×1.17) | 16.9 (×1.13) | 467,986 | predicted ² from 013-a100-80gb-vllm-bf16 |
| L4 | vLLM | fp8 | 4 | 2.97 | 0.129 | 0.644 | 12 (23) | 228 (×1.30) | 35.8 (×1.02) | 95,355 | predicted ² from 015-l4-vllm-fp8 |

² never run for this model: curves transferred from the named Qwen2.5-7B run (see "Predicting models we never benchmarked" in docs/benchmarks.md).
<!-- END GENERATED: recommend_other_models -->

### Do those recommendations hold under real load?

The table above checks the raw curves. This checks what a user actually gets: the
recommender's full answer for a model it was never tuned on, under `vllm serve` with
Poisson arrivals. That answer includes the replica count, `max_num_seqs`, and the
queueing model, serving overhead and p90 margins learned from the Qwen-7B serve runs.

Five setups were tested, each the recommender's first or second choice for a README
example workload. Two of them use curves that were only transferred from Qwen-7B, never
measured for that model, and one runs on two GPUs per replica. One replica is
load-tested at its share of the traffic.

The predictions were frozen in `predictions/serve.json` before the runs, and this table
reads only that file. "Targets met" means the measured p90 TTFT and median TPOT are within
the workload's targets.

<!-- BEGIN GENERATED: serve_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Granite-3.1-8B-Instruct | Chat assistant (1 replica) | A100-40GB bf16 | 034-a100-40gb-vllm-granite8b-bf16 | 5, 73 | 157 / 215 | 337 / 364 (-7%) | 337 vs 500 | **no** | 39.3 / 38.9 (50) | yes | [041-a100-40gb-serve-granite8b-bf16-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39352622758) |
| Granite-3.1-8B-Instruct | Chat assistant (1 replica) | A100-80GB bf16 | predicted from 013-a100-80gb-vllm-bf16 | 5, 82 | 139 / 170 | 290 / 316 (-8%) | 309 vs 500 | **no** | 27.7 / 30.0 (50) | yes | [042-a100-80gb-serve-granite8b-bf16-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39352622758) |
| Granite-3.1-8B-Instruct | Long-context interactive (2 replicas) | H100 fp8 | 036-h100-vllm-granite8b-fp8 | 10, 80 | 105 / 113 | 219 / 181 (+21%) | 219 vs 300 | yes | 25.2 / 19.3 (30) | yes | [043-h100-serve-granite8b-fp8-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39352622758) |
| Qwen2.5-32B-Instruct | Chat assistant (1 replica) | H100 fp8 | 037-h100-vllm-qwen32b-fp8 | 5, 86 | 134 / 188 | 260 / 345 (-25%) | 260 vs 500 | **no** | 32.1 / 33.7 (50) | yes | [044-h100-serve-qwen32b-fp8-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39352622758) |
| Qwen2.5-32B-Instruct | Long-context interactive (5 replicas) | 2× H100 fp8 | predicted from 017-h100-vllm-fp8 | 4, 44 | 138 / 151 | 249 / 325 (-23%) | 249 vs 300 | **no** | 17.0 / 20.3 (30) | **no** | [045-h100x2-serve-qwen32b-fp8-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39352622758) |

Over 5 runs, the median |error| is 18% for p50 TTFT, 21% for p90 TTFT and 8% for TPOT.
<!-- END GENERATED: serve_check -->

What the five runs (041–045) show:

- **Four of five recommendations met their targets**, including Granite on an A100-80GB.
  vLLM never ran Granite on that GPU, so its curves came from Qwen-7B. TPOT and the A100
  p90 TTFTs land close.
- **The miss is the H100 safety margin, not the curves.** Both Qwen-32B runs on H100
  had a p90 TTFT about 1.3× the prediction. The ×1.00 H100 margin had been learned from
  Qwen-7B runs only, where the model was conservative, and it didn't carry over to a 4×
  larger model. One of the two runs still had headroom; the long-context one
  (2× H100 per replica) went over its 300 ms target.
- **Fix:** the serving overhead and per-GPU margins now learn from serve runs of every
  model, with each run predicted from the curves the recommender would use for it. The
  H100 margin rises accordingly (see the margin table above). For the README's
  example workloads, this changes only the failed case, which now gets one more replica.
  The frozen table above still shows the predictions as they were before the runs.

**Checking the new H100 margin.** The ×1.28 H100 margin was fitted on runs that included
the two that exposed the problem, so it needs a run it wasn't fitted on. That run is
Qwen-32B on a single H100 (FP8) at the long-context workload. It is a setup and workload
not load-tested before, where the margined p90 lands just under the 300 ms target. Its
prediction was frozen in `predictions/serve-h100-margin.json` before the run.

<!-- BEGIN GENERATED: serve_margin_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen2.5-32B-Instruct | Long-context interactive (21 replicas) | H100 fp8 | 037-h100-vllm-qwen32b-fp8 | 0.952, 20 | 199 / 206 | 229 / 285 (-20%) | 295 vs 300 | yes | 18.5 / 18.4 (30) | yes | [046-h100-serve-qwen32b-fp8-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39377167766) |

Over 1 run, the median |error| is 4% for p50 TTFT, 20% for p90 TTFT and 0% for TPOT.
<!-- END GENERATED: serve_margin_check -->

The margin held. The raw p90 prediction was again about 20% low: for Qwen-32B on H100, the
tail runs about 1.25–1.33× what the queueing model predicts. The ×1.28 margin covered it with
little room to spare. That pattern was consistent across all three Qwen-32B H100 runs,
which makes it a property of this model on this GPU rather than noise. It is also why the
margin is per GPU but learned from every model: a smaller model on the same GPU
(Qwen-7B, Granite) came in under its prediction.

## SGLang vs vLLM (step 6)

The same offline benchmark, run on SGLang v0.5.21 (official image, pinned by digest) for
Qwen2.5-7B on the same GPUs and quantizations. Request settings match the vLLM runs:
context 4096, 256 running requests, prefix caching off, random token-id prompts.

Each engine otherwise keeps its own defaults, which is what a user gets out of the box.
That includes the share of GPU memory each one gives to weights + KV cache: vLLM's
`gpu_memory_utilization`, and SGLang's `mem_fraction_static`, which SGLang picks per GPU.

SGLang reports no per-request first-token time, so its TTFT is the end-to-end latency of
a one-token request on an idle engine. That includes a little more of the request path
than vLLM's queued → first-token. The decode step uses the same two-output-length
difference for both engines.

<!-- BEGIN GENERATED: engine_comparison -->
| GPU | Quant | Memory fraction for weights + KV: vLLM / SGLang | KV tokens: vLLM / SGLang | TTFT ms at 128: vLLM / SGLang | TTFT ms at 1024: vLLM / SGLang | TTFT ms at 4000: vLLM / SGLang | Decode step ms at batch 1: vLLM / SGLang | Largest batch both ran: step ms vLLM / SGLang | Runs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| L4 | awq-int4 | 0.92 / 0.68 | 246,528 / 178,501 | 41 / 59 | 288 / 341 | 1194 / 1491 | 19.0 / 18.1 | 128: 62.1 / 62.3 | [018-l4-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [057-l4-sglang-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| L4 | bf16 | 0.92 / 0.68 | 60,816 / 11,639 | 71 / 126 | 257 / 298 | 1034 / 1056 | 56.5 / 56.0 | 16: 60.9 / 60.5 | [006-l4-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39222305725) · [049-l4-sglang-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39393658297) |
| L4 | fp8 | 0.92 / 0.68 | 190,512 / 122,114 | 44 / 72 | 190 / 198 | 836 / 785 | 34.5 / 31.8 | 128: 63.7 / 62.7 | [015-l4-vllm-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [054-l4-sglang-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| A10G | awq-int4 | 0.92 / 0.68 | 246,480 / 177,846 | 32 / 43 | 228 / 255 | 907 / 999 | 10.8 / 10.0 | 128: 45.9 / 45.8 | [019-a10g-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [058-a10g-sglang-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| A10G | bf16 | 0.92 / 0.68 | 60,512 / 10,625 | 41 / 73 | 211 / 258 | 928 / 944 | 32.4 / 31.7 | 8: 33.4 / 33.4 | [011-a10g-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223773836) · [050-a10g-sglang-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| A100-40GB | bf16 | 0.92 / 0.82 | 360,528 / 333,296 | 20 / 29 | 68 / 78 | 255 / 261 | 12.2 / 11.1 | 256: 26.5 / 27.7 | [012-a100-40gb-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [061-a100-40gb-sglang-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39399774264) |
| A100-80GB | awq-int4 | 0.92 / 0.83 | 1,231,408 / 1,123,204 | 16 / 19 | 91 / 83 | 359 / 321 | 4.8 / 3.5 | 256: 33.0 / 27.5 | [020-a100-80gb-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [059-a100-80gb-sglang-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| A100-80GB | bf16 | 0.92 / 0.83 | 1,045,408 / 956,292 | 15 / 26 | 68 / 82 | 260 / 290 | 10.1 / 9.5 | 256: 25.9 / 28.7 | [013-a100-80gb-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223773836) · [052-a100-80gb-sglang-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| A100-80GB | fp8 | – / 0.83 | – / 1,061,837 | – / 21 | – / 85 | – / 327 | – / 5.6 | – | [055-a100-80gb-sglang-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| H100 | awq-int4 | 0.92 / 0.83 | 1,203,072 / 1,118,863 | 8 / 13 | 25 / 48 | 96 / 188 | 4.2 / 2.7 | 256: 11.6 / 16.1 | [021-h100-vllm-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [060-h100-sglang-awq-int4](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| H100 | bf16 | 0.92 / 0.83 | 1,035,104 / 951,951 | 9 / 14 | 24 / 29 | 91 / 97 | 6.1 / 5.4 | 256: 11.6 / 11.3 | [014-h100-vllm-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [053-h100-sglang-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
| H100 | fp8 | 0.92 / 0.83 | 1,149,168 / 1,062,434 | 7 / 11 | 18 / 20 | 68 / 67 | 4.2 / 3.3 | 256: 9.7 / 9.7 | [017-h100-vllm-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39223120807) · [056-h100-sglang-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39394458417) |
<!-- END GENERATED: engine_comparison -->

What the two engines do differently with the same model and GPU (runs 049–061):

- **Decode is close.** At batch 1 SGLang's step is equal or faster everywhere, most
  clearly with quantized weights (FP8 and AWQ on H100 and A100). At large batches the
  engines trade places: SGLang is slower with AWQ on H100 and BF16 on A100-80GB, and
  faster with AWQ on A100-80GB.
- **TTFT has a fixed extra cost on SGLang.** The cost is largest for short prompts and
  mostly fades by 4,000 tokens for BF16 and FP8 (at most 12% there). Part of it is measurement: SGLang's TTFT covers
  its whole request path. AWQ is the exception: SGLang's 4,000-token prefill is about
  twice vLLM's on H100 and 10–25% slower on L4 and A10G.
- **SGLang keeps more memory free by default.** On 24 GB cards (L4, A10G) its default
  memory fraction is far below vLLM's, which leaves about 5–6× fewer KV tokens in BF16.
  That is why BF16 on those cards can only run small batches in SGLang. On 40 and 80 GB
  cards SGLang holds 7–9% fewer.
- **FP8 on A100 works in SGLang.** It failed at startup in vLLM 0.30 (runs 016, 022), so
  SGLang adds a configuration vLLM couldn't run.
- One SGLang A100-40GB run (051) landed on an 80 GB card. Results whose GPU memory doesn't
  match the requested GPU are now left out of every table and fit, and 061 replaced it.

The recommender now picks the engine too. Each SGLang config is evaluated like a vLLM one,
and on equal cost a load-tested engine wins.

The same correction fits as for vLLM (TTFT = c0 + c1 × roofline, decode = a × roofline + b × batch), for SGLang:

<!-- BEGIN GENERATED: calibration_fits_sglang -->
| GPU | Quant | TTFT c0 (ms) | TTFT c1 | TTFT max error | Decode a | Decode b (µs/seq) | Decode max error | Run |
|---|---|---:|---:|---:|---:|---:|---:|---|
| L4 | awq-int4 | -7.9 | 1.42 | 37% | 0.81 | 229 | 5% | 057-l4-sglang-awq-int4 |
| L4 | bf16 | 63.9 | 0.93 | 6% | 0.96 | 124 | 2% | 049-l4-sglang-bf16 |
| L4 | fp8 | 22.6 | 1.36 | 7% | 0.94 | 104 | 2% | 054-l4-sglang-fp8 |
| A10G | awq-int4 | 13.1 | 1.37 | 4% | 0.82 | 197 | 14% | 058-a10g-sglang-awq-int4 |
| A10G | bf16 | 41.4 | 1.26 | 10% | 1.04 | 128 | 1% | 050-a10g-sglang-bf16 |
| A100-40GB | bf16 | 16.4 | 1.15 | 3% | 1.10 | 35 | 12% | 061-a100-40gb-sglang-bf16 |
| A100-80GB | awq-int4 | 7.6 | 1.43 | 11% | 1.40 | 34 | 28% | 059-a100-80gb-sglang-awq-int4 |
| A100-80GB | bf16 | 14.5 | 1.26 | 2% | 1.12 | 47 | 7% | 052-a100-80gb-sglang-bf16 |
| A100-80GB | fp8 | 8.7 | 1.45 | 14% | 1.24 | 42 | 13% | 055-a100-80gb-sglang-fp8 |
| H100 | awq-int4 | 4.5 | 2.60 | 21% | 1.65 | 29 | 22% | 060-h100-sglang-awq-int4 |
| H100 | bf16 | 6.9 | 1.28 | 5% | 1.12 | 7 | 11% | 053-h100-sglang-bf16 |
| H100 | fp8 | 6.0 | 1.64 | 3% | 1.27 | 6 | 17% | 056-h100-sglang-fp8 |
<!-- END GENERATED: calibration_fits_sglang -->

### Do SGLang's recommendations hold under load?

Before these runs SGLang had no load tests, so its recommendations borrowed vLLM's serving
overhead and p90 margins. Four SGLang recommendations, the recommender's top SGLang choice for each
workload, were load-tested with SGLang's own server and load tool:

- Qwen-7B, chat, on A100-40GB.
- Qwen-7B, long context, on H100 BF16.
- Qwen-7B, offline batch, on H100 FP8, at 25 req/s per replica.
- Granite-8B, chat, on A100-40GB. Its curves are only transferred from Qwen-7B's SGLang
  run.

Predictions were frozen in `predictions/serve-sglang.json` before the runs.

<!-- BEGIN GENERATED: serve_sglang_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | Chat assistant (1 replica) | A100-40GB bf16 (SGLang) | 061-a100-40gb-sglang-bf16 | 5, 93 | 142 / 117 | 272 / 214 (+27%) | 286 vs 500 | yes | 23.8 / 25.4 (50) | yes | [062-a100-40gb-sglang-serve-qwen7b-bf16-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39400553348) |
| Qwen2.5-7B-Instruct | Long-context interactive (2 replicas) | H100 bf16 (SGLang) | 053-h100-sglang-bf16 | 10, 96 | 114 / 82 | 223 / 184 (+21%) | 286 vs 300 | yes | 16.9 / 14.3 (30) | yes | [063-h100-sglang-serve-qwen7b-bf16-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39400553348) |
| Qwen2.5-7B-Instruct | Offline batch generation (2 replicas) | H100 fp8 (SGLang) | 056-h100-sglang-fp8 | 25, 256 | 68 / 36 | 104 / 46 (+128%) | 133 vs 5000 | yes | 11.3 / 13.5 (200) | yes | [064-h100-sglang-serve-qwen7b-fp8-offline](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39400553348) |
| Granite-3.1-8B-Instruct | Chat assistant (1 replica) | A100-40GB bf16 (SGLang) | predicted from 061-a100-40gb-sglang-bf16 | 5, 70 | 182 / 287 | 395 / 1394 (-72%) | 415 vs 500 | **no** | 40.9 / 49.1 (50) | **no** | [065-a100-40gb-sglang-serve-granite8b-bf16-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/39400553348) |

Over 4 runs, the median |error| is 38% for p50 TTFT, 49% for p90 TTFT and 16% for TPOT.
<!-- END GENERATED: serve_sglang_check -->

What the four runs (062–065) and two follow-ups (066–067) show:

- **The three Qwen-7B recommendations met their targets with room to spare.** TTFT came in
  well under the prediction because the borrowed vLLM serving overhead counted part of the
  request path twice. SGLang's offline TTFT already includes it.
- **The Granite recommendation missed badly**: p90 TTFT 1.4 s against a 500 ms target,
  with TPOT 20% over the prediction. The cause is in SGLang's defaults, not the transfer.
  - SGLang records decode CUDA graphs only up to a batch size set by GPU memory: 32 on
    35–60 GB cards like the A100-40GB, 48 on 24 GB cards, 256 on 80 GB cards (v0.5.21,
    `memory_hook.py`).
  - Past that limit each decode step runs without graphs. For Granite's 40 layers on an
    A100-40GB that took the step from 17.7 ms at batch 32 to 43.5 ms at batch 64 (run 067).
  - Run 067 was measured offline after the miss. Below the limit, the transferred curves
    were within about 10% of it, except TTFT at 128 tokens (−16%). Its KV size matched to
    0.3%.
  - The recommendation had about 55 requests running at once, past the limit, so every
    step paid the extra cost.
- **Fix:** SGLang configs are only used up to their CUDA-graph limit. That holds for the
  measured curves too, because interpolating across the jump would hide it.
  - Serve runs with more slots than that (062, 065) are left out of SGLang's calibration.
  - SGLang uses its own serving overhead. On GPUs without an SGLang load test it takes
    vLLM's p90 margin for that GPU.
  - The recommender now sends Granite chat on SGLang to an A100-80GB, where the limit is
    256, instead of an A100-40GB.
- Run 066 asked for an A100-40GB, landed on an 80 GB card, and is left out. 067 replaced
  it.

<!-- BEGIN GENERATED: sglang_calibration -->
SGLang serving overhead **9.8 ms** (median measured − predicted p50 TTFT), from 3 serve runs within the CUDA-graph limit (measured / predicted p90: 063-h100-sglang-serve-qwen7b-bf16-longctx ×0.97, 064-h100-sglang-serve-qwen7b-fp8-offline ×0.64, 071-a100-80gb-sglang-serve-qwen7b-bf16-chat-mixed ×0.78). p90 margins: L4 ×1.30, H100 ×1.00, A100-40GB ×1.25, A10G ×1.17, A100-80GB ×1.00; GPUs without an SGLang serve run take vLLM's margin for that GPU.
<!-- END GENERATED: sglang_calibration -->

## Mixed prompt and output lengths (step 8)

Until step 8 every request in a workload had the same prompt and output length. Real
traffic mixes short and long requests, and the planner now models that. A workload can
carry a joint (prompt, output) length distribution:

- a uniform range, as `vllm bench serve` draws it (`--range-ratio`);
- a log-normal shape around the means (`--prompt-cv`, `--output-cv`);
- or observed pairs from request logs (`--lengths FILE`).

The spread enters the queueing model where lengths matter:

- **Throughput** follows the means.
- **The decode step** sees the output-weighted mean context.
- **The slot queue's** Allen-Cunneen factor uses the variance of the slot service time,
  which was zero for fixed lengths.
- **The prefill queue** becomes M/G/1 (Pollaczek-Khinchine).
- **p90 TTFT** is taken over the mixture of each request's own prefill plus both waits.

With one length, every formula reduces to the step 3–6 model, so no earlier number moved.

Four setups are load-tested with uniform spreads (±90%, or ±75% where ±90% would pass the
benchmark server's 4,096-token context). Each prediction was frozen in
`predictions/serve-mixed.json` before the runs. Next to it is what a fixed-length planner
predicts for the same replica and load, from the means alone.

<!-- BEGIN GENERATED: serve_mixed_check -->
| Workload | Replica | Lengths sent: prompt mean (CV) / output mean (CV) | Load (req/s, max_num_seqs) | TTFT ms p50: spread-aware / fixed-length / measured | TTFT ms p90: spread-aware / fixed-length / measured | TPOT ms: spread-aware / fixed-length / measured | Targets met | Run |
|---|---|---|---|---:|---:|---:|---|---|
| Chat assistant ±90% | A100-40GB bf16 | 1060 (–) / 258 (–) | 5, 109 | 151 / 132 / 145 | 250 / 230 / 262 | 22.1 / 22.0 / 22.7 | yes | [068-a100-40gb-serve-qwen7b-bf16-chat-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
| Long-context interactive ±75% | H100 bf16 | 2085 (–) / 260 (–) | 10, 98 | 124 / 109 / 101 | 227 / 210 / 221 | 16.2 / 16.1 / 13.7 | yes | [069-h100-serve-qwen7b-bf16-longctx-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
| Offline batch generation ±90% | A100-40GB bf16 | 523 (–) / 522 (–) | 10, 256 | 179 / 133 / 8092 | 679 / 261 / 24076 | 46.3 / 38.9 / 63.1 | **no** | [070-a100-40gb-serve-qwen7b-bf16-offline-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
| Chat assistant ±90% | A100-80GB bf16 (SGLang) | 1004 (–) / 255 (–) | 5, 97 | 136 / 111 / 119 | 273 / 251 / 212 | 21.2 / 21.2 / 18.1 | yes | [071-a100-80gb-sglang-serve-qwen7b-bf16-chat-mixed](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52629777352) |
<!-- END GENERATED: serve_mixed_check -->

What the four runs (068–071) show:

- **Three of four met their targets.** On the two vLLM runs that kept up, the spread-aware
  p90 TTFT landed within 5% of the measurement, and the fixed-length prediction within 12%.
  At these loads the two models differ by only 10–20 ms, so modelling the spread matters
  less here than the other error sources. On the SGLang run both predicted high.
- **The offline batch replica fell behind.** It was planned at 93% of its slots. Time per
  output token came in at 63 ms against 46 predicted; the fixed-length model's 39 ms was
  further off. That cut capacity to 7.3 of the 10 offered requests per second, and the
  queue grew for the whole run: p90 TTFT reached 24 s.
  - The step between tokens (median ITL 29.5 ms) was close to the offline measurement.
    The extra time per token came from other requests' prefills interleaving with ~256
    decodes, which cost more than idle-engine prefills predict.
  - The planner had a safety margin on p90 TTFT but none on TPOT. Near saturation, a
    TPOT error turns straight into a queue that never drains.
- **Fix: a TPOT margin.** The planner now learns a TPOT margin per GPU and engine (worst
  measured ÷ predicted median TPOT over the serve runs, at least 1) and sizes queues with
  TPOT × margin.
  - A run that completed under 85% of its offered rate is left out of the TTFT margins:
    its tail measures a capacity failure, which the TPOT margin now covers.
  - Only 070 is affected. Every other run completed at least 90%.
- vLLM's load tool records per-request lengths only with `--save-detailed`, which these
  runs did not pass. Their "lengths sent" are means from the token totals. Later runs
  record the spread too.

**Checking the TPOT margin.** Two runs the margin wasn't fitted on: the offline workload on
the A100-40GB at the replica count the planner now gives it, and the planner's cheapest
choice for that workload, on H100. Predictions were frozen in
`predictions/serve-mixed-holdout.json` before the runs.

<!-- BEGIN GENERATED: serve_mixed_holdout -->
| Workload | Replica | Lengths sent: prompt mean (CV) / output mean (CV) | Load (req/s, max_num_seqs) | TTFT ms p50: spread-aware / fixed-length / measured | TTFT ms p90: spread-aware / fixed-length / measured | TPOT ms: spread-aware / fixed-length / measured | Targets met | Run |
|---|---|---|---|---:|---:|---:|---|---|
| Offline batch generation ±90% | A100-40GB bf16 | 529 (0.51) / 514 (0.51) | 7.143, 256 | 118 / 105 / 140 | 181 / 166 / 220 | 25.0 / 23.8 / 28.5 | yes | [072-a100-40gb-serve-qwen7b-bf16-offline-mixed-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52632604508) |
| Offline batch generation ±90% | H100 bf16 | 523 (0.51) / 508 (0.54) | 16.667, 256 | 72 / 67 / 44 | 95 / 89 / 60 | 11.1 / 10.5 / 9.0 | yes | [073-h100-serve-qwen7b-bf16-offline-mixed-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52632604508) |
<!-- END GENERATED: serve_mixed_holdout -->

Both held:

- **The A100-40GB replica now kept up.** The planner gives it 7 replicas (was 5), at 7.1
  req/s each. The busiest moment had 139 requests in flight out of 256 slots. TPOT was only
  14% over the raw prediction, where the margin allows 36%. So the margin is cautious at this
  load: 7 replicas is safe, and 6 might have been enough.
- **The planner's cheapest choice for the workload (3× H100) had room to spare.**
- Both runs recorded the lengths they sent: means within 4% of the plan, CVs 0.51–0.54
  against 0.52.

## Mixture-of-experts models (step 9)

A mixture-of-experts (MoE) layer replaces the MLP with many expert MLPs, and a router sends
each token to a few of them. The roofline now models that:

- **Memory holds every expert.** Parameter counts match the checkpoints exactly: Qwen3-30B-A3B
  has 30.53B parameters, 3.35B of them active per token; OLMoE-1B-7B has 6.92B, 1.28B active.
- **Compute follows the active parameters.**
- **Memory reads depend on the batch.** A forward pass over N tokens reads the shared weights
  plus, per MoE layer, the experts those tokens route to. With E experts, k chosen per token,
  and routing treated as uniform, that is E (1 − (1 − k/E)^N) experts. One token reads k of
  them; a long prompt or a big batch reads nearly all.

So an MoE model's decode step should start far below a dense model of the same size and climb
with the batch until every expert is read. Predictions for two MoE models use the same
corrections learned on dense Qwen2.5-7B, and were frozen in `predictions/transfer-moe.json`
before the runs:

- **Qwen3-30B-A3B-Instruct-2507:** 128 experts, 8 per token.
- **OLMoE-1B-7B-0125-Instruct:** 64 experts, 8 per token.

<!-- BEGIN GENERATED: transfer_check_moe -->
| Model | GPUs | Quant | KV tokens: predicted / measured | Non-KV overhead GiB: Qwen-7B / measured | TTFT ms at 1024: predicted / measured | TTFT worst error: transfer / roofline | Decode step ms at batch 1: predicted / measured | Decode worst error: transfer / roofline | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-30B-A3B-Instruct | H100 | bf16 | 137,567 / 137,280 | 3.71 / 3.78 | 30 / 38 | +63% / -54% | 2.7 / 4.3 | +192% / +152% | [079-h100-vllm-qwen3moe30b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52643309680) |
| Qwen3-30B-A3B-Instruct | H100 | fp8 | 441,835 / 446,848 | 3.74 / 3.29 | 22 / 48 | +61% / -77% | 2.0 / 4.1 | +109% / -66% | [075-h100-vllm-qwen3moe30b-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52635122336) |
| Qwen3-30B-A3B-Instruct | A100-80GB | bf16 | 143,574 / 155,504 | 3.48 / 2.43 | 46 / 71 | +49% / -55% | 4.4 / 7.2 | +170% / +134% | [076-a100-80gb-vllm-qwen3moe30b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52635122336) |
| OLMoE-1B-7B-Instruct | L4 | bf16 | 37,251 / 49,488 | 3.15 / 1.76 | 64 / 97 | -34% / -45% | 10.0 / 10.4 | +107% / +98% | [077-l4-vllm-olmoe7b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52635122336) |
| OLMoE-1B-7B-Instruct | A100-80GB | bf16 | 467,986 / 480,224 | 3.48 / 2.09 | 15 / 28 | -46% / -68% | 1.7 / 2.8 | +78% / -45% | [078-a100-80gb-vllm-olmoe7b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52635122336) |

Across 25 measured TTFT points and 39 decode-step points, the median |error| is 34% (TTFT) and 49% (decode) for the transfer, against 45% and 42% for the roofline alone.
<!-- END GENERATED: transfer_check_moe -->

### What the first MoE runs showed

- **Memory held.** Predicted KV caches were within 0–8% on four setups, and 25% low (the safe
  side) for OLMoE on the L4.
- **Speed did not.** The dense Qwen-7B corrections missed by a median 34% (TTFT) and 49% (decode),
  no better than the roofline alone. (Run 078's batch-2 decode step came out negative, a failed
  difference of two noisy timings, and is left out.)
- **The prompts were part of the problem.** Run 074 hung (see below) and was rerun as 079. In it,
  Qwen3-30B-A3B on an H100 decoded a batch of 128 in 12.8 ms per step. Reading all 61 GB of its
  experts takes at least 18.2 ms at that GPU's datasheet bandwidth, so the batch cannot have read
  every expert. The offline bench feeds random token ids, and on such input the router keeps
  choosing a few experts.

### Random prompts vs English text

The `vllm-text` suite runs the same grid with prompts cut at random offsets from English
text: the validation split of [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories),
pinned to a dataset revision. These are short stories generated by GPT-3.5 and GPT-4 with a small
vocabulary, not human writing or real user prompts. Decode step in ms:

| Setup | Batch 1 | Batch 32 | Batch 128 | Read every expert once |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B, H100 BF16: random (079) / text (080) | 4.3 / 4.3 | 9.1 / 12.7 | 12.8 / 20.0 | 18.2 |
| OLMoE-1B-7B, A100-80GB BF16: random (078) / text (081) | 2.8 / 2.8 | 6.6 / 10.0 | 16.1 / 16.3 | 6.8 |

The gap depends on the model and the batch size. At batch 128 random tokens cut the decode step by
36% on Qwen3-30B-A3B but only 1% on OLMoE; at batch 32 they cut it by 28% and 34%.

With text the large batch takes long enough to read every expert, as uniform routing assumes. Mid-
size batches still touch fewer experts than uniform routing predicts (12.7 ms at batch 32 against
a roofline of 19.5), because tokens of related text pick overlapping experts. TinyStories is
unusually uniform, so varied traffic probably sits between the two; the planner keeps uniform
routing, the safe bound. MoE models are now benchmarked with this text only. Their random-prompt
runs stay in `results/` but are not used for planning.

### An MoE correction, tested on held-out setups

The dense corrections fit MoE poorly in two ways. Decode has a fixed cost per step that the
dense fit lacks. Prefill above 512 tokens jumps by a step dense models don't show. A guess at
why, not checked: 512 tokens is vLLM's largest CUDA-graph capture size, and an MoE layer launches
more kernels, so running uncaptured costs it more. One correction, shared by every GPU, was
fitted on runs 080–081 (`transfer.moe_fit`):

    TTFT(p)        = roofline memory + c1 × roofline compute + c0 + jump × [p > 512]
    decode step(B) = roofline(B), experts read under uniform routing, + c

The fitted values were c1 = 1.19, c0 = 0.7 ms, jump = 14.3 ms, and c = 1.6 ms. Predictions for
three setups with no text run were frozen in `predictions/transfer-moe-text.json` before
runs 082–084:

<!-- BEGIN GENERATED: transfer_check_moe_text -->
| Model | GPUs | Quant | KV tokens: predicted / measured | Non-KV overhead GiB: Qwen-7B / measured | TTFT ms at 1024: predicted / measured | TTFT worst error: transfer / roofline | Decode step ms at batch 1: predicted / measured | Decode worst error: transfer / roofline | Run |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3-30B-A3B-Instruct | H100 | fp8 | 441,835 / 446,848 | 3.74 / 3.29 | 31 / 62 | -51% / -82% | 3.0 / 4.2 | -28% / -66% | [082-h100-vllm-text-qwen3moe30b-fp8](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52817504042) |
| Qwen3-30B-A3B-Instruct | A100-80GB | bf16 | 143,574 / 155,504 | 3.48 / 2.43 | 78 / 71 | +28% / -55% | 5.5 / 7.5 | +56% / +48% | [083-a100-80gb-vllm-text-qwen3moe30b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52817504042) |
| OLMoE-1B-7B-Instruct | L4 | bf16 | 37,251 / 49,488 | 3.15 / 1.76 | 120 / 94 | +27% / -43% | 11.8 / 10.4 | +21% / +17% | [084-l4-vllm-text-olmoe7b-bf16](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52817504042) |

Across 15 measured TTFT points and 23 decode-step points, the median |error| is 21% (TTFT) and 18% (decode) for the transfer, against 42% and 16% for the roofline alone.
<!-- END GENERATED: transfer_check_moe_text -->

- **TTFT improved:** a median error of 21%, against 42% for the roofline alone. On the A100 and
  L4 the correction overshot by up to 28%, the safe side.
- **H100 FP8 prefill was badly under-predicted:** 62 ms measured at 1,024–2,048 tokens against
  31–37 ms predicted. FP8 Qwen3-30B-A3B prefilled more slowly than BF16 on the same GPU (62 vs
  51 ms at 1,024 tokens), so the MoE kernels gain nothing from FP8 tensor cores here. Treating
  FP8 MoE prefill as BF16 compute only cut the leave-one-out median error from 20% to 18%, so
  that change was not made. One FP8 run is too little to model it.
- **Decode was no better than the roofline:** median errors of 18% and 16%. Small batches were
  under-predicted by up to 28% (the fixed cost differs by GPU). Mid-size batches were
  over-predicted by up to 56%, from uniform routing.

**What the planner did after step 9** (step 10 below replaced the safety factors). The correction
was refitted on all five text runs
(c1 = 0.98, c0 = 0.6 ms, jump = 23.3 ms, c = 2.0 ms). On top of the per-GPU serve margins it
added two MoE safety factors, each the worst under-prediction when every run is predicted by a
fit of the other four: ×2.03 on TTFT and ×1.38 on TPOT. MoE recommendations were therefore
deliberately cautious. They are planned for vLLM only: SGLang has no MoE evidence.

### Lost run 074

Run 074 hung until GitHub cancelled the job at its 75-minute timeout, which left no record. It
started together with run 075, which used the same weights and spent 224 s downloading them into
the shared volume; concurrent downloads of one repository are the likely cause, though its log
was not kept. It is in the ledger by hand at its worst case, 30 minutes of H100 time ($2.17).
The workflow now downloads each model once before the GPU jobs, and the launcher stops itself
before GitHub's timeout, so a stuck run still records what it cost.

## MoE plans under load (step 10)

Step 9 left MoE recommendations with large safety factors (×2.03 on TTFT, ×1.38 on TPOT) learned
from offline runs only. This step load-tests the recommender's top single-GPU pick for four MoE
workloads under `vllm serve`. Prompts are English text, from vLLM's own
`create_txt_slices_dataset` cutting the pinned TinyStories text to each request's length.
Predictions were frozen in `predictions/serve-moe.json` before the runs. The margin column is the
per-GPU serve margin times the MoE factor.

<!-- BEGIN GENERATED: serve_moe_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen3-30B-A3B-Instruct | Chat assistant (1 replica) | H100 fp8 | predicted from 017-h100-vllm-fp8 | 5, 91 | 96 / 74 | 125 / 128 (-2%) | 326 vs 500 | yes | 12.7 / 10.4 (50) | yes | [089-h100-serve-text-qwen3moe30b-fp8-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52828511750) |
| Qwen3-30B-A3B-Instruct | Long-context interactive (8 replicas) | H100 fp8 | predicted from 017-h100-vllm-fp8 | 2.5, 28 | 94 / 64 | 100 / 107 (-7%) | 260 vs 300 | yes | 6.0 / 7.0 (30) | yes | [090-h100-serve-text-qwen3moe30b-fp8-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52828511750) |
| OLMoE-1B-7B-Instruct | Chat assistant (1 replica) | A100-80GB bf16 | predicted from 013-a100-80gb-vllm-bf16 | 5, 95 | 99 / 47 | 132 / 68 (+95%) | 282 vs 500 | yes | 13.7 / 9.5 (50) | yes | [091-a100-80gb-serve-text-olmoe7b-bf16-chat](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52828511750) |
| OLMoE-1B-7B-Instruct | Offline batch generation (5 replicas) | A100-80GB bf16 | predicted from 013-a100-80gb-vllm-bf16 | 10, 256 | 77 / 66 | 97 / 80 (+22%) | 209 vs 5000 | yes | 17.3 / 17.4 (200) | yes | [092-a100-80gb-serve-text-olmoe7b-bf16-offline](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52828511750) |

Over 4 runs, the median |error| is 39% for p50 TTFT, 15% for p90 TTFT and 19% for TPOT.
<!-- END GENERATED: serve_moe_check -->

Runs 085–088 failed before measuring any load: `vllm bench serve`'s custom dataset reads the
prompt file with pandas, which the vLLM image leaves out. Its prompt files were written. The
image now installs pandas, and 089–092 reran them with the same parameters ($1.01 lost).

**Every recommendation met its targets, with room to spare.**

- The raw p90 TTFT predictions, before any margin, were within 2–7% on the H100 FP8 runs and too
  high on the A100-80GB runs (+22% and +95%), the safe side.
- The p50s were predicted 18–112% high. MoE requests spent less time in serving overhead than
  the dense median (42 ms) assumed.
- TPOT was predicted between 44% high (091) and 14% low (090, 7.0 ms measured against 6.0). The
  H100's serve margin (×1.19) covers the low one.
- Measured p90s were 2–4× under p90 × margin. The step 9 safety factors (×2.03 TTFT, ×1.38
  TPOT) came from offline runs, where H100 FP8 prefill was badly under-predicted. Under load it
  was not, and the per-GPU serve margins alone would have covered all four runs.

**What the planner does now.**

- MoE plans no longer carry the offline factors. `transfer.MoEFit` still reports them.
- Text-prompt serve runs of MoE models join the serve calibration like any other model's. That
  moved the shared serving overhead from 42.0 to 36.6 ms, and the per-GPU p90 margins by
  +0.01–0.04 (H100 ×1.29 → ×1.31). No MoE run raised a margin.
- MoE plans got cheaper. Long-context Qwen3-30B-A3B went from 8 × H100 FP8 ($31.59/hr) to
  2 × 2-GPU H100 FP8 ($15.80/hr); long-context and offline OLMoE from $11.85 to $7.90/hr.
- Those cheaper picks included 2-GPU (tensor-parallel) MoE replicas, which no MoE model had run.
  They failed their check (below), so MoE models are now planned on one GPU per replica.

### Two-GPU MoE replicas

The cheaper plans split each Qwen3-30B-A3B replica over two H100s (tensor parallel), a setup no
MoE model had run. Predictions for the recommender's long-context and offline picks were frozen
in `predictions/serve-moe-tp2.json` before the runs:

<!-- BEGIN GENERATED: serve_moe_tp2_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen3-30B-A3B-Instruct | Long-context interactive (2 replicas) | 2× H100 fp8 | predicted from 017-h100-vllm-fp8 | 10, 103 | 82 / 123 | 134 / 178 (-25%) | 176 vs 300 | **no** | 12.2 / 18.1 (30) | yes | [093-h100x2-serve-text-qwen3moe30b-fp8-longctx](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52832133721) |
| Qwen3-30B-A3B-Instruct | Offline batch generation (2 replicas) | 2× H100 fp8 | predicted from 017-h100-vllm-fp8 | 25, 256 | 58 / 22037 | 78 / 38032 (-100%) | 102 vs 5000 | **no** | 11.5 / 27.3 (200) | **no** | [094-h100x2-serve-text-qwen3moe30b-fp8-offline](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52832133721) |

Over 2 runs, the median |error| is 66% for p50 TTFT, 62% for p90 TTFT and 45% for TPOT.
<!-- END GENERATED: serve_moe_tp2_check -->

**Both missed, and one fell over.**

- **094, offline batch at 25 req/s:** the replica completed only 17.8 req/s (71%), and p90 TTFT
  reached 38 s. It generated 9,121 tokens/s with up to 256 requests in flight, about 28 ms per
  decode step. The prediction for two GPUs was 10.5 ms, and the one-GPU prediction (18.5 ms;
  run 082 measured 19.6 ms offline) is faster than what two GPUs delivered.
- **093, long context at 10 req/s:** it met its targets, but TPOT was 18.1 ms against 12.2
  predicted. Its p90 TTFT (178 ms) was just over p90 × margin (176 ms).

So tensor parallelism did not speed this MoE model up the way the roofline assumes: half the
weights and KV cache per GPU, plus the all-reduce traffic. A guess at why, not checked: splitting
every expert's 768-wide projections in two leaves very small matrix multiplies, and each of the
48 layers adds two all-reduces.

**What the planner does now.** MoE models are planned on one GPU per replica
(`transfer.candidate_configs`) until tensor-parallel MoE is benchmarked and modelled. The
long-context and offline picks for Qwen3-30B-A3B become 4 × H100 FP8 ($15.80/hr). Runs 093–094
match no config the planner offers, so they don't feed the serve calibration.

### The one-GPU offline pick under heavy load

The new offline pick for Qwen3-30B-A3B runs one H100 FP8 per replica at 12.5 req/s with 256
slots, the kind of load where the 2-GPU replica fell behind. Its prediction was frozen in
`predictions/serve-moe-offline.json` before the run:

<!-- BEGIN GENERATED: serve_moe_offline_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen3-30B-A3B-Instruct | Offline batch generation (4 replicas) | H100 fp8 | predicted from 017-h100-vllm-fp8 | 12.5, 256 | 74 / 93 | 105 / 124 (-16%) | 137 vs 5000 | yes | 19.4 / 20.7 (200) | yes | [095-h100-serve-text-qwen3moe30b-fp8-offline](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52834610361) |

Over 1 run, the median |error| is 20% for p50 TTFT, 16% for p90 TTFT and 6% for TPOT.
<!-- END GENERATED: serve_moe_offline_check -->

**It held.** The replica completed 11.85 of 12.5 req/s (95%, where 094 managed 71%) with up to
175 requests in flight. p90 TTFT was 124 ms against 105 predicted (137 with the margin), and TPOT
20.7 ms against 19.4, both far inside the targets. One GPU per MoE replica stays the plan. Run 095
now feeds the serve calibration like the other one-GPU MoE runs; it raised no margin.

## Shared prompt prefixes (step 11)

Many apps send the same long system prompt with every request. With prefix caching on, the
engine keeps that prefix's KV cache and reuses it, so each request only prefills its own tokens.

**The model.**

- **Prefill:** a request whose first `s` of `p` tokens are cached runs the linear layers and
  writes KV for the `p − s` new tokens only, but their attention still covers all `p`, and the
  cached KV is read (`roofline.prefill(..., cached=s)`). The measured TTFT curves have no cache
  hits, so a hit is priced as the uncached prompt length whose roofline prefill takes as long.
  That keeps the curve's fixed costs. vLLM caches whole 16-token blocks, so `s` is rounded down
  to a multiple of 16.
- **KV memory:** the shared prefix is held once per replica, not once per request.
- **Decode:** unchanged. Every request still reads its whole context, prefix included, at each
  step. If vLLM's kernels read the shared prefix once per batch, this is conservative.
- The warm-up of each load test uses other prompts and another prefix (seed 1), so the measured
  run starts with its prefix uncached, as a fresh replica would.

**The check.** Three of the recommender's picks, with predictions frozen in
`predictions/serve-prefix.json` before the runs (Qwen2.5-7B, random-token prompts behind a
random shared prefix):

<!-- BEGIN GENERATED: serve_prefix_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | Long-context interactive (1 replica) | H100 bf16 | 014-h100-vllm-bf16 | 20, 168 | 66 / 54 | 102 / 69 (+47%) | 134 vs 300 | yes | 14.3 / 9.9 (30) | yes | [096-h100-serve-qwen7b-bf16-longctx-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| Qwen2.5-7B-Instruct | Chat assistant (1 replica) | A10G awq-int4 | 019-a10g-vllm-awq-int4 | 5, 66 | 122 / 3138 | 207 / 8350 (-98%) | 218 vs 500 | **no** | 24.4 / 55.8 (50) | **no** | [097-a10g-serve-qwen7b-awq-chat-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| Qwen2.5-7B-Instruct | Chat assistant (1 replica) | A100-40GB bf16 | 012-a100-40gb-vllm-bf16 | 5, 135 | 84 / 60 | 102 / 75 (+35%) | 127 vs 500 | yes | 15.8 / 14.6 (50) | yes | [098-a100-40gb-serve-qwen7b-bf16-chat-mixed-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |

Over 3 runs, the median |error| is 41% for p50 TTFT, 47% for p90 TTFT and 45% for TPOT.
<!-- END GENERATED: serve_prefix_check -->

What the cache saves, and how the planner would have done without it:

<!-- BEGIN GENERATED: serve_prefix_savings -->
| Workload | Shared prefix / prompt | Replica | Replicas with cache (without) | p90 TTFT ms: with cache predicted / without cache predicted / measured | TPOT ms: predicted / measured | Prefix cache hit rate (vLLM log) | Run |
|---|---|---|---|---|---|---|---|
| Long-context interactive | 1536 / 2048 | H100 bf16 | 1 (3) | 102 / overloaded / 69 | 14.3 / 9.9 | 75% (max 75%) | [096-h100-serve-qwen7b-bf16-longctx-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| Chat assistant | 768 / 1024 | A10G awq-int4 | 1 (4) | 207 / overloaded / 8350 | 24.4 / 55.8 | 75% (max 75%) | [097-a10g-serve-qwen7b-awq-chat-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
| Chat assistant (lengths ±0.5) | 768 / 1024 | A100-40GB bf16 | 1 (1) | 102 / 225 / 75 | 15.8 / 14.6 | 75% (max 75%) | [098-a100-40gb-serve-qwen7b-bf16-chat-mixed-prefix](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52837649383) |
<!-- END GENERATED: serve_prefix_savings -->

**The H100 and A100 picks held; the A10G one fell behind.**

- **096 (H100) and 098 (A100-40GB)** met their targets with room to spare. p90 TTFT came in 26–32%
  under prediction and TPOT 8–31% under, the safe side. vLLM logged a 75% prefix-cache hit rate
  on all three runs, which is the shared share of the prompt (768 of 1,024 and 1,536 of 2,048
  tokens), so the cache worked as modelled. Decode probably costs less than modelled: reading
  the shared prefix's KV once per request is the conservative assumption.
- **097 (A10G AWQ)** fell behind. It completed 4.5 of 5 req/s with every one of its 66 slots full,
  p90 TTFT climbed to 8.4 s, and TPOT was 55.8 ms against 24.4 predicted at the busy batch (and 47.0
  at a full batch). The plan ran the replica at about 91% of its predicted capacity, on a GPU whose
  TPOT margin (×1.00) came from one low-load run (028). A 19% TPOT error at a full batch was enough
  to tip it over, and once it falls behind the batch fills and TPOT grows further.

**What changed.**

- A run counts as **saturated** when, by Little's law, the mean number of requests in the system
  (completed req/s × mean end-to-end latency) reached `max_num_seqs`. 097 completed 90% of its
  load, above the 85% that marked run 070 as overloaded, so the old test missed it. Only 070
  and 097 are saturated.
- A saturated run's TTFT says nothing about queueing, so it doesn't feed the p90 margins.
- Its TPOT is compared with the prediction at a full batch, which is the state it actually ran in,
  not the busy batch it never had. That puts 097 at ×1.19 (A10G TPOT margin ×1.00 → ×1.19), and moves
  070 from ×1.36 to ×1.28 (A100-40GB ×1.36 → ×1.28; hold-out run 072 measured ×1.14).
- The prefix runs 096 and 098 join the calibration: the serving overhead moves from 36.6 to 35.0 ms,
  and the per-GPU p90 margins by at most +0.01.

**Hold-out check.** With the A10G margin raised, the recommender's pick for the 768-token prefix
chat workload becomes 2 × L4 AWQ (a GPU and quantization with no serve run yet), and its A10G
answer becomes 2 replicas. Both predictions were frozen in `predictions/serve-prefix-holdout.json`
before the runs:

<!-- BEGIN GENERATED: serve_prefix_holdout -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | Chat assistant (2 replicas) | L4 awq-int4 | 018-l4-vllm-awq-int4 | 2.5, 43 | 152 / 175 | 220 / 284 (-22%) | 288 vs 500 | yes | 32.0 / 32.8 (50) | yes | [099-l4-serve-qwen7b-awq-chat-prefix-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52840378091) |
| Qwen2.5-7B-Instruct | Chat assistant (2 replicas) | A10G awq-int4 | 019-a10g-vllm-awq-int4 | 2.5, 58 | 114 / 105 | 140 / 165 (-15%) | 148 vs 500 | **no** | 14.7 / 15.1 (50) | yes | [100-a10g-serve-qwen7b-awq-chat-prefix-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52840378091) |

Over 2 runs, the median |error| is 10% for p50 TTFT, 19% for p90 TTFT and 3% for TPOT.
<!-- END GENERATED: serve_prefix_holdout -->

**Both met their targets.** Neither replica saturated (at most 20 of 43 and 10 of 58 slots in use
on average), both logged the expected 75% prefix-cache hit rate, and TPOT was within 3% of the
prediction on both. p90 TTFT came in 18–29% above the raw prediction. The L4's margin (×1.31)
just covered it (288 vs 284 ms). The A10G's (×1.06) didn't (148 vs 165 ms), though 165 ms is far
inside the 500 ms target. With both runs in the calibration the A10G p90 margin becomes ×1.18 and
the L4 TPOT margin ×1.02.

## Bursty arrivals (step 12)

Every load test so far sent requests at random (a Poisson stream). Real traffic often comes in
clumps: a batch job fires, a page loads, users act together. `vllm bench serve --burstiness B`
models that with gamma-distributed gaps between requests: the same mean rate, but the gaps'
squared coefficient of variation is 1/B (B = 1 is Poisson; B = 0.25 gives gaps 4× as variable).

**The model.** A clump of arrivals finds the prefill (and, at high load, every slot) busy more
often than random arrivals would. For each of the two queues in front of a request:

- **Chance of waiting:** the GI/M/1 result, σ, the root in (0, 1) of σ = A*(μ(1 − σ)), where
  A*(s) = (1 + s/(Bλ))^−B is the gamma gaps' Laplace transform. Poisson gives σ = ρ, the old
  model. At 40% load, B = 0.25 gives σ = 0.71.
- **A wait, given one,** is exponential with rate μ(1 − σ), so it's longer, with the same factor
  for service-time variability as before.
- The slot queue's Erlang C is scaled by σ/ρ, which is exact for one slot.
- Mean requests in flight, TPOT and the KV budget are unchanged. Bursts move the waits, not the
  averages.

For load that changes over the day (busy hours, quiet nights), plan at the peak rate: `--rps` is
the rate to stay within targets at.

**The check.** Three of the recommender's picks for bursty traffic, with predictions frozen in
`predictions/serve-burst.json` before the runs (Qwen2.5-7B, random-token prompts). Each prediction
also has the Poisson model's answer for the same replica and load, to show how much the bursts
add:

<!-- BEGIN GENERATED: serve_burst_check -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | Chat assistant, burstiness 0.25 (1 replica) | A100-80GB bf16 | 013-a100-80gb-vllm-bf16 | 5, 105 | 168 / 297 | 388 / 646 (-40%) | 421 vs 500 | **no** | 17.6 / 20.0 (50) | **no** | [101-a100-80gb-serve-qwen7b-bf16-chat-burst](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| Qwen2.5-7B-Instruct | Long-context interactive, burstiness 0.25 (2 replicas) | H100 fp8 | 017-h100-vllm-fp8 | 10, 106 | 101 / 135 | 211 / 277 (-24%) | 279 vs 300 | yes | 8.7 / 9.0 (30) | yes | [102-h100-serve-qwen7b-fp8-longctx-burst](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| Qwen2.5-7B-Instruct | Chat assistant, burstiness 0.1 (1 replica) | H100 bf16 | 014-h100-vllm-bf16 | 5, 256 | 94 / 103 | 194 / 245 (-21%) | 256 vs 500 | yes | 7.5 / 7.6 (50) | yes | [103-h100-serve-qwen7b-bf16-chat-burst10](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |

Over 3 runs, the median |error| is 25% for p50 TTFT, 24% for p90 TTFT and 3% for TPOT.
<!-- END GENERATED: serve_burst_check -->

<!-- BEGIN GENERATED: serve_burst_vs_poisson -->
| Workload | Burstiness (gaps' CV²) | Replica | Replicas (if Poisson) | p50 TTFT ms: bursty predicted / Poisson predicted / measured | p90 TTFT ms: bursty predicted / Poisson predicted / measured | Run |
|---|---|---|---|---|---|---|
| Chat assistant | 0.25 (4) | A100-80GB bf16 | 1 (1) | 168 / 120 / 297 | 388 / 210 / 646 | [101-a100-80gb-serve-qwen7b-bf16-chat-burst](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| Long-context interactive | 0.25 (4) | H100 fp8 | 2 (2) | 101 / 77 / 135 | 211 / 122 / 277 | [102-h100-serve-qwen7b-fp8-longctx-burst](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
| Chat assistant | 0.1 (10) | H100 bf16 | 1 (1) | 94 / 69 / 103 | 194 / 77 / 245 | [103-h100-serve-qwen7b-bf16-chat-burst10](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52853628618) |
<!-- END GENERATED: serve_burst_vs_poisson -->

**Bursts hurt more than predicted.** All three runs kept up (none saturated). TPOT was within 3%
on two and 13% over on run 101. But p90 TTFT came in 26–66% above the burst-aware prediction.
Run 101 (A100-80GB chat) missed its 500 ms target at 646 ms. The Poisson model's predictions were
56–69% too low, against 21–40% for the burst-aware one, so modelling the bursts was right, but not
enough. (Run 103 waited 53 minutes for a GitHub runner before it started; that cost nothing.)

**Why.** The old queue model halves each wait because fixed-length requests drain a queue faster
than exponential ones. That factor is Allen-Cunneen's (ca² + cs²)/2 relative to M/M, which is ½ for
Poisson arrivals (ca² = 1) and fixed service (cs² = 0), and it was carried over unchanged. With
bursty arrivals most of the wait comes from the clumps, not the service. GI/M/1 already prices the
clumps, so the service factor relative to it is (ca² + 1)/(ca² + cs²): 2 for Poisson, 5/4 at
ca² = 4 and 11/10 at ca² = 10 (`recommend.service_factor`). Poisson plans are unchanged.

The same three runs under the corrected model. It was fitted after seeing them, so this is a fit,
not a test:

<!-- BEGIN GENERATED: serve_burst_refit -->
| Run | p90 TTFT ms: frozen / corrected model / measured | p50 TTFT ms: frozen / corrected / measured |
|---|---|---|
| 101-a100-80gb-serve-qwen7b-bf16-chat-burst | 388 / 551 / 646 | 168 / 199 / 297 |
| 102-h100-serve-qwen7b-fp8-longctx-burst | 211 / 293 / 277 | 101 / 117 / 135 |
| 103-h100-serve-qwen7b-bf16-chat-burst10 | 194 / 298 / 245 | 94 / 117 / 103 |
<!-- END GENERATED: serve_burst_refit -->

The burst runs also join the serve calibration like any other, with their burst-aware predictions.
The A100-80GB p90 margin goes from ×1.08 to ×1.17 and its TPOT margin from ×1.08 to ×1.13 (run 101).
The serving overhead moves from 35.0 to 36.6 ms, and the other margins by 0.01 or less.

**Hold-out check.** Two runs the corrected model wasn't fitted on, with predictions frozen in
`predictions/serve-burst-holdout.json`: the failed A100-80GB chat setup at its new answer
(2 replicas instead of 1), and the long-context pick, now 3 × H100 FP8 instead of 2, with
p90 × margin just under the 300 ms target.

<!-- BEGIN GENERATED: serve_burst_holdout -->
| Model | Workload | Replica | Curves | Load per replica (req/s, max_num_seqs) | TTFT ms p50: predicted / measured | TTFT ms p90: predicted / measured (error) | p90 × margin vs target | Margin covers measured p90 | TPOT ms: predicted / measured (target) | Targets met | Run |
|---|---|---|---|---|---:|---:|---|---|---:|---|---|
| Qwen2.5-7B-Instruct | Chat assistant, burstiness 0.25 (2 replicas) | A100-80GB bf16 | 013-a100-80gb-vllm-bf16 | 2.5, 99 | 137 / 190 | 369 / 377 (-2%) | 432 vs 500 | yes | 13.0 / 14.2 (50) | yes | [104-a100-80gb-serve-qwen7b-bf16-chat-burst-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52862991646) |
| Qwen2.5-7B-Instruct | Long-context interactive, burstiness 0.25 (3 replicas) | H100 fp8 | 017-h100-vllm-fp8 | 6.667, 106 | 95 / 108 | 225 / 204 (+10%) | 295 vs 300 | yes | 6.5 / 6.8 (30) | yes | [105-h100-serve-qwen7b-fp8-longctx-burst-holdout](https://github.com/asmisawant/inference-capacity-planner/actions/runs/52862991646) |

Over 2 runs, the median |error| is 20% for p50 TTFT, 6% for p90 TTFT and 7% for TPOT.
<!-- END GENERATED: serve_burst_holdout -->

**Both held.** p90 TTFT came in within −2% and +10% of the corrected model's frozen predictions,
and TPOT within 9%. Both met their targets, and p90 × margin covered the measured p90 on both
(432 vs 377 ms, and 295 vs 204 ms). Neither replica saturated. With both runs in the calibration,
no margin moves.
