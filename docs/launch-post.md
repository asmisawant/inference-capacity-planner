# What $30 of GPU benchmarks taught me about sizing LLM serving

*Draft launch post for `capacity-planner` 0.1.0. Every number below comes from a run in this
repository; the links go to the benchmark log, where each one has its run.*

"How many GPUs do we need to serve this model?" usually gets answered with a spreadsheet, a
vendor blog post, or a guess plus a big safety margin. I wanted an answer I could check, so I
built [`capacity-planner`](https://github.com/asmisawant/inference-capacity-planner): give it a
model, your traffic and your latency targets, and it recommends the cheapest GPU, engine,
quantization, replica count and serving settings that meet them.

```bash
pip install capacity-planner
capacity-planner recommend --model Qwen/Qwen2.5-7B-Instruct \
  --prompt 1024 --output 256 --rps 5 --ttft-ms 500 --tpot-ms 50
```

It answers with something like *1 × A100-40GB, vLLM, BF16, `max_num_seqs` 76, $2.10/hr*, plus
the settings to launch it with.

## How it works, and the one rule

The core is a roofline model of each GPU: a forward pass takes as long as the slower of its
compute and its memory traffic. On top of that sit corrections fitted to real vLLM and SGLang
benchmarks on five GPUs (L4, A10G, A100 40/80 GB, H100), and a queueing model for traffic.

The rule I held the project to: **every recommendation is checked under real load, with the
prediction committed to git before the run is requested.** No tuning on the test after the
fact without a fresh hold-out. That rule is what produced the interesting findings, because
several predictions were wrong.

All of it ran on Modal through GitHub Actions, for about $30 of GPU time.

## How accurate is it?

- On **models it was never tuned on** (Granite-8B and Qwen2.5-32B, including two-GPU setups), the
  median error was 5% for time to first token and 9% for the decode step. The plain roofline
  was off by 31% and 19%.
- **33 recommended setups were load-tested** after their predictions were frozen. 27 met their
  latency targets. Each of the six misses led to a fix, and the fix was then checked on a run
  it wasn't fitted to.

The misses are the useful part. Here are the four I found most surprising.

## 1. Random-token benchmarks make mixture-of-experts models look cheap

Most offline LLM benchmarks feed random token ids. For dense models that's fine. For
mixture-of-experts (MoE) models it isn't, because the router decides which experts each token
reads, and on random input it keeps picking a few of them.

Qwen3-30B-A3B on an H100 decoded a batch of 128 in **12.8 ms** per step on random tokens.
Reading all of its expert weights once takes at least **18.2 ms** at that GPU's datasheet
bandwidth, so the batch can't have touched every expert. With real English text, the same
batch took **20.0 ms**: it read them all. At batch 32 the gap was 9.1 ms vs 12.7 ms.

If you size MoE serving from random-token numbers, you will under-provision.

## 2. Splitting an MoE model across two GPUs made it slower

The planner assumed tensor parallelism works for MoE as it does for dense models: half the
weights per GPU, plus some GPU-to-GPU traffic. So it recommended two-H100 replicas of
Qwen3-30B-A3B as the cheaper option. The load test disagreed.

Under heavy load the two-GPU replica ran about **28 ms per decode step**, against 10.5 ms
predicted, and slower than one H100 (one-GPU prediction 18.5 ms; measured 19.6 ms offline). It
kept up with only **71%** of its traffic, and the slowest 10% of requests waited **38 s** for
their first token.

My guess, not verified: splitting each expert's small matrices in half leaves tiny matrix
multiplies, and every one of the 48 layers adds two all-reduces. The planner now plans MoE
models on one GPU per replica, and the single-H100 plan held under heavy load
(12.5 requests/s per replica, up to 175 in flight).

## 3. Bursty traffic hurt more than the textbook says

Load tests usually send requests at random (Poisson) intervals. Real traffic comes in clumps.
I added a `--burstiness` option and a queueing model for it, then load-tested.

On the A100-80GB chat setup, the slowest 10% of requests waited for their first token:

| Model | Predicted p90 TTFT |
|---|---:|
| Treating traffic as random | 210 ms |
| My first burst-aware model | 388 ms |
| **Measured** | **646 ms** |

The target was 500 ms, so it missed. The bug was in a factor I'd carried over from random
traffic: fixed-length requests drain a queue about twice as fast as random-length ones, but
under bursts most of the wait comes from the clumps, so that advantage mostly disappears. With
the factor corrected, two new hold-out runs came in within **−2% and +10%** of prediction.

Accounting for bursts made the planner choose a bigger GPU or more replicas. Ignoring them would
have been off by 45–68%.

## 4. A shared system prompt can replace most of your replicas

Many apps send the same long system prompt with every request. With prefix caching on, the
engine keeps that prompt's computed state and only processes each request's new tokens.

With 1,536 of 2,048 prompt tokens shared, the planner went from **3 H100 replicas to 1**, and
the one replica met its targets with room to spare: the slowest 10% got their first token in
69 ms against a 300 ms target. vLLM's log showed a 75% cache hit rate, exactly the shared
share of the prompt.

The same change on a smaller GPU (A10G, 4 replicas down to 1) fell behind under load, because
it ran too close to that GPU's capacity. The planner now spots that kind of overload, raised the
A10G's safety margin, and its new plan (2 A10G replicas instead of 4) held on a re-test.

## What it covers, and what it doesn't

- **Covers:** any dense or MoE decoder model on the Hugging Face Hub (read from its config), vLLM
  and SGLang, BF16, FP8 and AWQ, tensor parallelism for dense models, mixed request lengths,
  shared prefixes and bursty arrivals.
- **Doesn't (yet):** newer GPUs like L40S, H200 or B200; tensor-parallel MoE; DeepSeek-style
  latent attention; speculative decoding. The calibration is tied to vLLM 0.30.0 and SGLang
  0.5.21, and engines change fast.

Models it hasn't benchmarked are planned from the closest measured setups and marked as
predicted, so you can see what's measured and what's extrapolated.

## Try it

```bash
pip install capacity-planner
capacity-planner recommend --help
```

The [benchmark log](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/benchmarks.md)
has every table, run link and miss. If you run it against your own deployment and it's wrong,
please open an issue with the numbers. That's exactly the data it needs.
