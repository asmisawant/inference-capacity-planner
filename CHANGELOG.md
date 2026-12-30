# Changelog

## 0.1.0

First release. `capacity-planner recommend` finds the cheapest GPU, engine, quantization,
replica count and serving settings that meet a p90 time-to-first-token and a
time-per-output-token target, from benchmarks rather than guesses.

- **GPUs:** L4, A10G, A100 40/80 GB and H100, at Modal's on-demand prices.
- **Engines:** vLLM 0.30.0 and SGLang 0.5.21.
- **Models:** any dense or mixture-of-experts decoder on the Hugging Face Hub, by its config;
  six benchmarked. Tensor parallelism for dense models.
- **Traffic:** fixed or mixed prompt and output lengths (a spread, or a file of observed
  lengths), a prompt prefix shared by every request (prefix caching), and bursty arrivals.
- **Accuracy:** every plan's model was checked against load tests with predictions frozen
  before the runs; see [docs/benchmarks.md](https://github.com/asmisawant/inference-capacity-planner/blob/main/docs/benchmarks.md).
