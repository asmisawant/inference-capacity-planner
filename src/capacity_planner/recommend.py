"""Recommend a GPU and serving config for a workload and latency targets.

    python -m capacity_planner.recommend --prompt 1024 --output 256 --rps 5 --ttft-ms 500 --tpot-ms 50

Only (GPU, quant) pairs that vLLM actually ran are considered (see calibration.py),
so every prediction is anchored to a measurement.

Serving model, per replica with B requests in flight (vLLM continuous batching):
- each decode step takes step(B, context) and gives every request one token;
- each request's prefill takes prefill(P) of GPU time, the idle-engine TTFT, and is
  assumed not to overlap with decode (conservative);
- so a request sees one token per  TPOT = step + B * prefill / O;
- max_num_seqs = the largest B whose TPOT and idle TTFT (prefill + one step) meet the
  targets: the replica's slots.
Queueing: requests arrive at random (Poisson) and wait when all max_num_seqs slots
are busy. Each replica is an M/D/c queue: c = max_num_seqs slots, service time
S = TTFT + O * TPOT at full occupancy (near-deterministic for fixed-length requests).
The waiting probability is Erlang C; the p90 wait uses the M/M/c tail scaled by
Allen-Cunneen's (1 + Cs^2) / 2 with Cs^2 = 0. Prefills also queue behind each
other on the one GPU: an M/D/1 queue with service = TTFT. Replicas are added until
p90 TTFT = TTFT + p90 slot wait + p90 prefill wait meets the target. Calibrated by serve run 023, where a
replica sized without queueing (max_num_seqs 15, 81% of slots busy on average)
measured a 4.0 s p90 TTFT against a 0.23 s prediction.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import sys
from dataclasses import dataclass, field

from .calibration import MeasuredConfig, measured_configs
from . import roofline as rf
from .roofline import DEFAULT_GPU_MEMORY_UTILIZATION
from .models import DEFAULT_MODEL, registry, resolve_model
from .validation import same_setup

ENGINE_LABELS = {"vllm": "vLLM 0.30.0", "sglang": "SGLang 0.5.21"}
SERVE_SUITES = {"serve": "vllm", "serve-text": "vllm", "sglang-serve": "sglang"}  # load-test suite -> engine


Lengths = tuple  # ((prompt tokens, output tokens, probability), ...)
GRID = 16  # quantile points per dimension when a length distribution is discretized


def _quantile_points(inverse_cdf, n: int = GRID) -> list[float]:
    """n equal-probability points: the distribution's quantiles at (i + 0.5) / n."""
    return [inverse_cdf((i + 0.5) / n) for i in range(n)]


def _joint(prompts: list[float], outputs: list[float]) -> Lengths:
    """Independent prompt and output lengths, equal-probability points each."""
    w = 1.0 / (len(prompts) * len(outputs))
    return tuple((max(1, round(p)), max(1, round(o)), w) for p in prompts for o in outputs)


@dataclass(frozen=True)
class Workload:
    """Traffic and targets. Requests arrive at random (Poisson) at `rps`.

    With `lengths` empty every request has prompt_len and output_len tokens. Otherwise
    `lengths` is the joint distribution of (prompt, output) tokens and prompt_len /
    output_len are its (rounded) means, for display; see Workload.uniform, .lognormal and
    .from_pairs.

    `prefix_len` > 0: every prompt starts with the same `prefix_len` tokens (a shared system
    prompt, say), counted in its length, and the engine caches them (prefix caching): see
    prefill_s.

    `burstiness` is vLLM bench serve's: gaps between arrivals are gamma-distributed with
    shape `burstiness` (1: Poisson; below 1, requests come in clumps). The gaps' squared
    coefficient of variation is 1 / burstiness. See queue_prediction.
    """

    prompt_len: int
    output_len: int
    rps: float
    ttft_slo_s: float
    tpot_slo_s: float
    lengths: Lengths = ()
    prefix_len: int = 0
    burstiness: float = 1.0

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.rps, self.ttft_slo_s, self.tpot_slo_s, self.burstiness)):
            raise ValueError("the request rate, latency targets and burstiness must be finite numbers")
        if not self.burstiness > 0:
            raise ValueError("burstiness must be positive (1: Poisson arrivals)")
        if min(self.prompt_len, self.output_len) < 1 or self.rps <= 0:
            raise ValueError("prompt_len, output_len and rps must be positive")
        if self.ttft_slo_s <= 0 or self.tpot_slo_s <= 0:
            raise ValueError("SLOs must be positive")
        if self.lengths:
            total = sum(q for _, _, q in self.lengths)
            if min(min(p, o) for p, o, _ in self.lengths) < 1 or min(q for _, _, q in self.lengths) <= 0:
                raise ValueError("lengths must be positive, with positive probabilities")
            object.__setattr__(self, "lengths", tuple((int(p), int(o), q / total) for p, o, q in self.lengths))
        if self.prefix_len < 0 or self.prefix_len >= min(p for p, _, _ in self.samples):
            shortest = min(p for p, _, _ in self.samples)
            raise ValueError(
                f"the shared prefix ({self.prefix_len} tokens) must be 0 or more and shorter than every prompt "
                f"(the shortest is {shortest})"
            )

    def with_prefix(self, prefix_len: int) -> "Workload":
        """The same traffic with every prompt's first `prefix_len` tokens shared (and cached)."""
        return dataclasses.replace(self, prefix_len=int(prefix_len))

    def with_burstiness(self, burstiness: float) -> "Workload":
        """The same traffic with gamma-distributed gaps between arrivals (1: Poisson)."""
        return dataclasses.replace(self, burstiness=float(burstiness))

    # --- constructors for mixed lengths ------------------------------------------
    @classmethod
    def from_lengths(cls, lengths: Lengths, rps: float, ttft_slo_s: float, tpot_slo_s: float) -> "Workload":
        total = sum(q for _, _, q in lengths)
        mp = sum(p * q for p, _, q in lengths) / total
        mo = sum(o * q for _, o, q in lengths) / total
        return cls(max(1, round(mp)), max(1, round(mo)), rps, ttft_slo_s, tpot_slo_s, tuple(lengths))

    @classmethod
    def uniform(cls, prompt: int, output: int, ratio: float, rps: float, ttft_slo_s: float, tpot_slo_s: float,
                prefix: int = 0):
        """Prompt and output lengths independent and uniform over [L (1 - r), L (1 + r)], as
        `vllm bench serve --dataset-name random --random-range-ratio r` draws them. With a
        shared `prefix` (`--random-prefix-len`), only the rest of the prompt varies."""
        if not 0 <= ratio < 1:
            raise ValueError("ratio must be in [0, 1)")
        if ratio == 0:
            return cls(prompt, output, rps, ttft_slo_s, tpot_slo_s, prefix_len=prefix)
        span = lambda n: (math.floor(n * (1 - ratio)), math.ceil(n * (1 + ratio)))  # noqa: E731
        (pl, ph), (ol, oh) = span(prompt - prefix), span(output)
        pl, ol = max(pl, 1), max(ol, 1)
        # integer-uniform on [lo, hi] ~ continuous uniform on [lo - 0.5, hi + 0.5]
        u = lambda lo, hi: lambda f: lo - 0.5 + f * (hi - lo + 1)  # noqa: E731
        prompts = [prefix + x for x in _quantile_points(u(pl, ph))]
        return cls.from_lengths(
            _joint(prompts, _quantile_points(u(ol, oh))), rps, ttft_slo_s, tpot_slo_s
        ).with_prefix(prefix)

    @classmethod
    def lognormal(
        cls, prompt_mean: float, prompt_cv: float, output_mean: float, output_cv: float,
        rps: float, ttft_slo_s: float, tpot_slo_s: float,
    ) -> "Workload":
        """Independent log-normal prompt and output lengths with these means and coefficients
        of variation (std / mean), a common shape for real chat traffic."""
        from statistics import NormalDist

        if not all(math.isfinite(x) and x >= 0 for x in (prompt_cv, output_cv)):
            raise ValueError("the coefficients of variation must be 0 or more")
        if min(prompt_mean, output_mean) < 1:
            raise ValueError("prompt_len, output_len and rps must be positive")

        def points(mean: float, cv: float) -> list[float]:
            if cv <= 0:
                return [mean]
            sigma = math.sqrt(math.log(1 + cv * cv))
            mu = math.log(mean) - sigma * sigma / 2
            z = NormalDist()
            return _quantile_points(lambda f: math.exp(mu + sigma * z.inv_cdf(f)))

        return cls.from_lengths(_joint(points(prompt_mean, prompt_cv), points(output_mean, output_cv)),
                                rps, ttft_slo_s, tpot_slo_s)

    @classmethod
    def from_pairs(cls, pairs: list[tuple[int, int]], rps: float, ttft_slo_s: float, tpot_slo_s: float):
        """Observed (prompt, output) pairs, e.g. from request logs: their joint distribution,
        reduced to at most GRID x GRID cells (by prompt, then output, quantiles)."""
        pairs = sorted((int(p), int(o)) for p, o in pairs)
        if not pairs:
            raise ValueError("no (prompt, output) pairs")
        if len(pairs) <= GRID * GRID:
            counts: dict[tuple[int, int], int] = {}
            for pair in pairs:
                counts[pair] = counts.get(pair, 0) + 1
            return cls.from_lengths(tuple((p, o, n) for (p, o), n in counts.items()), rps, ttft_slo_s, tpot_slo_s)
        cells = []
        for i in range(GRID):
            band = sorted(pairs[i * len(pairs) // GRID:(i + 1) * len(pairs) // GRID], key=lambda x: x[1])
            for j in range(GRID):
                cell = band[j * len(band) // GRID:(j + 1) * len(band) // GRID]
                if cell:
                    cells.append((
                        round(sum(p for p, _ in cell) / len(cell)), round(sum(o for _, o in cell) / len(cell)),
                        len(cell),
                    ))
        return cls.from_lengths(tuple(cells), rps, ttft_slo_s, tpot_slo_s)

    def per_replica(self, rps: float) -> "Workload":
        return dataclasses.replace(self, rps=rps)

    # --- moments ---------------------------------------------------------------------
    @property
    def samples(self) -> Lengths:
        return self.lengths or ((self.prompt_len, self.output_len, 1.0),)

    @property
    def fixed(self) -> bool:
        return len(self.samples) == 1

    @property
    def mean_prompt(self) -> float:
        return sum(p * q for p, _, q in self.samples)

    @property
    def mean_output(self) -> float:
        return sum(o * q for _, o, q in self.samples)

    @property
    def mean_seq_len(self) -> float:
        return self.mean_prompt + self.mean_output

    @property
    def kv_per_request(self) -> float:
        """Mean KV cache tokens a request holds of its own: a shared prefix is held once."""
        return self.mean_seq_len - self.prefix_len

    @property
    def max_seq_len(self) -> int:
        return max(p + o for p, o, _ in self.samples)

    @property
    def decode_context_len(self) -> int:
        """Mean context over decode steps: each output token sees prompt + tokens so far,
        so requests weigh in by output length."""
        if self.fixed:
            return self.prompt_len + self.output_len // 2
        num = sum(q * o * (p + o / 2) for p, o, q in self.samples)
        return round(num / sum(q * o for _, o, q in self.samples))

    def cv(self, which: str) -> float:
        xs = [(p if which == "prompt" else o, q) for p, o, q in self.samples]
        m = sum(x * q for x, q in xs)
        return math.sqrt(max(0.0, sum(x * x * q for x, q in xs) - m * m)) / m


@dataclass(frozen=True)
class OperatingPoint:
    batch: int
    decode_step_s: float
    tpot_s: float
    ttft_s: float  # idle TTFT (prefill + one step), mean over prompt lengths
    capacity_rps: float
    ttft_p90_idle_s: float = 0.0  # its p90 over prompt lengths (= ttft_s for fixed lengths)


TTFT_PERCENTILE = 0.90
SERVICE_CV2 = 0.0  # squared coefficient of variation of service time: fixed-length requests


@dataclass(frozen=True)
class QueuePrediction:
    """TTFT distribution of one replica: base + slot wait + prefill wait.

    Each wait is 0 with probability 1 - p and exponential with the given rate otherwise
    (the M/M/c tail, with the rate doubled per Allen-Cunneen for near-deterministic
    service). The two waits are treated as independent and summed exactly.
    """

    slots: int  # max_num_seqs
    rps: float  # per replica
    service_s: float  # TTFT + O * TPOT at the busy batch
    utilization: float  # mean busy slots / slots
    p_wait: float  # Erlang C: chance a request finds every slot busy
    slot_rate: float
    p_prefill: float  # chance a request arrives while another prefill is running
    prefill_rate: float
    busy: OperatingPoint  # at the expected number of busy slots
    base_ttft_s: float  # busy TTFT + half a decode step + serving overhead (mean over prompt lengths)
    # Mixed lengths: each request's own base TTFT (its prefill) and probability. Empty: one value.
    bases: tuple[tuple[float, float], ...] = ()
    service_cv2: float = SERVICE_CV2  # squared coefficient of variation of the slot service time

    def wait_survival(self, t: float) -> float:
        """P(slot wait + prefill wait > t)."""
        p1, r1, p2, r2 = self.p_wait, self.slot_rate, self.p_prefill, self.prefill_rate
        if abs(r1 - r2) < 1e-9 * max(r1, r2):
            both = (1 + r1 * t) * math.exp(-r1 * t)
        else:  # hypoexponential survival
            both = (r2 * math.exp(-r1 * t) - r1 * math.exp(-r2 * t)) / (r2 - r1)
        return (p1 * (1 - p2) * math.exp(-r1 * t) + p2 * (1 - p1) * math.exp(-r2 * t) + p1 * p2 * both)

    def ttft_survival(self, t: float) -> float:
        """P(TTFT > t) over the mixture of base TTFTs, each plus the independent waits."""
        return sum(q * (1.0 if t < b else self.wait_survival(t - b)) for b, q in self.bases)

    def ttft_quantile(self, q: float) -> float:
        if self.bases:
            lo = min(b for b, _ in self.bases)
            hi = max(b for b, _ in self.bases) + 1.0
            while self.ttft_survival(hi) > 1 - q:
                hi *= 2
            for _ in range(60):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self.ttft_survival(mid) > 1 - q else (lo, mid)
            return hi
        if self.wait_survival(0.0) <= 1 - q:
            return self.base_ttft_s
        lo, hi = 0.0, 1.0
        while self.wait_survival(hi) > 1 - q:
            hi *= 2
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if self.wait_survival(mid) > 1 - q else (lo, mid)
        return self.base_ttft_s + hi

    @property
    def ttft_p50_s(self) -> float:
        return self.ttft_quantile(0.5)

    @property
    def ttft_p90_s(self) -> float:
        return self.ttft_quantile(TTFT_PERCENTILE)


@dataclass(frozen=True)
class Recommendation:
    gpu: str
    quant: str
    feasible: bool
    reason: str = ""
    replicas: int = 0
    max_num_seqs: int = 0  # largest batch whose TPOT and idle TTFT meet the targets
    queue: QueuePrediction | None = None
    kv_cache_tokens: int = 0
    price_per_hour: float = 0.0
    run_id: str = ""  # the vllm run behind the curves (for predicted configs: the Qwen-7B source run)
    compile_fallback: bool = False
    gpus_per_replica: int = 1  # tensor-parallel degree
    predicted: bool = False  # curves transferred from Qwen-7B, never measured for this model
    engine: str = "vllm"
    load_tested: bool = True  # False: the engine has no serve runs; overhead/margins borrowed from vLLM
    extrapolated: bool = False  # some requests are longer than the benchmarked context (4096 tokens)
    ttft_margin: float = 1.0  # p90 TTFT safety factor from serve runs (see serve_calibration)
    tpot_margin: float = 1.0  # TPOT safety factor from serve runs; the queue and TPOT target use TPOT x it
    prefix_caching: bool = False  # the workload has a shared prefix: launch with prefix caching on
    max_model_len: int = 4096  # context length to launch with: the benchmarks', or longer if needed
    awq_repo: str | None = None  # the checkpoint an awq-int4 plan serves

    @property
    def operating(self) -> OperatingPoint | None:
        return self.queue.busy if self.queue else None

    @property
    def cost_per_hour(self) -> float:
        return self.replicas * self.price_per_hour

    def cost_per_million_tokens(self, w: Workload, output_only: bool = False) -> float:
        tokens_per_s = w.rps * (w.mean_output if output_only else w.mean_seq_len)
        return self.cost_per_hour / 3600 / tokens_per_s * 1e6


def erlang_c(c: int, a: float) -> float:
    """Probability of waiting in an M/M/c queue with offered load a (< c) Erlangs."""
    if not 0 <= a < c:
        raise ValueError("need 0 <= a < c")
    b = 1.0  # Erlang B, built up one server at a time (numerically stable)
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return c * b / (c - a * (1 - b))


# Prefix caching reuses whole KV blocks: vLLM's are 16 tokens; SGLang's radix cache is per token.
CACHE_BLOCK = {"vllm": 16, "sglang": 1}


def cached_tokens(engine: str, prompt_len: int, prefix_len: int) -> int:
    """Leading tokens of a prompt found in the prefix cache: the shared prefix, in whole blocks."""
    block = CACHE_BLOCK.get(engine, 16)
    return min(prefix_len // block * block, prompt_len - 1)


def prefill_s(c: MeasuredConfig, prompt_len: int, cached: int = 0) -> float:
    """Idle-engine prefill time of a prompt whose first `cached` tokens are in the cache.

    The measured (or transferred) TTFT curve has no cache hits, so a hit is priced as the
    uncached prompt length whose roofline prefill takes as long: the new tokens' work plus
    their attention over the cached part and reading its KV. That keeps the curve's fixed
    costs and shape, which the roofline alone misses."""
    if cached <= 0:
        return c.ttft_s(prompt_len)
    roof = lambda p, s=0: rf.prefill(c.gpu, c.model, c.quant, p, 1, eff=c.eff, tp=c.tp, cached=s).time_s  # noqa: E731
    target = roof(prompt_len, cached)
    lo, hi = 1, prompt_len  # smallest uncached length at least as slow (roof is nondecreasing)
    while lo < hi:
        mid = (lo + hi) // 2
        if roof(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return c.ttft_s(lo)


def wait_probability(rate: float, mu: float, burstiness: float = 1.0) -> float:
    """GI/M/1 with gamma(shape k = burstiness) gaps between arrivals at `rate` and service
    rate `mu`: the chance an arrival waits, sigma, the root in (0, 1) of
    sigma = A*(mu (1 - sigma)), A*(s) = (1 + s / (k rate))^-k the gaps' Laplace transform.
    A wait, given one, is exponential with rate mu (1 - sigma). Poisson (k = 1): sigma = rho."""
    rho = rate / mu
    if not 0 <= rho < 1:
        raise ValueError("need 0 <= rho < 1")
    if burstiness == 1.0 or rho == 0:
        return rho
    k = burstiness
    f = lambda s: s - (1 + mu * (1 - s) / (k * rate)) ** -k  # noqa: E731  (< 0 below the root)
    lo, hi = 0.0, 1.0 - 1e-12
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return hi


def prefill_times(c: MeasuredConfig, w: Workload) -> list[float]:
    """Idle-engine prefill time of each prompt length in the workload."""
    return [prefill_s(c, p, cached_tokens(c.engine, p, w.prefix_len)) for p, _, _ in w.samples]


def _weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    acc = 0.0
    for v, wt in sorted(zip(values, weights)):
        acc += wt
        if acc >= q - 1e-12:
            return v
    return max(values)


def operating_point(
    c: MeasuredConfig, w: Workload, batch: int, pf: list[float] | None = None, tpot_margin: float = 1.0
) -> OperatingPoint:
    """One replica with `batch` requests in flight. Mixed lengths enter through their means
    (throughput), the output-weighted mean context (decode step) and, for the idle TTFT
    check, the p90 over prompt lengths."""
    pf = prefill_times(c, w) if pf is None else pf
    step = c.decode_step_s(batch, w.decode_context_len)
    if w.fixed:
        prefill = pf[0]
        tpot = (step + batch * prefill / w.output_len) * tpot_margin
        return OperatingPoint(
            batch=batch, decode_step_s=step, tpot_s=tpot, ttft_s=prefill + step,
            capacity_rps=batch / (w.output_len * tpot), ttft_p90_idle_s=prefill + step,
        )
    qs = [q for _, _, q in w.samples]
    prefill = sum(x * q for x, q in zip(pf, qs))
    tpot = (step + batch * prefill / w.mean_output) * tpot_margin
    return OperatingPoint(
        batch=batch, decode_step_s=step, tpot_s=tpot, ttft_s=prefill + step,
        capacity_rps=batch / (w.mean_output * tpot),
        ttft_p90_idle_s=_weighted_quantile([x + step for x in pf], qs, TTFT_PERCENTILE),
    )


def evaluate(
    c: MeasuredConfig, w: Workload, ttft_margin: float = 1.0, overhead_s: float = 0.0, tpot_margin: float = 1.0
) -> Recommendation:
    """Cheapest replica count for one config. The p90 TTFT (including `overhead_s`) must
    meet the target after multiplying by `ttft_margin` (both from serve runs, see
    serve_calibration)."""
    base = dict(
        ttft_margin=ttft_margin,
        tpot_margin=tpot_margin,
        gpu=c.gpu.name,
        quant=c.quant.name,
        kv_cache_tokens=c.kv_cache_tokens,
        price_per_hour=c.gpu.price_per_hour * c.tp,
        run_id=c.source,
        compile_fallback=c.compile_fallback,
        gpus_per_replica=c.tp,
        predicted=c.predicted,
        engine=c.engine,
        prefix_caching=w.prefix_len > 0,
        # Engines refuse to start with a context longer than the model supports.
        max_model_len=min(max(c.max_model_len, w.max_seq_len), c.model.max_position_embeddings),
    )
    if w.max_seq_len > c.model.max_position_embeddings:
        return Recommendation(
            feasible=False,
            reason=f"prompt+output up to {w.max_seq_len} > the model's context {c.model.max_position_embeddings}",
            **base,
        )
    # Past the benchmarked context, TTFT and decode follow the roofline's shape from the
    # longest measured points (MeasuredConfig): flagged, not refused.
    base["extrapolated"] = w.max_seq_len > c.max_model_len
    # KV cache: each slot is budgeted its sequence's full length (mean over the workload);
    # a shared prefix is held once.
    b_max = min(int((c.kv_cache_tokens - w.prefix_len) // w.kv_per_request), c.max_measured_batch, c.max_num_seqs)
    if b_max < 1:
        return Recommendation(feasible=False, reason="one sequence does not fit in the KV cache", **base)

    pf = prefill_times(c, w)
    points = [operating_point(c, w, b, pf, tpot_margin) for b in range(1, b_max + 1)]
    ok = [p for p in points if p.tpot_s <= w.tpot_slo_s and p.ttft_p90_idle_s <= w.ttft_slo_s]
    if not ok:
        p1 = points[0]
        why = []
        if p1.ttft_p90_idle_s > w.ttft_slo_s:
            why.append(f"TTFT {p1.ttft_p90_idle_s * 1e3:.0f} ms at batch 1")
        if p1.tpot_s > w.tpot_slo_s:
            why.append(f"TPOT {p1.tpot_s * 1e3:.1f} ms at batch 1")
        return Recommendation(feasible=False, reason="misses SLO: " + ", ".join(why), **base)

    best = max(ok, key=lambda p: p.capacity_rps)  # nearly always the largest batch in `ok`
    slots = best.batch
    start = max(1, math.ceil(w.rps / best.capacity_rps))
    for replicas in range(start, start * 20 + 20):
        q = queue_prediction(c, w, slots, w.rps / replicas, overhead_s, pf, tpot_margin)
        if q is not None and q.ttft_p90_s * ttft_margin <= w.ttft_slo_s:
            return Recommendation(feasible=True, replicas=replicas, max_num_seqs=slots, queue=q, **base)
    return Recommendation(feasible=False, reason="queueing keeps p90 TTFT above target", **base)


def queue_prediction(
    c: MeasuredConfig, w: Workload, slots: int, rps: float, overhead_s: float = 0.0, pf: list[float] | None = None,
    tpot_margin: float = 1.0,
) -> QueuePrediction | None:
    """One replica with `slots` = max_num_seqs at `rps`; None if it can't keep up.

    `overhead_s` is the fixed per-request cost of the online path (HTTP, tokenizing the
    prompt text, streaming) that the offline TTFT measurements don't include.

    Mixed lengths make service times vary. The slot queue uses Allen-Cunneen with the
    slot service time's squared coefficient of variation Cs^2 (0 for fixed lengths, which
    halves the M/M/c wait); the prefill queue is M/G/1 (Pollaczek-Khinchine: mean wait
    rho E[X^2] / (2 E[X] (1 - rho)) given a wait). TTFT is each request's own prefill plus
    both waits, so its p90 is taken over the mixture of prompt lengths.

    Bursty arrivals (w.burstiness < 1): each queue's chance of waiting and its wait rate come
    from GI/M/1 with gamma gaps (wait_probability: sigma replaces rho, and the rate
    mu (1 - rho) becomes mu (1 - sigma)), with the same service-variability factor as above.
    The slot queue's Erlang C is scaled by sigma / rho, which is exact for one slot.
    """
    pf = prefill_times(c, w) if pf is None else pf
    busy = busy_point(c, w, slots, rps, pf, tpot_margin)
    k = w.burstiness
    if w.fixed:
        service = busy.ttft_s + w.output_len * busy.tpot_s
        a = rps * service
        rho = rps * busy.ttft_s  # prefills share one GPU: M/D/1 with service = TTFT
        if a >= slots or rho >= 1:
            return None
        acf = service_factor(1 / k, SERVICE_CV2)  # deterministic service: half the Poisson wait
        sig_s, sig_p = wait_probability(rps, slots / service, k), wait_probability(rps, 1 / busy.ttft_s, k)
        return QueuePrediction(
            slots=slots,
            rps=rps,
            service_s=service,
            utilization=a / slots,
            p_wait=_slot_wait(slots, a, sig_s),
            slot_rate=acf * slots / service * (1 - sig_s),
            p_prefill=sig_p,
            prefill_rate=acf / busy.ttft_s * (1 - sig_p),
            busy=busy,
            base_ttft_s=busy.ttft_s + busy.decode_step_s / 2 + overhead_s,
        )
    step, tpot = busy.decode_step_s, busy.tpot_s
    qs = [q for _, _, q in w.samples]
    x = [f + step for f in pf]  # each request's prefill (plus the step it joins)
    svc = [xi + o * tpot for xi, (_, o, _) in zip(x, w.samples)]
    mean = lambda v: sum(a * q for a, q in zip(v, qs))  # noqa: E731
    ex, ex2 = mean(x), mean([a * a for a in x])
    es, es2 = mean(svc), mean([a * a for a in svc])
    a, rho = rps * es, rps * ex
    if a >= slots or rho >= 1:
        return None
    cs2 = max(0.0, es2 / (es * es) - 1)
    sig_s, sig_p = wait_probability(rps, slots / es, k), wait_probability(rps, 1 / ex, k)
    return QueuePrediction(
        slots=slots,
        rps=rps,
        service_s=es,
        utilization=a / slots,
        p_wait=_slot_wait(slots, a, sig_s),
        slot_rate=service_factor(1 / k, cs2) * slots / es * (1 - sig_s),
        p_prefill=sig_p,
        prefill_rate=service_factor(1 / k, ex2 / (ex * ex) - 1) / ex * (1 - sig_p),
        busy=busy,
        base_ttft_s=ex + step / 2 + overhead_s,
        bases=tuple((xi + step / 2 + overhead_s, q) for xi, q in zip(x, qs)),
        service_cv2=cs2,
    )


def service_factor(ca2: float, cs2: float) -> float:
    """How much faster than exponential service a queue drains, given the arrival gaps' and
    service times' squared coefficients of variation: the ratio of Kingman / Allen-Cunneen's
    (ca2 + 1) to (ca2 + cs2), multiplying the GI/M wait rate. Poisson (ca2 = 1) and fixed
    service (cs2 = 0) give 2, the old halving; bursty arrivals shrink it toward 1, as the
    arrival clumps, not the service, then make most of the wait."""
    return (ca2 + 1) / (ca2 + cs2)


def _slot_wait(slots: int, a: float, sigma: float) -> float:
    """Chance every slot is busy on arrival: Erlang C, scaled by GI/M/1's sigma / rho for
    bursty arrivals (no change for Poisson, where sigma = rho)."""
    rho = a / slots
    return min(1.0, erlang_c(slots, a) * (sigma / rho if rho > 0 else 1.0))


def busy_point(
    c: MeasuredConfig, w: Workload, slots: int, rps: float, pf: list[float] | None = None, tpot_margin: float = 1.0
) -> OperatingPoint:
    """Expected requests in flight B, from Little's law B = rps * (TTFT(B) + O * TPOT(B)).

    The right side grows with B, so iterating from B = 1 climbs to the fixed point.
    """
    pf = prefill_times(c, w) if pf is None else pf
    b = 1
    for _ in range(slots):
        p = operating_point(c, w, b, pf, tpot_margin)
        nxt = max(1, min(slots, math.ceil(rps * (p.ttft_s + w.mean_output * p.tpot_s))))
        if nxt <= b:
            return p
        b = nxt
    return operating_point(c, w, b, pf, tpot_margin)


# On equal cost, prefer less quantization (no accuracy risk), then more latency headroom.
QUANT_PREFERENCE = {"bf16": 0, "fp8": 1, "awq-int4": 2}


def predict(
    c: MeasuredConfig, w: Workload, max_num_seqs: int, overhead_s: float = 0.0, tpot_margin: float = 1.0
) -> QueuePrediction | None:
    """One replica with this max_num_seqs at w.rps (as limited by KV cache and measurements)."""
    slots = min(max_num_seqs, int((c.kv_cache_tokens - w.prefix_len) // w.kv_per_request), c.max_measured_batch)
    return queue_prediction(c, w, slots, w.rps, overhead_s, tpot_margin=tpot_margin) if slots >= 1 else None


@dataclass(frozen=True)
class ServeCalibration:
    """What the serve runs add to the model.

    - overhead_s: median over runs of measured - predicted p50 TTFT, the fixed cost of
      the online path that offline TTFT measurements miss;
    - by_gpu: p90 TTFT safety factor, the worst measured / predicted (with overhead)
      over that GPU's runs, never below 1. GPUs without runs use the largest.
    - tpot_by_gpu: the same for median TPOT. The planner sizes the queue with TPOT x this,
      so a GPU whose TPOT ran over its prediction under load keeps capacity in hand (run
      070: 36% over at 93% utilization, and the replica fell behind).
    """

    overhead_s: float
    by_gpu: dict[str, float]
    ratios: tuple[tuple[str, str, float], ...]  # (run id, gpu, measured / predicted p90)
    tpot_by_gpu: dict[str, float] = field(default_factory=dict)
    tpot_ratios: tuple[tuple[str, str, float], ...] = ()  # (run id, gpu, measured / predicted TPOT)

    @property
    def default(self) -> float:
        return max(self.by_gpu.values(), default=1.0)

    def __call__(self, gpu: str) -> float:
        return self.by_gpu.get(gpu, self.default)

    def tpot(self, gpu: str) -> float:
        return self.tpot_by_gpu.get(gpu, max(self.tpot_by_gpu.values(), default=1.0))


NO_CALIBRATION = ServeCalibration(0.0, {}, ())


def serve_runs(results: list[dict], configs: list[MeasuredConfig]) -> list[tuple[dict, MeasuredConfig, Workload]]:
    by_key = {(c.model.name, c.engine, *c.key): c for c in configs}
    out = []
    for r in results:
        if r["suite"] not in SERVE_SUITES:
            continue
        c = by_key.get((r.get("model", DEFAULT_MODEL), SERVE_SUITES[r["suite"]], r["gpu"], r["quant"], r.get("tp", 1)))
        if c is not None:
            s = r["serve"]
            w = Workload.uniform(s["prompt"], s["output"], s.get("range_ratio", 0.0), s["rps"], 1e9, 1e9,
                                 prefix=s.get("prefix", 0)).with_burstiness(s.get("burstiness", 1.0))
            out.append((r, c, w))
    return out


# Achieved / offered request rate below which a serve run counts as overloaded. Completions
# lag arrivals by the drain of the last requests (a ~15 s service time gives run 072 0.90
# while it kept up); the one run that fell behind (070) completed 0.73. Every other run: >= 0.90.
KEPT_UP = 0.85


def saturated(r: dict) -> bool:
    """The replica fell behind with every slot full: by Little's law the mean number of
    requests in the system (completed req/s x mean end-to-end latency) reached max_num_seqs,
    so requests waited outside the slots for the whole run. Run 097 completed 90% of its
    load (above KEPT_UP) this way, its queue growing to an 8 s p90 TTFT."""
    res = r["result"]["serve"]["result"]
    e2e = res.get("mean_e2el_ms") or res.get("mean_e2e_latency_ms")
    return bool(e2e) and res["request_throughput"] * e2e / 1e3 >= r["serve"]["max_num_seqs"]


def serve_calibration(
    results: list[dict] | None = None,
    configs: list[MeasuredConfig] | None = None,
    exclude: frozenset[str] = frozenset(),
    engine: str = "vllm",
) -> ServeCalibration:
    """Fit overhead and margins on `engine`'s serve runs, leaving out run ids in `exclude`.

    By default every serve run counts, for any model: a run is predicted from the configs
    the recommender would use for its model (measured, or transferred from Qwen-7B)."""
    import statistics

    from .models import registry
    from .transfer import candidate_configs
    from .validation import load_results

    results = load_results() if results is None else results
    if configs is None:
        configs = [c for m in registry() for c in candidate_configs(m, results)]
    runs = []
    for r, c, w in serve_runs(results, configs):
        # A run with more slots than the curves are trusted for (SGLang past its CUDA-graph
        # limit) can't be predicted; it says nothing about overhead or margins.
        if c.engine != engine or r["serve"]["max_num_seqs"] > c.max_measured_batch or r["id"] in exclude:
            continue
        runs.append((r, c, w))
    measured = lambda r, k: r["result"]["serve"]["result"][k] / 1e3  # noqa: E731
    # 1. TPOT margins, from the raw predictions. A saturated replica ran every slot full, so its
    # TPOT is compared with the prediction at max_num_seqs, not at the busy batch it never had.
    tpot_ratios = []
    for r, c, w in runs:
        q = predict(c, w, r["serve"]["max_num_seqs"])
        if q is not None:
            at = operating_point(c, w, q.slots).tpot_s if saturated(r) else q.busy.tpot_s
            tpot_ratios.append((r["id"], r["gpu"], measured(r, "median_tpot_ms") / at))
    tpot_by_gpu: dict[str, float] = {}
    for _, gpu, ratio in tpot_ratios:
        tpot_by_gpu[gpu] = max(tpot_by_gpu.get(gpu, 1.0), ratio)
    # 2. Overhead and p90 TTFT margins. A replica that fell behind its load (completed under
    # KEPT_UP of the offered requests per second) measured a capacity failure, not a queueing
    # tail; the TPOT margin covers that (run 070), so its TTFT says nothing about the margin.
    preds = []
    for r, c, w in runs:
        res = r["result"]["serve"]["result"]
        q = predict(c, w, r["serve"]["max_num_seqs"])
        if q is not None and res["request_throughput"] >= KEPT_UP * w.rps and not saturated(r):
            preds.append((r, q))
    if not preds:
        return NO_CALIBRATION
    overhead = max(0.0, statistics.median(measured(r, "median_ttft_ms") - q.ttft_p50_s for r, q in preds))
    ratios = tuple((r["id"], r["gpu"], measured(r, "p90_ttft_ms") / (q.ttft_p90_s + overhead)) for r, q in preds)
    by_gpu: dict[str, float] = {}
    for _, gpu, ratio in ratios:
        by_gpu[gpu] = max(by_gpu.get(gpu, 1.0), ratio)
    tpot_ratios = tuple(tpot_ratios)
    return ServeCalibration(overhead, by_gpu, ratios, tpot_by_gpu, tpot_ratios)


def engine_calibrations(results: list[dict] | None = None) -> dict[str, tuple[ServeCalibration, bool]]:
    """engine -> (calibration, has its own serve runs).

    An engine without serve runs uses vLLM's calibration. One with serve runs uses its own
    serving overhead and its own p90 margin on the GPUs it was load-tested on; on other GPUs
    it takes vLLM's margin for that GPU (part of the tail is the hardware), never less than
    its own largest margin."""
    from .calibration import ENGINES

    cals = {e: serve_calibration(results, engine=e) for e in ENGINES}
    base = cals["vllm"]
    out = {}
    for e, c in cals.items():
        if e == "vllm" or not c.ratios:
            out[e] = (c if e == "vllm" else base, e == "vllm")
            continue
        own, own_tpot = c.default, max(c.tpot_by_gpu.values(), default=1.0)
        by_gpu = {g: max(m, own) for g, m in base.by_gpu.items()} | c.by_gpu
        tpot_by_gpu = {g: max(m, own_tpot) for g, m in base.tpot_by_gpu.items()} | c.tpot_by_gpu
        out[e] = (ServeCalibration(c.overhead_s, by_gpu, c.ratios, tpot_by_gpu, c.tpot_ratios), True)
    return out


def recommend(
    w: Workload,
    quants: set[str] | None = None,
    configs: list[MeasuredConfig] | None = None,
    cal: ServeCalibration | dict[str, ServeCalibration] | None = None,
    model: str = DEFAULT_MODEL,
    engines: set[str] | None = None,
) -> list[Recommendation]:
    """All candidate configs for `model`, feasible ones first, cheapest first.

    Serving overhead and p90 margins come from each engine's serve runs (all models). An
    engine without serve runs borrows vLLM's, and its rows are marked not load-tested."""
    from dataclasses import replace

    from .transfer import candidate_configs

    configs = candidate_configs(model) if configs is None else configs
    cals = engine_calibrations() if cal is None else cal
    awq_repo = resolve_model(model).awq_repo
    recs = []
    for c in configs:
        if (quants is not None and c.quant.name not in quants) or (engines is not None and c.engine not in engines):
            continue
        ecal, tested = (cals, True) if isinstance(cals, ServeCalibration) else cals[c.engine]
        recs.append(replace(
            evaluate(c, w, ecal(c.gpu.name), ecal.overhead_s, ecal.tpot(c.gpu.name)), load_tested=tested,
            awq_repo=awq_repo if c.quant.name == "awq-int4" else None,
        ))

    def key(r: Recommendation):
        tpot = r.operating.tpot_s if r.operating else 0.0
        return (
            not r.feasible, round(r.cost_per_hour, 6), r.predicted, not r.load_tested,
            QUANT_PREFERENCE[r.quant], tpot, r.gpu, r.engine,
        )

    return sorted(recs, key=key)


def table(w: Workload, recs: list[Recommendation], top: int | None = None) -> str:
    rows = [
        "| GPU | Engine | Quant | Replicas | $/hr | $/1M tokens (in+out) | $/1M output tokens | Busy slots (max_num_seqs) | TTFT ms p90 (× margin) | TPOT ms (× margin) | KV cache tokens | Run |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    feasible = [r for r in recs if r.feasible]
    shown = feasible[:top] if top else feasible
    for r in shown:
        o = r.operating
        note = (" ¹" if r.compile_fallback else "") + (" ⁴" if r.extrapolated else "")
        gpu = r.gpu if r.gpus_per_replica == 1 else f"{r.gpus_per_replica}× {r.gpu}"
        run = f"predicted ² from {r.run_id}" if r.predicted else r.run_id
        rows.append(
            f"| {gpu} | {ENGINE_LABELS[r.engine].split()[0]}{'' if r.load_tested else ' ³'} | {r.quant}{note} | {r.replicas} | {r.cost_per_hour:.2f} "
            f"| {r.cost_per_million_tokens(w):.3f} | {r.cost_per_million_tokens(w, output_only=True):.3f} "
            f"| {o.batch} ({r.max_num_seqs}) | {r.queue.ttft_p90_s * r.ttft_margin * 1e3:.0f} (×{r.ttft_margin:.2f}) "
            f"| {o.tpot_s * 1e3:.1f} (×{r.tpot_margin:.2f}) "
            f"| {r.kv_cache_tokens:,} | {run} |"
        )
    if not feasible:
        rows.append("| _none_ | | | | | | | | | | | |")
    infeasible = [r for r in recs if not r.feasible]
    out = "\n".join(rows)
    if infeasible:
        out += "\n\nNot feasible: " + "; ".join(
            f"{'' if r.gpus_per_replica == 1 else f'{r.gpus_per_replica}× '}{r.gpu} {ENGINE_LABELS[r.engine].split()[0]} {r.quant} ({r.reason})"
            for r in infeasible
        ) + "."
    if any(r.compile_fallback for r in shown):
        out += "\n\n¹ benchmarked with vLLM's eager compile backend after an Inductor error."
    if any(r.predicted for r in shown):
        out += (
            "\n\n² never run for this model: curves transferred from the named Qwen2.5-7B run "
            "(see \"Predicting models we never benchmarked\" in docs/benchmarks.md)."
        )
    if any(r.extrapolated for r in shown):
        out += (
            "\n\n⁴ some requests are longer than the 4,096-token context the benchmarks used: their TTFT "
            "and decode cost are extrapolated with the roofline."
        )
    if any(not r.load_tested for r in shown):
        out += (
            "\n\n³ no load test on this engine yet: serving overhead and p90 margins are borrowed "
            "from vLLM's serve runs."
        )
    return out


# Example workloads for the README. Change them here, not in the README.
EXAMPLES = (
    ("Chat assistant", Workload(1024, 256, rps=5, ttft_slo_s=0.5, tpot_slo_s=0.05)),
    ("Long-context interactive", Workload(2048, 256, rps=20, ttft_slo_s=0.3, tpot_slo_s=0.03)),
    ("Offline batch generation", Workload(512, 512, rps=50, ttft_slo_s=5.0, tpot_slo_s=0.2)),
)


def examples_markdown(top: int = 3) -> str:
    from .transfer import candidate_configs

    configs = candidate_configs()
    cal = engine_calibrations()
    parts = []
    for name, w in EXAMPLES:
        recs = recommend(w, configs=configs, cal=cal)
        parts.append(f"**{name}:** {describe(w)}.\n\n{table(w, recs, top)}")
    return "\n\n".join(parts)


def other_models_markdown(top: int = 3) -> str:
    """The first example workload for every registry model besides the default."""
    from .transfer import candidate_configs

    cal = engine_calibrations()
    name, w = EXAMPLES[0]
    parts = []
    for model in registry():
        if model == DEFAULT_MODEL:
            continue
        recs = recommend(w, configs=candidate_configs(model), cal=cal, model=model)
        parts.append(f"**{model}, {name.lower()}:** {describe(w)}.\n\n{table(w, recs, top)}")
    return "\n\n".join(parts)


def describe(w: Workload) -> str:
    return (
        (f"{w.prompt_len}-token prompts, {w.output_len}-token outputs, " if w.fixed else
         f"prompts {w.mean_prompt:.0f} tokens on average (CV {w.cv('prompt'):.2f}), outputs "
         f"{w.mean_output:.0f} (CV {w.cv('output'):.2f}), ")
        + (f"the first {w.prefix_len} prompt tokens shared, " if w.prefix_len else "")
        + (f"bursty arrivals (burstiness {w.burstiness:g}), " if w.burstiness != 1 else "")
        + f"{w.rps:g} requests/s, "
        f"TTFT ≤ {w.ttft_slo_s * 1e3:g} ms, TPOT ≤ {w.tpot_slo_s * 1e3:g} ms"
    )


def engine_args(r: Recommendation) -> str:
    """The recommendation as the engine's own launch settings."""
    # The KV cache was measured with this context length. Engines default to the model's own
    # maximum, which can exceed the KV cache of a small GPU and stop the server from starting.
    extra = f", {'context_length' if r.engine == 'sglang' else 'max_model_len'}={r.max_model_len}"
    if r.quant == "fp8":
        extra += ", quantization=fp8"  # quantized from the BF16 checkpoint at load time
    elif r.quant == "awq-int4" and r.awq_repo:
        extra += f", model={r.awq_repo}"
    if r.engine == "sglang":  # memory fraction: SGLang's default, as benchmarked
        cache = "radix cache on" if r.prefix_caching else "disable_radix_cache"
        return f"tp_size={r.gpus_per_replica}, max_running_requests={r.max_num_seqs}, {cache}{extra}"
    return (
        f"tensor_parallel_size={r.gpus_per_replica}, max_num_seqs={r.max_num_seqs}, "
        f"gpu_memory_utilization={DEFAULT_GPU_MEMORY_UTILIZATION}"
        + (", enable_prefix_caching=True" if r.prefix_caching else "") + extra
    )


def main(argv: list[str] | None = None) -> int:
    """`python -m capacity_planner.recommend ...` = `capacity-planner recommend ...`."""
    from .cli import main as cli_main

    return cli_main(["recommend", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    sys.exit(main())
