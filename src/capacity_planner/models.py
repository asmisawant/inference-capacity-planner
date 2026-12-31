"""Model architecture, parameter counts and per-token costs, derived from a HF config.json."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

DTYPE_BYTES = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0}


class UnsupportedModel(ValueError):
    """The config is not one the roofline formulas cover."""


class HubError(RuntimeError):
    """The Hugging Face Hub could not be reached or refused the request for now."""


# Keys that give a mixture-of-experts model's expert count and experts per token.
EXPERT_COUNT_KEYS = ("num_local_experts", "num_experts", "n_routed_experts")
EXPERTS_PER_TOKEN_KEYS = ("num_experts_per_tok", "experts_per_token", "moe_topk")
REQUIRED_KEYS = (
    "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size",
    "max_position_embeddings",
)
# Shared experts, as a count of extra experts every token runs (GLM-4-MoE, EXAONE-MoE).
SHARED_EXPERT_COUNT_KEYS = ("n_shared_experts", "num_shared_experts")
SHARED_EXPERT_SIZE_KEYS = ("shared_expert_intermediate_size", "shared_intermediate_size")
# Activations of plain two-matrix MLPs. The gated MLPs modelled here have three.
UNGATED_ACTIVATIONS = {"gelu", "gelu_new", "gelu_fast", "relu", "relu2", "xielu"}
UNGATED_MODEL_TYPES = {"starcoder2", "gpt_neox", "phi", "persimmon", "nemotron"}
ATTENTION_LAYER_TYPES = {"full_attention", "sliding_attention", "chunked_attention", "attention"}
STATE_SPACE_KEY = re.compile(r"^(n_)?mamba_|^ssm_|^linear_(num|conv|key|value|attn)_|^attn_(layer_period|type_list)$|^conv_L_cache$")
# Hugging Face model types whose structure these formulas were checked against. Another type
# that passes every check below is planned too, with a note (see architecture_note).
KNOWN_MODEL_TYPES = {
    "llama", "mistral", "ministral", "ministral3", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
    "olmo", "olmo2", "olmo3", "olmoe", "granite", "granitemoe", "granitemoeshared", "granitemoehybrid",
    "gemma", "gemma2", "gemma3_text", "phi3", "phimoe", "cohere", "cohere2", "glm", "glm4", "glm4_moe",
    "smollm3", "internlm3", "ernie4_5", "stablelm", "minimax_m2", "cwm",
}
# Types that share the embedding with lm_head unless their config says otherwise.
TIED_BY_DEFAULT = {"gemma", "gemma2", "gemma3_text", "cohere", "cohere2", "ernie4_5", "smollm3"}


def _check_supported(name: str, cfg: dict) -> None:
    """Refuse configs the formulas would get wrong, rather than guess."""
    if cfg.get("kv_lora_rank"):
        raise UnsupportedModel(f"{name}: multi-head latent attention (DeepSeek MLA) is not modelled yet")
    method = str((cfg.get("quantization_config") or {}).get("quant_method", "")).lower()
    if method == "mxfp4":
        raise UnsupportedModel(f"{name}: natively MXFP4-quantized checkpoints (e.g. gpt-oss) are not modelled yet")
    if cfg.get("quantization_config"):
        raise UnsupportedModel(
            f"{name}: already-quantized checkpoint ({method or 'unknown method'}). Give the original BF16 "
            "model's repo id: the planner considers quantized versions of it itself"
        )
    if "text_config" in cfg:
        raise UnsupportedModel(f"{name}: multimodal configs (text_config) are not modelled yet")
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise UnsupportedModel(
            f"{name}: not a standard decoder-only transformer config (missing {', '.join(missing)})"
        )
    archs = cfg.get("architectures") or []
    if cfg.get("is_encoder_decoder") or (archs and not any(a.endswith(("ForCausalLM", "LMHeadModel")) for a in archs)):
        raise UnsupportedModel(f"{name}: not a text-generation (decoder-only) model ({', '.join(archs)})")
    other = sorted({str(t) for t in cfg.get("layer_types") or []} - ATTENTION_LAYER_TYPES)
    state = [] if cfg.get("layer_types") else [k for k in cfg if STATE_SPACE_KEY.match(k) and cfg[k]]
    if other or state:
        raise UnsupportedModel(
            f"{name}: layers other than standard attention ({', '.join(other or state[:3])}) are not modelled yet"
        )
    act = cfg.get("hidden_act") or cfg.get("hidden_activation")
    if cfg.get("model_type") in UNGATED_MODEL_TYPES or act in UNGATED_ACTIVATIONS:
        raise UnsupportedModel(f"{name}: MLPs without a gate (activation {act}) are not modelled")
    if cfg.get("mlp_bias"):
        raise UnsupportedModel(f"{name}: MLP biases are not modelled")
    bad = [k for k in REQUIRED_KEYS if isinstance(cfg[k], bool) or not isinstance(cfg[k], int) or cfg[k] < 1]
    if bad:
        raise UnsupportedModel(f"{name}: expected one positive integer for {', '.join(bad)}")


def _experts(name: str, cfg: dict) -> dict:
    """The mixture-of-experts fields of a ModelSpec; empty for a dense model."""
    def first(keys):
        return next((cfg[k] for k in keys if cfg.get(k)), 0)

    n, k = first(EXPERT_COUNT_KEYS), first(EXPERTS_PER_TOKEN_KEYS)
    if n == 1:  # one "expert" is a dense MLP
        return {}
    if not n:
        odd = [x for x in cfg if ("expert" in x or x.startswith("moe_")) and cfg[x] and not isinstance(cfg[x], bool)]
        if odd:
            raise UnsupportedModel(f"{name}: unrecognized mixture-of-experts config ({', '.join(sorted(odd)[:3])})")
        return {}
    if not k:
        raise UnsupportedModel(f"{name}: mixture-of-experts config without experts per token")
    size = cfg.get("moe_intermediate_size") or cfg["intermediate_size"]
    shared, count = first(SHARED_EXPERT_SIZE_KEYS), first(SHARED_EXPERT_COUNT_KEYS)
    step, dense_first = cfg.get("decoder_sparse_step") or 1, cfg.get("first_k_dense_replace") or 0
    if not all(isinstance(x, int) for x in (n, k, size, shared, count, step, dense_first)):
        raise UnsupportedModel(f"{name}: mixture-of-experts settings that differ by layer are not modelled")
    dense_only = set(cfg.get("mlp_only_layers") or [])
    return dict(
        num_experts=n,
        experts_per_token=k,
        expert_intermediate_size=size,
        shared_expert_intermediate_size=shared or count * size,
        moe_layers=sum(
            1 for i in range(cfg["num_hidden_layers"])
            if i >= dense_first and i not in dense_only and (i + 1) % step == 0
        ),
    )


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    vocab_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool = False
    qkv_bias: bool = True  # biases on the q/k/v projections (Qwen2 has them, Llama/Granite don't)
    head_dim_override: int | None = None  # some configs set head_dim != hidden / heads
    # Mixture of experts (0 experts: a dense model). An MoE layer replaces the MLP with
    # num_experts expert MLPs of expert_intermediate_size, a router picks experts_per_token
    # of them per token, and an optional shared expert runs for every token.
    num_experts: int = 0
    experts_per_token: int = 0
    expert_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    moe_layers: int = 0  # how many layers are MoE; the others have a dense MLP of intermediate_size
    qk_norm_params_per_layer: int = 0  # per-head (Qwen3) or full (OLMoE) q/k RMSNorm weights

    @classmethod
    def from_hf_config(cls, name: str, cfg: dict) -> "ModelSpec":
        """Decoder-only transformer with GQA attention and gated (SwiGLU) MLPs, dense or
        mixture-of-experts (Mixtral, Qwen2/3-MoE, OLMoE, Granite-MoE, GLM-4-MoE style)."""
        _check_supported(name, cfg)
        archs = cfg.get("architectures") or []
        if "attention_bias" in cfg:
            qkv_bias = bool(cfg["attention_bias"])
        else:  # Qwen2 configs don't carry the flag; their q/k/v projections have biases
            qkv_bias = any(a.startswith("Qwen2") for a in archs)
        moe = _experts(name, cfg)
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
        kv_heads = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
        if any(a.startswith("Qwen3") for a in archs):  # per-head q_norm and k_norm
            qk_norm = 2 * head_dim
        elif any(a.startswith("Olmoe") or a.startswith("Olmo2") for a in archs):  # over the full q and k
            qk_norm = cfg["num_attention_heads"] * head_dim + kv_heads * head_dim
        else:
            qk_norm = 0
        return cls(
            name=name,
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_layers=cfg["num_hidden_layers"],
            num_heads=cfg["num_attention_heads"],
            num_kv_heads=kv_heads,
            vocab_size=cfg["vocab_size"],
            max_position_embeddings=cfg["max_position_embeddings"],
            tie_word_embeddings=cfg.get("tie_word_embeddings", cfg.get("model_type") in TIED_BY_DEFAULT),
            qkv_bias=qkv_bias,
            head_dim_override=cfg.get("head_dim"),
            qk_norm_params_per_layer=qk_norm,
            **moe,
        )

    @property
    def head_dim(self) -> int:
        return self.head_dim_override or self.hidden_size // self.num_heads

    @property
    def q_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    # --- parameter counts -------------------------------------------------
    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    @property
    def attention_params_per_layer(self) -> int:
        """q, k, v and o projections."""
        h = self.hidden_size
        return h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h

    @property
    def expert_params(self) -> int:
        """One expert's gate, up and down projections."""
        return 3 * self.hidden_size * self.expert_intermediate_size

    @property
    def shared_expert_params(self) -> int:
        return 3 * self.hidden_size * self.shared_expert_intermediate_size

    @property
    def dense_layers(self) -> int:
        return self.num_layers - self.moe_layers

    @property
    def linear_params_per_layer(self) -> int:
        """Weights of the matmuls in one dense decoder layer (q, k, v, o, gate, up, down)."""
        return self.attention_params_per_layer + 3 * self.hidden_size * self.intermediate_size

    @property
    def router_params(self) -> int:
        """Routers (and shared-expert gates) of all MoE layers: tiny, kept in BF16."""
        per_layer = self.hidden_size * self.num_experts + (self.hidden_size if self.shared_expert_intermediate_size else 0)
        return self.moe_layers * per_layer

    @property
    def small_params_per_layer(self) -> int:
        """Biases and the RMSNorm weights: tiny, never quantized."""
        bias = (self.q_dim + 2 * self.kv_dim) if self.qkv_bias else 0
        return bias + 2 * self.hidden_size + self.qk_norm_params_per_layer

    @property
    def embedding_params(self) -> int:
        return self.vocab_size * self.hidden_size

    @property
    def lm_head_params(self) -> int:
        return 0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size

    @property
    def decoder_linear_params(self) -> int:
        """Every matmul weight in the decoder layers, all experts included: what memory holds
        and quantization shrinks."""
        if not self.is_moe:
            return self.num_layers * self.linear_params_per_layer
        moe_mlp = self.num_experts * self.expert_params + self.shared_expert_params
        return (
            self.num_layers * self.attention_params_per_layer
            + self.dense_layers * 3 * self.hidden_size * self.intermediate_size
            + self.moe_layers * moe_mlp
        )

    @property
    def active_linear_params(self) -> int:
        """Matmul weights one token runs through: for MoE, only its experts_per_token experts."""
        if not self.is_moe:
            return self.decoder_linear_params
        return self.decoder_linear_params - self.moe_layers * (self.num_experts - self.experts_per_token) * self.expert_params

    def distinct_experts(self, tokens: float) -> float:
        """Expected experts per MoE layer that `tokens` tokens route to, if each picks
        experts_per_token of num_experts uniformly at random: E (1 - (1 - k/E)^tokens).
        One token reads k experts; a large batch reads nearly all of them."""
        if not self.is_moe:
            return 0.0
        e, k = self.num_experts, self.experts_per_token
        return e * (1 - (1 - k / e) ** max(tokens, 0))

    @property
    def total_params(self) -> int:
        return (
            self.embedding_params
            + self.decoder_linear_params
            + self.router_params
            + self.num_layers * self.small_params_per_layer
            + self.hidden_size  # final norm
            + self.lm_head_params
        )

    @property
    def active_params(self) -> int:
        """Parameters one token uses (the 'A3B' in a model name): total minus unused experts."""
        return self.total_params - (self.decoder_linear_params - self.active_linear_params)

    @property
    def non_embedding_params(self) -> int:
        """Matches the model-card convention: total minus input embedding and lm_head."""
        return self.total_params - self.embedding_params - self.lm_head_params

    # --- per-token costs --------------------------------------------------
    def kv_bytes_per_token(self, kv_dtype: str = "bf16", tp: int = 1) -> float:
        """K and V for every layer: 2 * layers * kv_heads * head_dim * bytes.

        With tensor parallelism each GPU holds ceil(kv_heads / tp) heads (replicated when
        tp exceeds the number of KV heads); this is the per-GPU figure.
        """
        heads = -(-self.num_kv_heads // tp)
        return 2 * self.num_layers * heads * self.head_dim * DTYPE_BYTES[kv_dtype]

    def linear_flops_per_token(self, include_lm_head: bool = True) -> float:
        """2 FLOPs (multiply + add) per weight per token for every matmul (for MoE, the
        token's own experts only)."""
        params = self.active_linear_params
        if include_lm_head:
            params += self.vocab_size * self.hidden_size
        return 2.0 * params

    def attention_flops_per_token(self, context_len: int) -> float:
        """QK^T and softmax(.)V for one query token against `context_len` keys, all layers."""
        return 4.0 * self.num_layers * self.q_dim * context_len


DEFAULT_MODEL = "Qwen2.5-7B-Instruct"


@dataclass(frozen=True)
class ModelEntry:
    name: str
    repo: str  # Hugging Face repo of the BF16 weights
    file: str | None = None  # config.json snapshot in capacity_planner/data; None: fetched from the Hub
    awq_repo: str | None = None  # official AWQ int4 checkpoint, if any


def registry() -> dict[str, ModelEntry]:
    """The models this repo benchmarked, with their configs pinned in capacity_planner/data."""
    text = resources.files("capacity_planner").joinpath("data", "models.json").read_text()
    return {m["name"]: ModelEntry(**m) for m in json.loads(text)["models"]}


def resolve_model(name: str) -> ModelEntry:
    """A registry model by name or Hugging Face repo id (any case), else any Hub repo id
    ("owner/name"), whose config is fetched on first use."""
    entries = registry()
    if name in entries:
        return entries[name]
    for e in entries.values():
        if name.lower() in (e.name.lower(), e.repo.lower()):
            return e
    if name.count("/") == 1 and all(name.split("/")):
        return ModelEntry(name=name, repo=name)
    raise KeyError(
        f"unknown model {name!r}: give a Hugging Face repo id like 'owner/name', or one of {sorted(entries)}"
    )


def cache_dir() -> Path:
    return Path(os.environ.get("CAPACITY_PLANNER_CACHE", Path.home() / ".cache" / "capacity-planner"))


HUB_URL = "https://huggingface.co/{repo}/resolve/{revision}/config.json"


def fetch_hub_config(repo: str, revision: str = "main") -> dict:
    """config.json of a Hub repo, cached under cache_dir(). HF_TOKEN is sent if set, which
    gated repos (e.g. Llama) need after their license is accepted on the Hub."""
    path = cache_dir() / "hub" / repo.replace("/", "--") / revision / "config.json"
    if path.exists():
        return json.loads(path.read_text())
    req = urllib.request.Request(HUB_URL.format(repo=urllib.parse.quote(repo), revision=revision))
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                cfg = json.loads(resp.read())
            break
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise PermissionError(
                    f"{repo} is gated, private or misspelled: check the name, accept any license on huggingface.co, and set HF_TOKEN"
                ) from None
            if e.code == 404:
                raise KeyError(f"no config.json for {repo!r} on the Hugging Face Hub") from None
            if e.code == 429 and attempt == 0:  # rate-limited: wait as asked (capped), once
                time.sleep(min(float(e.headers.get("Retry-After") or 5) if e.headers else 5, 30))
                continue
            hint = " Setting HF_TOKEN raises the Hub's rate limit." if e.code == 429 and not token else ""
            raise HubError(f"Hugging Face Hub returned HTTP {e.code} for {repo}.{hint} Try again shortly.") from None
        except urllib.error.URLError as e:
            raise HubError(f"could not reach huggingface.co for {repo}: {e.reason}") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg))
    return cfg


def model_config(entry: ModelEntry) -> dict:
    if entry.file:
        return json.loads(resources.files("capacity_planner").joinpath("data", entry.file).read_text())
    return fetch_hub_config(entry.repo)


def load_model(name: str = DEFAULT_MODEL) -> ModelSpec:
    entry = resolve_model(name)
    return ModelSpec.from_hf_config(entry.name, model_config(entry))


def architecture_note(name: str) -> str | None:
    """A warning for a Hub model whose architecture passed the checks but isn't a known one."""
    entry = resolve_model(name)
    kind = model_config(entry).get("model_type")
    if entry.file or kind in KNOWN_MODEL_TYPES:
        return None
    return (
        f"Architecture {kind!r} has not been checked against the planner's formulas: it is planned as a "
        "standard transformer (grouped-query attention, gated MLPs), which may be wrong."
    )


def is_benchmarked(name: str) -> bool:
    """True for registry models (the ones with benchmark runs); False for Hub models."""
    return resolve_model(name).name in registry()
