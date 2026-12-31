import io
import json
import urllib.error

import pytest

from capacity_planner import models as M
from capacity_planner.models import load_model, registry


@pytest.fixture
def qwen():
    return load_model("Qwen2.5-7B-Instruct")


def test_param_count_matches_model_card(qwen):
    # Model card: "Number of Parameters: 7.61B; Number of Parameters (Non-Embedding): 6.53B".
    assert qwen.total_params == 7_615_616_512
    assert round(qwen.non_embedding_params / 1e9, 2) == 6.53


def test_architecture(qwen):
    assert qwen.head_dim == 128
    assert qwen.kv_dim == 512  # GQA: 4 KV heads
    assert not qwen.tie_word_embeddings


def test_kv_bytes_per_token(qwen):
    # 2 (K,V) * 28 layers * 4 heads * 128 dim * 2 bytes
    assert qwen.kv_bytes_per_token("bf16") == 57_344
    assert qwen.kv_bytes_per_token("fp8") == 28_672


def test_flops_per_token(qwen):
    # Decoder linears + lm_head, 2 FLOPs per weight.
    expected = 2 * (qwen.decoder_linear_params + 152064 * 3584)
    assert qwen.linear_flops_per_token() == expected
    assert qwen.linear_flops_per_token(include_lm_head=False) == 2 * qwen.decoder_linear_params
    assert qwen.attention_flops_per_token(1000) == 4 * 28 * 3584 * 1000


def test_unknown_model():
    with pytest.raises(KeyError):
        load_model("nope")


@pytest.mark.parametrize("name", sorted(registry()))
def test_param_count_matches_checkpoint_bytes(name):
    """Every registry model ships BF16 safetensors, so the checkpoint is 2 bytes per parameter."""
    import json
    from importlib import resources

    cfg = json.loads(resources.files("capacity_planner").joinpath("data", registry()[name].file).read_text())
    assert cfg["_source"]["safetensors_total_bytes"] == 2 * load_model(name).total_params


# --- models from the Hugging Face Hub (network mocked) --------------------------------

LLAMA_8B = {  # meta-llama/Llama-3.1-8B-Instruct config.json, architecture fields
    "architectures": ["LlamaForCausalLM"], "attention_bias": False, "mlp_bias": False,
    "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
    "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 128256,
    "max_position_embeddings": 131072, "tie_word_embeddings": False,
}


@pytest.fixture
def hub(monkeypatch, tmp_path):
    """Serve configs from a dict instead of huggingface.co; record requests."""
    served, seen = {}, []

    def urlopen(req, timeout=None):
        seen.append(req)
        repo = req.full_url.split("huggingface.co/")[1].split("/resolve/")[0]
        if repo not in served:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        if served[repo] == "gated" and not req.get_header("Authorization"):
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)
        return io.BytesIO(json.dumps(served[repo]).encode())

    monkeypatch.setattr(M.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("CAPACITY_PLANNER_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    return served, seen


def test_hub_model_is_fetched_once_and_cached(hub):
    served, seen = hub
    served["meta-llama/Llama-3.1-8B-Instruct"] = LLAMA_8B
    m = M.load_model("meta-llama/Llama-3.1-8B-Instruct")
    assert m.name == "meta-llama/Llama-3.1-8B-Instruct"
    assert m.total_params == 8_030_261_248  # the model card's 8.03B
    assert m.kv_bytes_per_token() == 131_072
    M.load_model("meta-llama/Llama-3.1-8B-Instruct")
    assert len(seen) == 1  # second load from the cache
    assert not M.is_benchmarked("meta-llama/Llama-3.1-8B-Instruct")


def test_gated_hub_model_needs_a_token(hub, monkeypatch):
    served, seen = hub
    served["meta-llama/Llama-3.1-8B-Instruct"] = "gated"
    with pytest.raises(PermissionError, match="HF_TOKEN"):
        M.load_model("meta-llama/Llama-3.1-8B-Instruct")
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    served["meta-llama/Llama-3.1-8B-Instruct"] = LLAMA_8B
    M.load_model("meta-llama/Llama-3.1-8B-Instruct")
    assert seen[-1].get_header("Authorization") == "Bearer hf_test"


def test_unknown_hub_repo(hub):
    with pytest.raises(KeyError, match="no config.json"):
        M.load_model("nobody/nothing")
    with pytest.raises(KeyError, match="owner/name"):
        M.load_model("not-a-repo-id")


MIXTRAL_8X7B = {  # mistralai/Mixtral-8x7B-Instruct-v0.1 config.json, architecture fields
    "architectures": ["MixtralForCausalLM"], "hidden_size": 4096, "intermediate_size": 14336,
    "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32000,
    "max_position_embeddings": 32768, "tie_word_embeddings": False, "num_local_experts": 8,
    "num_experts_per_tok": 2,
}


def test_unsupported_configs_are_refused(hub):
    served, _ = hub
    served["deepseek-ai/DeepSeek-V2-Lite-Chat"] = {**LLAMA_8B, "n_routed_experts": 64, "kv_lora_rank": 512}
    served["openai/gpt-oss-20b"] = {**LLAMA_8B, "num_local_experts": 32, "experts_per_token": 4,
                                    "quantization_config": {"quant_method": "mxfp4"}}
    served["google/gemma-3-12b-it"] = {"architectures": ["Gemma3ForConditionalGeneration"], "text_config": {}}
    served["odd/moe"] = {**LLAMA_8B, "num_local_experts": 8}
    for repo, why in (
        ("deepseek-ai/DeepSeek-V2-Lite-Chat", "latent attention"), ("openai/gpt-oss-20b", "MXFP4"),
        ("google/gemma-3-12b-it", "multimodal"), ("odd/moe", "experts per token"),
    ):
        with pytest.raises(M.UnsupportedModel, match=why):
            M.load_model(repo)


def test_moe_params_and_expert_reads(hub):
    served, _ = hub
    served["mistralai/Mixtral-8x7B-Instruct-v0.1"] = MIXTRAL_8X7B
    m = M.load_model("mistralai/Mixtral-8x7B-Instruct-v0.1")
    assert m.is_moe and m.moe_layers == 32
    assert m.total_params == 46_702_792_704  # Mixtral-8x7B's 46.7B
    assert round(m.active_params / 1e9, 1) == 12.9  # "12.9B active parameters per token"
    assert m.distinct_experts(1) == pytest.approx(2) and m.distinct_experts(0) == 0
    assert m.distinct_experts(64) == pytest.approx(8, rel=1e-6)  # a big batch reads every expert
    q = load_model("Qwen3-30B-A3B-Instruct")  # 128 experts, 8 per token
    assert q.distinct_experts(16) == pytest.approx(128 * (1 - (1 - 8 / 128) ** 16))
    assert load_model().distinct_experts(16) == 0 and not load_model().is_moe


def test_moe_roofline_reads_only_touched_experts():
    from capacity_planner import roofline as rf
    from capacity_planner.gpus import GPUS

    q, h100, bf16 = load_model("Qwen3-30B-A3B-Instruct"), GPUS["H100"], rf.QUANTIZATIONS["bf16"]
    full = rf.weight_bytes(q, bf16)
    one = rf.streamed_weight_bytes(q, bf16, 1)
    expert_bytes = q.moe_layers * q.expert_params * 2
    assert full - one == pytest.approx((q.num_experts - 8) * expert_bytes)
    assert one < rf.streamed_weight_bytes(q, bf16, 32) < full
    # decode at batch 1 reads ~3B params' worth, not 30B: memory time far below a dense 30B
    assert rf.decode_step(h100, q, bf16, 1, 640).memory_s < 0.2 * full / (h100.mem_bw_gbs * 1e9)
    # FLOPs follow active parameters
    assert q.linear_flops_per_token(include_lm_head=False) == 2 * q.active_linear_params
    # a dense model streams every weight whatever the batch
    d = load_model()
    assert rf.streamed_weight_bytes(d, bf16, 1) == rf.weight_bytes(d, bf16)


def test_registry_models_resolve_by_repo_id_without_network(hub):
    _, seen = hub
    assert M.resolve_model("Qwen/Qwen2.5-7B-Instruct").name == "Qwen2.5-7B-Instruct"
    assert M.resolve_model("qwen2.5-32b-instruct").name == "Qwen2.5-32B-Instruct"
    assert M.load_model("Qwen/Qwen2.5-7B-Instruct").name == "Qwen2.5-7B-Instruct"
    assert seen == [] and M.is_benchmarked("Qwen/Qwen2.5-7B-Instruct")


def test_recommend_for_a_hub_model(hub):
    from capacity_planner.recommend import Workload, recommend

    served, _ = hub
    served["meta-llama/Llama-3.1-8B-Instruct"] = LLAMA_8B
    recs = recommend(Workload(1024, 256, 5, 0.5, 0.05), model="meta-llama/Llama-3.1-8B-Instruct")
    feasible = [r for r in recs if r.feasible]
    assert feasible and all(r.predicted for r in recs)
    assert not any(r.quant == "awq-int4" for r in recs)  # no known AWQ checkpoint


def test_rate_limit_is_retried_once_then_reported(monkeypatch, tmp_path):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(req)
        if len(calls) == 1 or req.full_url.endswith("busy/model/resolve/main/config.json"):
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "0"}, None)
        return io.BytesIO(json.dumps(LLAMA_8B).encode())

    monkeypatch.setattr(M.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    monkeypatch.setenv("CAPACITY_PLANNER_CACHE", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert M.load_model("owner/model").num_layers == 32 and len(calls) == 2  # retried
    with pytest.raises(M.HubError, match="HF_TOKEN raises"):
        M.load_model("busy/model")


def test_offline_is_one_line(monkeypatch, tmp_path):
    def urlopen(req, timeout=None):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(M.urllib.request, "urlopen", urlopen)
    monkeypatch.setenv("CAPACITY_PLANNER_CACHE", str(tmp_path))
    with pytest.raises(M.HubError, match="could not reach huggingface.co"):
        M.load_model("owner/model")


@pytest.mark.parametrize("change, why", [
    ({"architectures": ["BertForMaskedLM"]}, "not a text-generation"),
    ({"layer_types": ["full_attention", "linear_attention"]}, "standard attention"),
    ({"mamba_d_state": 16, "attn_layer_period": 8}, "standard attention"),
    ({"hidden_act": "relu2"}, "without a gate"),
    ({"model_type": "starcoder2"}, "without a gate"),
    ({"quantization_config": {"quant_method": "awq"}}, "already-quantized checkpoint (awq)"),
    ({"moe_num_experts": 64, "moe_k": 3}, "unrecognized mixture-of-experts"),
    ({"num_experts": 8, "moe_topk": [2, 2]}, "differ by layer"),
    ({"intermediate_size": [1, 2]}, "one positive integer"),
])
def test_configs_the_formulas_would_get_wrong_are_refused(change, why):
    with pytest.raises(M.UnsupportedModel) as e:
        M.ModelSpec.from_hf_config("m", {**LLAMA_8B, **change})
    assert why in str(e.value)


def test_config_variants():
    base = M.ModelSpec.from_hf_config("m", LLAMA_8B)
    same = {"num_experts": 1, "layer_types": ["full_attention"], "num_local_experts": 0, "quantization_config": None}
    assert M.ModelSpec.from_hf_config("m", {**LLAMA_8B, **same}) == base
    heads = M.ModelSpec.from_hf_config("m", {**LLAMA_8B, "num_key_value_heads": None})
    assert heads.num_kv_heads == LLAMA_8B["num_attention_heads"]
    no_tie = {k: v for k, v in LLAMA_8B.items() if k != "tie_word_embeddings"}
    assert M.ModelSpec.from_hf_config("m", {**no_tie, "model_type": "gemma2"}).lm_head_params == 0
    assert M.ModelSpec.from_hf_config("m", {**no_tie, "model_type": "llama"}).lm_head_params > 0


def test_shared_expert_count_and_leading_dense_layers():
    """GLM-4.5-Air (zai-org/GLM-4.5-Air config): about 106B parameters, 12B active."""
    m = M.ModelSpec.from_hf_config("glm", {
        "architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe", "hidden_size": 4096, "head_dim": 128,
        "intermediate_size": 10944, "moe_intermediate_size": 1408, "num_hidden_layers": 46, "num_attention_heads": 96,
        "num_key_value_heads": 8, "vocab_size": 151552, "max_position_embeddings": 131072, "attention_bias": True,
        "n_routed_experts": 128, "num_experts_per_tok": 8, "n_shared_experts": 1, "first_k_dense_replace": 1,
        "tie_word_embeddings": False,
    })
    assert (m.moe_layers, m.shared_expert_intermediate_size) == (45, 1408)
    assert m.total_params == pytest.approx(106e9, rel=0.02)
    # The published 12B active leaves out the token embedding and output head.
    assert m.active_params - 2 * m.vocab_size * m.hidden_size == pytest.approx(12e9, rel=0.03)
