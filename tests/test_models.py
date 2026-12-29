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


def test_moe_and_multimodal_configs_are_refused(hub):
    served, _ = hub
    served["mistralai/Mixtral-8x7B-Instruct-v0.1"] = {**LLAMA_8B, "num_local_experts": 8}
    served["google/gemma-3-12b-it"] = {"architectures": ["Gemma3ForConditionalGeneration"], "text_config": {}}
    with pytest.raises(M.UnsupportedModel, match="mixture-of-experts"):
        M.load_model("mistralai/Mixtral-8x7B-Instruct-v0.1")
    with pytest.raises(M.UnsupportedModel, match="multimodal"):
        M.load_model("google/gemma-3-12b-it")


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
