import json

import pytest

from capacity_planner import cli
from tests.test_models import LLAMA_8B, hub  # noqa: F401  (fixture)


def run(capsys, *argv):
    rc = cli.main(list(argv))
    out = capsys.readouterr()
    return rc, out.out, out.err


CHAT = ["--prompt", "1024", "--output", "256", "--rps", "5", "--ttft-ms", "500", "--tpot-ms", "50"]


def test_recommend_text(capsys):
    rc, out, _ = run(capsys, "recommend", "--model", "Qwen/Qwen2.5-7B-Instruct", *CHAT)
    assert rc == 0 and out.startswith("Qwen2.5-7B-Instruct: 1024-token prompts")
    assert "| GPU | Engine |" in out and "\nRecommended: 1 x " in out and "per 1M tokens" in out


def test_recommend_json_and_filters(capsys):
    rc, out, _ = run(capsys, "recommend", *CHAT, "--json", "--gpu", "H100", "--engine", "sglang")
    data = json.loads(out)
    assert rc == 0 and data["benchmarked"] and data["model"] == "Qwen2.5-7B-Instruct"
    recs = data["recommendations"]
    assert recs and all(r["gpu"] == "H100" and r["engine"] == "sglang" for r in recs)
    best = recs[0]
    assert best["feasible"] and best["ttft_p90_ms"] * best["ttft_margin"] <= 500 and best["tpot_ms"] <= 50
    assert "max_running_requests" in best["launch"]


def test_recommend_hub_model(capsys, hub):  # noqa: F811
    served, _ = hub
    served["meta-llama/Llama-3.1-8B-Instruct"] = LLAMA_8B
    rc, out, _ = run(capsys, "recommend", "--model", "meta-llama/Llama-3.1-8B-Instruct", *CHAT)
    assert rc == 0 and "Not benchmarked here" in out and "Recommended (predicted)" in out


def test_errors_are_one_line(capsys, hub):  # noqa: F811
    served, _ = hub
    served["deepseek-ai/DeepSeek-V2-Lite-Chat"] = {**LLAMA_8B, "n_routed_experts": 64, "kv_lora_rank": 512}
    rc, _, err = run(capsys, "recommend", "--model", "deepseek-ai/DeepSeek-V2-Lite-Chat", *CHAT)
    assert rc == 2 and "latent attention" in err and "Traceback" not in err
    rc, _, err = run(capsys, "recommend", "--model", "foo", *CHAT)
    assert rc == 2 and "owner/name" in err


def test_impossible_targets(capsys):
    rc, out, _ = run(capsys, "recommend", *CHAT[:6], "--ttft-ms", "1", "--tpot-ms", "1")
    assert rc == 1 and "No configuration meets these targets." in out


@pytest.mark.parametrize("cmd", ["models", "gpus"])
def test_listings(capsys, cmd):
    rc, out, _ = run(capsys, cmd)
    assert rc == 0 and ("Qwen2.5-32B-Instruct" in out if cmd == "models" else "H100" in out)


def test_traffic_shapes(capsys, tmp_path):
    base = ["recommend", "--rps", "5", "--ttft-ms", "500", "--tpot-ms", "50", "--json"]
    rc, out, _ = run(capsys, *base, "--prompt", "1024", "--output", "256", "--range-ratio", "0.9")
    wl = json.loads(out)["workload"]
    assert rc == 0 and wl["prompt_tokens_cv"] == pytest.approx(0.52, abs=0.01)
    rc, out, _ = run(capsys, *base, "--prompt", "1024", "--output", "256", "--prompt-cv", "0.5")
    wl = json.loads(out)["workload"]
    assert rc == 0 and wl["output_tokens_cv"] == 0 and 0.4 < wl["prompt_tokens_cv"] < 0.55
    csv = tmp_path / "lens.csv"
    csv.write_text("prompt_tokens,completion_tokens\n100,10\n300,30\n")
    jsonl = tmp_path / "lens.jsonl"
    jsonl.write_text('{"prompt": 100, "output": 10}\n{"prompt": 300, "output": 30}\n')
    for f in (csv, jsonl):
        rc, out, _ = run(capsys, *base, "--lengths", str(f))
        wl = json.loads(out)["workload"]
        assert rc == 0 and (wl["prompt_tokens_mean"], wl["output_tokens_mean"]) == (200, 20)
    rc, _, err = run(capsys, *base)
    assert rc == 2 and "--lengths FILE" in err
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    rc, _, err = run(capsys, *base, "--lengths", str(bad))
    assert rc == 2 and "none of" in err


def test_version(capsys):
    from pathlib import Path

    from capacity_planner import __version__

    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out.strip() == f"capacity-planner {__version__}"
    tomllib = pytest.importorskip("tomllib")  # Python 3.11+
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert "version" in project["dynamic"] and project["name"] == "capacity-planner"


BASE = ["recommend", "--rps", "5", "--ttft-ms", "500", "--tpot-ms", "50"]


@pytest.mark.parametrize("extra, why", [
    (["--prompt", "100", "--output", "20", "--rps", "inf"], "finite"),
    (["--prompt", "100", "--output", "20", "--ttft-ms", "nan"], "finite"),
    (["--prompt", "100", "--output", "20", "--prompt-cv", "-1"], "0 or more"),
    (["--prompt", "100", "--output", "20", "--prompt-cv", "nan"], "0 or more"),
    (["--prompt", "100", "--output", "20", "--range-ratio", "0.5", "--prompt-cv", "1"], "give one"),
    (["--prompt", "100", "--output", "20", "--prefix-len", "100"], "shortest is 100"),
    (["--lengths", "no-such-file.csv"], "no-such-file.csv: No such file"),
    (["--lengths", "no-such-file.csv", "--prompt", "100"], "one or the other"),
])
def test_bad_input_is_one_clear_line(capsys, extra, why):
    rc, _, err = run(capsys, *BASE, *extra)
    assert rc == 2 and why in err and err.count("\n") == 1


def test_top_must_be_positive(capsys):
    with pytest.raises(SystemExit):
        cli.main(["recommend", *CHAT, "--top", "0"])
    assert "must be 1 or more" in capsys.readouterr().err


@pytest.mark.parametrize("text", [
    "\ufeffprompt,output\n100,10\n300,30\n", "Prompt, Output\n100, 10\n300, 30\n",
    '[{"prompt": 100, "output": 10}, {"prompt": 300, "output": 30}]',
])
def test_length_file_formats(tmp_path, text):
    f = tmp_path / "f"
    f.write_text(text, encoding="utf-8")
    assert cli.read_length_pairs(str(f)) == [(100, 10), (300, 30)]


@pytest.mark.parametrize("text, why", [
    ("prompt,output\n100,10\n100,0\n", "row 2: output must be a positive"), ("prompt,output\n1,x\n", "not 'x'"),
    ("{bad\n", "not valid JSON"), ("[1, 2]", "must be an object"), ("", "no rows"),
])
def test_bad_length_files(tmp_path, text, why):
    f = tmp_path / "f"
    f.write_text(text)
    with pytest.raises(ValueError, match=why):
        cli.read_length_pairs(str(f))


def test_launch_settings_are_complete(capsys):
    def launch(*argv):
        return json.loads(run(capsys, "recommend", *CHAT, "--json", *argv)[1])["recommendations"][0]["launch"]

    assert "max_model_len=4096" in launch("--gpu", "H100", "--engine", "vllm", "--quant", "bf16")
    assert "quantization=fp8" in launch("--gpu", "H100", "--quant", "fp8")
    assert "model=Qwen/Qwen2.5-7B-Instruct-AWQ" in launch("--gpu", "H100", "--quant", "awq-int4")
    assert "context_length=4096" in launch("--gpu", "H100", "--engine", "sglang", "--quant", "bf16")
    assert "max_model_len=9256" in launch("--gpu", "H100", "--engine", "vllm", "--prompt", "9000")


def test_nothing_to_plan_with_is_explained(capsys):
    rc, out, _ = run(capsys, "recommend", *CHAT, "--model", "OLMoE-1B-7B-Instruct", "--engine", "sglang")
    assert rc == 1 and "mixture-of-experts models are vLLM-only" in out


def test_unknown_architecture_is_flagged(capsys, hub):  # noqa: F811
    served, _ = hub
    served["me/new"] = {**LLAMA_8B, "model_type": "brand_new"}
    served["me/llama"] = {**LLAMA_8B, "model_type": "llama"}
    assert "Warning: Architecture 'brand_new'" in run(capsys, "recommend", *CHAT, "--model", "me/new")[1]
    assert "Warning" not in run(capsys, "recommend", *CHAT, "--model", "me/llama")[1]
    assert json.loads(run(capsys, "recommend", *CHAT, "--model", "me/new", "--json")[1])["note"]


def test_context_length_stays_within_the_model(capsys, hub):  # noqa: F811
    """TinyLlama supports 2048 tokens; launching with the benchmarks' 4096 would be refused."""
    hub[0]["me/short"] = {**LLAMA_8B, "model_type": "llama", "max_position_embeddings": 2048}
    out = json.loads(run(capsys, "recommend", *CHAT, "--model", "me/short", "--json")[1])
    assert all("4096" not in r.get("launch", "") for r in out["recommendations"])
    assert "=2048" in out["recommendations"][0]["launch"]
