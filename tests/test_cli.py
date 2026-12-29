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
    served["mistralai/Mixtral-8x7B-Instruct-v0.1"] = {**LLAMA_8B, "num_local_experts": 8}
    rc, _, err = run(capsys, "recommend", "--model", "mistralai/Mixtral-8x7B-Instruct-v0.1", *CHAT)
    assert rc == 2 and "mixture-of-experts" in err and "Traceback" not in err
    rc, _, err = run(capsys, "recommend", "--model", "foo", *CHAT)
    assert rc == 2 and "owner/name" in err


def test_impossible_targets(capsys):
    rc, out, _ = run(capsys, "recommend", *CHAT[:6], "--ttft-ms", "1", "--tpot-ms", "1")
    assert rc == 1 and "No configuration meets these targets." in out


@pytest.mark.parametrize("cmd", ["models", "gpus"])
def test_listings(capsys, cmd):
    rc, out, _ = run(capsys, cmd)
    assert rc == 0 and ("Qwen2.5-32B-Instruct" in out if cmd == "models" else "H100" in out)
