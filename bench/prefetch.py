"""Download each model the pending runs need into the shared Modal volume, one at a time.

Run by the bench workflow before the GPU jobs. Two jobs that download the same weights into
the volume at the same time can hang: run 074 (Qwen3-30B-A3B, H100) did, while run 075 with
the same weights started with it and spent 224 s downloading. Here every repo is fetched once,
on a CPU container, so GPU jobs start from a warm cache.

    python -m bench.prefetch --matrix '<the plan job's matrix JSON>'
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def repos(matrix: list[dict]) -> list[str]:
    from bench.vllm_bench import hf_model
    from capacity_planner.models import DEFAULT_MODEL

    out: list[str] = []
    for m in matrix:
        if m["suite"] == "micro":
            continue
        repo = hf_model(m.get("model") or DEFAULT_MODEL, m["quant"])[0]
        if repo not in out:
            out.append(repo)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    args = ap.parse_args(argv)
    todo = repos(json.loads(args.matrix))
    if not todo:
        print("nothing to prefetch")
        return 0
    for key in ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        if key in os.environ:
            os.environ[key] = os.environ[key].strip()
    import modal

    from bench.modal_app import app, download

    with modal.enable_output(), app.run():
        for repo in todo:
            print(f"{repo}: revision {download.remote(repo)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
