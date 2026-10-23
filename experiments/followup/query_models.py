"""Query a model on the follow-up image sets with the frozen benchmark protocol (Sec. 4,
App. Follow-Up Experiments in Detail, "Protocol and cost").

Replicates the harness request exactly (``canyonbench.eval.adapters`` and
``canyonbench.trace.runner._query``): the registered system and user prompt, a 6 x 6 grid with
at most 6 evidence cells, the image thumbnailed to 768 px and sent as JPEG at quality 90,
temperature 0, the strict JSON response schema, and up to three re-queries on a malformed
response before a format failure is recorded. It is self-contained (the prompts and schema are
frozen copies in ``prompts/``) so it does not depend on the checkout it runs beside; when
``canyonbench`` is importable its own response validator is used.

Reads SETS_DIR/<set>_manifest.json for each requested set and appends one JSON row per query to
OUT.jsonl (the row schema is described in the data repository's followup/README.md). Resumable:
rows already in OUT (by key) are skipped. The API key is read from the environment variable
named by ``--api-key-env``. ``--max-calls`` and ``--max-cost`` cap a run.

Usage:
    python -m experiments.followup.query_models SETS_DIR OUT.jsonl --base-url URL \
        --model NAME --api-key-env VAR [--sets sweep,removal] [--prompts neutral_presence_v4] \
        [--workers 48] [--max-tokens 512] [--subset FILE.json]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import yaml
from PIL import Image

HERE = Path(__file__).resolve().parent
PROMPTS = HERE / "prompts"
SCHEMA = json.loads((PROMPTS / "response_schema.json").read_text())
GRID, BUDGET, MAX_SIDE, PARSE_RETRIES = 6, 6, 768, 3


def load_prompts(path: Path) -> dict[str, dict]:
    return {p["id"]: p for p in yaml.safe_load(path.read_text())["prompts"]}


def encode_image(path: Path) -> str:
    with Image.open(path) as src:
        img = src.convert("RGB")
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


VALID = {f"{r},{c}" for r in range(GRID) for c in range(GRID)}


try:  # the harness's own validator when the checkout is importable
    from canyonbench.trace.schemas import TraceResponse as _TraceResponse
except Exception:  # fall back to the equivalent checks in parse()
    _TraceResponse = None


def parse(raw: str) -> dict:
    """TraceResponse validation plus validate_protocol(grid=6, K=6)."""

    if _TraceResponse is not None:
        r = _TraceResponse.model_validate_json(raw)
        r.validate_protocol(grid_size=GRID, cell_budget=BUDGET)
        return r.model_dump()
    v = json.loads(raw)
    if not isinstance(v, dict) or set(v) != {
        "answer",
        "confidence",
        "evidence_cells",
        "cell_ranking",
    }:
        raise ValueError(f"keys {sorted(v) if isinstance(v, dict) else type(v)}")
    if v["answer"] not in ("yes", "no", "abstain"):
        raise ValueError("answer")
    if (
        not isinstance(v["confidence"], int)
        or isinstance(v["confidence"], bool)
        or not 0 <= v["confidence"] <= 100
    ):
        raise ValueError("confidence")
    for name in ("evidence_cells", "cell_ranking"):
        cells = v[name]
        if not isinstance(cells, list) or len(cells) > 10 or len(cells) != len(set(cells)):
            raise ValueError(name)
        if set(cells) - VALID:
            raise ValueError(f"{name} outside grid")
    if set(v["cell_ranking"]) != set(v["evidence_cells"]):
        raise ValueError("ranking != cells")
    if len(v["evidence_cells"]) > BUDGET:
        raise ValueError("over budget")
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("sets_dir", type=Path, help="image sets with <set>_manifest.json files")
    ap.add_argument("out", type=Path, help="JSONL file to append rows to")
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint")
    ap.add_argument("--model", required=True, help="name the server answers to")
    ap.add_argument("--label", default=None, help="model label stored in rows")
    ap.add_argument("--api-key-env", required=True, help="environment variable with the key")
    ap.add_argument("--sets", default="sweep,removal")
    ap.add_argument("--prompts", default="neutral_presence_v4")
    ap.add_argument("--prompt-file", type=Path, default=PROMPTS / "trace_prompts.yaml")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument(
        "--subset", type=Path, default=None, help="JSON list of image paths to restrict to"
    )
    ap.add_argument("--max-calls", type=int, default=0, help="hard cap on HTTP calls (0 = none)")
    ap.add_argument(
        "--max-cost", type=float, default=0.0, help="hard USD cap from reported usage (0 = none)"
    )
    ap.add_argument(
        "--usage", action="store_true", help="request OpenRouter usage accounting (cost per call)"
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="run only the first N pending jobs (pilot)"
    )
    a = ap.parse_args()

    prompts = load_prompts(a.prompt_file)
    label = a.label or a.model
    items = []
    for s in a.sets.split(","):
        items += json.loads((a.sets_dir / f"{s}_manifest.json").read_text())
    if a.subset:
        keep = set(json.loads(a.subset.read_text()))
        items = [it for it in items if it["image"] in keep]
    jobs = []
    for it in items:
        for pid in a.prompts.split(","):
            key = hashlib.sha256(f"{label}|{pid}|{it['image']}".encode()).hexdigest()[:24]
            jobs.append((key, pid, it))
    done = set()
    if a.out.exists():
        for line in a.out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["key"])
    todo = [j for j in jobs if j[0] not in done]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(jobs)} jobs, {len(done)} done, {len(todo)} to run", flush=True)

    key = os.environ[a.api_key_env]
    client = httpx.Client(
        base_url=a.base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {key}"},
        timeout=a.timeout,
        limits=httpx.Limits(max_connections=a.workers + 4),
    )
    lock = threading.Lock()
    calls = {"n": 0, "in": 0, "out": 0, "cost": 0.0}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fh = a.out.open("a")

    def one(job: tuple) -> dict:
        k, pid, it = job
        p = prompts[pid]
        user = p["user"].format(target_class=it["target_class"], grid_size=GRID, cell_budget=BUDGET)
        payload = {
            "model": a.model,
            "messages": [
                {"role": "system", "content": p["system"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + encode_image(a.sets_dir / it["image"])
                            },
                        },
                    ],
                },
            ],
            "temperature": 0,
            "max_tokens": a.max_tokens,
            **({"usage": {"include": True}} if a.usage else {}),
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "canyonbench_response", "strict": True, "schema": SCHEMA},
            },
        }
        errors, raw, parsed, attempts = [], None, None, 0
        row_cost = [0.0]
        t0 = time.monotonic()
        for attempt in range(1, PARSE_RETRIES + 2):
            attempts = attempt  # kept after the loop: the number of requests made
            with lock:
                if a.max_calls and calls["n"] >= a.max_calls:
                    errors.append("max-calls cap reached")
                    break
                if a.max_cost and calls["cost"] >= a.max_cost:
                    errors.append("max-cost cap reached")
                    break
                calls["n"] += 1
            try:
                r = client.post("/chat/completions", json=payload)
                r.raise_for_status()
                v = r.json()
                u = v.get("usage") or {}
                with lock:
                    calls["in"] += int(u.get("prompt_tokens") or 0)
                    calls["out"] += int(u.get("completion_tokens") or 0)
                    calls["cost"] += float(u.get("cost") or 0.0)
                    row_cost[0] += float(u.get("cost") or 0.0)
                raw = v["choices"][0]["message"]["content"]
                parsed = parse(raw)
                break
            except Exception as exc:  # recorded and retried, as in the harness
                errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
        row = {
            "key": k,
            "model": label,
            "prompt_id": pid,
            **it,
            "answer": parsed["answer"] if parsed else None,
            "confidence": parsed["confidence"] if parsed else None,
            "evidence_cells": parsed["evidence_cells"] if parsed else None,
            "format_failure": parsed is None,
            "attempts": attempts,
            "error": " | ".join(errors) if parsed is None else None,
            "raw": raw,
            "latency_s": round(time.monotonic() - t0, 2),
            "cost_usd": round(row_cost[0], 6),
        }
        with lock:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        return row

    n = ff = yes = 0
    t0 = time.monotonic()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, j) for j in todo]
        for f in as_completed(futs):
            row = f.result()
            n += 1
            ff += row["format_failure"]
            yes += row["answer"] == "yes"
            if n % 50 == 0 or n == len(todo):
                el = time.monotonic() - t0
                print(
                    f"{n}/{len(todo)}  {n / el:.1f}/s  format_fail={ff}  yes={yes}  "
                    f"calls={calls['n']} tok_in={calls['in']} tok_out={calls['out']} "
                    f"cost=${calls['cost']:.3f}",
                    flush=True,
                )
    fh.close()
    print(
        f"QUERY OK calls={calls['n']} tok_in={calls['in']} tok_out={calls['out']} "
        f"cost=${calls['cost']:.4f}"
    )


if __name__ == "__main__":
    main()
