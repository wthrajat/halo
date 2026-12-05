"""Regression benchmarks for a Halo-trained model (BFCL, IFEval, GSM8K), with the plan-then-stop study's own harness.

The study's harness (`v2/bench` in github.com/wthrajat/plan-then-stop) renders each item with Inkling's tml_v0
renderer and scores raw sampled tokens with each benchmark's official checker. Only the sampling moves here, from
the Tinker API to vLLM; prompts, decoding (greedy, effort 0.9, each benchmark's token cap) and scoring are the
study's.

    # 1. CPU, with the study checkout and tinker-cookbook: render every item's prompt
    python competition/plan_then_stop/benchmarks.py prompts <study>/v2/bench prompts.jsonl
    # 2. one GPU with vLLM 0.35 or later: sample greedily, the base model and the merged checkpoint (merge_adapter.py)
    python competition/plan_then_stop/benchmarks.py sample prompts.jsonl base.raw.jsonl
    python competition/plan_then_stop/benchmarks.py sample prompts.jsonl tuned.raw.jsonl --model <merged checkpoint>
    # 3. CPU: score both arms with the study's checkers and compare them paired by item
    python competition/plan_then_stop/benchmarks.py score <study>/v2/bench base.raw.jsonl tuned.raw.jsonl results.json
"""

import argparse
import importlib
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

BENCHES = ("bfcl", "ifeval", "gsm8k")
MODEL = "thinkingmachines/Inkling-2-Mini"


def _import_harness(bench_dir: str):
    sys.path.insert(0, bench_dir)
    common = importlib.import_module("bench_common")
    benches = {name: importlib.import_module(name).BENCH for name in BENCHES}
    return common, benches


def _items(benches, common) -> dict:
    args = argparse.Namespace(categories=None, per_category=None, seed=0, n=None)
    items = {}
    for name, bench in benches.items():
        if name == "bfcl":
            args.categories = ",".join(importlib.import_module("bfcl").DEFAULT_CATEGORIES)
        items[name] = common.select(bench.load_items(args), None, 0)
    return items


def write_prompts(bench_dir: str, destination: str) -> None:
    common, benches = _import_harness(bench_dir)
    with open(destination, "w") as out:
        for name, items in _items(benches, common).items():
            for item in items:
                row = {
                    "bench": name,
                    "item_id": item.item_id,
                    "prompt_ids": common.prompt_tokens(item, common.EFFORT),
                    "max_tokens": benches[name].max_tokens,
                }
                out.write(json.dumps(row) + "\n")
            print(f"{name}: {len(items)} prompts")


def sample(prompts_path: str, destination: str, model_id: str, max_model_len: int) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sample_vllm = importlib.import_module("sample_vllm")
    rows = [json.loads(line) for line in open(prompts_path)]
    model = sample_vllm.VllmModel(model_id, None, max_model_len=max_model_len)
    by_cap = defaultdict(list)
    for row in rows:
        by_cap[row["max_tokens"]].append(row)
    with open(destination, "w") as out:
        for cap, group in sorted(by_cap.items()):
            replies = sample_vllm.sample(
                model, [row["prompt_ids"] for row in group], samples=1, temperature=0.0, max_tokens=cap, seed=0,
                batch_prompts=0,
            )
            for row, [(tokens, finish_reason)] in zip(group, replies, strict=True):
                raw = {"bench": row["bench"], "item_id": row["item_id"], "arm": "base" if model_id == MODEL else "tuned",
                       "sample": 0, "max_tokens": cap, "tokens": tokens, "stop_type": finish_reason}
                out.write(json.dumps(raw) + "\n")
            print(f"sampled {len(group)} prompts at a {cap}-token cap", flush=True)


def _scored(common, bench, items, raw_rows: list[dict]) -> list[dict]:
    with tempfile.TemporaryDirectory() as folder:
        raw_path = Path(folder) / "arm.raw.jsonl"
        common.write_jsonl(raw_path, raw_rows)
        return common.score_file(bench, items, raw_path)


def score(bench_dir: str, base_path: str, tuned_path: str, destination: str) -> None:
    common, benches = _import_harness(bench_dir)
    items = _items(benches, common)
    arms = {"base": base_path, "tuned": tuned_path}
    raw = {arm: [json.loads(line) for line in open(path)] for arm, path in arms.items()}
    report = {}
    for name, bench in benches.items():
        scored = {arm: _scored(common, bench, items[name], [r for r in rows if r["bench"] == name])
                  for arm, rows in raw.items()}
        metrics = sorted({key for row in scored["base"] for key in row.get("binary", {})})
        paired = {}
        for metric in metrics:
            # BFCL scores each category under its own metric, so a row holds only its category's.
            values = {
                arm: {row["item_id"]: row["binary"][metric] for row in rows if row["binary"].get(metric) is not None}
                for arm, rows in scored.items()
            }
            paired[metric] = common.paired(values["base"], values["tuned"])
        report[name] = {"items": len(items[name]), **{arm: bench.summarize(rows) for arm, rows in scored.items()},
                        "paired": paired}
    Path(destination).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prompts = commands.add_parser("prompts")
    prompts.add_argument("bench_dir")
    prompts.add_argument("destination")
    run = commands.add_parser("sample")
    run.add_argument("prompts")
    run.add_argument("destination")
    run.add_argument("--model", default=MODEL, help="the base model, or a merged checkpoint")
    run.add_argument("--max_model_len", type=int, default=16384)
    scoring = commands.add_parser("score")
    scoring.add_argument("bench_dir")
    scoring.add_argument("base")
    scoring.add_argument("tuned")
    scoring.add_argument("destination")
    args = parser.parse_args()
    if args.command == "prompts":
        write_prompts(args.bench_dir, args.destination)
    elif args.command == "sample":
        sample(args.prompts, args.destination, args.model, args.max_model_len)
    else:
        score(args.bench_dir, args.base, args.tuned, args.destination)


if __name__ == "__main__":
    main()
