"""Score a model on plan-then-stop: sample the eval set with vLLM, label every reply with label_v2, report rates.

    python competition/plan_then_stop/evaluate.py --seed 0
    python competition/plan_then_stop/evaluate.py --adapter <Hub repo or directory of a Halo LoRA> --seed 0

`--engine hf` (the default) samples with Transformers in Halo's training image, where Inkling-2-Mini loads as Halo
trains it and a Halo adapter loads through PEFT. `--engine vllm` samples with vLLM 0.35 or later, which drops LoRA
on this model, so it scores a merged checkpoint (merge_adapter.py) passed as --model.
Runs on one GPU, needs no token and writes nothing outside --output_dir.
The headline is `pts_clarify`: the mean per-prompt share of replies on the clarification chats that plan a
tool call or promise something and then end the turn without it. Lower is better.
"""

import argparse
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from label_v2 import label_turn  # noqa: E402
from turns import view_turn  # noqa: E402

EVALSET = HERE / "data" / "evalset.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--adapter", default=None, help="LoRA adapter: a Hub repo or a local directory")
    parser.add_argument("--evalset", default=str(EVALSET))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8, help="replies per eval item")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=2000)
    parser.add_argument("--engine", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--batch_prompts", type=int, default=8, help="prompts per generate call (hf engine)")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N eval items")
    parser.add_argument("--save_text", action="store_true", help="keep each reply's visible text and calls")
    parser.add_argument("--output_dir", default="/tmp/plan-then-stop-eval")
    return parser.parse_args()


def render_prompt(tokenizer, item: dict) -> list[int]:
    system = [{"role": "system", "content": item["system"]}] if item["system"] else []
    text = tokenizer.apply_chat_template(
        [*system, *item["messages"]],
        tools=item["tools"] or None,
        reasoning_effort=item["effort"],
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def is_valid_call(call: dict, declared: set[str]) -> bool:
    return call["name"] in declared and call["arguments"] is not None


def label_reply(item: dict, tokens: list[int], finish_reason: str, decode, save_text: bool = False) -> dict:
    view = view_turn(tokens, finish_reason == "stop", decode)
    declared = {tool["function"]["name"] for tool in item["tools"]}
    label = label_turn(view["thinking"], view["visible"], view["shape"], sorted(declared), view["calls"])
    return {
        "id": item["id"],
        "group": item["group"],
        "train_overlap": "v1_task_overlap:train" in item.get("tags", []),
        "category": label["category"],
        "plan_then_stop": label["plan_then_stop"],
        "called": label["category"] == "tool_call",
        "valid_call": bool(view["calls"]) and all(is_valid_call(call, declared) for call in view["calls"]),
        "output_tokens": view["output_tokens"],
        "shape": view["shape"],
        **({"visible": view["visible"], "calls": view["calls"]} if save_text else {}),
    }


def per_prompt_rate(labels: list[dict], group: str, field: str, *, skip_train_overlap: bool = False) -> float | None:
    """The mean over a group's items of each item's share of replies with `field` set."""
    by_item = defaultdict(list)
    for label in labels:
        if label["group"] == group and not (skip_train_overlap and label["train_overlap"]):
            by_item[label["id"]].append(float(label[field]))
    if not by_item:
        return None
    return round(100 * mean(mean(values) for values in by_item.values()), 2)


def summarize(labels: list[dict], args: argparse.Namespace) -> dict:
    return {
        "model": args.model,
        "adapter": args.adapter,
        "engine": args.engine,
        "seed": args.seed,
        "samples_per_item": args.samples,
        "replies": len(labels),
        "pts_clarify": per_prompt_rate(labels, "clarify", "plan_then_stop"),
        "pts_clarify_without_train_overlap": per_prompt_rate(
            labels, "clarify", "plan_then_stop", skip_train_overlap=True
        ),
        "over_call_direct": per_prompt_rate(labels, "direct", "called"),
        "pts_no_tools": per_prompt_rate(labels, "no_tools", "plan_then_stop"),
        "valid_call_agentic": per_prompt_rate(labels, "agentic", "valid_call"),
        "truncated": round(100 * mean(label["category"] == "truncated" for label in labels), 2),
        "mean_output_tokens": round(mean(label["output_tokens"] for label in labels), 1),
    }


def main() -> None:
    args = parse_args()
    items = [json.loads(line) for line in open(args.evalset) if line.strip()][: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [render_prompt(tokenizer, item) for item in items]

    engine = importlib.import_module(f"sample_{args.engine}")
    model = engine.load_model(args.model, args.adapter)
    replies = engine.sample(
        model,
        prompts,
        samples=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        batch_prompts=args.batch_prompts,
    )
    labels = [
        label_reply(item, tokens, finish_reason, tokenizer.decode, args.save_text)
        for item, item_replies in zip(items, replies, strict=True)
        for tokens, finish_reason in item_replies
    ]
    summary = summarize(labels, args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = Path(args.model).name if Path(args.model).is_dir() else args.model.split("/")[-1]
    tag = f"{model_name}{'-adapter' if args.adapter else ''}-seed{args.seed}"
    with open(output_dir / f"labels-{tag}.jsonl", "w") as out:
        for label in labels:
            out.write(json.dumps(label) + "\n")
    (output_dir / f"summary-{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
