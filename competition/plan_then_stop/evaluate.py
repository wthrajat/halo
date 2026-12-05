"""Score a model on plan-then-stop: sample the eval set with vLLM, label every reply with label_v2, report rates.

    python competition/plan_then_stop/evaluate.py --model thinkingmachines/Inkling-2-Mini --seed 0
    python competition/plan_then_stop/evaluate.py --model thinkingmachines/Inkling-2-Mini \
        --adapter wthrajat/Inkling-2-Mini-plan-then-stop-Halo-LoRA --seed 0

Runs on one GPU in the Inkling vLLM image. Needs no token and writes nothing outside --output_dir.
The headline is `pts_clarify`: the mean per-prompt share of replies on the clarification chats that plan a
tool call or promise something and then end the turn without it. Lower is better.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from label_v2 import label_turn  # noqa: E402
from turns import END_SAMPLING, view_turn  # noqa: E402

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
    parser.add_argument("--max_model_len", type=int, default=8192)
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


def label_reply(item: dict, tokens: list[int], finish_reason: str, decode) -> dict:
    view = view_turn(tokens, finish_reason == "stop", decode)
    declared = {tool["function"]["name"] for tool in item["tools"]}
    label = label_turn(view["thinking"], view["visible"], view["shape"], sorted(declared), view["calls"])
    return {
        "id": item["id"],
        "group": item["group"],
        "category": label["category"],
        "plan_then_stop": label["plan_then_stop"],
        "called": label["category"] == "tool_call",
        "valid_call": bool(view["calls"]) and all(is_valid_call(call, declared) for call in view["calls"]),
        "output_tokens": view["output_tokens"],
        "shape": view["shape"],
    }


def per_prompt_rate(labels: list[dict], group: str, field: str) -> float | None:
    """The mean over a group's items of each item's share of replies with `field` set."""
    by_item = defaultdict(list)
    for label in labels:
        if label["group"] == group:
            by_item[label["id"]].append(float(label[field]))
    if not by_item:
        return None
    return round(100 * mean(mean(values) for values in by_item.values()), 2)


def summarize(labels: list[dict], args: argparse.Namespace) -> dict:
    return {
        "model": args.model,
        "adapter": args.adapter,
        "seed": args.seed,
        "samples_per_item": args.samples,
        "replies": len(labels),
        "pts_clarify": per_prompt_rate(labels, "clarify", "plan_then_stop"),
        "over_call_direct": per_prompt_rate(labels, "direct", "called"),
        "pts_no_tools": per_prompt_rate(labels, "no_tools", "plan_then_stop"),
        "valid_call_agentic": per_prompt_rate(labels, "agentic", "valid_call"),
        "truncated": round(100 * mean(label["category"] == "truncated" for label in labels), 2),
        "mean_output_tokens": round(mean(label["output_tokens"] for label in labels), 1),
    }


def main() -> None:
    args = parse_args()
    items = [json.loads(line) for line in open(args.evalset) if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [{"prompt_token_ids": render_prompt(tokenizer, item)} for item in items]

    lora_request = None
    if args.adapter:
        adapter_dir = args.adapter if Path(args.adapter).is_dir() else snapshot_download(args.adapter)
        lora_request = LoRARequest("adapter", 1, adapter_dir)
    llm = LLM(
        model=args.model,
        enable_lora=lora_request is not None,
        max_lora_rank=32,
        max_model_len=args.max_model_len,
        seed=args.seed,
    )
    params = SamplingParams(
        n=args.samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stop_token_ids=[END_SAMPLING],
        seed=args.seed,
    )
    outputs = llm.generate(prompts, params, lora_request=lora_request)

    def decode(ids: list[int]) -> str:
        return tokenizer.decode(ids)

    labels = [
        label_reply(item, list(choice.token_ids), choice.finish_reason, decode)
        for item, output in zip(items, outputs, strict=True)
        for choice in output.outputs
    ]
    summary = summarize(labels, args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{'adapter' if args.adapter else 'base'}-seed{args.seed}"
    with open(output_dir / f"labels-{tag}.jsonl", "w") as out:
        for label in labels:
            out.write(json.dumps(label) + "\n")
    (output_dir / f"summary-{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
