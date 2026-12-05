"""Check the DPO training pairs against the eval set for exact and near-duplicate user messages.

    python competition/plan_then_stop/check_overlap.py <train.jsonl> competition/plan_then_stop/data/evalset.jsonl

Training prompts are token ids, so each user message is decoded from between `<|message_user|><|content_text|>`
and `<|end_message|>`. Messages are compared whitespace- and case-normalized: exact matches, then the closest
pairs by difflib's ratio.
"""

import difflib
import json
import re
import sys

from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download

USER_TURN = re.compile(r"<\|message_user\|><\|content_text\|>(.*?)<\|end_message\|>", re.S)
SHORTEST = 20  # characters; shorter turns ("ok", "thanks") repeat across any two chat sets


def normalized(text: str) -> str:
    return " ".join(text.lower().split())


def main() -> None:
    train_path, eval_path = sys.argv[1], sys.argv[2]
    tokenizer = Tokenizer.from_file(hf_hub_download("thinkingmachines/Inkling-2-Mini", "tokenizer.json"))
    train = set()
    for line in open(train_path):
        text = tokenizer.decode(json.loads(line)["prompt_ids"], skip_special_tokens=False)
        train.update(normalized(turn) for turn in USER_TURN.findall(text))
    evaluation = {
        normalized(message["content"]): item["id"]
        for line in open(eval_path)
        for item in [json.loads(line)]
        for message in item["messages"]
        if message["role"] == "user" and isinstance(message["content"], str)
    }
    train = {text for text in train if len(text) >= SHORTEST}
    evaluation = {text: item for text, item in evaluation.items() if len(text) >= SHORTEST}
    exact = sorted(evaluation[text] for text in train & evaluation.keys())
    closest = sorted(
        ((difflib.SequenceMatcher(None, a, b).ratio(), a[:80], b[:80]) for a in train for b in evaluation),
        reverse=True,
    )[:5]
    report = {
        "train_user_messages": len(train),
        "eval_user_messages": len(evaluation),
        "exact_matches": exact,
        "closest": [{"ratio": round(ratio, 3), "train": a, "eval": b} for ratio, a, b in closest],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
