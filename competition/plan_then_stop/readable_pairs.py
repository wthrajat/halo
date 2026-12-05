"""Decode the token-id DPO pairs into the dataset's readable config: the same pairs as text, special tokens shown.

    python competition/plan_then_stop/readable_pairs.py <Inkling-2-Mini tokenizer.json> <dataset folder>
"""
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file(sys.argv[1])
root = Path(sys.argv[2])
(root / "readable").mkdir(exist_ok=True)
for split in ("train", "test"):
    rows = [json.loads(line) for line in open(root / "data" / f"{split}.jsonl")]
    meta = [json.loads(line) for line in open(root / "metadata" / f"{split}.jsonl")]
    with open(root / "readable" / f"{split}.jsonl", "w") as out:
        for row, info in zip(rows, meta, strict=True):
            readable = {
                "pair_id": info["pair_id"],
                "kind": info["kind"],
                "case": info["case"],
                "prompt_text": tokenizer.decode(row["prompt_ids"], skip_special_tokens=False),
                "chosen_text": tokenizer.decode(row["chosen_ids"], skip_special_tokens=False),
                "rejected_text": tokenizer.decode(row["rejected_ids"], skip_special_tokens=False),
            }
            out.write(json.dumps(readable, ensure_ascii=False) + "\n")
    print(split, len(rows))
