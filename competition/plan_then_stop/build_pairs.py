"""Write the plan-then-stop DPO pairs as Halo's pre-tokenized preference rows: train (the 200 published pairs) and test."""
import json
import random
import sys
from pathlib import Path

source_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
train_pairs = [json.loads(line) for line in open(source_dir / "pairs-both-pub.train.jsonl")]
train_ids = {pair["pair_id"] for pair in train_pairs}
held_pairs = [json.loads(line) for line in open(source_dir / "pairs-both-pub.jsonl") if json.loads(line)["pair_id"] not in train_ids]
test_pairs = random.Random(0).sample(held_pairs, 64)


def token_row(pair: dict) -> dict:
    # The shared prefix ends the prompt: the two sides differ only from the decision token on.
    return {"prompt_ids": pair["prompt"] + pair["shared"], "chosen_ids": pair["chosen"], "rejected_ids": pair["rejected"]}


def metadata_row(pair: dict, split: str) -> dict:
    return {"pair_id": pair["pair_id"], "kind": pair["kind"], "case": pair["case"], "split": split}


(out_dir / "data").mkdir(parents=True, exist_ok=True)
(out_dir / "metadata").mkdir(parents=True, exist_ok=True)
for split, pairs in (("train", train_pairs), ("test", test_pairs)):
    with open(out_dir / "data" / f"{split}.jsonl", "w") as rows, open(out_dir / "metadata" / f"{split}.jsonl", "w") as meta:
        for pair in pairs:
            rows.write(json.dumps(token_row(pair)) + "\n")
            meta.write(json.dumps(metadata_row(pair, split)) + "\n")
print(len(train_pairs), "train,", len(test_pairs), "test")
