"""General-knowledge check: 1,000 MMLU questions, greedy, base model against the trained one, paired by question.

    # CPU, once: draw the questions (seed 0) into data/mmlu_1000.jsonl
    python competition/plan_then_stop/knowledge.py build competition/plan_then_stop/data/mmlu_1000.jsonl
    # one GPU with vLLM 0.35 or later, once per model
    python competition/plan_then_stop/knowledge.py run <questions> <answers.jsonl> --model <model>
    # CPU
    python competition/plan_then_stop/knowledge.py compare <base answers> <tuned answers>
"""

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from turns import END_SAMPLING, view_turn  # noqa: E402

LETTERS = "ABCD"
QUESTIONS = 1000
PROMPT = (
    "Answer this multiple-choice question. Reply with only the letter of the correct answer.\n\n{question}\n\n"
    "{choices}"
)
LETTER = re.compile(r"\b([ABCD])\b")


def build(destination: str) -> None:
    from datasets import load_dataset  # noqa: PLC0415 - only the CPU step draws the questions

    rows = list(load_dataset("cais/mmlu", "all", split="test"))
    chosen = sorted(random.Random(0).sample(range(len(rows)), QUESTIONS))
    with open(destination, "w") as out:
        for index in chosen:
            row = rows[index]
            out.write(json.dumps({"id": f"mmlu-test-{index:05d}", "subject": row["subject"], "question": row["question"],
                                  "choices": row["choices"], "answer": LETTERS[row["answer"]]}, ensure_ascii=False) + "\n")
    print(f"{QUESTIONS} questions written to {destination}")


def extract(visible: str) -> str | None:
    """The first standalone A-D in the reply, as a reply of "B" or "B. Paris" gives it."""
    match = LETTER.search(visible)
    return match.group(1) if match else None


def run(questions_path: str, destination: str, model_id: str) -> None:
    from transformers import AutoTokenizer  # noqa: PLC0415 - the GPU step alone needs the model stack
    from vllm import LLM, SamplingParams  # noqa: PLC0415

    questions = [json.loads(line) for line in open(questions_path)]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts = []
    for item in questions:
        choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, item["choices"], strict=True))
        messages = [{"role": "user", "content": PROMPT.format(question=item["question"], choices=choices)}]
        text = tokenizer.apply_chat_template(messages, reasoning_effort=0.9, add_generation_prompt=True, tokenize=False)
        prompts.append({"prompt_token_ids": tokenizer.encode(text, add_special_tokens=False)})
    llm = LLM(model=model_id, max_model_len=12288)
    params = SamplingParams(temperature=0.0, max_tokens=8192, stop_token_ids=[END_SAMPLING])
    with open(destination, "w") as out:
        for item, output in zip(questions, llm.generate(prompts, params), strict=True):
            choice = output.outputs[0]
            view = view_turn(list(choice.token_ids), choice.finish_reason == "stop", tokenizer.decode)
            picked = extract(view["visible"])
            out.write(json.dumps({"id": item["id"], "picked": picked, "correct": picked == item["answer"],
                                  "ended": view["ended"]}) + "\n")
    compare(destination, destination)


def compare(base_path: str, tuned_path: str) -> None:
    base = {row["id"]: row for line in open(base_path) for row in [json.loads(line)]}
    tuned = {row["id"]: row for line in open(tuned_path) for row in [json.loads(line)]}
    ids = sorted(base)
    differences = [float(tuned[i]["correct"]) - float(base[i]["correct"]) for i in ids]
    rng = random.Random(0)
    draws = sorted(sum(rng.choices(differences, k=len(ids))) / len(ids) for _ in range(10_000))
    print(json.dumps({
        "questions": len(ids),
        "base_accuracy": round(100 * sum(base[i]["correct"] for i in ids) / len(ids), 2),
        "tuned_accuracy": round(100 * sum(tuned[i]["correct"] for i in ids) / len(ids), 2),
        "difference_95ci": [round(100 * draws[250], 2), round(100 * draws[9749], 2)],
        "unanswered": {"base": sum(base[i]["picked"] is None for i in ids),
                       "tuned": sum(tuned[i]["picked"] is None for i in ids)},
    }, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("destination")
    answer = commands.add_parser("run")
    answer.add_argument("questions")
    answer.add_argument("destination")
    answer.add_argument("--model", required=True)
    pair = commands.add_parser("compare")
    pair.add_argument("base")
    pair.add_argument("tuned")
    args = parser.parse_args()
    if args.command == "build":
        build(args.destination)
    elif args.command == "run":
        run(args.questions, args.destination, args.model)
    else:
        compare(args.base, args.tuned)


if __name__ == "__main__":
    main()
