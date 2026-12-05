"""Compare two models' evaluate.py labels across seeds: per-seed rates, their mean, and a paired bootstrap by prompt.

    python competition/plan_then_stop/compare.py --base base/labels-*.jsonl --tuned tuned/labels-*.jsonl

Each prompt's rate pools its replies from every seed. The difference's 95% interval resamples prompts (10,000
draws, seed 0), pairing each prompt's base and tuned rates, as the study's clustered bootstrap does.
"""

import argparse
import json
import random
from collections import defaultdict
from statistics import mean

METRICS = {
    "pts_clarify": ("clarify", "plan_then_stop", False),
    "pts_clarify_without_train_overlap": ("clarify", "plan_then_stop", True),
    "over_call_direct": ("direct", "called", False),
    "pts_no_tools": ("no_tools", "plan_then_stop", False),
    "valid_call_agentic": ("agentic", "valid_call", False),
}
DRAWS = 10_000


def read_labels(paths: list[str]) -> list[list[dict]]:
    return [[json.loads(line) for line in open(path)] for path in paths]


def prompt_rates(runs: list[list[dict]], group: str, field: str, skip_overlap: bool) -> dict[str, float]:
    values = defaultdict(list)
    for labels in runs:
        for label in labels:
            if label["group"] == group and not (skip_overlap and label.get("train_overlap")):
                values[label["id"]].append(float(label[field]))
    return {prompt: mean(rates) for prompt, rates in values.items()}


def seed_rate(labels: list[dict], group: str, field: str, skip_overlap: bool) -> float:
    return 100 * mean(prompt_rates([labels], group, field, skip_overlap).values())


def bootstrap(base: dict[str, float], tuned: dict[str, float]) -> tuple[float, float]:
    prompts = sorted(base)
    differences = [tuned[prompt] - base[prompt] for prompt in prompts]
    rng = random.Random(0)
    draws = sorted(mean(rng.choices(differences, k=len(differences))) for _ in range(DRAWS))
    return 100 * draws[int(0.025 * DRAWS)], 100 * draws[int(0.975 * DRAWS) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", nargs="+", required=True)
    parser.add_argument("--tuned", nargs="+", required=True)
    args = parser.parse_args()
    runs = {"base": read_labels(args.base), "tuned": read_labels(args.tuned)}
    report = {"seeds": len(runs["tuned"]), "replies_per_seed": len(runs["tuned"][0])}
    for name, (group, field, skip_overlap) in METRICS.items():
        rates = {arm: prompt_rates(arm_runs, group, field, skip_overlap) for arm, arm_runs in runs.items()}
        if not rates["base"]:
            continue  # an eval set without this group, such as the fresh clarification chats
        per_seed = {
            f"{arm}_per_seed": [round(seed_rate(run, group, field, skip_overlap), 2) for run in arm_runs]
            for arm, arm_runs in runs.items()
        }
        low, high = bootstrap(rates["base"], rates["tuned"])
        report[name] = {
            "prompts": len(rates["base"]),
            **per_seed,
            **{arm: round(100 * mean(arm_rates.values()), 2) for arm, arm_rates in rates.items()},
            "difference": round(100 * mean(rates["tuned"][p] - rates["base"][p] for p in rates["base"]), 2),
            "difference_95ci": [round(low, 2), round(high, 2)],
            "prompts_with_any": {arm: sum(rate > 0 for rate in arm_rates.values()) for arm, arm_rates in rates.items()},
        }
    for arm, arm_runs in runs.items():
        report[f"{arm}_truncated"] = round(100 * mean(l["category"] == "truncated" for r in arm_runs for l in r), 2)
        report[f"{arm}_mean_output_tokens"] = round(mean(l["output_tokens"] for r in arm_runs for l in r), 1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
