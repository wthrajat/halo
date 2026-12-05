"""Check that a served model carries a Halo adapter: the log-probability gap it gives held-out DPO pairs.

    python competition/plan_then_stop/check_adapter.py --engine hf --adapter <Halo adapter>
    python competition/plan_then_stop/check_adapter.py --engine vllm --model <merged checkpoint>

For each test pair it scores log p(chosen | prompt) - log p(rejected | prompt). With `--engine hf` it scores the base
model with and without the adapter (PEFT), which gives the DPO margin, beta * (tuned gap - base gap). With
`--engine vllm` it scores one model, so a merged checkpoint's gap can be set beside the adapter's under PEFT.
"""

import argparse
import importlib
import json
import sys
from pathlib import Path
from statistics import mean

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))

DATASET = "wthrajat/inkling-2-mini-plan-then-stop-dpo-pairs"
MODEL = "thinkingmachines/Inkling-2-Mini"
BETA = 0.5


def _completion_logprob_vllm(llm, prompt: list[int], completion: list[int]) -> float:
    from vllm import SamplingParams  # noqa: PLC0415 - each engine imports only its own stack

    params = SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0)
    output = llm.generate([{"prompt_token_ids": prompt + completion}], params)[0]
    scored = output.prompt_logprobs[len(prompt) :]
    return sum(position[token].logprob for position, token in zip(scored, completion, strict=True))


def _scores_vllm(pairs: list[dict], model_id: str) -> dict[str, list[tuple[float, float]]]:
    llm = importlib.import_module("sample_vllm").VllmModel(model_id, None).llm
    return {
        model_id: [
            (
                _completion_logprob_vllm(llm, pair["prompt_ids"], pair["chosen_ids"]),
                _completion_logprob_vllm(llm, pair["prompt_ids"], pair["rejected_ids"]),
            )
            for pair in pairs
        ]
    }


def _completion_logprob_hf(model, prompt: list[int], completion: list[int]) -> float:
    import torch  # noqa: PLC0415

    ids = torch.tensor([prompt + completion], device="cuda")
    with torch.inference_mode():
        logits = model(input_ids=ids).logits[0, len(prompt) - 1 : -1].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    return logprobs.gather(1, torch.tensor(completion, device="cuda")[:, None]).sum().item()


def _scores_hf(pairs: list[dict], adapter: str) -> dict[str, list[tuple[float, float]]]:
    sample_hf = importlib.import_module("sample_hf")
    model = sample_hf.load_model(MODEL, adapter)
    scores = {}
    for arm in ("adapter", "base"):
        if arm == "base":
            model.disable_adapter_layers()
        scores[arm] = [
            (
                _completion_logprob_hf(model, pair["prompt_ids"], pair["chosen_ids"]),
                _completion_logprob_hf(model, pair["prompt_ids"], pair["rejected_ids"]),
            )
            for pair in pairs
        ]
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine", choices=("hf", "vllm"), required=True)
    parser.add_argument("--adapter", help="Halo adapter (hf engine)")
    parser.add_argument("--model", default=MODEL, help="model to score (vllm engine)")
    parser.add_argument("--pairs", type=int, default=16)
    args = parser.parse_args()
    path = hf_hub_download(DATASET, "data/test.jsonl", repo_type="dataset")
    pairs = [json.loads(line) for line in open(path)][: args.pairs]
    if args.engine == "vllm":
        scores = _scores_vllm(pairs, args.model)
    else:
        scores = _scores_hf(pairs, args.adapter)
    gaps = {arm: [chosen - rejected for chosen, rejected in rows] for arm, rows in scores.items()}
    report = {
        "engine": args.engine,
        "pairs": len(pairs),
        "mean_chosen_minus_rejected": {arm: round(mean(values), 3) for arm, values in gaps.items()},
        "chosen_minus_rejected": {arm: [round(value, 3) for value in values] for arm, values in gaps.items()},
    }
    if args.engine == "hf":
        margins = [BETA * (tuned - base) for tuned, base in zip(gaps["adapter"], gaps["base"], strict=True)]
        report["mean_dpo_margin"] = round(mean(margins), 3)
        report["pairs_preferring_chosen_more"] = sum(margin > 0 for margin in margins)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
