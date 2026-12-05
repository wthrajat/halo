# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): none, post-training track
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @wthrajat
- Branch of the public fork that holds the final code: work

## What changed and why

Inkling 2 Mini often plans a clarifying tool call in its reasoning, writes a short lead-in and ends the turn
without the call. I trained a rank-32 LoRA on the text tower's attention with Halo's DPO, on 200 pairs that
fork at the two tokens where the turn goes wrong: after the reasoning, and after the lead-in. The pairs are token
ids, because no message list can express a fork inside a turn. Halo's DPO trainer already accepted token-id pairs,
but `scripts/training/preference/dpo.py` ran every dataset through the chat template first; I changed its data
step (`halo/entrypoints/data_setup.py`) to pass them through, with a test and a docs line. vLLM drops LoRA on
this model without an error, so the evaluated checkpoint is the adapter merged into the release's attention.

## Result

Plan-then-stop on 150 held-out clarification chats: 11.94% of replies for the base model, 0.78% after training
(lower is better). Mean of per-chat rates over sampling seeds 0, 1 and 2, 8 replies per chat at temperature 1.0,
thinking effort 0.9 and 2,000 tokens, one H200, vLLM nightly f8d3513, labels from the deterministic `label_v2`
rule.

- Without the 12 chats that resemble a training request: 12.68% to 0.85%.
- Tool call on a direct question, 60 chats: 9.51% to 9.72%.
- Plan-then-stop with no tool declared, 30 chats: 0.0% to 0.0%.
- Valid tool calls on agentic coding tasks, 30 tasks: 98.47% to 99.44%.
- Replies cut at the token cap: 0.94% to 0.69%. Tokens per reply: 396.3 to 412.7.
- Greedy benchmarks: BFCL irrelevance, a tool call when none fits, 23.22% to 24.02%; BFCL all five categories
  82.64% to 82.22%; IFEval prompt-level strict 79.48% to 81.70%; GSM8K strict match 91.36% to 92.12%.
- 109 fresh clarification chats written for this check, 3 seeds: 8.1% to 0.65%.
- Retrained from the recipe with training seeds 1 and 2: 11.94% to 0.75% and to 0.5%.
- MMLU, 1,000 seeded test questions, greedy: 82.2% to 82.8%.

## How to reproduce

```bash
bash competition/plan_then_stop/eval_in_halo_image.sh --model wthrajat/Inkling-2-Mini-plan-then-stop-Halo --seed 0
```

One H200 per run, in the public Halo 1.3.0 Hopper image. The script puts the pinned vLLM nightly (f8d3513) in
a virtual environment of its own, since Halo's Inkling vLLM image predates Inkling 2 Mini; the same eval in
`vllm/vllm-openai:nightly-f8d3513...` gives matching numbers. Run it with `--model thinkingmachines/Inkling-2-Mini` for the base,
seeds 0 to 2, then `compare.py`. Training: `python scripts/training/preference/dpo.py
examples/preference/inkling2/dpo-inkling2-mini-plan-then-stop-lora.yaml` on one H200 in the Halo 1.3.0 image with
this checkout; `merge_adapter.py` then folds step 25 into a copy of the release.

## What it builds on

- My earlier study, [github.com/wthrajat/plan-then-stop](https://github.com/wthrajat/plan-then-stop) and its
  [paper](https://www.wthrajat.com/papers/plan-then-stop.pdf): the DPO pairs, the eval set, `label_v2` and the
  benchmark harness. What is new here is the Halo training, the Halo fix, the merge for vLLM, the offline
  evaluation and the checks.
- vLLM nightly f8d3513 for sampling, Transformers for the model and chat template, tinker-cookbook's `tml_v0`
  renderer for tokenizing the pairs and benchmark prompts.
- Eval and benchmark data: WildChat-1M, IN3, BFCL v4, IFEval, GSM8K.

## Limits

One model and one failure; the eval is mostly English (236 of 270 chats). The label is a rule (precision .86,
recall .92 against the study's model-rated gold set), not a human judgement. 22 of 150 clarification chats still
show at least one early stop in 24 replies.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @wthrajat, 2026-12-05
