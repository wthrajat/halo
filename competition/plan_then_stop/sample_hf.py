"""Sample replies with Transformers' generate, in the Halo training image, which loads Inkling-2-Mini as Halo trains it.

A Halo-trained LoRA adapter loads through PEFT under the names it was saved with.
"""

import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText

from turns import END_SAMPLING

PAD = 199999  # <|endoftext|>, the pad token Halo's recipe sets


def load_model(model_id: str, adapter: str | None):
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    if adapter:
        adapter_dir = adapter if Path(adapter).is_dir() else snapshot_download(adapter)
        model = PeftModel.from_pretrained(model, adapter_dir)
    return model.eval()


def _left_padded(prompts: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(prompt) for prompt in prompts)
    ids = torch.full((len(prompts), width), PAD, dtype=torch.long)
    mask = torch.zeros((len(prompts), width), dtype=torch.long)
    for row, prompt in enumerate(prompts):
        ids[row, width - len(prompt) :] = torch.tensor(prompt)
        mask[row, width - len(prompt) :] = 1
    return ids.cuda(), mask.cuda()


def _reply(row: list[int]) -> tuple[list[int], str]:
    if END_SAMPLING in row:
        return row[: row.index(END_SAMPLING) + 1], "stop"
    return row, "length"


@torch.inference_mode()
def sample(model, prompts: list[list[int]], *, samples: int, temperature: float, max_tokens: int, seed: int,
           batch_prompts: int) -> list[list[tuple[list[int], str]]]:
    """`samples` replies per prompt, as (token ids, finish reason), in prompt order."""
    torch.manual_seed(seed)
    order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
    replies: dict[int, list[tuple[list[int], str]]] = {}
    started = time.time()
    for start in range(0, len(order), batch_prompts):
        batch = order[start : start + batch_prompts]
        ids, mask = _left_padded([prompts[index] for index in batch])
        generated = model.generate(
            input_ids=ids,
            attention_mask=mask,
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            top_k=0,
            max_new_tokens=max_tokens,
            num_return_sequences=samples,
            eos_token_id=END_SAMPLING,
            pad_token_id=PAD,
        )
        new_tokens = generated[:, ids.shape[1] :].tolist()
        for position, index in enumerate(batch):
            rows = new_tokens[position * samples : (position + 1) * samples]
            replies[index] = [_reply(row) for row in rows]
        done = min(start + batch_prompts, len(order))
        print(f"sampled {done}/{len(order)} prompts in {time.time() - started:.0f} s", flush=True)
    return [replies[index] for index in range(len(prompts))]
