"""Sample replies with vLLM (0.35 or later, which serves Inkling-2-Mini).

vLLM accepts a LoRA adapter on Inkling-2-Mini's attention and then leaves the outputs unchanged (check_adapter.py
measures a zero log-probability shift where Transformers with PEFT measures the trained one). So this engine
refuses adapters: merge one into the release with merge_adapter.py and pass the merged checkpoint as the model.
"""

from vllm import LLM, SamplingParams

from turns import END_SAMPLING


class VllmModel:
    def __init__(self, model_id: str, adapter: str | None, max_model_len: int = 8192):
        if adapter:
            raise ValueError(
                "vLLM drops LoRA on Inkling-2-Mini without an error. Merge the adapter into the release with "
                "merge_adapter.py and pass the merged checkpoint as --model, or use --engine hf."
            )
        self.llm = LLM(model=model_id, max_model_len=max_model_len)


def load_model(model_id: str, adapter: str | None) -> VllmModel:
    return VllmModel(model_id, adapter)


def sample(model: VllmModel, prompts: list[list[int]], *, samples: int, temperature: float, max_tokens: int,
           seed: int, batch_prompts: int) -> list[list[tuple[list[int], str]]]:
    """`samples` replies per prompt, as (token ids, finish reason), in prompt order; vLLM batches by itself."""
    del batch_prompts
    params = SamplingParams(
        n=samples, temperature=temperature, max_tokens=max_tokens, stop_token_ids=[END_SAMPLING], seed=seed
    )
    outputs = model.llm.generate([{"prompt_token_ids": prompt} for prompt in prompts], params)
    return [[(list(choice.token_ids), choice.finish_reason) for choice in output.outputs] for output in outputs]
