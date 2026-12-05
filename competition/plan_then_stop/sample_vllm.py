"""Sample replies with vLLM (0.35 or later, which serves Inkling-2-Mini). A Halo-trained adapter is renamed to
vLLM's module names on the way in."""

import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from export_vllm_adapter import export_adapter, is_halo_adapter
from turns import END_SAMPLING


class VllmModel:
    def __init__(self, model_id: str, adapter: str | None, max_model_len: int = 8192):
        self.lora_request = None
        if adapter:
            adapter_dir = Path(adapter if Path(adapter).is_dir() else snapshot_download(adapter))
            if is_halo_adapter(adapter_dir):
                served_dir = Path(tempfile.mkdtemp(prefix="vllm-adapter-"))
                export_adapter(adapter_dir, served_dir)
                adapter_dir = served_dir
            self.lora_request = LoRARequest("adapter", 1, str(adapter_dir))
        self.llm = LLM(
            model=model_id,
            enable_lora=self.lora_request is not None,
            max_lora_rank=32,
            max_model_len=max_model_len,
        )


def load_model(model_id: str, adapter: str | None) -> VllmModel:
    return VllmModel(model_id, adapter)


def sample(model: VllmModel, prompts: list[list[int]], *, samples: int, temperature: float, max_tokens: int,
           seed: int, batch_prompts: int) -> list[list[tuple[list[int], str]]]:
    """`samples` replies per prompt, as (token ids, finish reason), in prompt order; vLLM batches by itself."""
    del batch_prompts
    params = SamplingParams(
        n=samples, temperature=temperature, max_tokens=max_tokens, stop_token_ids=[END_SAMPLING], seed=seed
    )
    outputs = model.llm.generate(
        [{"prompt_token_ids": prompt} for prompt in prompts], params, lora_request=model.lora_request
    )
    return [[(list(choice.token_ids), choice.finish_reason) for choice in output.outputs] for output in outputs]
