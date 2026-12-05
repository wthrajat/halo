"""Fold a Halo-trained Inkling-2-Mini attention LoRA into a copy of the release checkpoint, for engines that serve
the merged weights but not the adapter (vLLM drops LoRA on Inkling-2-Mini without an error).

    python competition/plan_then_stop/merge_adapter.py <release snapshot dir> <Halo adapter dir> <output dir>

Each adapted attention weight W (bf16, [out, in]) becomes W + (lora_alpha / r) * B @ A, written back in place
at its own offsets, so the quantized expert banks and every other tensor stay byte-identical to the release.
"""

import json
import re
import shutil
import struct
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

# Halo trains on Transformers' modules; the release names them as Transformers' conversion mapping reads them.
ENGINE_NAMES = {
    "q_proj.linear": "wq_du",
    "k_proj.linear": "wk_dv",
    "v_proj.linear": "wv_dv",
    "relative_position_bias.linear": "wr_du",
    "o_proj.linear": "wo_ud",
}
HALO_KEY = re.compile(
    r"(?:base_model\.model\.)?(?:model\.)?language_model\.layers\.(\d+)\.self_attn\."
    r"(q_proj\.linear|k_proj\.linear|v_proj\.linear|relative_position_bias\.linear|o_proj\.linear)"
    r"\.(lora_[AB])\.weight"
)
DTYPE_BYTES = {"BF16": (torch.bfloat16, 2)}


def checkpoint_key(layer: str, module: str) -> str:
    return f"model.llm.layers.{layer}.attn.{ENGINE_NAMES[module]}.weight"


def adapter_deltas(adapter_dir: Path) -> dict[str, torch.Tensor]:
    """Each adapted release tensor's name and its LoRA update, (lora_alpha / r) * B @ A, in fp32."""
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = config["lora_alpha"] / config["r"]
    halves = defaultdict(dict)
    for key, tensor in load_file(adapter_dir / "adapter_model.safetensors").items():
        match = HALO_KEY.fullmatch(key)
        if match is None:
            raise ValueError(f"{key} is not an attention LoRA weight of Inkling-2-Mini's text tower")
        layer, module, side = match.groups()
        halves[checkpoint_key(layer, module)][side] = tensor.float()
    return {name: scale * pair["lora_B"] @ pair["lora_A"] for name, pair in halves.items()}


def merge_in_place(shard: Path, deltas: dict[str, torch.Tensor]) -> list[str]:
    """Add each delta to its tensor inside ``shard``; returns the names merged."""
    with shard.open("r+b") as handle:
        header_length = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_length))
        data_start = 8 + header_length
        merged = []
        for name, delta in deltas.items():
            entry = header.get(name)
            if entry is None:
                continue
            dtype, width = DTYPE_BYTES[entry["dtype"]]
            if list(delta.shape) != entry["shape"]:
                raise ValueError(f"{name}: adapter update {list(delta.shape)} does not match the weight {entry['shape']}")
            start, end = entry["data_offsets"]
            handle.seek(data_start + start)
            weight = torch.frombuffer(bytearray(handle.read(end - start)), dtype=dtype).view(entry["shape"])
            updated = (weight.float() + delta).to(dtype).contiguous()
            if updated.numel() * width != end - start:
                raise ValueError(f"{name}: the merged tensor would not fill its {end - start} bytes")
            handle.seek(data_start + start)
            handle.write(updated.view(torch.uint8).numpy().tobytes())
            merged.append(name)
    return merged


def main() -> None:
    base_dir, adapter_dir, out_dir = (Path(argument) for argument in sys.argv[1:4])
    deltas = adapter_deltas(adapter_dir)
    # The Hub cache's snapshot holds symlinks into its blob store: copy what they point at.
    shutil.copytree(base_dir, out_dir, symlinks=False, dirs_exist_ok=True)
    merged = []
    for shard in sorted(out_dir.glob("*.safetensors")):
        merged += merge_in_place(shard, deltas)
    missing = sorted(set(deltas) - set(merged))
    if missing:
        raise ValueError(f"{len(missing)} adapted weights were not found in the checkpoint, e.g. {missing[0]}")
    print(f"merged {len(merged)} attention weights into {out_dir}")


if __name__ == "__main__":
    main()
