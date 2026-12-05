"""Rename a Halo-trained Inkling-2-Mini attention LoRA to the module names vLLM serves it under.

    python competition/plan_then_stop/export_vllm_adapter.py <checkpoint-dir> <output-dir>

Halo trains on Transformers' modules (`self_attn.q_proj.linear`, ...); vLLM's Inkling 2 model keeps the
checkpoint's (`attn.wq_du`, ...), the names Transformers' conversion mapping reads them from. Only the
safetensors header changes: every tensor's bytes are copied as they are.
"""

import json
import re
import struct
import sys
from pathlib import Path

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


def engine_key(key: str) -> str:
    match = HALO_KEY.fullmatch(key)
    if match is None:
        raise ValueError(f"{key} is not an attention LoRA weight of Inkling-2-Mini's text tower; vLLM serves no other")
    layer, module, side = match.groups()
    return f"language_model.layers.{layer}.attn.{ENGINE_NAMES[module]}.{side}.weight"


def rename_safetensors(source: Path, destination: Path) -> list[str]:
    """Copy a safetensors file with every tensor renamed; returns the engine module names it adapts."""
    data = source.read_bytes()
    header_length = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8 : 8 + header_length])
    metadata = header.pop("__metadata__", None)
    renamed = {engine_key(key): entry for key, entry in header.items()}
    if metadata is not None:
        renamed["__metadata__"] = metadata
    new_header = json.dumps(renamed, separators=(",", ":")).encode()
    new_header += b" " * (-len(new_header) % 8)
    destination.write_bytes(struct.pack("<Q", len(new_header)) + new_header + data[8 + header_length :])
    return sorted({key.split(".attn.")[1].split(".")[0] for key in renamed if key != "__metadata__"})


def is_halo_adapter(directory: Path) -> bool:
    """Whether the adapter in ``directory`` names its modules as Halo trains them, under ``self_attn``."""
    with (directory / "adapter_model.safetensors").open("rb") as data:
        header_length = struct.unpack("<Q", data.read(8))[0]
        keys = json.loads(data.read(header_length)).keys()
    return any(".self_attn." in key for key in keys)


def export_adapter(source: Path, destination: Path) -> dict:
    """Write ``source``'s adapter under vLLM's module names into ``destination``; returns its adapter config."""
    destination.mkdir(parents=True, exist_ok=True)
    modules = rename_safetensors(source / "adapter_model.safetensors", destination / "adapter_model.safetensors")
    config = json.loads((source / "adapter_config.json").read_text())
    config["target_modules"] = modules
    config["base_model_name_or_path"] = "thinkingmachines/Inkling-2-Mini"
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2))
    return config


def main() -> None:
    destination = Path(sys.argv[2])
    config = export_adapter(Path(sys.argv[1]), destination)
    print(f"wrote {destination}: r={config['r']}, alpha={config['lora_alpha']}, modules={config['target_modules']}")


if __name__ == "__main__":
    main()
