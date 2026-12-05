"""Train the plan-then-stop DPO LoRA on Inkling-2-Mini with Halo, on one Modal H200.

    modal run competition/plan_then_stop/modal_train.py --run-name smoke --overrides "--max_steps=2"

Checkpoints land on the `halo-runs` Volume under /checkpoints/<run-name>.
"""

import shlex
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
RECIPE = "examples/preference/inkling2/dpo-inkling2-mini-plan-then-stop-lora.yaml"
VOLUME_ROOT = Path("/mnt/halo")
REPO_ROOT = Path(__file__).resolve().parents[2]

app = modal.App("halo-plan-then-stop-train")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": str(VOLUME_ROOT),
        }
    )
    .add_local_file(REPO_ROOT / RECIPE, f"/workspace/{RECIPE}")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={str(VOLUME_ROOT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train(run_name: str, overrides: list[str]) -> int:
    output_dir = VOLUME_ROOT / "checkpoints" / run_name
    for directory in (VOLUME_ROOT / "tmp", output_dir):
        directory.mkdir(parents=True, exist_ok=True)
    command = [
        "python",
        "scripts/training/preference/dpo.py",
        RECIPE,
        f"--output_dir={output_dir}",
        *overrides,
    ]
    print("+", shlex.join(command), flush=True)
    with open(output_dir / "train.log", "w") as log:
        process = subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        returncode = process.wait()
    volume.commit()
    return returncode


@app.local_entrypoint()
def main(run_name: str, overrides: str = "") -> None:
    returncode = train.remote(run_name, shlex.split(overrides))
    if returncode != 0:
        raise SystemExit(returncode)
