"""Train the plan-then-stop DPO LoRA on Inkling-2-Mini with Halo on one Modal H200, or run Halo's checks on CPU.

    modal run competition/plan_then_stop/modal_train.py::main --run-name smoke --overrides "--max_steps=2"
    modal run competition/plan_then_stop/modal_train.py::run_checks --commands "ruff check halo"

Both run this checkout (the competition base and this submission's change) over the public Halo 1.3.0 image's copy,
as the judges' rerun does. Checkpoints land on the `halo-runs` Volume under /checkpoints/<run-name>, logs under /logs.
"""

import shlex
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
RECIPE = "examples/preference/inkling2/dpo-inkling2-mini-plan-then-stop-lora.yaml"
VOLUME_ROOT = Path("/mnt/halo")
# parent, not parents[n]: the container imports this file from /root, where parents[2] does not exist.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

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
    .add_local_dir(REPO_ROOT, "/workspace", ignore=[".git", "**/__pycache__", ".impeccable", "**/.DS_Store"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _stream(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("+", shlex.join(command), flush=True)
    with open(log_path, "w") as log:
        process = subprocess.Popen(command, cwd="/workspace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return process.wait()


@app.function(
    image=image,
    gpu="H200",
    volumes={str(VOLUME_ROOT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def train(run_name: str, overrides: list[str]) -> int:
    (VOLUME_ROOT / "tmp").mkdir(parents=True, exist_ok=True)
    # Halo refuses a non-empty output_dir, so the log goes beside it.
    command = [
        "python",
        "scripts/training/preference/dpo.py",
        RECIPE,
        f"--output_dir={VOLUME_ROOT / 'checkpoints' / run_name}",
        *overrides,
    ]
    returncode = _stream(command, VOLUME_ROOT / "logs" / f"{run_name}.log")
    volume.commit()
    return returncode


@app.function(
    image=image,
    cpu=8,
    memory=32768,
    volumes={str(VOLUME_ROOT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def check(commands: list[str]) -> int:
    failures = 0
    for command in commands:
        failures += _stream(["bash", "-lc", command], Path("/tmp/check.log")) != 0
    volume.commit()
    return failures


@app.local_entrypoint()
def main(run_name: str, overrides: str = "") -> None:
    returncode = train.remote(run_name, shlex.split(overrides))
    if returncode != 0:
        raise SystemExit(returncode)


@app.local_entrypoint()
def run_checks(commands: str) -> None:
    failures = check.remote([line for line in commands.split(";;") if line.strip()])
    if failures:
        raise SystemExit(f"{failures} check command(s) failed")
