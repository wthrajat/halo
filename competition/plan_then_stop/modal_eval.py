"""Run evaluate.py on one Modal H200 in Halo's Inkling vLLM image.

    modal run competition/plan_then_stop/modal_eval.py --name base-s0 --args "--seed 0"
    modal run competition/plan_then_stop/modal_eval.py --name tinker-s0 \
        --args "--adapter wthrajat/Inkling-2-Mini-plan-then-stop-LoRA --seed 0"

Summaries and per-reply labels land on the `halo-runs` Volume under /eval/<name>.
"""

import shlex
import subprocess
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.1.dev25249-1.3.0"
VOLUME_ROOT = Path("/mnt/halo")
HERE = Path(__file__).resolve().parent

app = modal.App("halo-plan-then-stop-eval")
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": f"{VOLUME_ROOT}/hf", "VLLM_SERVER_DEV_MODE": "0"})
    .add_local_dir(HERE, "/root/plan_then_stop", ignore=["__pycache__"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    volumes={str(VOLUME_ROOT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def evaluate(name: str, args: list[str]) -> int:
    command = [
        "python3",
        "/root/plan_then_stop/evaluate.py",
        f"--output_dir={VOLUME_ROOT}/eval/{name}",
        *args,
    ]
    print("+", shlex.join(command), flush=True)
    returncode = subprocess.run(command).returncode
    volume.commit()
    return returncode


@app.local_entrypoint()
def main(name: str, args: str = "") -> None:
    returncode = evaluate.remote(name, shlex.split(args))
    if returncode != 0:
        raise SystemExit(returncode)
