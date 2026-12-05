"""Run evaluate.py on one Modal H200: `--engine hf` in Halo's training image, `--engine vllm` in vLLM nightly.

    modal run competition/plan_then_stop/modal_eval.py --name base-s0 --args "--seed 0"
    modal run competition/plan_then_stop/modal_eval.py --name dpo-s0 \
        --args "--adapter /mnt/halo/checkpoints/<run>/checkpoint-5 --seed 0"
    modal run competition/plan_then_stop/modal_eval.py --name base-vllm-s0 --engine vllm --args "--seed 0"

Summaries and per-reply labels land on the `halo-runs` Volume under /eval/<name>.
"""

import shlex
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# Inkling-2-Mini needs vLLM 0.35 or later; Halo's Inkling vLLM image predates it.
VLLM_IMAGE = "vllm/vllm-openai:nightly"
VOLUME_ROOT = Path("/mnt/halo")
HERE = Path(__file__).resolve().parent
ENV = {"HF_HOME": f"{VOLUME_ROOT}/hf", "TMPDIR": "/tmp"}

app = modal.App("halo-plan-then-stop-eval")
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(ENV)
    .add_local_dir(HERE, "/root/plan_then_stop", ignore=["__pycache__"])
)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Modal reads the image's Python version through `python`, which the image does not ship.
    .run_commands(
        "ln -sf \"$(command -v python3)\" /usr/local/bin/python",
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(ENV)
    .add_local_dir(HERE, "/root/plan_then_stop", ignore=["__pycache__"])
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
FUNCTION_OPTIONS = {
    "gpu": "H200",
    "volumes": {str(VOLUME_ROOT): volume},
    "secrets": [modal.Secret.from_name("huggingface-secret")],
    "timeout": 4 * 3600,
}


def _run(name: str, engine: str, args: list[str]) -> int:
    command = [
        "python3",
        "/root/plan_then_stop/evaluate.py",
        f"--engine={engine}",
        f"--output_dir={VOLUME_ROOT}/eval/{name}",
        *args,
    ]
    print("+", shlex.join(command), flush=True)
    returncode = subprocess.run(command).returncode
    volume.commit()
    return returncode


@app.function(image=halo_image, **FUNCTION_OPTIONS)
def evaluate_hf(name: str, args: list[str]) -> int:
    return _run(name, "hf", args)


@app.function(image=vllm_image, **FUNCTION_OPTIONS)
def evaluate_vllm(name: str, args: list[str]) -> int:
    return _run(name, "vllm", args)


@app.local_entrypoint()
def main(name: str, engine: str = "hf", args: str = "") -> None:
    function = {"hf": evaluate_hf, "vllm": evaluate_vllm}[engine]
    returncode = function.remote(name, shlex.split(args))
    if returncode != 0:
        raise SystemExit(returncode)
