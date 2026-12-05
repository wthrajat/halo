"""Run evaluate.py on one Modal H200: `--engine hf` in Halo's training image, `--engine vllm` in vLLM nightly.

    modal run competition/plan_then_stop/modal_eval.py::main --name base-s0 --args "--seed 0"
    modal run competition/plan_then_stop/modal_eval.py::main --name dpo-s0 \
        --args "--adapter /mnt/halo/checkpoints/<run>/checkpoint-5 --seed 0"
    modal run competition/plan_then_stop/modal_eval.py::main --name base-vllm-s0 --engine vllm --args "--seed 0"
    modal run competition/plan_then_stop/modal_eval.py::main --name bench-base --engine vllm --script benchmarks.py \
        --args "sample /mnt/halo/bench/prompts.jsonl /mnt/halo/bench/base.raw.jsonl"
    modal run competition/plan_then_stop/modal_eval.py::sweep --jobs "a|--seed 0;;b|--seed 1"

Summaries and per-reply labels land on the `halo-runs` Volume under /eval/<name>.
"""

import shlex
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# Inkling-2-Mini needs vLLM 0.35 or later; Halo's Inkling vLLM image predates it. This is the nightly every number
# was measured on (vLLM 0.35.0rc1.dev290+gf8d351340), pinned by its commit.
VLLM_IMAGE = "vllm/vllm-openai:nightly-f8d35134050854e7f3fabae9d16a070d98132e05"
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


def _run(name: str, engine: str, script: str, args: list[str]) -> int:
    command = ["bash" if script.endswith(".sh") else "python3", f"/root/plan_then_stop/{script}", *args]
    if script == "evaluate.py":
        command[2:2] = [f"--engine={engine}", f"--output_dir={VOLUME_ROOT}/eval/{name}"]
    print("+", shlex.join(command), flush=True)
    returncode = subprocess.run(command).returncode
    volume.commit()
    return returncode


@app.function(image=halo_image, **FUNCTION_OPTIONS)
def evaluate_hf(name: str, script: str, args: list[str]) -> int:
    return _run(name, "hf", script, args)


@app.function(image=vllm_image, **FUNCTION_OPTIONS)
def evaluate_vllm(name: str, script: str, args: list[str]) -> int:
    return _run(name, "vllm", script, args)


@app.local_entrypoint()
def sweep(jobs: str, engine: str = "vllm") -> None:
    """Several evaluate.py runs from one app, each on its own GPU: `jobs` is "name|args;;name|args"."""
    function = {"hf": evaluate_hf, "vllm": evaluate_vllm}[engine]
    calls = []
    for job in filter(str.strip, jobs.split(";;")):
        name, args = job.split("|", 1)
        calls.append((name.strip(), function.spawn(name.strip(), "evaluate.py", shlex.split(args))))
    failed = [name for name, call in calls if call.get() != 0]
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


@app.local_entrypoint()
def main(name: str, engine: str = "hf", script: str = "evaluate.py", args: str = "") -> None:
    function = {"hf": evaluate_hf, "vllm": evaluate_vllm}[engine]
    returncode = function.remote(name, script, shlex.split(args))
    if returncode != 0:
        raise SystemExit(returncode)
