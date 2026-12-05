#!/usr/bin/env bash
# Run evaluate.py inside the public Halo 1.3.0 image. Halo's own Inkling vLLM image predates Inkling 2 Mini, so this
# puts the vLLM nightly every reported number was measured on into a virtual environment of its own, beside the
# image's Python, and leaves the image's packages as they are. Arguments go to evaluate.py, for example:
#   bash competition/plan_then_stop/eval_in_halo_image.sh --model wthrajat/Inkling-2-Mini-plan-then-stop-Halo --seed 0
set -euo pipefail

VLLM_COMMIT=f8d35134050854e7f3fabae9d16a070d98132e05
VLLM_VERSION=0.35.0rc1.dev290+gf8d351340
ENV_DIR=${VLLM_ENV_DIR:-/tmp/plan-then-stop-vllm}
HERE=$(cd "$(dirname "$0")" && pwd)

if [ ! -x "$ENV_DIR/bin/python" ]; then
  uv venv --quiet --python 3.12 "$ENV_DIR"
  # The nightly is a pre-release, which uv skips unless pinned. Inkling 2 Mini's architecture (inkling2_loop)
  # arrived in Transformers 5.24.
  uv pip install --quiet --python "$ENV_DIR/bin/python" "vllm==$VLLM_VERSION" "transformers>=5.24" \
    --extra-index-url "https://wheels.vllm.ai/$VLLM_COMMIT" --index-strategy unsafe-best-match \
    --prerelease=allow --torch-backend=auto
fi
exec "$ENV_DIR/bin/python" "$HERE/evaluate.py" --engine vllm "$@"
