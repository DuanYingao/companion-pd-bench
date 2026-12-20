#!/usr/bin/env bash
set -euo pipefail
VENV=${VLLM_VENV:-/tmp/vllm-venv}
VLLM_VERSION=${VLLM_VERSION:-0.8.5.post1}
PYVER=${VLLM_PYTHON_VERSION:-3.11}
pip install -q uv
if [ -x "$VENV/bin/python" ]; then
  have=$("$VENV/bin/python" -c 'import sys;print("%d.%d"%sys.version_info[:2])')
  if [ "$have" != "$PYVER" ]; then
    echo "existing venv uses Python $have, need $PYVER -> recreating"
    rm -rf "$VENV"
  fi
fi
if [ ! -x "$VENV/bin/python" ]; then
  uv venv "$VENV" --python "$PYVER" --managed-python --seed
fi
uv pip install --python "$VENV/bin/python" \
  "vllm" \
  "transformers" \
  'lmcache[nixl]==0.5.7.post1'
"$VENV/bin/python" - <<'PY'
import torch, vllm
print("vllm", vllm.__version__, "| torch", torch.__version__, "| cuda", torch.version.cuda,
      "| gpus", torch.cuda.device_count())
PY
pip install -q -r "$(dirname "$0")/../requirements-client.txt"
echo "OK. export VLLM_PYTHON=$VENV/bin/python  (default path already matches)"
