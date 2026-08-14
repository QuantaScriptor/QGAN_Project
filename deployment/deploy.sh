#!/bin/bash
set -euo pipefail

if [ -z "${PYTHON:-}" ]; then
  if [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PYTHON" --torch-backend "${UV_TORCH_BACKEND:-cpu}" -e .
else
  "$PYTHON" -m pip install -e .
fi
"$PYTHON" -m qgan.train "$@"
