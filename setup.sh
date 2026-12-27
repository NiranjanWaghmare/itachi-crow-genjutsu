#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "This project is designed for macOS on Apple Silicon." >&2
fi

PYTHON=""
for candidate in python3.12 python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 12) else 1)'; then
      PYTHON="$candidate"
      break
    fi
  fi
done

if [[ -z "$PYTHON" ]]; then
  echo "Python 3.11 or 3.12 is required. Install it with: brew install python@3.12" >&2
  exit 1
fi

if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON" -m venv .venv
fi

if [[ -x .venv/bin/pip ]]; then
  .venv/bin/python -m pip install -r requirements.txt
elif command -v uv >/dev/null 2>&1; then
  .venv/bin/python -m ensurepip --upgrade >/dev/null 2>&1 || true
  if [[ -x .venv/bin/pip ]]; then
    .venv/bin/python -m pip install -r requirements.txt
  else
    uv pip install --python .venv/bin/python -r requirements.txt
  fi
else
  echo "pip is missing from .venv. Remove .venv and run ./setup.sh again." >&2
  exit 1
fi

for model in hand_landmarker.task face_landmarker.task selfie_segmenter.tflite; do
  if [[ ! -s "models/$model" ]]; then
    echo "Missing models/$model. Restore the bundled models from the repository." >&2
    exit 1
  fi
done

echo "Setup complete. Run: source .venv/bin/activate && python main.py"
