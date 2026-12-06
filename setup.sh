#!/usr/bin/env bash
# Create .venv and install everything needed for the Nepali transliteration pipeline.
set -euo pipefail

cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "error: MLX requires macOS on Apple Silicon (arm64). Detected $(uname -s)/$(uname -m)." >&2
  exit 1
fi

# Pick the newest Python >= 3.10 available (macOS's /usr/bin/python3 is 3.9, too old for current mlx-lm).
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
  for candidate in python3.13 python3.12 python3.11 python3.10 \
                   /opt/homebrew/bin/python3.13 /opt/homebrew/bin/python3.12 \
                   /opt/homebrew/bin/python3.11 /opt/homebrew/bin/python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        PYTHON="$(command -v "$candidate")"
        break
      fi
    fi
  done
fi

if [[ -z "$PYTHON" ]]; then
  echo "error: Python 3.10+ not found. Install one with:  brew install python@3.12" >&2
  exit 1
fi

echo "==> Using $PYTHON ($("$PYTHON" --version))"

if [[ ! -d .venv ]]; then
  echo "==> Creating virtual environment in .venv"
  "$PYTHON" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> Upgrading pip"
python -m pip install --upgrade pip wheel >/dev/null

echo "==> Installing requirements"
python -m pip install -r requirements.txt

mkdir -p data models adapters
chmod +x train_and_fuse.sh macos_shortcut.sh 2>/dev/null || true

python - <<'PY'
import mlx.core as mx
import mlx_lm
print(f"==> mlx {mx.__version__}, mlx-lm {mlx_lm.__version__}, default device: {mx.default_device()}")
PY

cat <<'EOF'

Setup complete. Next steps:
  source .venv/bin/activate
  python generate_dataset.py          # builds data/train.jsonl + data/valid.jsonl
  ./train_and_fuse.sh                 # LoRA fine-tune + fuse into models/nepali-translit-0.5b
  python server.py --benchmark        # latency benchmark
  python server.py                    # start daemon on 127.0.0.1:8765
EOF
