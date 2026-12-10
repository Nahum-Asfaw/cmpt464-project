#!/usr/bin/env bash
# Clone NVIDIA's Learning Convex Decomposition repo and fetch its pretrained checkpoint.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/third_party/learning-convex-decomposition"
mkdir -p "$ROOT/third_party"
if [ ! -d "$DEST/.git" ]; then
  git clone https://github.com/nv-tlabs/learning-convex-decomposition.git "$DEST"
fi
mkdir -p "$DEST/ckpt"
if [ ! -f "$DEST/ckpt/model_convexdecomp.ckpt" ]; then
  python - <<PY
from huggingface_hub import hf_hub_download
hf_hub_download("mikaelaangel/learning-convex-decomp-ckpt", "model_convexdecomp.ckpt",
                local_dir="$DEST/ckpt")
PY
fi
echo "export LCD_ROOT=$DEST"
