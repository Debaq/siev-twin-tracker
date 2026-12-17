#!/usr/bin/env bash
# Instala venv + torch CPU + SAM 2 + checkpoint. Reproducible.
set -euo pipefail
cd "$(dirname "$0")"
CK=${SAM2_CK:-sam2.1_hiera_tiny}
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python numpy opencv-python-headless matplotlib pillow tqdm hydra-core iopath
[ -d sam2_repo ] || git clone --depth 1 https://github.com/facebookresearch/sam2 sam2_repo
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python --no-build-isolation -e sam2_repo || \
SAM2_BUILD_CUDA=0 uv pip install --python .venv/bin/python -e sam2_repo
mkdir -p checkpoints
[ -f checkpoints/$CK.pt ] || curl -L -o checkpoints/$CK.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/$CK.pt
echo OK
