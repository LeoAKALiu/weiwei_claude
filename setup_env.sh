#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="scaffold-denet"

echo "==> Creating conda environment: $ENV_NAME (Python 3.10)"
conda create -n "$ENV_NAME" python=3.10 -y

echo "==> Activating environment"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"

echo "==> Installing PyTorch with CUDA 12.1 (adjust if needed)"
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

echo "==> Installing project requirements"
pip install -r requirements.txt

echo "==> Cloning LaMa (residual inpainting)"
mkdir -p third_party_repos
if [ ! -d "third_party_repos/lama" ]; then
    git clone https://github.com/advimman/lama third_party_repos/lama
    pip install -r third_party_repos/lama/requirements.txt
else
    echo "   LaMa already cloned, skipping."
fi

echo ""
echo "==> Optional: E2FGVI (temporal inpainting, CC BY-NC 4.0 — non-commercial only)"
echo "    To install, run:"
echo "    git clone https://github.com/MCG-NKU/E2FGVI third_party_repos/E2FGVI"
echo "    pip install -r third_party_repos/E2FGVI/requirements.txt"
echo ""
echo "==> Optional: GCA-Matting (higher-quality alpha, Adobe weights — non-commercial)"
echo "    To install, run:"
echo "    git clone https://github.com/Yaoyi-Li/GCA-Matting third_party_repos/GCA-Matting"
echo "    pip install -r third_party_repos/GCA-Matting/requirements.txt"
echo ""
echo "==> Downloading LaMa big-lama checkpoint"
echo "    (Manual step — download from https://github.com/advimman/lama#prediction-for-test-images)"
echo "    Place checkpoint at: third_party_repos/lama/big-lama/"
echo ""
echo "==> Setup complete. Activate with: conda activate $ENV_NAME"
echo "==> Quick test: python pipeline.py --mode image --input examples/downloaded-image.jpg"
