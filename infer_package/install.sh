#!/usr/bin/env bash
# Automated environment setup for the TRELLIS.2 standalone inference package.
# Requires: conda (or mamba), CUDA toolkit, git, g++/ninja. An NVIDIA GPU is required.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

ENV_NAME="${ENV_NAME:-trellis2_infer}"
PY_VER="3.10"
CUDA_CHANNEL="${CUDA_CHANNEL:-cu128}"
TORCH_VER="${TORCH_VER:-2.11.0}"
TORCHVISION_VER="${TORCHVISION_VER:-0.26.0}"

echo "=== [1/6] conda env: $ENV_NAME (python $PY_VER) ==="
if conda env list | grep -qw "$ENV_NAME"; then
  echo "env exists, skipping creation"
else
  conda create -y -n "$ENV_NAME" python="$PY_VER"
fi
eval "$(conda shell.bash hook)"
conda activate "$ENV_NAME"

echo "=== [2/6] PyTorch ($TORCH_VER $CUDA_CHANNEL) ==="
if ! python -c "import torch" 2>/dev/null; then
  pip install "torch==${TORCH_VER}" "torchvision==${TORCHVISION_VER}" \
    --index-url "https://download.pytorch.org/whl/${CUDA_CHANNEL}"
else
  python -c "import torch; print('torch already:', torch.__version__)"
fi

echo "=== [3/6] pip dependencies ==="
pip install -r requirements.txt

echo "=== [4/6] CUDA extensions: flash-attn / nvdiffrast / cumesh / flex-gemm ==="
pip install "flash-attn==2.7.3" --no-build-isolation || echo "[WARN] flash-attn failed; set ATTN_BACKEND=sdpa"
if ! python -c "import nvdiffrast" 2>/dev/null; then
  git clone -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git /tmp/nvdiffrast_src
  pip install /tmp/nvdiffrast_src --no-build-isolation
fi
if ! python -c "import cumesh" 2>/dev/null; then
  git clone --recursive https://github.com/JeffreyXiang/CuMesh.git /tmp/CuMesh_src
  pip install /tmp/CuMesh_src --no-build-isolation
fi
if ! python -c "import flex_gemm" 2>/dev/null; then
  git clone --recursive https://github.com/JeffreyXiang/FlexGEMM.git /tmp/FlexGEMM_src
  pip install /tmp/FlexGEMM_src --no-build-isolation
fi

echo "=== [5/6] o-voxel (build from bundled source) ==="
if ! python -c "import o_voxel" 2>/dev/null; then
  pip install ./o_voxel_src --no-build-isolation
fi

echo "=== [6/6] verify ==="
python - <<'PY'
import importlib
mods = ["torch", "transformers", "peft", "safetensors", "PIL", "trimesh",
        "flash_attn", "nvdiffrast", "cumesh", "flex_gemm", "o_voxel"]
for m in mods:
    try:
        importlib.import_module(m)
        print("  OK", m)
    except Exception as e:
        print("  MISSING", m, "->", type(e).__name__)
PY
echo "=== DONE. Activate with: conda activate $ENV_NAME ==="
