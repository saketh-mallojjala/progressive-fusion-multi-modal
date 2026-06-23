#!/usr/bin/env bash
# Set up the Python environment for the H100 HPC run.
# Usage:  bash scripts/hpc/setup_env.sh
# Creates a venv at ./.venv and installs a GPU-ready, TensorFlow-compatible stack.
set -euo pipefail

cd "$(dirname "$0")/../.."          # repo root
echo "Repo root: $(pwd)"

PYTHON="${PYTHON:-python3}"
echo "Using interpreter: $($PYTHON --version)"

# --- virtual environment ---
if [ ! -d .venv ]; then
    "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

# --- dependencies ---
# tensorflow 2.15 ships Keras 2 natively (no TF_USE_LEGACY_KERAS needed) and bundles CUDA 12 wheels
# that run on H100.  transformers must stay <5 (5.x dropped TensorFlow / TFBertModel).
# torch is needed so BertLayer can convert the safetensors checkpoint to TF weights.
pip install "tensorflow[and-cuda]==2.15.*"
pip install "transformers>=4.30,<5" torch \
            opencv-python-headless scikit-learn pandas numpy \
            matplotlib seaborn tqdm gdown requests

# --- verify the GPU is visible to TensorFlow ---
echo "=== GPU check ==="
python - <<'PY'
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print("TensorFlow:", tf.__version__)
print("GPUs detected:", gpus)
assert gpus, "No GPU visible to TensorFlow — check CUDA drivers / module load before training."
print("OK: H100 visible.")
PY

echo ""
echo "Environment ready. Activate it in new shells with:  source .venv/bin/activate"
