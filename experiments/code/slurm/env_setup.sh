#!/bin/bash
# Run ONCE on the login node (needs internet / a package mirror). Usage:  TORCH_INDEX=https://download.pytorch.org/whl/cu124 bash env_setup.sh
set -e
CODE_DIR="${CODE_DIR:-/dist_home/siju/AFS/code}"; source "$CODE_DIR/slurm/config.sh"

#module load python/3.11 cuda/12.4 gcc                          # EDIT as needed
#module load gcc
python3 --version
python3 -m venv "$ENV_DIR"; source "$ENV_DIR/bin/activate"; pip install --upgrade pip
# IMPORTANT: choose the PyTorch build that matches the cluster's NVIDIA driver (`nvidia-smi` shows the maximum CUDA version it supports).
# The default PyPI wheel may need a very recent driver. Example indexes: .../whl/cu121, .../whl/cu124, .../whl/cu126.
if [ -n "${TORCH_INDEX:-}" ]; then pip install torch --index-url "$TORCH_INDEX"; else pip install torch; fi
if [ -n "${TORCH_INDEX:-}" ]; then 
  pip install torch torchvision torchaudio --index-url "$TORCH_INDEX"
else 
  pip install torch torchvision torchaudio
fi

pip install -r "$CODE_DIR/requirements.txt" statsmodels
python - <<'PY'
import torch, sklearn, scipy, pandas, matplotlib
import saga
print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| sklearn", sklearn.__version__, "| saga", getattr(saga, "__version__", "?"))
print("NOTE: GPU visibility can only be tested on a GPU node:  srun --partition=$PARTITION --gres=$GRES --pty python -c 'import torch;print(torch.cuda.is_available())'")
PY
