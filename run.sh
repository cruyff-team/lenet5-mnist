#!/usr/bin/env bash
# End-to-end: build image, check GPU, download MNIST + checksums, train (one run), evaluate.
# Run from Git Bash / Linux:  bash run.sh
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs data checkpoints
exec > >(tee logs/run_stdout.txt) 2>&1
export MSYS_NO_PATHCONV=1
HOST_DIR="$(pwd -W 2>/dev/null || pwd)"
IMG=lenet5-lecun98:1
SEED=1998
ETA_SCALE=0.1   # paper schedule x0.1, see DEVIATIONS.md
RUN="docker run --rm --gpus all -v ${HOST_DIR}:/work -w /work ${IMG}"

echo "== [1/5] docker build"; date -u
docker build -t "$IMG" .

echo "== [2/5] GPU check inside container"
$RUN sh -c 'nvidia-smi; echo; python -c "import torch,torchvision; print(\"torch\",torch.__version__,\"torchvision\",torchvision.__version__,\"cuda\",torch.version.cuda,\"available\",torch.cuda.is_available(),\"device\",torch.cuda.get_device_name(0))"' > logs/gpu_check.txt
cat logs/gpu_check.txt
grep -q "available True" logs/gpu_check.txt || { echo "GPU NOT AVAILABLE IN CONTAINER - stopping"; exit 1; }

echo "== [3/5] MNIST download + checksums"
$RUN python -c "import torchvision; torchvision.datasets.MNIST('data',train=True,download=True); torchvision.datasets.MNIST('data',train=False,download=True)"
$RUN sh -c 'cd data/MNIST/raw && echo "# sha256" && sha256sum * && echo "# md5" && md5sum *' > logs/data_checksums.txt
cat logs/data_checksums.txt

echo "== [4/5] train (seed ${SEED}, eta scale ${ETA_SCALE})"
$RUN python train.py --seed "$SEED" --eta-scale "$ETA_SCALE"

echo "== [5/5] standalone eval from checkpoint"
$RUN python eval.py | tee logs/eval_stdout.txt
date -u; echo "== done"
