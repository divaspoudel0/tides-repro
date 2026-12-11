#!/usr/bin/env bash
set -euo pipefail
cd /tmp/tides
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
CCCL_ROOT="${CCCL_ROOT:-/tmp/cccl}"
if [ ! -d "$CCCL_ROOT/libcudacxx/include" ]; then
  mkdir -p "$CCCL_ROOT"
  curl -sL https://github.com/NVIDIA/cccl/archive/refs/heads/main.tar.gz -o "$CCCL_ROOT/cccl.tar.gz"
  tar xzf "$CCCL_ROOT/cccl.tar.gz" -C "$CCCL_ROOT" --wildcards "*/libcudacxx/include/*" "*/cub/*" "*/thrust/*"
  mv "$CCCL_ROOT"/cccl-main/* "$CCCL_ROOT"/ 2>/dev/null || true
fi
export CUDA_HOME
export CCCL_ROOT
export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nvcc --version | tail -1
bash scripts/build.sh
./bin/tides --suite "${TIDES_SUITE:-all}" --reps "${TIDES_REPS:-5}"

