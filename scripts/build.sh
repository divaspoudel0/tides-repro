#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
CCCL_ROOT="${CCCL_ROOT:-/tmp/cccl}"
ARCH="${ARCH:-sm_120}"
INCLUDES="-Iinclude -I$CUDA_HOME/include -I$CCCL_ROOT/libcudacxx/include -I$CCCL_ROOT/cub -I$CCCL_ROOT/thrust"
mkdir -p build bin
for source in src/*.cu; do
  object="build/$(basename "${source%.cu}").o"
  if [ ! -f "$object" ] || [ "$source" -nt "$object" ] || [ include/tides.h -nt "$object" ]; then
    "$CUDA_HOME/bin/nvcc" -O2 -std=c++17 -arch="$ARCH" $INCLUDES -c "$source" -o "$object"
  fi
done
mkdir -p build/lib bin
ln -sf "$(ls "$CUDA_HOME"/lib/libcublas.so.* 2>/dev/null | head -1)" build/lib/libcublas.so
ln -sf "$(ls "$CUDA_HOME"/lib/libcudart.so.* 2>/dev/null | head -1)" build/lib/libcudart.so
"$CUDA_HOME/bin/nvcc" build/*.o -o bin/tides -Lbuild/lib -lcublas -lcudart \
  -Xlinker -rpath -Xlinker "$CUDA_HOME/lib"
