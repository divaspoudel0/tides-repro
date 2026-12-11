#include "tides.h"

#include <algorithm>

namespace tides {
namespace {

template <typename T, int Rows, bool ShortIsRows>
__global__ void smallKernel(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ z, int m,
                            int n, int k, std::size_t strideX, std::size_t strideY,
                            std::size_t strideZ) {
  constexpr int kColumns = 32 / Rows;
  const int lane = threadIdx.x & 31;
  const int row = lane / kColumns;
  const int columnOffset = lane % kColumns;
  const int pair = blockIdx.y;
  const int column = blockIdx.x * kColumns + columnOffset;
  const int longExtent = ShortIsRows ? n : m;
  const int shortExtent = ShortIsRows ? m : n;
  if (row >= shortExtent || column >= longExtent) {
    return;
  }
  const int xRowIndex = ShortIsRows ? row : column;
  const int yRowIndex = ShortIsRows ? column : row;
  const T* xRow = x + static_cast<std::size_t>(pair) * strideX + static_cast<std::size_t>(xRowIndex) * k;
  const T* yRow = y + static_cast<std::size_t>(pair) * strideY + static_cast<std::size_t>(yRowIndex) * k;
  T accumulator = T(0);
  for (int inner = 0; inner < k; ++inner) {
    accumulator += xRow[inner] * yRow[inner];
  }
  const std::size_t outputIndex = ShortIsRows ? static_cast<std::size_t>(row) * n + column
                                              : static_cast<std::size_t>(column) * n + row;
  z[static_cast<std::size_t>(pair) * strideZ + outputIndex] = accumulator;
}

template <typename T>
void dispatchSmall(const Group& group, const Workspace& workspace, cudaStream_t stream) {
  const Shape shape = group.shape;
  const std::size_t strideX = static_cast<std::size_t>(shape.m) * shape.k;
  const std::size_t strideY = static_cast<std::size_t>(shape.n) * shape.k;
  const std::size_t strideZ = static_cast<std::size_t>(shape.m) * shape.n;
  const T* x = static_cast<const T*>(workspace.x) + group.offsetX;
  const T* y = static_cast<const T*>(workspace.y) + group.offsetY;
  T* z = static_cast<T*>(workspace.z) + group.offsetZ;
  const bool shortIsRows = shape.m <= shape.n;
  const int shortSide = shortIsRows ? shape.m : shape.n;
  const int longSide = shortIsRows ? shape.n : shape.m;
  const int columns = 32 / shortSide;
  const dim3 grid((longSide + columns - 1) / columns, group.count);
  if (shortSide == 1) {
    if (shortIsRows) {
      smallKernel<T, 1, true><<<grid, 32, 0, stream>>>(x, y, z, shape.m, shape.n, shape.k, strideX,
                                                       strideY, strideZ);
    } else {
      smallKernel<T, 1, false><<<grid, 32, 0, stream>>>(x, y, z, shape.m, shape.n, shape.k, strideX,
                                                        strideY, strideZ);
    }
  } else if (shortSide == 2) {
    if (shortIsRows) {
      smallKernel<T, 2, true><<<grid, 32, 0, stream>>>(x, y, z, shape.m, shape.n, shape.k, strideX,
                                                       strideY, strideZ);
    } else {
      smallKernel<T, 2, false><<<grid, 32, 0, stream>>>(x, y, z, shape.m, shape.n, shape.k, strideX,
                                                        strideY, strideZ);
    }
  } else {
    if (shortIsRows) {
      smallKernel<T, 3, true><<<grid, 32, 0, stream>>>(x, y, z, shape.m, shape.n, shape.k, strideX,
                                                       strideY, strideZ);
    } else {
      smallKernel<T, 3, false><<<grid, 32, 0, stream>>>(x, y, z, shape.m, shape.n, shape.k, strideX,
                                                        strideY, strideZ);
    }
  }
}

}

void launchSmall(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle, cudaStream_t stream) {
  for (const Group& group : plan.groups) {
    if (group.tier != Tier::Small) {
      continue;
    }
    if (precision == Precision::FP32) {
      dispatchSmall<float>(group, workspace, stream);
    } else {
      dispatchSmall<double>(group, workspace, stream);
    }
  }
}

}

