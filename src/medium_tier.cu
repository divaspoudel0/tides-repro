#include "tides.h"

#include <algorithm>

namespace tides {
namespace {

template <typename T, int Threads>
__global__ void mediumTiledKernel(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ z,
                                  int m, int n, int k, std::size_t strideX, std::size_t strideY,
                                  std::size_t strideZ) {
  extern __shared__ char sharedStorage[];
  T* sharedX = reinterpret_cast<T*>(sharedStorage);
  T* sharedY = sharedX + static_cast<std::size_t>(m) * k;
  const int pair = blockIdx.x;
  const T* xBase = x + static_cast<std::size_t>(pair) * strideX;
  const T* yBase = y + static_cast<std::size_t>(pair) * strideY;
  T* zBase = z + static_cast<std::size_t>(pair) * strideZ;
  for (int index = threadIdx.x; index < m * k; index += Threads) {
    sharedX[index] = xBase[index];
  }
  for (int index = threadIdx.x; index < n * k; index += Threads) {
    sharedY[index] = yBase[index];
  }
  __syncthreads();
  const int tilesAlongM = m / 2;
  const int tileCount = tilesAlongM * (n / 2);
  for (int tile = threadIdx.x; tile < tileCount; tile += Threads) {
    const int tileM = tile % tilesAlongM;
    const int tileN = tile / tilesAlongM;
    const int row = tileM * 2;
    const int column = tileN * 2;
    T accumulator00 = T(0);
    T accumulator01 = T(0);
    T accumulator10 = T(0);
    T accumulator11 = T(0);
    for (int inner = 0; inner < k; ++inner) {
      const T x0 = sharedX[static_cast<std::size_t>(row) * k + inner];
      const T x1 = sharedX[static_cast<std::size_t>(row + 1) * k + inner];
      const T y0 = sharedY[static_cast<std::size_t>(column) * k + inner];
      const T y1 = sharedY[static_cast<std::size_t>(column + 1) * k + inner];
      accumulator00 += x0 * y0;
      accumulator01 += x0 * y1;
      accumulator10 += x1 * y0;
      accumulator11 += x1 * y1;
    }
    T* destination = zBase + static_cast<std::size_t>(row) * n + column;
    destination[0] = accumulator00;
    destination[1] = accumulator01;
    destination[n] = accumulator10;
    destination[n + 1] = accumulator11;
  }
}

template <typename T, int Threads>
__global__ void mediumScalarKernel(const T* __restrict__ x, const T* __restrict__ y, T* __restrict__ z,
                                   int m, int n, int k, std::size_t strideX, std::size_t strideY,
                                   std::size_t strideZ) {
  extern __shared__ char sharedStorage[];
  T* sharedX = reinterpret_cast<T*>(sharedStorage);
  T* sharedY = sharedX + static_cast<std::size_t>(m) * k;
  const int pair = blockIdx.x;
  const T* xBase = x + static_cast<std::size_t>(pair) * strideX;
  const T* yBase = y + static_cast<std::size_t>(pair) * strideY;
  T* zBase = z + static_cast<std::size_t>(pair) * strideZ;
  for (int index = threadIdx.x; index < m * k; index += Threads) {
    sharedX[index] = xBase[index];
  }
  for (int index = threadIdx.x; index < n * k; index += Threads) {
    sharedY[index] = yBase[index];
  }
  __syncthreads();
  for (int tile = threadIdx.x; tile < m * n; tile += Threads) {
    const int row = tile / n;
    const int column = tile % n;
    T accumulator = T(0);
    for (int inner = 0; inner < k; ++inner) {
      accumulator += sharedX[static_cast<std::size_t>(row) * k + inner] *
                     sharedY[static_cast<std::size_t>(column) * k + inner];
    }
    zBase[static_cast<std::size_t>(row) * n + column] = accumulator;
  }
}

template <typename T>
void dispatchMedium(const Group& group, const Workspace& workspace, cudaStream_t stream) {
  const Shape shape = group.shape;
  const std::size_t strideX = static_cast<std::size_t>(shape.m) * shape.k;
  const std::size_t strideY = static_cast<std::size_t>(shape.n) * shape.k;
  const std::size_t strideZ = static_cast<std::size_t>(shape.m) * shape.n;
  const T* x = static_cast<const T*>(workspace.x) + group.offsetX;
  const T* y = static_cast<const T*>(workspace.y) + group.offsetY;
  T* z = static_cast<T*>(workspace.z) + group.offsetZ;
  const std::size_t sharedBytes =
      (static_cast<std::size_t>(shape.m) * shape.k + static_cast<std::size_t>(shape.n) * shape.k) *
      sizeof(T);
  const bool even = (shape.m % 2 == 0) && (shape.n % 2 == 0);
  const int threads = shape.m * shape.n <= 256 ? 64 : 256;
  if (even) {
    if (threads == 64) {
      mediumTiledKernel<T, 64><<<group.count, 64, sharedBytes, stream>>>(x, y, z, shape.m, shape.n, shape.k,
                                                                        strideX, strideY, strideZ);
    } else {
      mediumTiledKernel<T, 256><<<group.count, 256, sharedBytes, stream>>>(x, y, z, shape.m, shape.n,
                                                                          shape.k, strideX, strideY,
                                                                          strideZ);
    }
  } else {
    if (threads == 64) {
      mediumScalarKernel<T, 64><<<group.count, 64, sharedBytes, stream>>>(x, y, z, shape.m, shape.n,
                                                                         shape.k, strideX, strideY,
                                                                         strideZ);
    } else {
      mediumScalarKernel<T, 256><<<group.count, 256, sharedBytes, stream>>>(x, y, z, shape.m, shape.n,
                                                                           shape.k, strideX, strideY,
                                                                           strideZ);
    }
  }
}

}

void launchMedium(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle, cudaStream_t stream) {
  for (const Group& group : plan.groups) {
    if (group.tier != Tier::Medium) {
      continue;
    }
    if (precision == Precision::FP32) {
      dispatchMedium<float>(group, workspace, stream);
    } else {
      dispatchMedium<double>(group, workspace, stream);
    }
  }
}

}

