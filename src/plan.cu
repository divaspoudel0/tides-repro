#include "tides.h"

#include <algorithm>
#include <stdexcept>

namespace tides {

std::size_t elementSize(Precision precision) {
  return precision == Precision::FP32 ? sizeof(float) : sizeof(double);
}

const char* precisionName(Precision precision) {
  return precision == Precision::FP32 ? "fp32" : "fp64";
}

const char* tierName(Tier tier) {
  switch (tier) {
    case Tier::Small:
      return "small";
    case Tier::Medium:
      return "medium";
    default:
      return "large";
  }
}

Tier dispatchTier(Shape shape, Precision precision) {
  const int shortSide = std::min(shape.m, shape.n);
  const int longSide = std::max(shape.m, shape.n);
  if (shortSide < 4 && longSide <= 1024) {
    return Tier::Small;
  }
  const long operandVolume = static_cast<long>(shape.m) * shape.k + static_cast<long>(shape.n) * shape.k;
  const long volumeLimit = precision == Precision::FP32 ? 8192 : 4096;
  const long outputSize = static_cast<long>(shape.m) * shape.n;
  if (operandVolume <= volumeLimit && outputSize <= 1024) {
    return Tier::Medium;
  }
  return Tier::Large;
}

Plan buildPlan(const std::vector<Shape>& shapes, const std::vector<int>& counts, Precision precision) {
  if (shapes.size() != counts.size()) {
    throw std::invalid_argument("shape and count vectors differ in length");
  }
  Plan plan;
  for (std::size_t index = 0; index < shapes.size(); ++index) {
    const Shape shape = shapes[index];
    const int count = counts[index];
    Group group;
    group.shape = shape;
    group.count = count;
    group.tier = dispatchTier(shape, precision);
    group.offsetX = plan.elemsX;
    group.offsetY = plan.elemsY;
    group.offsetZ = plan.elemsZ;
    plan.elemsX += static_cast<std::size_t>(count) * shape.m * shape.k;
    plan.elemsY += static_cast<std::size_t>(count) * shape.n * shape.k;
    plan.elemsZ += static_cast<std::size_t>(count) * shape.m * shape.n;
    switch (group.tier) {
      case Tier::Small:
        plan.pairsSmall += count;
        break;
      case Tier::Medium:
        plan.pairsMedium += count;
        break;
      default:
        plan.pairsLarge += count;
        break;
    }
    plan.groups.push_back(group);
  }
  return plan;
}

void allocateWorkspace(Workspace& workspace, const Plan& plan, Precision precision) {
  workspace.bytesX = plan.elemsX * elementSize(precision);
  workspace.bytesY = plan.elemsY * elementSize(precision);
  workspace.bytesZ = plan.elemsZ * elementSize(precision);
  cudaMalloc(&workspace.x, workspace.bytesX);
  cudaMalloc(&workspace.y, workspace.bytesY);
  cudaMalloc(&workspace.z, workspace.bytesZ);
  cudaMemset(workspace.z, 0, workspace.bytesZ);
}

void freeWorkspace(Workspace& workspace) {
  if (workspace.x != nullptr) {
    cudaFree(workspace.x);
  }
  if (workspace.y != nullptr) {
    cudaFree(workspace.y);
  }
  if (workspace.z != nullptr) {
    cudaFree(workspace.z);
  }
  workspace = Workspace{};
}

__global__ void fillKernel(float* data, std::size_t count, unsigned seed) {
  const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = index; i < count; i += stride) {
    const unsigned value = (seed + static_cast<unsigned>(i) * 2654435761u) % 1024u;
    data[i] = static_cast<float>(value) / 1024.0f - 0.5f;
  }
}

__global__ void fillKernel(double* data, std::size_t count, unsigned seed) {
  const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = index; i < count; i += stride) {
    const unsigned value = (seed + static_cast<unsigned>(i) * 2654435761u) % 1024u;
    data[i] = static_cast<double>(value) / 1024.0 - 0.5;
  }
}

__global__ void errorKernel(const float* reference, const float* observed, std::size_t count, double* out) {
  const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = index; i < count; i += stride) {
    const double a = reference[i];
    const double b = observed[i];
    const double denominator = fmax(fabs(a), 1e-6);
    const double relative = fabs(a - b) / denominator;
    atomicMax(reinterpret_cast<unsigned long long*>(out), __double_as_longlong(relative));
  }
}

__global__ void errorKernel(const double* reference, const double* observed, std::size_t count,
                            double* out) {
  const std::size_t index = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = index; i < count; i += stride) {
    const double a = reference[i];
    const double b = observed[i];
    const double denominator = fmax(fabs(a), 1e-6);
    const double relative = fabs(a - b) / denominator;
    atomicMax(reinterpret_cast<unsigned long long*>(out), __double_as_longlong(relative));
  }
}

void fillWorkspace(Workspace& workspace, const Plan& plan, Precision precision, unsigned seed) {
  const int threads = 256;
  const int blocks = 256;
  if (precision == Precision::FP32) {
    fillKernel<<<blocks, threads>>>(static_cast<float*>(workspace.x), plan.elemsX, seed);
    fillKernel<<<blocks, threads>>>(static_cast<float*>(workspace.y), plan.elemsY, seed + 17u);
  } else {
    fillKernel<<<blocks, threads>>>(static_cast<double*>(workspace.x), plan.elemsX, seed);
    fillKernel<<<blocks, threads>>>(static_cast<double*>(workspace.y), plan.elemsY, seed + 17u);
  }
  cudaDeviceSynchronize();
}

double maxRelativeError(const Workspace& reference, const Workspace& observed, const Plan& plan,
                        Precision precision) {
  double* deviceError = nullptr;
  cudaMalloc(&deviceError, sizeof(double));
  cudaMemset(deviceError, 0, sizeof(double));
  const int threads = 256;
  const int blocks = 512;
  if (precision == Precision::FP32) {
    errorKernel<<<blocks, threads>>>(static_cast<const float*>(reference.z),
                                     static_cast<const float*>(observed.z), plan.elemsZ, deviceError);
  } else {
    errorKernel<<<blocks, threads>>>(static_cast<const double*>(reference.z),
                                     static_cast<const double*>(observed.z), plan.elemsZ, deviceError);
  }
  double hostError = 0.0;
  cudaMemcpy(&hostError, deviceError, sizeof(double), cudaMemcpyDeviceToHost);
  cudaFree(deviceError);
  return hostError;
}

double medianKernelMilliseconds(const std::function<void()>& body, int repetitions, cudaStream_t stream) {
  std::vector<float> samples;
  samples.reserve(static_cast<std::size_t>(repetitions));
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  for (int iteration = 0; iteration < repetitions + 1; ++iteration) {
    cudaEventRecord(start, stream);
    body();
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    float elapsed = 0.0f;
    cudaEventElapsedTime(&elapsed, start, stop);
    if (iteration > 0) {
      samples.push_back(elapsed);
    }
  }
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

}
