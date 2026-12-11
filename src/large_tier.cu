#include "tides.h"

namespace tides {
namespace {

void gemmGroup(const Group& group, Precision precision, const Workspace& workspace, cublasHandle_t handle) {
  const Shape shape = group.shape;
  const long strideY = static_cast<long>(shape.n) * shape.k;
  const long strideX = static_cast<long>(shape.m) * shape.k;
  const long strideZ = static_cast<long>(shape.m) * shape.n;
  if (precision == Precision::FP32) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasSgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, shape.n, shape.m, shape.k, &alpha,
        static_cast<const float*>(workspace.y) + group.offsetY, shape.k, strideY,
        static_cast<const float*>(workspace.x) + group.offsetX, shape.k, strideX, &beta,
        static_cast<float*>(workspace.z) + group.offsetZ, shape.n, strideZ, group.count);
  } else {
    const double alpha = 1.0;
    const double beta = 0.0;
    cublasDgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, shape.n, shape.m, shape.k, &alpha,
        static_cast<const double*>(workspace.y) + group.offsetY, shape.k, strideY,
        static_cast<const double*>(workspace.x) + group.offsetX, shape.k, strideX, &beta,
        static_cast<double*>(workspace.z) + group.offsetZ, shape.n, strideZ, group.count);
  }
}

}

void launchBatchedTier(const Plan& plan, Tier tier, Precision precision, const Workspace& workspace,
                       cublasHandle_t handle, cudaStream_t stream) {
  cublasSetStream(handle, stream);
  for (const Group& group : plan.groups) {
    if (group.tier != tier) {
      continue;
    }
    gemmGroup(group, precision, workspace, handle);
  }
}

void launchLarge(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                 cudaStream_t stream) {
  launchBatchedTier(plan, Tier::Large, precision, workspace, handle, stream);
}

void launchUniform(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                   cudaStream_t stream) {
  cublasSetStream(handle, stream);
  for (const Group& group : plan.groups) {
    gemmGroup(group, precision, workspace, handle);
  }
}

}
