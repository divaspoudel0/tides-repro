#include "tides.h"

namespace tides {

void launchSmall(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                 cudaStream_t stream) {
  launchBatchedTier(plan, Tier::Small, precision, workspace, handle, stream);
}

void launchMedium(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                  cudaStream_t stream) {
  launchBatchedTier(plan, Tier::Medium, precision, workspace, handle, stream);
}

}
