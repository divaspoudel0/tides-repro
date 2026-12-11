#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace tides {

enum class Tier { Small, Medium, Large };

enum class Precision { FP32, FP64 };

struct Shape {
  int m;
  int n;
  int k;
};

struct Group {
  Shape shape;
  Tier tier;
  int count;
  std::size_t offsetX;
  std::size_t offsetY;
  std::size_t offsetZ;
};

struct Plan {
  std::vector<Group> groups;
  std::size_t elemsX = 0;
  std::size_t elemsY = 0;
  std::size_t elemsZ = 0;
  long pairsSmall = 0;
  long pairsMedium = 0;
  long pairsLarge = 0;
};

struct Workspace {
  void* x = nullptr;
  void* y = nullptr;
  void* z = nullptr;
  std::size_t bytesX = 0;
  std::size_t bytesY = 0;
  std::size_t bytesZ = 0;
};

std::size_t elementSize(Precision precision);
const char* precisionName(Precision precision);
const char* tierName(Tier tier);

Tier dispatchTier(Shape shape, Precision precision);
Plan buildPlan(const std::vector<Shape>& shapes, const std::vector<int>& counts, Precision precision);

void allocateWorkspace(Workspace& workspace, const Plan& plan, Precision precision);
void freeWorkspace(Workspace& workspace);
void fillWorkspace(Workspace& workspace, const Plan& plan, Precision precision, unsigned seed);
double maxRelativeError(const Workspace& reference, const Workspace& observed, const Plan& plan,
                        Precision precision);

void launchSmall(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                 cudaStream_t stream);
void launchMedium(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                  cudaStream_t stream);
void launchLarge(const Plan& plan, Precision precision, const Workspace& workspace,
                 cublasHandle_t handle, cudaStream_t stream);
void launchBatchedTier(const Plan& plan, Tier tier, Precision precision, const Workspace& workspace,
                       cublasHandle_t handle, cudaStream_t stream);
void launchUniform(const Plan& plan, Precision precision, const Workspace& workspace, cublasHandle_t handle,
                   cudaStream_t stream);

double medianKernelMilliseconds(const std::function<void()>& body, int repetitions,
                                cudaStream_t stream);

struct ContractionPoint {
  Shape shape;
  int pairs;
};

std::vector<ContractionPoint> contractionSuite(const std::string& name, Precision precision);

void runContractionSuite(const std::string& suite, Precision precision, int repetitions,
                         cublasHandle_t handle);

struct TransTask {
  int order;
  int ext[6];
  int perm[6];
  std::size_t offIn;
  std::size_t offOut;
};

void runTransposeSuite(int repetitions);

}
