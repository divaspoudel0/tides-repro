#include "tides.h"

#include <cstdio>
#include <string>
#include <vector>

namespace tides {
namespace {

constexpr int kDefaultPairs = 8192;

struct AspectShape {
  int m;
  int n;
};

const AspectShape kMediumShapes[] = {
    {4, 4},    {8, 2},    {2, 8},    {8, 4},    {4, 8},    {16, 2},   {8, 8},
    {16, 4},   {4, 16},   {16, 8},   {8, 16},   {32, 4},   {16, 16},  {32, 8},
    {8, 32},   {32, 16},  {16, 32},  {64, 8},   {32, 32},  {64, 16},  {16, 64},
};

const int kSmallColumns[] = {4, 8, 16, 32, 64, 128, 256, 512};
const int kSmallDepths[] = {4, 16, 64};
const int kLargeSides[] = {64, 128, 256, 512, 1024};

}

std::vector<ContractionPoint> contractionSuite(const std::string& name, Precision precision) {
  std::vector<ContractionPoint> points;
  if (name == "small" || name == "all") {
    for (int depth : kSmallDepths) {
      for (int column : kSmallColumns) {
        points.push_back(ContractionPoint{Shape{2, column, depth}, kDefaultPairs});
      }
    }
  }
  if (name == "medium" || name == "all") {
    for (const AspectShape& shape : kMediumShapes) {
      points.push_back(ContractionPoint{Shape{shape.m, shape.n, 16}, kDefaultPairs});
    }
  }
  if (name == "large" || name == "all") {
    const int pairs = 94;
    for (int side : kLargeSides) {
      points.push_back(ContractionPoint{Shape{side, side, side}, pairs});
    }
  }
  return points;
}

void runContractionSuite(const std::string& suite, Precision precision, int repetitions,
                         cublasHandle_t handle) {
  std::printf("CSV,contraction,%s,%s,m,n,k,pairs,tier,uniform_ms,tiered_ms,speedup,max_rel_err\n",
              suite.c_str(), precisionName(precision));
  cudaStream_t stream = nullptr;
  for (const ContractionPoint& point : contractionSuite(suite, precision)) {
    const Plan plan = buildPlan({point.shape}, {point.pairs}, precision);
    Workspace uniformWorkspace;
    Workspace tieredWorkspace;
    allocateWorkspace(uniformWorkspace, plan, precision);
    allocateWorkspace(tieredWorkspace, plan, precision);
    fillWorkspace(uniformWorkspace, plan, precision, 7919u);
    fillWorkspace(tieredWorkspace, plan, precision, 7919u);

    const auto uniformBody = [&]() { launchUniform(plan, precision, uniformWorkspace, handle, stream); };
    const double uniformMilliseconds = medianKernelMilliseconds(uniformBody, repetitions, stream);
    cudaDeviceSynchronize();

    const auto tieredBody = [&]() {
      launchSmall(plan, precision, tieredWorkspace, handle, stream);
      launchMedium(plan, precision, tieredWorkspace, handle, stream);
      launchLarge(plan, precision, tieredWorkspace, handle, stream);
    };
    const double tieredMilliseconds = medianKernelMilliseconds(tieredBody, repetitions, stream);
    cudaDeviceSynchronize();

    const double error = maxRelativeError(uniformWorkspace, tieredWorkspace, plan, precision);
    const Tier tier = dispatchTier(point.shape, precision);
    std::printf("CSV,contraction,%s,%s,%d,%d,%d,%d,%s,%.4f,%.4f,%.3f,%.6f\n", suite.c_str(),
                precisionName(precision), point.shape.m, point.shape.n, point.shape.k, point.pairs,
                tierName(tier), uniformMilliseconds, tieredMilliseconds,
                uniformMilliseconds / tieredMilliseconds, error);
    std::fflush(stdout);
    freeWorkspace(uniformWorkspace);
    freeWorkspace(tieredWorkspace);
  }
}

}
