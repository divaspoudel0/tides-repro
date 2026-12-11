#include "tides.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace tides {
namespace {

constexpr int kMaxOrder = 6;

__global__ void transposeKernel(const double* __restrict__ in, double* __restrict__ out,
                                const TransTask* __restrict__ tasks, int taskCount, int ctasPerTask) {
  const int taskIndex = blockIdx.x / ctasPerTask;
  const int slot = blockIdx.x % ctasPerTask;
  if (taskIndex >= taskCount) {
    return;
  }
  const TransTask task = tasks[taskIndex];
  long running = 1;
  for (int mode = task.order - 1; mode >= 0; --mode) {
    running *= task.ext[mode];
  }
  const long total = running;
  long destinationStride[kMaxOrder];
  long destinationStrideByPosition[kMaxOrder];
  running = 1;
  for (int position = task.order - 1; position >= 0; --position) {
    destinationStrideByPosition[position] = running;
    running *= task.ext[task.perm[position]];
  }
  for (int position = 0; position < task.order; ++position) {
    destinationStride[task.perm[position]] = destinationStrideByPosition[position];
  }
  const long start = static_cast<long>(slot) * blockDim.x + threadIdx.x;
  const long step = static_cast<long>(ctasPerTask) * blockDim.x;
  const double* source = in + task.offIn;
  double* destination = out + task.offOut;
  for (long index = start; index < total; index += step) {
    long remaining = index;
    long destinationOffset = 0;
    for (int mode = task.order - 1; mode >= 0; --mode) {
      const int extent = task.ext[mode];
      const int coordinate = static_cast<int>(remaining % extent);
      remaining /= extent;
      destinationOffset += static_cast<long>(coordinate) * destinationStride[mode];
    }
    destination[destinationOffset] = source[index];
  }
}

long taskElements(const TransTask& task) {
  long product = 1;
  for (int mode = 0; mode < task.order; ++mode) {
    product *= task.ext[mode];
  }
  return product;
}

constexpr int kThreads = 256;
constexpr int kTargetCtas = 4096;
constexpr int kMaxCtasPerTask = 32;

void dispatchGrouped(const double* in, double* out, const TransTask* deviceTasks,
                     const TransTask* hostTasks, int taskCount) {
  (void)hostTasks;
  const int ctasPerTask = std::max(1, std::min(kMaxCtasPerTask, kTargetCtas / std::max(1, taskCount)));
  transposeKernel<<<taskCount * ctasPerTask, kThreads>>>(in, out, deviceTasks, taskCount,
                                                        ctasPerTask);
}

void dispatchPerBlock(const double* in, double* out, const TransTask* deviceTasks,
                      const TransTask* hostTasks, int taskCount) {
  for (int index = 0; index < taskCount; ++index) {
    const int grid = std::min<long>((taskElements(hostTasks[index]) + kThreads - 1) / kThreads, 1024);
    transposeKernel<<<grid, kThreads>>>(in, out, deviceTasks + index, 1, grid);
  }
}

struct TransProblem {
  std::vector<TransTask> tasks;
  std::size_t elements = 0;
};

TransProblem makeHeterogeneous(int count, unsigned seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<double> logElements(2.4, 5.3);
  std::uniform_int_distribution<int> orderDistribution(2, 5);
  std::uniform_int_distribution<int> growthDistribution(2, 8);
  std::uniform_int_distribution<int> modeDistribution(0, 999);
  TransProblem problem;
  std::size_t offset = 0;
  for (int block = 0; block < count; ++block) {
    TransTask task{};
    task.order = orderDistribution(generator);
    const long target = static_cast<long>(std::pow(10.0, logElements(generator)));
    for (int mode = 0; mode < task.order; ++mode) {
      task.ext[mode] = 1;
    }
    long product = 1;
    int guard = 0;
    while (product < target && guard < 4096) {
      const int mode = modeDistribution(generator) % task.order;
      if (task.ext[mode] < 64) {
        const int growth = growthDistribution(generator);
        task.ext[mode] *= growth;
        product *= growth;
      }
      ++guard;
    }
    for (int position = 0; position < task.order; ++position) {
      task.perm[position] = position;
    }
    bool identity = true;
    while (identity) {
      std::shuffle(task.perm, task.perm + task.order, generator);
      identity = true;
      for (int position = 0; position < task.order; ++position) {
        if (task.perm[position] != position) {
          identity = false;
        }
      }
    }
    task.offIn = offset;
    task.offOut = offset;
    offset += static_cast<std::size_t>(product);
    problem.tasks.push_back(task);
  }
  problem.elements = offset;
  return problem;
}

TransProblem makeUniform(int count) {
  TransProblem problem;
  const int extents[4] = {373, 6, 200, 2};
  const int permutation[4] = {2, 0, 3, 1};
  const std::size_t elements = 373u * 6u * 200u * 2u;
  for (int block = 0; block < count; ++block) {
    TransTask task{};
    task.order = 4;
    for (int mode = 0; mode < 4; ++mode) {
      task.ext[mode] = extents[mode];
      task.perm[mode] = permutation[mode];
    }
    task.offIn = static_cast<std::size_t>(block) * elements;
    task.offOut = task.offIn;
    problem.tasks.push_back(task);
  }
  problem.elements = static_cast<std::size_t>(count) * elements;
  return problem;
}

double measureCase(const TransProblem& problem, bool grouped, int repetitions, double* bandwidthOut) {
  const std::size_t bytes = problem.elements * sizeof(double);
  double* deviceIn = nullptr;
  double* deviceOut = nullptr;
  cudaMalloc(&deviceIn, bytes);
  cudaMalloc(&deviceOut, bytes);
  cudaMemset(deviceIn, 0, bytes);
  cudaMemset(deviceOut, 0, bytes);
  TransTask* deviceTasks = nullptr;
  cudaMalloc(&deviceTasks, problem.tasks.size() * sizeof(TransTask));
  cudaMemcpy(deviceTasks, problem.tasks.data(), problem.tasks.size() * sizeof(TransTask),
             cudaMemcpyHostToDevice);
  const int taskCount = static_cast<int>(problem.tasks.size());
  const auto body = [&]() {
    if (grouped) {
      dispatchGrouped(deviceIn, deviceOut, deviceTasks, problem.tasks.data(), taskCount);
    } else {
      dispatchPerBlock(deviceIn, deviceOut, deviceTasks, problem.tasks.data(), taskCount);
    }
  };
  const double milliseconds = medianKernelMilliseconds(body, repetitions, nullptr);
  if (bandwidthOut != nullptr) {
    *bandwidthOut = 2.0 * static_cast<double>(bytes) / (milliseconds * 1.0e-3) / 1.0e9;
  }
  cudaFree(deviceIn);
  cudaFree(deviceOut);
  cudaFree(deviceTasks);
  return milliseconds;
}

}

void runTransposeSuite(int repetitions) {
  const int heterogeneousCounts[] = {8, 24, 57, 161, 361, 1326, 1720, 6159};
  std::printf("CSV,transpose,mode,blocks,elements,grouped_ms,per_block_ms,speedup,grouped_gbps,per_block_gbps\n");
  for (int count : heterogeneousCounts) {
    const TransProblem problem = makeHeterogeneous(count, 1234u + static_cast<unsigned>(count));
    double groupedBandwidth = 0.0;
    double perBlockBandwidth = 0.0;
    const double grouped = measureCase(problem, true, repetitions, &groupedBandwidth);
    const double perBlock = measureCase(problem, false, repetitions, &perBlockBandwidth);
    std::printf("CSV,transpose,heterogeneous,%d,%zu,%.4f,%.4f,%.3f,%.1f,%.1f\n", count, problem.elements,
                grouped, perBlock, perBlock / grouped, groupedBandwidth, perBlockBandwidth);
    std::fflush(stdout);
  }
  const TransProblem uniform = makeUniform(73);
  double groupedBandwidth = 0.0;
  double perBlockBandwidth = 0.0;
  const double grouped = measureCase(uniform, true, repetitions, &groupedBandwidth);
  const double perBlock = measureCase(uniform, false, repetitions, &perBlockBandwidth);
  std::printf("CSV,transpose,uniform,73,%zu,%.4f,%.4f,%.3f,%.1f,%.1f\n", uniform.elements, grouped,
              perBlock, perBlock / grouped, groupedBandwidth, perBlockBandwidth);
  std::fflush(stdout);
}

}
