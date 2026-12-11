#include "tides.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

struct Options {
  std::string suite = "all";
  std::string precision = "both";
  int repetitions = 5;
};

Options parseOptions(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--suite" && index + 1 < argc) {
      options.suite = argv[++index];
    } else if (argument == "--precision" && index + 1 < argc) {
      options.precision = argv[++index];
    } else if (argument == "--reps" && index + 1 < argc) {
      options.repetitions = std::atoi(argv[++index]);
    }
  }
  return options;
}

void printDevice() {
  cudaDeviceProp properties{};
  cudaGetDeviceProperties(&properties, 0);
  std::printf("INFO,device,%s,%d.%d,%d,%zu\n", properties.name, properties.major, properties.minor,
              properties.multiProcessorCount, properties.sharedMemPerBlock);
}

}

int main(int argc, char** argv) {
  const Options options = parseOptions(argc, argv);
  printDevice();
  cublasHandle_t handle = nullptr;
  cublasCreate(&handle);
  const bool runTranspose = options.suite == "all" || options.suite == "transpose";
  const bool runContraction = options.suite != "transpose";
  if (runContraction) {
    if (options.precision == "fp32" || options.precision == "both") {
      tides::runContractionSuite(options.suite == "transpose" ? "all" : options.suite,
                                 tides::Precision::FP32, options.repetitions, handle);
    }
    if (options.precision == "fp64" || options.precision == "both") {
      tides::runContractionSuite(options.suite == "transpose" ? "all" : options.suite,
                                 tides::Precision::FP64, options.repetitions, handle);
    }
  }
  if (runTranspose) {
    tides::runTransposeSuite(options.repetitions);
  }
  cublasDestroy(handle);
  return 0;
}
