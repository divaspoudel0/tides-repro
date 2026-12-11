# TIDES reproduction

Reproduction harness for the SC26 paper *TIDES: Tiered Block-Sparse Tensor Contraction with
Streaming Transpose on GPUs*. The paper reports, on an NVIDIA H100, geometric-mean speedups of
2.14x (FP64) and 1.69x (FP32) over cuTENSOR 2.6.0 block-sparse contraction, plus per-tier synthetic
speedup curves and grouped-transpose bandwidth.

This repository rebuilds the parts of the system that can be measured without access to the
unreleased TIDES source or to cuTENSOR's block-sparse API. It contains:

- `src/plan.cu` block-sparse plan with the paper's tier boundaries.
- `src/bench_contraction.cu` synthetic block-sparse sweep (small, medium, large block regimes).
- `src/transpose.cu` grouped heterogeneous transpose versus one launch per block.
- `tools/molab_job.py` remote execution bridge used for every run.

## Build

```
make
```

`nvcc -O2 -std=c++17` as in the paper. `CUDA_HOME` defaults to the toolkit that owns `nvcc` on
`PATH`; `CCCL_ROOT` points at a CCCL checkout that supplies `nv/include` headers.

## Run

```
./bin/tides --suite all --reps 5
```

Rows are printed as `CSV,...` lines. `uniform_ms` is the incumbent path (grouped batched GEMM over
already GEMM-callable block layouts, or one transpose launch per block); `tiered_ms` is the TIDES
path under test for the branch that produced the binary.

## Experiment branches

- `uniform-dispatch` baseline: every block pair goes through grouped batched GEMM, transposes are
  one launch per block.
- `tiered-dispatch`: adds the shared-memory Medium tier and the warp-level Small tier.
- `grouped-transpose`: replaces per-block transpose launches with one grouped launch over a packed
  task list.
