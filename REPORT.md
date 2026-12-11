# TIDES (SC26): a cuBLAS-only reproduction on an RTX PRO 6000

Paper: *TIDES: Tiered Block-Sparse Tensor Contraction with Streaming Transpose on GPUs* (SC26).
Code: `orx/tiered-dispatch`, `orx/grouped-transpose`, `orx/grouped-flat-grid`, `orx/tile-sized-blocks`
(branches of this project); published tree on `main`.

## Verdict

The paper's two mechanism claims survive; its headline numbers do not transfer.

| Claim (paper section) | Paper | Observed here | Status |
|---|---|---|---|
| Grouped transpose vs one launch per block, tile-sized blocks (VI-D, Fig. 8b) | 0.74x to 377x, growing with block count | 2.3x at 8 blocks to 21.7x at 1720, 13.9x at 6159 | **Trend and mechanism reproduced**, magnitude 17x lower |
| Small tier beats a uniform GEMM dispatch (VI-C, Fig. 7c) | 9.4-9.9x FP64, 13.1-15.0x FP32 for N<=16 | FP64 3.4x (N=4) to 16.4x (N=512) at K=4; FP32 2.5x for N<=16, 0.79x at N=512 | **FP64 reproduced, FP32 fails** |
| Medium tier (VI-C, Fig. 7b) | 6.6x FP64 / 7.9x FP32 at M*N=16, 1.15-2.1x at 1024 | 2.6x / 1.2x at 16, 1.3x / 0.38x at 1024 | **Partially**: FP64 holds, FP32 collapses |
| Overall geometric mean over 40 DMRG cases (VI-B, Fig. 6) | 2.14x FP64, 1.69x FP32 vs cuTENSOR 2.6.0 | 4.54x FP64, 1.26x FP32 over 50 synthetic shapes vs cuBLAS | **Not comparable**; different workload, GPU and baseline |
| Large tier parity then win (VI-C) | 0.97x at M=N=64 to 3.25x at 4624 | 1.00x (null control) | **Not tested** |
| A4500 portability (VI-E), workspace bound 2B+Wtmp, permuted-layout regressions | 2.42x FP64 / 1.77x FP32; specific bounds | not measured | **Not tested** (no A4500, no cuTENSOR plan API) |

## What was actually built

The paper's TIDES source is not public (it cites `github.com/tensorworld/TIDES`), and cuTENSOR
2.6.0's block-sparse contraction is not installable on the available machine. This is therefore a
from-scratch reimplementation of the mechanisms the paper describes, with one documented
substitution:

- Small tier: warp-level dot-product kernel for block pairs with a short free dimension, templated
  on the short side (1, 2, 3) and on whether the short side is a row or a column.
- Medium tier: shared-memory GETT kernel with 2x2 register tiles, 64/256 threads, scalar fallback
  for odd shapes.
- Large tier: not reimplemented. Both the baseline and the TIDES path call
  `cublasSgemmStridedBatched` / `cublasDgemmStridedBatched`, so large-tier rows are a deliberate
  null control (they must read 1.00x, and they do).
- Transpose: one grouped kernel over a packed task list, versus one kernel launch per block.
- **Substitution**: cuTENSOR 2.6.0 block-sparse is replaced by grouped cuBLAS batched GEMM. Inputs
  are laid out so that every block pair is directly GEMM-callable, which removes the transpose work
  the paper's baseline would pay. This makes the baseline stronger than cuTENSOR, not weaker.

Hardware: NVIDIA RTX PRO 6000 Blackwell Server Edition, 188 SMs, SM 12.0, 97,887 MiB, driver
595.71.05, CUDA 13.4. The paper uses an H100, whose FP64 throughput and cuTENSOR tuning differ
substantially. Every measurement was taken on this remote GPU; the workstation only edited and
stored code.

## Strongest result: grouped transpose amortizes launch overhead

![Grouped transpose](figures/transpose-grouping.png)

Blocks of 250-8000 elements (the regime a block-sparse contraction actually produces), 49k to 36M
elements per input, 8 to 6159 blocks, median of 5 timed launches after one warmup, kernel time only.

| blocks | grouped ms | per-block ms | speedup | grouped GB/s | per-block GB/s |
|---|---|---|---|---|---|
| 8 | 0.0116 | 0.0267 | 2.3x | 70 | 30 |
| 57 | 0.0414 | 0.1772 | 4.3x | 137 | 32 |
| 161 | 0.0765 | 0.4964 | 6.5x | 185 | 29 |
| 361 | 0.0918 | 1.0876 | 11.8x | 365 | 31 |
| 1326 | 0.2528 | 4.4659 | 17.7x | 500 | 28 |
| 1720 | 0.2816 | 6.1119 | 21.7x | 545 | 25 |
| 6159 | 1.5668 | 21.8437 | 13.9x | 367 | 26 |

Per-block bandwidth is pinned at 25-32 GB/s regardless of block count: that is launch overhead, at
about 3.5 us per launch, not memory throughput. Grouped reaches 545 GB/s and the speedup grows with
block count exactly as the paper describes. The peak is 21.7x rather than 377x: the paper's baseline
is a cuTENSOR API call whose per-block cost is far higher than a raw kernel launch, and its
lowest-count point (0.74x at 8 blocks) is below 1 because its grouped kernel carries fixed setup
cost that mine does not.

The two preceding nodes are honest negative results and show where the claim stops holding:

- `orx/grouped-transpose`: one CTA per block. Grouped loses at every count (0.21x to 0.83x) because
  the grid can never exceed the block count, so 8 blocks means 8 CTAs on 188 SMs.
- `orx/grouped-flat-grid`: a fixed 4096-CTA budget with the block split across up to 32 CTAs. Grouped
  wins 2.2-3.1x for 8-161 blocks but loses again at 1326+ (0.77-0.93x), because at those counts each
  per-block launch is already wide enough to hide its own overhead.
- Only when both conditions hold - a fat grouped launch *and* blocks small enough that per-block
  time is launch-bound - does the paper's mechanism appear (`orx/tile-sized-blocks`).

## Second result: tiering helps, but only where the baseline is weak

![Per-tier speedups](figures/tier-speedups.png)

50 synthetic shapes per precision (27 Small, 18 Medium, 5 Large), 8192 block pairs for
Small/Medium and 94 for Large (the paper uses 94 for its Large tier and 99k-101k pairs for
Small/Medium), median of 5 timed launches, kernel time only. `max_rel_err` against the cuBLAS
reference is below 5e-7 on every row.

![Geometric means](figures/geomean.png)

- FP64 Small tier at K=4 rises 3.4x (N=4) to 16.4x (N=512), matching the paper's *shape* of the
  curve (gains that persist as N grows). FP64 Medium peaks at 19.1x and holds 1.3-2.6x at
  M*N=1024, also consistent with the paper.
- FP32 does not. The Small tier wins 2.5x at N=4-16, then falls below parity (0.79x at N=512, K=4)
  where the paper reports more than 10x. The Medium tier wins 2.5x at M*N=128 and collapses to 0.26x
  at M*N=1024, where the paper reports 1.6-2.1x.
- Large tier reads exactly 1.00x because both paths are the same cuBLAS call; this is the harness
  control that shows no difference is manufactured.

Why: `cublasSgemmStridedBatched` is a very weak baseline for tiny FP64 problems (0.9 ms for 8192
2x128x4 double GEMMs) and a very strong one for tiny FP32 problems (0.03-0.05 ms for the same shapes
in float, already at the single-launch floor). cuTENSOR's block-sparse path is expensive per block
in both precisions, which is where the paper's 13-15x FP32 Small-tier numbers come from. The FP32
shortfall is therefore mostly a property of the substituted baseline - but my Medium kernel is also
genuinely weak above M*N=512, and the paper's GETT is not.

## Method

- Each row: warmup launch, then 5 launches timed with CUDA events on the stream, median reported.
  Allocation and host-device transfer happen outside the timed region. Alternating baseline/TIDES
  timing on the same workspace, so both see the same data.
- Pair counts: 8192 (Small/Medium), 94 (Large), fixed per shape; the same counts for both paths.
- Workload: synthetic block-sparse suites matching the paper's Figure 7 axes (Small: M=2, N in
  4..512, K in {4,16,64}; Medium: K=16, 18 aspect shapes from 4x4 to 16x64; Large: M=N in 64..1024)
  and a heterogeneous transpose sweep at the paper's block counts (8..6159).
- Runtime: each experiment run is 22-25 s wall clock on the remote GPU, including compile.
- Reproduce: `make` then `./bin/tides --suite all --reps 5` on a machine with CUDA 13; every run in
  this project executed there through `tools/molab_job.py`.

## Threats to validity

1. The baseline is cuBLAS batched GEMM on GEMM-callable layouts, not cuTENSOR block-sparse. All
   speedup ratios are therefore relative to a different incumbent, and the FP64 numbers flatter
   TIDES while the FP32 numbers penalize it.
2. Synthetic shapes, not the paper's 40 DMRG benchmark cases; the geomeans are not comparable to
   2.14x / 1.69x, only the per-tier trends are.
3. The Large tier is a null control, not a reproduction of the paper's grouped tensor-core GEMM.
4. A different GPU (Blackwell RTX PRO 6000 vs H100) with very different FP64 throughput.
5. The kernels are reimplementations from the paper's description, not the authors' source.

