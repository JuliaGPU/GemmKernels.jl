# A model-guided search order for the tuner

`GK_STRATEGY=model` makes `tune.jl` try configurations in the order of a cost model instead of
in random order (`tuning/model-order.jl`). The measurements, verification and bookkeeping are
the same; only the order changes. Measurement remains a burst measurement, as before.

## Rules, and why they are allowed

The model only uses:

- the contraction: its modes and extents (as for any new contraction);
- the code base: which configurations the kernels accept (the tuner's pre-check), how the
  GETT layouts copy data (which copies are vectorised, strided, or cross a mode boundary), how
  much shared memory each kernel needs, and how a configuration pads or partially covers
  M, N and K;
- the GPU: number of SMs, shared memory and registers per SM, maximum threads and blocks per
  SM, and generic throughput ratios of an Ada/Ampere SM (below).

It does **not** use any measured time of any configuration of any contraction. Past sweeps are
only used afterwards, to evaluate the order (`tuning/replay-order.jl`).

These rules were written on 28 November 2026, after a day of profiling TCCG TC12-14 and
TC19-30 with the thesis configurations. Some of the rules (address arithmetic, partial edge
tiles, shared memory limiting the async kernels) were informed by that work. To keep the claim
about unseen contractions honest, the evaluation reports TC1-8, TC15-18 and TC31-48
separately: contractions that were not studied.

## The model

For each configuration the model estimates a time in arbitrary units; configurations are tried
in increasing order of that estimate. The estimate is the time of the busiest SM:

    time = (blocks on the busiest SM) × (cycles per block) / (latency hiding) × (instruction overhead)

1. **Validity.** Configurations the tuner's pre-check rejects, configurations whose copies
   would cross a tensor mode boundary (`GETTLayout.copy_tile_crossing`), and configurations
   whose estimated registers per thread exceed 255 are never tried first (they come last, in
   random order, as the random fallback reaches them).

2. **Work.** M, N and K are padded exactly as `prepare` pads them (`EDGE = pad`: to multiples of
   the block shape; `EDGE = partial`: only K). Tiles = ⌈M/BLOCK_M⌉ × ⌈N/BLOCK_N⌉ × SPLIT_K, and
   the blocks on the busiest SM = ⌈tiles / SMs⌉.

3. **Cycles per block**, per K-tile, times the K-tiles of the block's part, plus a prologue
   (one K-tile's copies and the latency of global memory) and the epilogue. Per K element:
   - tensor cores: BLOCK_M × BLOCK_N / 256 (multiply-adds per SM per cycle, FP16 with FP32
     accumulation);
   - global memory: 2 × (BLOCK_M + BLOCK_N) bytes / 14 bytes per cycle per SM (L2 bandwidth
     share), each operand divided by its copy efficiency (below);
   - shared memory: warps × 2 × (warp_M + warp_N) bytes / 128 bytes per cycle (fragment loads);
   - the kernel decides how these combine: `singlestage` does not overlap its own copies with
     its computation (compute + memory, of which other resident blocks hide a share), the
     pipelined and async kernels do (the maximum of the three);
   - a K-tile takes at least the latency of global memory (600 cycles, an L2 hit) divided by
     how many K-tiles the kernel loads ahead (1 for `singlestage`, 2 for the pipelined kernels,
     stages − 1 for the async kernels) and by the resident blocks;
   - each K-tile adds its barriers (40 cycles each: 2 for `singlestage` and `pipelined_ng`, 3
     for `pipelined`, 1 for the async kernels);
   - split-K adds the partial tiles' round trip through global memory (8 × BLOCK_M × BLOCK_N
     bytes per part); the epilogue adds the store of D.

4. **Copy efficiency** of A, B and D, from the GETT layout the configuration selects (`PERM_*`,
   `is_*_col_major`), exactly as `createGETTContractionPlan` decides:
   - a strided copy (the copied dimension's first mode is not the tensor's stride-1 mode) loads
     element by element: efficiency 1/4;
   - a vectorised copy has efficiency 1, reduced when the run of memory-adjacent leading modes
     is short (sectors partly used: `bytes / (32 × sectors)` for a run of that many bytes);
   - with partial edge tiles, a leading mode whose extent is not a multiple of 16 elements
     (32 bytes) costs 10% (unaligned columns).

5. **Latency hiding.** Resident blocks per SM = the minimum of the shared-memory limit (the
   kernel's shared memory, as the pre-check estimates it), the register limit (registers per
   thread estimated from accumulators, fragments, staging registers and a base of 40), the
   thread limit and the block limit, and never more than the blocks the SM actually gets.
   Latency hiding = min(1, resident warps / needed warps), with needed warps 16 for
   `singlestage`, 8 for `pipelined`, `pipelined_ng` and the async kernels, and 4 for the
   async kernels with double-buffered fragments.

6. **Instruction overhead.** `INDEXING = default` costs 10% more than `lean32` (64-bit division
   and modulo chains in the address arithmetic). CTA swizzles other than the two `-1` variants
   cost 0.5% per doubling (they only matter for L2 reuse, which the model does not estimate), so
   that the model tries them after the default swizzle of an otherwise equal configuration.

## The order

1. Every valid configuration's structural part (block shape, warps, operator shape, kernel,
   split-K, edge, indexing) is combined with every layout (`PERM_*`, `is_*_col_major`), and the
   best few layouts of each are kept; with the swizzles, all candidates are sorted by estimated
   time.
2. Many candidates have (nearly) equal estimates, e.g. when they differ only in the number of
   stages, a swizzle or a layout the model cannot tell apart. To avoid spending the budget on
   near-duplicates, candidates with the same tile shape (block shape, warps, operator shape)
   are penalised by 3% for every earlier one: the order visits the most promising tile shapes
   first and comes back to their variants later.
3. Every 10th configuration is taken from the original random order instead, as insurance
   against blind spots of the model.
4. When the model's list (at most 200,000 configurations) is exhausted, the tuner continues
   in random order (configurations already tried are skipped, as before).

## Revisions

The rules above (revision 0) were committed before any sweep results were looked at.

**Revision 1**, after inspecting the model's own order (no measurements involved), before any
GPU run with it: with tile shapes as the only groups in step 2, the first 200 configurations
of TC1 and TC13 still covered just 3-4 block shapes, because the model barely tells warp and
operator shapes apart. Step 2 now counts earlier candidates at three levels (the same block
shape, the same tile shape, the same tile shape and kernel), 3% for each: the first 200
configurations then cover 22-23 block shapes and 170-200 tile shapes. `GK_MODEL_GROUP=tile`
restores revision 0.

**Revision 2** (29 November 2026, `GK_MODEL_REVISION=2`, the default; `GK_MODEL_REVISION=1`
restores revision 1). The GPU comparison of revision 1 with random order on eight held-out TCs
(29 November) found it better on 5 and much worse on TC8, and an analysis of its estimates
against the random runs (`model-miss.jl`) found the same errors on all eight. How revision 2
was made, so that the held-out TCs still test it:

- It only fixes errors that also show on the TCs that were *not* held out (9-14, 19-30), in
  the 28 November sweep (the same errors did: every other kernel 1.6-2.3 times slower relative
  to singlestage than estimated, no measurable cost of default indexing, partial edge tiles
  faster than estimated, good configurations missing from the order).
- Its parameters were fitted on those TCs only: a robust regression (Huber weights) of
  log(measured / estimated time) over their 8,936 timed configurations, with an offset per TC.
- Choices between variants were made with a replay against the same sweep, on those TCs only
  (`rev2/` scripts: a Python port of this file, checked to give identical estimates on all
  709,884 configurations of the sweep and the same order up to ties). Unlike
  `replay-order.jl`, that replay uses the real order, so configurations the order leaves out
  are only reached through the random slots.
- The held-out TCs are used once, afterwards: one replay against the 28 November sweep, then
  the GPU comparison.

Changes:

1. Time factors per kernel, relative to singlestage: pipelined 1.938, pipelined_ng 2.223,
   pipelined_async_<n> 1.788, pipelined_async_db_<n> 2.370 (the model's pipelining and
   latency terms favoured them about twice too much).
2. Partial edge tiles: factor 0.868.
3. Default indexing: no overhead (was 10%; fitted 1.02).
4. The diversification penalty grows with the logarithm of the count, 1 + 0.2 log2(1 +
   count), instead of 3% per earlier candidate (see `penalty_factor`).

Not changed, after testing on the non-held-out TCs: keeping the best 2 layouts per choice of
column-major tensors instead of the best 4 overall, and ranking configurations over the
model's register estimate last instead of leaving them out (no difference in the replay). A
padding term was fitted too, but with the implausible sign (more padding faster), and left out.

Replay on the 18 non-held-out TCs (the sweep's timed configurations; best found after the
given number of them, relative to the sweep's best; geometric mean over the TCs):

| Order | after 10 | after 25 | after 50 | after 100 | after 200 | first within 10% |
|---|---|---|---|---|---|---|
| random | 1.906 | 1.401 | 1.254 | 1.164 | 1.079 | 156 |
| revision 1 | 1.175 | 1.146 | 1.122 | 1.091 | 1.051 | 52 |
| revision 2 | 1.099 | 1.071 | 1.062 | 1.051 | 1.030 | 8 |

The held-out TCs (1-8, 15-18, 31-48), replayed once against the same sweep after revision 2
was frozen:

| Order | after 10 | after 25 | after 50 | after 100 | after 200 | first within 10% |
|---|---|---|---|---|---|---|
| random | 2.356 | 1.607 | 1.345 | 1.189 | 1.092 | 148 |
| revision 1 | 1.656 | 1.362 | 1.230 | 1.132 | 1.063 | 57 |
| revision 2 | 1.609 | 1.303 | 1.193 | 1.098 | 1.047 | 35 |

After 50 configurations, revision 2 is better than revision 1 on 11 held-out TCs, worse on 7
(most on TC46, 37, 38 and 41) and equal on 12 (mostly 6-mode TCs whose sample contains none of
either order's configurations); 33 of the 95 configurations within 10% of their TC's best are
in its order, against 17.

GPU comparison (29-30 November, `compare-orders.sh`, events filter, the eight held-out TCs of
the first comparison, 2 repetitions with seeds 1 and 2, 20 minutes per TC and order): on 7
TCs (1, 5, 16, 18, 33, 41, 47) all 14 runs of revision 2 came within 5% of the best of all
runs (median 78 s), against 4 of the 14 random runs; without TC8 the geometric mean of each
run's best relative to the best of all runs is 1.039 against 1.204 after 2 minutes and 1.005
against 1.078 after 20. On TC8 (memory-bound, N = 24, K = 32) revision 2 ended at 2.7-2.8 times
the best (revision 1: 1.79), random within 1.09: all of TC8's good configurations store D
column-major with layouts the model ranks 6th-30th in their structure, so the order (4 layouts
per structure) leaves them out. Next: a better estimate of strided copies (revision 3), to be
justified on non-held-out TCs first.

**Revision 3** (30 November 2026, `GK_MODEL_REVISION=3`; the default until 22 December 2026). Revision 2 failed on
TC8 in the GPU comparison. A layout study on the TCs that were not held out
(`tuning/layout-study.jl`: every layout of the 3 fastest structures of TCs 9, 10, 11, 19, 27
and 28, 592 timings) showed that the model ranks layouts well there, so it gave no evidence
for a layout fix. TC8 was therefore moved to the design set: it was studied the same way (360
timings), and the held-out TCs are now 1-7, 15-18 and 31-48. Changes, chosen on the 18
non-held-out TCs and TC8 only:

1. **Strided copies** are rated by the 32-byte sectors a warp's copy tile touches (see
   `strided_efficiency`): 1/8 times the sector efficiency relative to one element per sector,
   at most revision 1's 1/4. In the layout studies, the best 4 layouts by estimate include the
   fastest (within 3%) in all 16 non-held-out structures (as before) and now in all 3 of TC8
   (before: 3.9-4.1 times slower).
2. **The register estimate is soft**: a structure over it is no longer rejected (it rejected
   TC28's two fastest structures), but estimated with one block per SM and 20% slower.
3. **Random slots from the model's filtered set**: every 3rd configuration (was every 10th)
   comes from the random order, drawn first from the configurations the model estimates within
   3 times its best estimate (`GK_MODEL_FILTER`), then from the rest. The model thus only has
   to be right within a factor of about 3, not in its fine ranking, which matters for other
   GPUs: its factors were calibrated on the RTX 6000 Ada.

Replay against the 28 November sweep (best found after the given number of its timed
configurations, relative to the sweep's best; geometric means), TC8 against its random runs of
29-30 November:

| Order | 18 non-held-out TCs: after 10 | after 50 | after 200 | TC8: after 50 | TC8: first within 10% |
|---|---|---|---|---|---|
| random | 1.906 | 1.254 | 1.079 | 2.46 | - |
| revision 2 | 1.099 | 1.062 | 1.030 | 2.61 | 1,250 |
| revision 3 | 1.063 | 1.009 | 1.000 | 1.00 | 4 |

The 29 held-out TCs (1-7, 15-18, 31-48), replayed once against the same sweep after revision 3
was frozen (`model-calibration/evalho3.py`):

| Order | after 10 | after 25 | after 50 | after 100 | after 200 | first within 10% |
|---|---|---|---|---|---|---|
| random | 2.327 | 1.589 | 1.335 | 1.186 | 1.093 | - |
| revision 2 | 1.578 | 1.279 | 1.179 | 1.092 | 1.046 | 34 |
| revision 3 | 1.084 | 1.058 | 1.040 | 1.028 | 1.015 | 9 |

After 50 configurations revision 3 is better than revision 2 on 21 of the 29 TCs, worse on 1
(by less than 2%) and equal on 7. The Julia revision 3 gives the same estimates as the Python
one on all 709,884 configurations of the sweep (largest relative difference 4e-16).

GPU comparison (30 November, `rev3-chain.sh`): revision 3 on the eight TCs of the earlier
comparisons (1, 5, 16, 18, 33, 41, 47 held out; 8 in the design set), seeds 1 and 2, 20 minutes
per TC, against the random runs of the revision-2 comparison with the same seeds (the same
random orders). Best found, relative to the best of all runs (revision 2, revision 3 and
random) on the TC, geometric mean over the 16 runs:

| Order | after 15 min | after 20 min | without TC8: after 15 min | after 20 min |
|---|---|---|---|---|
| random | 1.092 | 1.074 | 1.099 | 1.078 |
| revision 2 | 1.142 | 1.141 | 1.006 | 1.005 |
| revision 3 | 1.015 | 1.009 | 1.018 | 1.011 |

Revision 3 finds TC8's best within a minute in both runs (revision 2: 2.7-2.8 times the best
after 20 minutes) and is within 1-3% of the best on every TC after 20 minutes; it is worse than
random with the same seed in one run (TC16, by 0.3%). On the seven other TCs it gives up about
0.6% against revision 2 (most on TC33, 41 and 47, up to 2.7%), the price of every third
configuration being a random one.

## Pre-permuted operands (3 December 2026)

The search space gained a dimension, `PERMUTE` (`none`, `A`, `B`, `AB`): an operand can first be
permuted into GEMM order by a kernel of its own (`ALGO_TGETT`), as cuTENSOR's TTGT does. The model
estimates such a configuration on the permuted problem, plus the permutation: one read and one
write of the operand at 80% of the DRAM bandwidth (`dram_bytes`, from the device's memory clock
and bus width). `permute_options` leaves out the values that would permute an operand already in
GEMM order. This adds no measured times to the model: the 80% is a property of the GPU's memory
(a plain copy reached 78-88% on an RTX 2080 Ti and an RTX 4070). Ranking now runs on several
threads, as the permuted variants multiply its work by up to four.

The first P1 sweep (3 December) showed our permutation kernel 2-9 times slower than a copy, so
the 80% estimate ranked permuted configurations too high, and TC19 and TC20 lost part of their
sweep time to them. Since then the tuner times `Tensors.permute_tensor!` on each operand on the
GPU before a problem's clock starts (`measure_permutations`, printed as "permutations into GEMM
order"), and the model uses those times (`MEASURED_PERMUTE`, scaled to each configuration's
padding) instead of the estimate. The estimate remains where nothing was measured (e.g.
`replay-order.jl`, `check-model-order.jl`).

## Evaluation

1. **Replay** (`tuning/replay-order.jl`) against earlier random sweeps on the RTX 6000 Ada
   (old kernels only: singlestage, pipelined, pipelined_ng; default indexing, padding): both
   orders are restricted to the configurations the sweep tried, and the budget counts compiled
   or measured configurations. This compares the orders on a sparse, uniform sample of the
   space; it cannot judge the very top of the model's order in the full space (e.g. how
   diverse it is), nor the new kernels and options.
2. **GPU runs** (`tuning/compare-orders.sh`, `tuning/compare-orders.jl`): every held-out TC is
   tuned once per strategy with the same time budget, in alternating order, with the full,
   current search space; the measure is the best time found after a given time.

## Calibration per GPU (20 December 2026)

Revision 2's factors and the throughputs in `GPUInfo` (256 FP16 multiply-adds with FP32
accumulation, 128 bytes from shared memory and 14 from the L2 per SM and cycle) were taken on
the RTX 6000 Ada. On an A100 and an H100 the order misses most winners: of the 48 TCs of each
GPU's first sweep (22 minutes per TC, phase 3; `hpc/gk-sweep.pbs`), phase 3's winner is among
the model's first 200,000 configurations for 16 (A100) and 10 (H100), and its tile shape for 22
and 13 (`tuning/model-rank.jl`). Nearly all the others are pipelined kernels with asynchronous
copies, which the model estimates at 1.5-3.2 times its best. The sweeps found them through the
random share of the order, refinement and seeding.

1. **Throughputs, measured** (`tuning/gpu-throughputs.jl`, about a minute): per SM, on the SM's
   own cycle counter (so independent of the clock the GPU runs at), with 2 blocks of 8 warps per
   SM on all SMs at once: WMMA 16x16x16 FP16 -> FP32 on four independent accumulators;
   conflict-free 32-bit shared-memory loads, eight per iteration; 16-byte L2 loads that bypass
   the L1 (`ld.global.cg`) from a buffer that fits in the L2, two per iteration. The median over
   the SMs, which agree within 2%:

   | GPU | tensor | shared | L2 |
   |---|---|---|---|
   | (RTX 6000 Ada, the model's values) | 256 | 128 | 14 |
   | A100-SXM4-80GB | 1,023 | 126 | 15.6 |
   | H100 NVL | 1,353 | 126 | 17.4 |

   The A100's 1,023 matches its theoretical 1,024 (312 TFLOPS / 108 SMs / 1.41 GHz / 2); the
   H100's is about two thirds of its 2,048, the share `mma.sync` reaches (`wgmma` reaches the
   rest). `GK_MODEL_THROUGHPUTS=tensor,shared,global` gives them to the model (unset: the Ada
   values). Alone they do not bring the winners forward: on the A100 the winners' tile shapes
   come later (geometric mean rank 116 against 58, over the 19 TCs ranked either way), on the
   H100 about as late (1,177 against 1,113); the per-kernel factors dominate.
2. **Factors, fitted per GPU** (`tuning/calibrate-factors.jl`): for every configuration a sweep on
   that GPU timed in the design TCs (8-14, 19-30, as revision 3; the held-out TCs stay out), the
   model's estimate without the factors (with the GPU's own throughputs), and log(measured /
   estimated time) = TC + kernel + edge, fitted by median polish (robust, like revision 2's Huber
   regression). The kernel terms, relative to singlestage, and the partial edge term become the
   factors, written to a file that `GK_MODEL_FACTORS` reads (unset: revision 2's).

   *Which configurations.* Revision 2 fitted on a uniform random sample. A sweep in the model's
   order times configurations for different reasons, recorded in its `source` column: the model's
   order and its random share (chosen without knowing how anything like them ran), and refinement
   and seeding (the neighbours and earlier winners of configurations that ran fast). The first
   version fitted on all of them within 3 times each TC's fastest, and gave factors near 1 (A100:
   0.95-1.14, H100: 1.02-1.20, against revision 2's 1.79-2.37), which made the order worse, not
   better: the winners' tile shapes ranked at a geometric mean of about 30,000 instead of 116
   (A100) and 14,000 instead of 1,177 (H100), and the winners themselves missed the first 200,000
   for 38 and 41 of 48 TCs, design and held-out TCs alike. Both choices select on the outcome:
   refinement adds the fast neighbours of fast configurations, and the cut at 3 times keeps only
   the fast ones of each kernel. For the kernels whose configurations vary most, the asynchronous
   ones, that leaves their best, which then look as fast as singlestage's typical configuration,
   and the order puts thousands of their untimed (and mostly slow) configurations ahead of the
   winners. So the fit now takes only the model's order and its random share
   (`GK_CALIB_SOURCES=model,random`) and no cut on the time (`GK_CALIB_WITHIN`): a choice by the
   model's estimate is a cut on the predictor, which leaves the fit unbiased. The script also
   prints the first version's fit and the fit per source, and how widely each kernel's
   configurations scatter around the fit: a factor per kernel can only rank well if that
   scatter is small, and a wide one points at a property of the configuration the model lacks.
   *Too few unbiased configurations.* On the H100's sweep (job 43139898) that leaves 3,738
   configurations of the design TCs (model 3,565, random 173; refine 2,961 and related 145 left
   out), and nearly all of them singlestage: the sweep followed revision 2's order, which puts the
   asynchronous kernels last, so they come almost only from the random share, 27-32 per kernel
   (the double-buffered ones and pipelined_ng 2-18, too few to fit). Their factors came out at
   0.88-1.08, with a scatter of 0.72-1.42 times the fit (10th to 90th percentile), and the
   winners still missed the first 200,000 for 40 of 48 TCs. The random share alone gives
   1.21-1.36, refinement 1.17-1.25. So a sweep's leftovers cannot calibrate the kernels its order
   ranks low; a calibration per GPU needs a sample of its own, uniform over the configurations
   (as revision 2's 8,936 on the RTX 6000 Ada), a few hours of measurement per GPU (4 below).
3. **Check** (`tuning/model-rank.jl`): the ranks of the sweep's winners in the full order with
   the GPU's throughputs and factors, against those the sweep ran with; the held-out TCs show
   whether the factors generalise.
4. **A sample of its own** (21 December 2026; `hpc/gk-random.pbs`, HPC-UGent jobs 15808969 and
   43140162): the tuner in random order only (`GK_STRATEGY=random`, no refinement), 15 minutes
   per design TC, every configuration measured until it was found slow, which then keeps the
   time the tuner stopped at; 2,054 (A100) and 2,208 (H100) configurations of the design TCs,
   88-463 per kernel, fitted with the slow ones included (`GK_CALIB_SOURCES=random
   GK_CALIB_STATUS=success,slow`) and the GPU's measured throughputs. The factors agree between
   the two GPUs: the pipelined kernels 1.28-1.71 times singlestage's estimate (revision 2:
   1.79-2.37), partial edges 0.88-0.90 (0.87).

   | kernel | A100 | H100 |
   |---|---|---|
   | pipelined | 1.53 | 1.63 |
   | pipelined_ng | 1.36 | 1.51 |
   | pipelined_async_2 / 3 / 4 | 1.55 / 1.58 / 1.42 | 1.55 / 1.71 / 1.49 |
   | pipelined_async_db_2 / 3 / 4 | 1.50 / 1.28 / 1.36 | 1.68 / 1.53 / 1.54 |
   | partial edge | 0.90 | 0.88 |

   The fit leaves a wide scatter: the median configuration is 1.43 (H100) and 1.58 (A100) times
   off, and the middle 80% within 0.47-2.12 and 0.42-2.62 times the fit, about the same for every
   kernel, and not explained by the slices, BLOCK_K, the warp tile, the operation shape, split-K,
   indexing, edge, the layouts or the CTA swizzle (on the H100's sample, nearly every value's
   median within 0.8-1.2 of the fit, the spread within each value as wide; the exceptions are
   blocks of 1,024 threads, 256 x 256 tiles and 16 x 64 warp tiles, 1.3, 1.6 and 1.4 times slower
   than estimated). With these factors the order puts the winners earlier on both
   GPUs (model-rank.jl, the sweeps' winners, ranked with the GPU's measured throughputs and, as
   the columns marked Ada, an Ada SM's; geometric means over the TCs ranked either way):

   | | A100, first fit (2) | A100, sample | H100, first fit (2) | H100, sample |
   |---|---|---|---|---|
   | winners not in the first 200,000 (of 48), measured / Ada | 38 / 35 | 35 / 28 | 40 / 42 | 35 / 35 |
   | winner's tile shape, rank, measured / Ada | 30,380 / 28,447 | 271 / 131 | 5,678 / 5,209 | 4,615 / 2,874 |
   | the same, held-out TCs | 39,478 / 46,567 | 165 / 92 | 15,591 / 11,646 | 11,386 / 10,183 |

   The columns marked Ada pair the factors with throughputs they were not fitted with. Fitted
   again on the same samples with an Ada SM's throughputs (`hpc/gk-recalib.pbs`, jobs 15809172 and
   43140244), the factors come out a little higher (A100 1.36-1.64, H100 1.57-1.81; partial edges
   0.89), and the consistent pairs compare as follows:

   | | A100, measured | A100, Ada | H100, measured | H100, Ada |
   |---|---|---|---|---|
   | winners not in the first 200,000 (of 48) | 35 | 28 | 35 | 37 |
   | winner's tile shape, rank | 271 | 99 | 4,615 | 2,404 |
   | the same, held-out TCs | 165 | 73 | 11,386 | 7,726 |

   So the tuner's factors on these GPUs are those fitted with an Ada SM's throughputs, which a
   file in `tuning/model-factors/` gives together with them (`throughputs = 256,128,14`; taken
   when `GK_MODEL_FACTORS` is unset; set but empty: revision 2's): with them the winners' tile
   shapes rank earliest on both GPUs, and on the A100 the most winners fall within the first
   200,000. As in 1, the measured throughputs serve the model less than the factors do. On the
   H100 the winners of the TCs with six-mode tensors (31-46) remain beyond the first 200,000,
   nearly all of them pipelined_async_2, which the model estimates at 1.8-2.8 times its best.
   The residuals per TC (`tuning/model-residuals.jl` on h100-sweep1, all sources) show the
   asynchronous kernels at 0.71-0.79 of their estimate relative to singlestage's in the design
   TCs and at 0.48 in TC31-48. Selected on outcome as described in 2, these are too low
   throughout, but the gap between the groups points at a property of TC31-48 (a short K, a 75 MB
   output) that the model lacks; on the A100 the gap is smaller (0.72 against 0.61). Held out,
   those TCs cannot set a factor; a design set with contractions of that shape could.
5. **That design set** (a fourth fit, "rev4" in its scripts; `hpc/gk-rev4.pbs`, jobs 15809223 and 43140265): TC31, 37 and
   44 sampled in random order as in 4 (15 minutes each), added to the design TCs, and the factors
   fitted again on both samples with an Ada SM's throughputs (A100 1.43-1.66, H100 1.50-1.85;
   partial edges 0.88). Ranked with the 15 other TCs of 31-48 held out, against the factors of 4
   under the same split (Ada columns):

   | | A100, 4 | A100, fourth fit | H100, 4 | H100, fourth fit |
   |---|---|---|---|---|
   | winners not in the first 200,000 (of 48) | 28 | 28 | 37 | 36 |
   | held-out winners not in the first 200,000 | 11 | 11 | 20 | 20 |
   | winner's tile shape, rank, held-out TCs | 78 | 60 | 7,726 | 8,037 |
   | the same, all TCs | 99 | 112 | 2,404 | 1,966 |

   Within the noise of each other, and on the H100 every held-out TC of 31-48 but TC47 stays
   beyond the first 200,000, its winner estimated at 1.6-2.3 times the model's best either way.
   The factors of 4 stay. Per-kernel factors cannot express what these contractions have in
   common: the model needs a term of its own for them (open).

**Revision 4** (21 December 2026; the default since 22 December, `GK_MODEL_REVISION=3` for revision 3). What the TCs of item 5 have in common
is a short K (32, one or two K-tiles): there the prologue and the epilogue are most of a block's
time, and revision 3's estimate got them wrong in two ways. It applied a kernel's factor (1.4-1.8
for the pipelined kernels on the A100 and H100) to the whole block, prologue and epilogue
included, which are the same for every kernel; and it counted the first K-tile's load twice, in
the prologue and in the loop, with the full latency of global memory for every block, also when
several blocks share the SM and hide each other's. On TC31, the sweep's winner
(pipelined_async_2, 128 x 64 x 32, 4 blocks per SM) took 64 us, and revision 3 estimated it at
1.96 times its favourite (singlestage, 256 x 128 x 16, one block per SM), which took 81 us.
Revision 4 applies the factor to the main loop only, counts the first K-tile in the loop, and
divides its latency by the resident blocks. The factors stay those of item 4 above (refitted for revision 4
on the same samples, they came out unstable and ranked worse).

Checked offline (a port of the estimate to Python, which reproduces model-residuals.jl's table
exactly) on each GPU's sweep: per TC, the
estimate of the winner over the best estimate among the configurations the sweep timed
(geometric mean over the TCs; lower is better), and the rank correlation between estimate and
time on the random samples (A100 and H100) per TC (mean; higher is better):

| | design TCs, 3 / 4 | TC31-48, 3 / 4 | TC1-7, 15-18, 3 / 4 |
|---|---|---|---|
| H100 NVL, winner over best | 1.33 / 1.30 | 1.83 / 1.18 | 1.34 / 1.23 |
| H100 NVL, rank correlation | 0.47 / 0.50 | 0.28 / 0.39 | 0.36 / 0.51 |
| A100, winner over best | 1.28 / 1.24 | 1.38 / 1.05 | 1.34 / 1.24 |
| A100, rank correlation | 0.45 / 0.51 | 0.20 / 0.19 | 0.37 / 0.49 |
| RTX 4070 (2 December sweep), winner over best | 1.25 / 1.23 | 1.47 / 1.19 | 1.28 / 1.22 |
| RTX 2080 Ti (2 December sweep), winner over best | 1.38 / 1.38 | 1.21 / 1.07 | 1.35 / 1.31 |

Better or equal on every GPU and group of TCs but one (the A100's rank correlation on TC31-48,
0.20 against 0.19).

On the full order (`model-rank.jl` on each GPU's 22-minute sweep, the same factors, Ada's
throughputs; jobs 15809297 and 43140318, 22 December 2026): the winners and their tile shapes
within the first 200,000 configurations, and, over the TCs ranked within them by both
revisions, the geometric mean of their ranks and on how many TCs revision 4 ranks them earlier
or later; and the estimate of the winner over the model's best, over all 48 TCs:

| | A100, 3 / 4 | H100 NVL, 3 / 4 |
|---|---|---|
| winners within 200,000 | 20 / 24 | 11 / 14 |
| their rank, TCs ranked by both | 19,102 / 9,844 (19 TCs: 13 earlier, 6 later) | 58,093 / 52,059 (10: 5, 5) |
| winners' tile shapes within 200,000 | 26 / 27 | 15 / 22 |
| their rank, TCs ranked by both | 213 / 77 (25: 19 earlier, 6 later) | 5,010 / 4,146 (15: 7, 8) |
| the same, TC31-48 | 51 / 9 (13 TCs) | 511 / 44 (1 TC) |
| winner over the model's best | 1.36 / 1.18 | 1.55 / 1.26 |

A clear gain on the A100, above all on TC31-48; on the H100 more winners and tile shapes come
within the first 200,000, with the paired ranks about even (its sweep predates the wgmma
kernels, and most of its winners stay beyond 200,000 either way). Revision 4 is the default;
`calibrate-factors.jl` still fits revision 3's factors, which revision 4 uses.
