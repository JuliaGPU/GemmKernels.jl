## constants

using JSON
using Base.Iterators: product
using Combinatorics: permutations
using StatsBase
using LaTeXStrings

const data_type = Float16
const compute_type = Float16
const accumulate_type = Float32

const zero_c = true

# GK_SUITE: another list of contractions in the format of test/benchmark-suite.json (the TCCG
# suite, the default), e.g. variants of TCCG contractions with an operand stored in another mode
# order (tuning/permute-trial.jl). GK_PROBLEMS then counts in that list.
config_path = get(ENV, "GK_SUITE", joinpath(@__DIR__, "../test/benchmark-suite.json"))
fp = open(config_path, "r")
const jsonData = JSON.parse(read(fp, String))


## configurations

include("../configs/configs.jl")

# a machine profile's settings (GK_MACHINE_PROFILE), before any of them is read
include(joinpath(@__DIR__, "machine-profile.jl"))
apply_machine_profile!()

# The design TCs of the cost model's calibration (21 December 2026): the TCs calibrate-factors.jl
# fits on, which model-rank.jl and model-residuals.jl show apart from the held-out ones. By
# default revision 3's, 8-14 and 19-30; GK_DESIGN_TCS another list (commas or colons, as qsub -v
# allows; GK_CALIB_TCS, calibrate-factors.jl's earlier name for it, still counts). Revision 4 of the
# A100's and H100's factors adds TC31, 37 and 44 (MODEL-ORDER.md, "Calibration per GPU").
const DESIGN_TCS = let s = strip(get(ENV, "GK_DESIGN_TCS", get(ENV, "GK_CALIB_TCS", "")))
    isempty(s) ? [8:14; 19:30] : parse.(Int, split(s, r"[,:]"; keepempty = false))
end

# GK_PROBLEMS selects contractions by their number in the TCCG suite (1-48, the order of
# test/benchmark-suite.json), e.g. GK_PROBLEMS=13,14,20; unset or empty means all of them.
function generate_problems()
    selection = strip(get(ENV, "GK_PROBLEMS", ""))
    selected = isempty(selection) ? collect(eachindex(jsonData)) :
                                    [parse(Int, strip(i)) for i in split(selection, ',')]
    all(in(eachindex(jsonData)), selected) ||
        error("GK_PROBLEMS=$selection: contraction numbers must be between 1 and $(length(jsonData))")
    problems = []
    for el in jsonData[selected]
        push!(problems, WMMATensorContraction(; name=el["parseableName"], extents=el["extents"],
                                                data_type, compute_type, accumulate_type, zero_c))
    end
    problems
end

# Register limits during the sweep (GK_MAXREGS_SWEEP=1, 22 December 2026; default 0). ptxas chooses
# a kernel's number of registers without regard to how many of its thread blocks then fit on an SM: a
# TC11 kernel on the H100 with 130 registers instead of 128 ran one block of 256 threads per SM
# instead of two, and took 43% longer; TC18's best on the A100 took 277 us with 160 registers, 200 us
# with at most 128. So when the sweep has measured a kernel whose registers are what keeps another
# block off the SM (not its shared memory, its
# threads or the limit on blocks, and there are more blocks than run at once), and a limit of at
# least REGISTER_LIMIT_SHARE of its registers lets another one on, and even then only if it would be
# the new best with that much more throughput, the same configuration with that limit (MAXREGS) goes
# to the front of the queue (limit_registers!, as refine! queues a new best's neighbours).
const REGISTER_LIMITS = get(ENV, "GK_MAXREGS_SWEEP", "0") == "1"
const REGISTER_LIMIT_SHARE = parse(Float64, get(ENV, "GK_MAXREGS_SHARE", "0.75"))
const NO_LIMIT = REGISTER_LIMITS ? (; MAXREGS = "") : (;)

function create_configs()
    DataFrame(
        # problem
        name=String[],
        extents=Vector{Int}[],

        # config
        BLOCK_M=Int[],
        BLOCK_N=Int[],
        BLOCK_K=Int[],
        WARPS_M=Int[],
        WARPS_N=Int[],
        OP_M=Int[],
        OP_N=Int[],
        OP_K=Int[],
        kernel_str=String[],
        SPLIT_K=Int[],
        INDEXING=String[],
        EDGE=String[],
        PERMUTE=String[],
        ## layout
        is_A_col_major=Bool[],
        is_B_col_major=Bool[],
        is_D_col_major=Bool[],
        PERM_M=Vector{Int}[],
        PERM_N=Vector{Int}[],
        PERM_K=Vector{Int}[],
        ## CTA swizzling
        cta_swizzle_str=String[];
        ## a limit on the registers per thread ("": none), only with GK_MAXREGS_SWEEP=1
        (REGISTER_LIMITS ? (; MAXREGS=String[]) : (;))...
    )
end

# All kernels the GPU supports: the asynchronous-copy kernels need sm_80 or later. Exclude
# them with GEMMKERNELS_TUNE_ASYNC=0 (e.g. to reproduce sweeps that didn't have them). The
# async kernels come with 2-4 stages, with the fragments of A and B in single registers
# (pipelined_async_<stages>) or double-buffered (pipelined_async_db_<stages>; see
# Kernel.matmul_pipelined_async's `double_buffer`); GEMMKERNELS_TUNE_ASYNC_DB=0 leaves out
# the latter.
const TUNE_ASYNC = get(ENV, "GEMMKERNELS_TUNE_ASYNC", "1") != "0" &&
                   CUDA.functional() && CUDA.capability(device()) >= v"8.0"
const TUNE_ASYNC_DB = TUNE_ASYNC && get(ENV, "GEMMKERNELS_TUNE_ASYNC_DB", "1") != "0"
# <kernel>_sliced_<n> (Kernel.matmul_sliced, Kernel.matmul_singlestage_sliced): a kernel with C
# and D passed through shared memory in n slices, which allows larger tiles and more blocks per
# SM (cuBLAS's GEMMs for TCCG TC12 and TC20 use 256 x 128 tiles on the RTX 2080 Ti, which need
# 128 KiB of shared memory for D otherwise). The single-stage kernel's won TC12 and TC20 on
# both GPUs in the first sweep with them (3 December 2026: 128 x 128 tiles, which did not fit
# before on the RTX 2080 Ti). With every kernel sliced (GEMMKERNELS_TUNE_SLICED=all), the
# winners of the next sweep (TC12, 9, 20, 1) were sliced single-stage, pipelined and async
# kernels, never pipelined_ng or the double-buffered async ones, and the 2.5 times larger
# search space cost the other TCs: so by default (1) only those three are sliced.
# GEMMKERNELS_TUNE_SLICED=0 leaves them out, =singlestage only has the single-stage kernel's.
const TUNE_SLICED = get(ENV, "GEMMKERNELS_TUNE_SLICED", "1")
TUNE_SLICED in ("0", "1", "all", "singlestage") ||
    error("GEMMKERNELS_TUNE_SLICED must be 0, 1, all or singlestage, not $TUNE_SLICED")
const BASE_KERNEL_STRINGS = vcat(["singlestage", "pipelined", "pipelined_ng"],
                                 TUNE_ASYNC ? ["pipelined_async_2", "pipelined_async_3", "pipelined_async_4"] : String[],
                                 TUNE_ASYNC_DB ? ["pipelined_async_db_2", "pipelined_async_db_3", "pipelined_async_db_4"] : String[])
const KERNEL_STRINGS = vcat(BASE_KERNEL_STRINGS,
                            [k * "_sliced_$n" for k in (TUNE_SLICED == "all" ? BASE_KERNEL_STRINGS :
                                                        TUNE_SLICED == "1" ? filter(k -> k in ("singlestage", "pipelined") ||
                                                                                         startswith(k, "pipelined_async_") &&
                                                                                         !startswith(k, "pipelined_async_db_"),
                                                                                    BASE_KERNEL_STRINGS) :
                                                        TUNE_SLICED == "singlestage" ? ["singlestage"] : String[])
                                              for n in (2, 4)])

# The tensor-core operator shapes (OP_M, OP_N, OP_K) the search combines (GK_OPERATORS, 4 December
# 2026): WMMA's (16 x 16 x 16, 8 x 32 x 16, 32 x 8 x 16; "wmma"), mma.sync's 16 x 8 x 16 ("mma")
# and 16 x 8 x 8 ("mma8"; Operator.MMAOp, sm_75 and later). The shape implies the operator:
# (16, 8, K) is MMAOp, every other one WMMAOp (operator_of). Default: wmma,mma,mma8 on sm_75
# (p25: phase 3 kept mma.sync for 23 of 48 TCs on an RTX 2080 Ti, 6 of them 16 x 8 x 8), wmma,mma
# on sm_80 and later (RTX 4070: 18 of 48, 16 x 8 x 8 once), wmma before sm_75. As a search
# dimension rather than a phase-3 choice, the operator is explored with the shapes it suits: it
# changes registers, fragments and shared memory (TC15 on the RTX 2080 Ti: one block per SM or
# two). The cost model has no term for the operator, so a structure's operators come together
# in its order.
const OPERATOR_SHAPE_SETS = Dict("wmma" => [(16, 16, 16), (8, 32, 16), (32, 8, 16)],
                                 "mma" => [(16, 8, 16)], "mma8" => [(16, 8, 8)])
const OPERATORS = String.(split(get(ENV, "GK_OPERATORS",
    !CUDA.functional() ? "wmma" :
    CUDA.capability(device()) >= v"8.0" ? "wmma,mma" :
    CUDA.capability(device()) >= v"7.5" ? "wmma,mma,mma8" : "wmma"), ','))
all(in(keys(OPERATOR_SHAPE_SETS)), OPERATORS) ||
    error("GK_OPERATORS: unknown operator in $(join(OPERATORS, ',')) (wmma, mma, mma8)")
const OP_SHAPES = Tuple(vcat((OPERATOR_SHAPE_SETS[o] for o in OPERATORS)...))
operator_of(OP_M, OP_N) = (OP_M, OP_N) == (16, 8) ? "mma" : "wmma"
# a configuration's operator: its OPERATOR (phase 3 records it), else what its shape implies
operator_of(config) = hasproperty(config, :OPERATOR) && !ismissing(config.OPERATOR) && !isempty(config.OPERATOR) ?
    config.OPERATOR : operator_of(config.OP_M, config.OP_N)

# The slices of a kernel string (1 if not sliced), and the kernel it slices
kernel_slices(str) = ModelOrder.slices(str)
kernel_base(str) = ModelOrder.base_kernel(str)

# The number of stages of an async kernel string (pipelined_async_<n> or
# pipelined_async_db_<n>, possibly sliced), and whether it double-buffers the fragments
async_stages(str) = ModelOrder.last_number(kernel_base(str), '_')
async_double_buffer(str) = startswith(str, "pipelined_async_db_")

# Split-K (several thread blocks per output tile, each computing part of K) only helps when
# there are too few output tiles to fill the GPU and K is long enough to divide: it is tried for
# contractions with fewer than 256 output tiles of 128 × 128 (under two waves on a GPU with
# 108-142 SMs) and K of at least 1024 (in the TCCG suite: TC13, TC14 and TC19), with these
# numbers of parts (GK_SPLIT_K; "1" disables it). Only singlestage, the pipelined and the async kernels
# support it; precheck_config rejects the other combinations without a worker.
const SPLIT_K_VALUES = parse.(Int, split(get(ENV, "GK_SPLIT_K", "1,2,4,8,16"), ','))

# <kernel>_direct (Kernel.matmul_direct): a kernel with C and D straight between the registers
# and global memory, without shared memory or barriers for them (mma.sync only: the configurations
# with another operator shape, or with split-K, are rejected without a worker). Opt-in
# (GEMMKERNELS_TUNE_DIRECT=1: every base kernel, not the sliced ones), while it is untimed.
const TUNE_DIRECT = get(ENV, "GEMMKERNELS_TUNE_DIRECT", "0") == "1"
TUNE_DIRECT && append!(KERNEL_STRINGS, [k * "_direct" for k in BASE_KERNEL_STRINGS])
kernel_direct(str) = ModelOrder.is_direct(str)

# GPU memory a configuration allocates on top of the problem's tensors (tune.jl adds it to the
# measurement worker's memory limit): the split-K workspace, one partial tile per part and
# output tile, in the accumulator type (Float32), for the largest padding (as sizeof(problem))
# and the most parts; plus the counters, one Int32 per output tile of the smallest tile shape.
function extra_gpu_memory(problem)
    D, A, B = problem.modes
    padded = Configs.pad_extents(problem.extents, problem.modes)
    # pre-permuted operands: a buffer for each permuted one
    permutes = permute_values(problem)
    permuted = (any(v -> occursin('A', v), permutes) ? prod(padded[A]) : 0) +
               (any(v -> occursin('B', v), permutes) ? prod(padded[B]) : 0)
    extra = permuted * sizeof(Float16)
    parts = maximum(split_k_values(problem))
    parts == 1 && return extra
    get(ENV, "GK_REFINE_SPLITS", "0") == "1" && (parts = max(parts, 32))      # (MAX_PARTS)
    M = prod(padded[m] for m in intersect(D, A); init = 1)
    N = prod(padded[n] for n in intersect(D, B); init = 1)
    return extra + parts * M * N * sizeof(Float32) + sizeof(Int32) * cld(M, 8) * cld(N, 8)
end

function split_k_values(problem)
    D, A, B = problem.modes
    extent(modes) = prod(problem.extents[m] for m in modes; init = 1)
    M, N, K = extent(intersect(D, A)), extent(intersect(D, B)), extent(intersect(A, B))
    return (cld(M, 128) * cld(N, 128) < 256 && K >= 1024) ? SPLIT_K_VALUES : [1]
end

# The address arithmetic of the GETT layouts (GETTLayout.createGETTLayout's `indexing`):
# "default" (the original layouts) or "lean32" (32-bit, without redundant modulos; only for
# tensors with fewer than 2^31 elements, which precheck_config checks). Neither is faster for
# every contraction (on an RTX 6000 Ada, lean32 made 8 of 9 TCCG contractions 2-27% faster
# and one 7% slower), so both are tuned (GK_INDEXING; "default" restores the search space
# from before).
const INDEXING_VALUES = String.(strip.(split(get(ENV, "GK_INDEXING", "default,lean32"), ',')))

# How the M and N dimensions are covered when they are not multiples of the block shape
# (GETTPlan's `edge`): "pad" (pad modes until they are, as before) or "partial" (partial edge
# tiles: the layouts skip the stores beyond the edge and clamp the loads, so only K is padded;
# see GETTLayout.GETTLayoutMasked). Neither is faster for every contraction (with the thesis
# configurations on an RTX 6000 Ada, "partial" made 9 of 11 TCCG contractions 4-27% faster, but
# TC12 and TC13, which gain no tiles, 1-3% slower), so both are tuned (GK_EDGE; "pad"
# restores the search space from before). "partialk": partial K tiles too (A and B load zeros
# beyond K, see GETTLayout.GETTLayoutKMasked), so nothing is padded: TCCG TC9 is memory-bound,
# and padding its K of 72 to 80 makes B 11% larger (3 December 2026). Tried only where K is not
# a multiple of BLOCK_K (elsewhere precheck_config calls it a duplicate of "partial").
const EDGE_VALUES = String.(strip.(split(get(ENV, "GK_EDGE", "pad,partial,partialk"), ',')))

# Pre-permuted operands (the configurations' PERMUTE; ALGO_TGETT, see src/tensors/contraction.jl):
# "none" (the GETT kernel reads A and B as they are), or "A", "B" or "AB": that operand is first
# permuted into GEMM order by a kernel of its own, as cuTENSOR's TTGT does, and the measured time
# includes the permutation. It pays off where the GETT kernel cannot copy an operand
# contiguously: on TCCG TC14 and TC28, tuned on pre-permuted variants, our kernels plus the
# permutation were 2.3-6.5 times faster than on the originals (RTX 2080 Ti and RTX 4070, 2
# December 2026). Per problem, only the values that permute an operand not yet in GEMM order are
# tried (ModelOrder.permute_options). GK_PERMUTE=none restores the search space from before.
const PERMUTE_VALUES = String.(strip.(split(get(ENV, "GK_PERMUTE", "none,A,B,AB"), ',')))
permute_values(problem) = ModelOrder.permute_options(ModelOrder.Problem(problem.name, collect(problem.extents)),
                                                     PERMUTE_VALUES)

# Where the contractions' α is applied (GK_ALPHA; Tensors.ALPHA_PLACEMENT): "fragments" (the
# default, every fragment of A) or "accumulators" (once, before D is stored, where β = 0 and
# without split-K). Set in every process that includes this file (the tuner and its workers).
const ALPHA_PLACEMENT = Symbol(get(ENV, "GK_ALPHA", "fragments"))
ALPHA_PLACEMENT in (:fragments, :accumulators) || error("GK_ALPHA must be fragments or accumulators, not $ALPHA_PLACEMENT")
isdefined(GemmKernels.Tensors, :ALPHA_PLACEMENT) && (GemmKernels.Tensors.ALPHA_PLACEMENT[] = ALPHA_PLACEMENT)

# The order in which configurations are tried (GK_STRATEGY): "random" (the default: a random
# permutation of the whole space), or "model" (first the configurations a cost model rates
# best, with every 10th one taken from the random order, then the rest in random order; see
# tuning/MODEL-ORDER.md).
const STRATEGY = get(ENV, "GK_STRATEGY", "random")
STRATEGY in ("random", "model") || error("GK_STRATEGY must be random or model, not $STRATEGY")

# The cost model's calibration for this GPU (21 December 2026): with GK_MODEL_FACTORS unset, the
# tuner's file for this GPU if it has one, model-factors/<the GPU's name>.txt (the A100-SXM4-80GB's
# and the H100 NVL's, fitted on a uniform random sample of the design TCs; MODEL-ORDER.md,
# "Calibration per GPU"), with the throughputs they were fitted with (unless GK_MODEL_THROUGHPUTS
# is set). GK_MODEL_FACTORS set but empty: revision 2's factors and an Ada SM's throughputs, on
# any GPU. (The name from the device without a context: the tuner's workers load this file too;
# GK_GPU_NAME where CUDA cannot tell.) The processes the tuner starts inherit the variable.
model_factors_file(gpu) = joinpath(@__DIR__, "model-factors", replace(gpu, r"[^A-Za-z0-9.]+" => "-") * ".txt")
if !haskey(ENV, "GK_MODEL_FACTORS")
    let gpu = haskey(ENV, "GK_GPU_NAME") ? ENV["GK_GPU_NAME"] : (try CUDA.name(CUDA.CuDevice(0)) catch; "" end)
        f = isempty(gpu) ? "" : model_factors_file(gpu)
        isfile(f) && (ENV["GK_MODEL_FACTORS"] = f)
    end
end
include(joinpath(@__DIR__, "model-order.jl"))

config_iterator(problem) = STRATEGY == "model" ? ModelOrderIterator(problem, random_config_iterator(problem)) :
                                                 random_config_iterator(problem)

const SWIZZLES = ["horizontal-1", "horizontal-2", "horizontal-4", "horizontal-8", "horizontal-16",
                  "vertical-1", "vertical-2", "vertical-4", "vertical-8", "vertical-16"]

# the GPU, as the cost model sees it (queried once, before tune.jl gives up the GPU)
# GK_MODEL_THROUGHPUTS=tensor,shared,global (20 December 2026): the three throughputs per SM and
# cycle (FP16 multiply-adds with FP32 accumulation, bytes from shared memory, bytes from the L2) of
# this GPU, as tuning/gpu-throughputs.jl measures them, instead of an Ada SM's (256, 128, 14), with
# which the model rates nearly every configuration as limited by computation on an A100 or H100
# (their SMs do about 1,024 multiply-adds per cycle). Unset: an Ada SM's, as before.
# With per-GPU factors (GK_MODEL_FACTORS, see above), the throughputs they were fitted with, if
# their file gives them, unless GK_MODEL_THROUGHPUTS is set.
const MODEL_THROUGHPUTS = let s = get(ENV, "GK_MODEL_THROUGHPUTS", "")
    isempty(s) && ModelOrder.MODEL_FACTORS.throughputs !== nothing && (s = ModelOrder.MODEL_FACTORS.throughputs)
    isempty(s) ? nothing : begin
        v = parse.(Float64, split(s, ','))
        (length(v) == 3 && all(>(0), v)) || error("GK_MODEL_THROUGHPUTS: three positive numbers (tensor,shared,global), not $s")
        (; tensor_macs = v[1], shared_bytes = v[2], global_bytes = v[3])
    end
end
const MODEL_GPU = Ref{Any}(nothing)
function model_gpu()
    MODEL_GPU[] === nothing || return MODEL_GPU[]
    dev = device()
    attr(a) = CUDA.attribute(dev, a)
    gpu = ModelOrder.GPUInfo(; sms = attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
                         smem_per_sm = attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR),
                         smem_per_block = attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
                         regs_per_sm = attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR),
                         max_threads_per_sm = attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR),
                         max_blocks_per_sm = attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR),
                         async = TUNE_ASYNC, max_tuple_splat = FRAGMENT_LIMIT,
                         # DRAM bytes per SM cycle: 2 transfers per memory clock (the attribute
                         # gives 10501 MHz for the RTX 4070's 504 GB/s), at the highest SM clock
                         dram_bytes = 2 * attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE) *
                                      attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH) / 8 /
                                      attr(GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_CLOCK_RATE),
                         (MODEL_THROUGHPUTS === nothing ? (;) : MODEL_THROUGHPUTS)...)
    MODEL_GPU[] = gpu
end

# The model's order, with every RANDOM_EVERY-th configuration from the random order. Its
# length is that of the whole space (as tune.jl reports coverage); configurations it yields
# twice are skipped by tune.jl.
# Revision 3 (see MODEL-ORDER.md): every 3rd configuration comes from the random order, and
# those random configurations are drawn first from the ones the model estimates within
# MODEL_FILTER (GK_MODEL_FILTER, default 3) times its best estimate; only when the random order
# has no more of those does it continue with the rest of the space (in a new random order).
# (GK_RANDOM_EVERY; default 10 since 6 December 2026, 3 before: in p12, configurations from the
# random order were within 5% of their TC's best at 0.1-0.8% of the measurements, against
# 1.2-3% for the model's order and 4-10% for refinement, throughout the 8 minutes of a TC)
const RANDOM_EVERY = parse(Int, get(ENV, "GK_RANDOM_EVERY", "10"))
# where the iterator's last configuration came from (the results' source column): model,
# random, refine, or seed (GK_SEED_CONFIGS); tune.jl's own warm start (GK_WARM_START) is "warm"
const CONFIG_SOURCE = Ref("random")
const MODEL_FILTER = ModelOrder.REVISION >= 3 ? parse(Float64, get(ENV, "GK_MODEL_FILTER", "3")) : Inf

struct ModelOrderIterator{R}
    problem::Any
    random::R
end

Base.length(it::ModelOrderIterator) = length(it.random)

# The model's order of a problem's configurations, computed once (tune.jl does so before the
# problem's sweep starts, so that the workers starting up do not slow it down; it reports the
# time, which compare-orders.jl adds to the model's runs)
const MODEL_ORDERS = Dict{String, Any}()
# The operands a problem's PERMUTE values permute, with their permutation into GEMM order:
# (operand name, the tensor in `data` (A, B, ...), permutation)
function permuted_operands(problem, data)
    D, A, B = problem.modes
    targetA, targetB = GemmKernels.Tensors.gemm_order(A, B, D)
    permutes = permute_values(problem)
    [(op, x, [findfirst(==(m), modes) for m in target])
     for (op, x, modes, target) in (("A", data[1], A, targetA), ("B", data[2], B, targetB))
     if any(v -> occursin(op, v), permutes)]
end

# Choose the fastest variant of the permutation kernel for each operand a problem's PERMUTE
# values permute (Tensors.choose_permute_variant!; kept for the rest of this process's runs,
# see Tensors.PERMUTE_VARIANT), on `data` (A, B, ...), and log every variant's time. The
# measurement worker does this before it times a problem's permutations; tune.jl's phase 3
# (and profile-best.jl) in their own process, which measured permuted configurations with the
# default variant before (3 December 2026: TC14's best on the RTX 2080 Ti, 928 μs in the sweep
# with the two-element kernel, came out at 1015 μs in phase 3).
# Since the variants are kept per size (4 December 2026), this chooses for the unpadded
# operands (the size the configurations with EDGE = partial or partialk permute, logged; `data`
# is padded to the largest padding, which no configuration permutes), and the configurations
# padded otherwise get theirs chosen when they first permute (PERMUTE_CHOOSE, turned on below),
# in their warm-up run.
function choose_permutations!(problem, data)
    isdefined(GemmKernels.Tensors, :choose_permute_variant!) || return
    D, A, B = problem.modes
    for (op, x, perm) in permuted_operands(problem, data)
        ext = Tuple(problem.extents[op == "A" ? A : B])
        isdefined(GemmKernels.Tensors, :PERMUTE_CHOOSE) && (x = Configs.padded_view(x, ext))
        dst = CuArray{eltype(x)}(undef, ntuple(i -> size(x, perm[i]), ndims(x)))
        try
            timed = GemmKernels.Tensors.choose_permute_variant!(dst, x, perm)
            @info "Permuting $op of $(problem.name) ($(join(size(x), "×"))): " * join(["$(v.qmerge ? "merged" : "unmerged") $(v.shape)$(v.pairs ? " pairs" : ""): $(round(1e6 * t; digits = 1)) μs" for (v, t) in timed], ", ")
        finally
            CUDA.unsafe_free!(dst)
        end
    end
end

# mode fusion in the GETT layouts (GK_FUSE_MODES=1; see GETTLayout.FUSE_MODES), in every
# process that prepares configurations
get(ENV, "GK_FUSE_MODES", "0") == "1" && isdefined(GemmKernels.Tensors.GETTLayout, :FUSE_MODES) &&
    (GemmKernels.Tensors.GETTLayout.FUSE_MODES[] = true)

# the sliced kernels' copies of C and D (GK_SLICE_COPIES=block|slice|interleaved; see Kernel.SLICE_COPIES):
# over the whole block tile (the default) or over the slice only
haskey(ENV, "GK_SLICE_COPIES") && isdefined(GemmKernels.Kernel, :SLICE_COPIES) &&
    (GemmKernels.Kernel.SLICE_COPIES[] = Symbol(ENV["GK_SLICE_COPIES"]))

# the tuner's processes choose the permutation kernel's variant for every size they permute
# (see choose_permutations!)
isdefined(GemmKernels.Tensors, :PERMUTE_CHOOSE) && (GemmKernels.Tensors.PERMUTE_CHOOSE[] = true)

# The time of permuting A and B into GEMM order (Tensors.permute_tensor!, as ALGO_TGETT does),
# on the measurement worker's data for the problem (allocated by prepare_problem, padded to the
# largest padding), for the cost model (ModelOrder.MEASURED_PERMUTE): operand => (μs, elements,
# SM clock in MHz). Only the operands some PERMUTE value permutes, each with the fastest
# variant of the permutation kernel (choose_permutations!).
function measure_permutations(problem)
    out = Dict{String, NTuple{3, Float64}}()
    state = prepared_state[]
    (state === nothing || !hasproperty(state, :data)) && return out
    choose_permutations!(problem, state.data)
    for (op, x, perm) in permuted_operands(problem, state.data)
        dst = CuArray{eltype(x)}(undef, ntuple(i -> size(x, perm[i]), ndims(x)))
        try
            GemmKernels.Tensors.permute_tensor!(dst, x, perm)
            synchronize()
            t = minimum(CUDA.@elapsed(GemmKernels.Tensors.permute_tensor!(dst, x, perm)) for _ in 1:5)
            mhz = sm_clock()
            isfinite(mhz) || (mhz = attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_CLOCK_RATE) / 1000)
            out[op] = (1e6 * t, Float64(length(x)), mhz)
        finally
            CUDA.unsafe_free!(dst)
        end
    end
    return out
end

function model_order(problem)
    # only the current problem's order is kept (10 December 2026): kept for every problem, the
    # orders (up to 200,000 configurations each, about 100 MB) made up most of the tuner's own
    # memory late in a sweep (p50: 7.4 GB on hydor, 11.4 GB on ripper after about 35 TCs),
    # which left fewer compilation workers within GK_MEMORY_LIMIT
    filter!(kv -> first(kv) == problem.name, MODEL_ORDERS)
    get!(MODEL_ORDERS, problem.name) do
        gpu = model_gpu()
        t = @elapsed candidates = ModelOrder.ordered_candidates(
            problem.name, [problem.extents...];
            kernels = KERNEL_STRINGS, split_k_values = split_k_values(problem),
            indexing_values = INDEXING_VALUES, edge_values = EDGE_VALUES,
            permute_values = permute_values(problem), swizzles = SWIZZLES, op_shapes = OP_SHAPES,
            gpu, valid = c -> precheck_config(c; max_shmem = gpu.smem_per_block) === nothing)
        @info "Cost model: $(length(candidates)) configurations of $(problem.name) in order, in $(round(t; digits = 1)) s"
        # the tuner adds configurations to its table by position
        REGISTER_LIMITS && (candidates = [merge(c, NO_LIMIT) for c in candidates])
        isempty(candidates) || keys(first(candidates)) == Tuple(Symbol.(names(create_configs()))) ||
            error("the cost model's configurations have fields $(keys(first(candidates))), not the tuner's columns $(names(create_configs()))")
        (candidates, t)
    end
end

# Refinement (GK_REFINE=1): whenever a configuration becomes a problem's best (tune.jl calls
# refine! then), its neighbours come next, before the model's order continues: the same
# configuration with every other arrangement of its warps and with the other operator shapes.
# The cost model rates the warp arrangements of a block alike, so in a 5-minute sweep the tuner
# tried none of the 4-warp ones of TC12's best block on the RTX 4070 (the first came at position
# 74,881 of the model's 200,000), whereas p5's best with 4 × 1 warps instead of 2 × 8 was 7%
# faster (p9, 3 December 2026). In p10's sweeps (8 TCs, 5 minutes each), a neighbour of the
# previous best was the last improvement for 3 TCs on the RTX 2080 Ti and 5 on the RTX 4070.
# Only neighbours the cost model considers valid are queued (it rejects, e.g., 256 × 64 blocks
# with 1 × 1 warps, too many accumulator fragments per warp, which the pre-check lets through:
# 30 of p10's 38 compilation errors on the RTX 2080 Ti were configurations the model rejects,
# 36 of 40 on the RTX 4070), at most 1024 threads, and each once per problem; the tuner skips
# configurations it has seen.
const REFINE = get(ENV, "GK_REFINE", "0") == "1"
const REFINE_QUEUE = Dict{String, Vector{Any}}()
const REFINE_SEEN = Dict{String, Set{UInt}}()
# Block sizes that are not powers of two (23 December 2026): the search space has none, but with
# GK_REFINE_BLOCKS_MN and GK_REFINE_BLOCKS_K (lists, e.g. 96,192 and 48; default none), refinement
# also tries these values for a new best's BLOCK_M, BLOCK_N and BLOCK_K where they are within a
# factor of two of its own, and 3 and 6 warps, which divide such blocks.
block_list(name) = parse.(Int, filter(!isempty, strip.(split(get(ENV, name, ""), ','))))
const REFINE_BLOCKS = (BLOCK_M = block_list("GK_REFINE_BLOCKS_MN"), BLOCK_N = block_list("GK_REFINE_BLOCKS_MN"),
                       BLOCK_K = block_list("GK_REFINE_BLOCKS_K"))
const NEIGHBOUR_WARPS = let w = all(isempty, REFINE_BLOCKS) ? 2 .^ (0:3) : [1, 2, 3, 4, 6, 8]
    [(wm, wn) for wm in w for wn in w]
end
const NEIGHBOUR_OPS = OP_SHAPES
# Since 6 December 2026 refinement also varies one of the block sizes (halved or doubled), the
# kernel, the CTA swizzle, split-K, the indexing, the edge handling and the permutation, besides
# the warps and the operator shape; of those neighbours, the GK_REFINE_MAX (default 40) the
# model estimates best are queued per new best (in p12, refinement found the best configuration
# of 30 of the 48 TCs on the RTX 2080 Ti, and 29 on the RTX 4070). GK_REFINE_WIDE=0: only the
# warps and the operator shape, all of them, as before.
const REFINE_WIDE = get(ENV, "GK_REFINE_WIDE", "1") == "1"
const REFINE_MAX = parse(Int, get(ENV, "GK_REFINE_MAX", "40"))
# Since 24 December 2026 refinement also varies how the operands and the result are ordered: for
# each PERMUTE value, the GK_REFINE_LAYOUTS (default 2; 0: none, as before) orderings the model
# estimates best with the new best's other parameters. Before, a neighbour with another PERMUTE
# value kept the ordering that suited the operand as it was, and nothing changed it afterwards:
# in p247 on the RTX 6000 Ada, TC32 and TC38 ended 10% and 9% slower than in p165, with an
# ordering the model itself ranks well below that of p165's best.
const REFINE_LAYOUTS = parse(Int, get(ENV, "GK_REFINE_LAYOUTS", "2"))
# the `count` best orderings of a configuration by the model's estimate that pass the pre-check
# (of equal estimates, those with the fewest differences first)
function best_layouts(base, p, gpu, count)
    scored = Tuple{Float64, Int, typeof(base)}[]
    for pm in ModelOrder.permutations_of(p.Mmodes), pn in ModelOrder.permutations_of(p.Nmodes),
        pk in ModelOrder.permutations_of(p.Kmodes), a in (true, false), b in (true, false), d in (true, false)
        c = merge(base, (; is_A_col_major = a, is_B_col_major = b, is_D_col_major = d,
                           PERM_M = pm, PERM_N = pn, PERM_K = pk))
        score = ModelOrder.score(c; gpu, problem = p)
        isfinite(score) || continue
        push!(scored, (score, Base.count(k -> c[k] != base[k], keys(c)), c))
    end
    sort!(scored; by = x -> (x[1], x[2]))
    best = typeof(base)[]
    for (_, _, c) in scored
        length(best) == count && break
        precheck_config(c; max_shmem = gpu.smem_per_block) === nothing && push!(best, c)
    end
    return best
end
# More stages (24 December 2026): the search space has async kernels of 2-4 stages; with
# GK_REFINE_STAGES (a list, e.g. 5,6; default none) refinement also tries these numbers of
# stages when the new best is an async kernel (on the A100, 6 stages made TC14 13% faster; the kernels
# take up to 8).
const REFINE_STAGES = parse.(Int, filter(!isempty, strip.(split(get(ENV, "GK_REFINE_STAGES", ""), ','))))
all(n -> 2 <= n <= 8, REFINE_STAGES) || error("GK_REFINE_STAGES: numbers from 2 to 8")
function with_stages(kernel_str, n)
    m = match(r"^(pipelined_async_(?:db_)?)\d+(.*)$", kernel_str)
    return m === nothing ? nothing : string(m[1], n, m[2])
end
# Split-K that fills the GPU (24 December 2026): the search space has 1, 2, 4, 8 and 16 parts. With
# GK_REFINE_SPLITS=1 (default 0), refinement also tries, where split-K applies, as many parts as
# fill one and two waves of the SMs with the new best's block shape, that shape and those next to it
# included, and one part more or fewer (cuTENSOR's plan of TC19 on the H100: 3 parts of 41 tiles for
# 132 SMs, 43% faster than our best with 4).
const REFINE_SPLITS = get(ENV, "GK_REFINE_SPLITS", "0") == "1"
const MAX_PARTS = 32
function wave_splits(problem, c, sms)
    split_k_values(problem) == [1] && return Int[]
    D, A, B = problem.modes
    extent(modes) = prod(problem.extents[m] for m in modes; init = 1)
    tiles = cld(extent(intersect(D, A)), c.BLOCK_M) * cld(extent(intersect(D, B)), c.BLOCK_N)
    fills = [waves * sms ÷ tiles for waves in (1, 2)]
    return sort!(unique!(filter(s -> 2 <= s <= MAX_PARTS, [fills; c.SPLIT_K - 1; c.SPLIT_K + 1])))
end
const REFINE_SEED_HASHES = Dict{String, Set{UInt}}()
# of those, the seeds from related problems (GK_SEED_RELATED): source "related" instead of "seed"
const RELATED_SEED_HASHES = Dict{String, Set{UInt}}()
seed_source(name, c) = hash(c) in get(RELATED_SEED_HASHES, name, ()) ? "related" :
                       hash(c) in get(REFINE_SEED_HASHES, name, ()) ? "seed" :
                       hash(c) in get(LIMITED_HASHES, name, ()) ? "registers" : "refine"
function refine!(problem, row)
    REFINE || return 0
    keys = Tuple(Symbol.(names(create_configs())))
    base = NamedTuple{keys}(Tuple(k in (:extents, :PERM_M, :PERM_N, :PERM_K) ? collect(Int, row[k]) : row[k]
                                  for k in keys))
    queue = get!(Vector{Any}, REFINE_QUEUE, problem.name)
    seen = get!(Set{UInt}, REFINE_SEEN, problem.name)
    push!(seen, hash(base))
    # (its neighbours use other numbers of registers: each gets a limit of its own if it needs one)
    base = merge(base, NO_LIMIT)
    p = ModelOrder.Problem(problem.name, collect(problem.extents))
    gpu = model_gpu()
    n = length(queue)
    candidates = Tuple{Float64, Any}[]
    function add(c)
        32 * c.WARPS_M * c.WARPS_N <= 1024 || return
        h = hash(c)
        h in seen && return
        push!(seen, h)
        score = ModelOrder.score(c; gpu, problem = p)
        isfinite(score) && push!(candidates, (score, c))
    end
    for (wm, wn) in NEIGHBOUR_WARPS
        add(merge(base, (; WARPS_M = wm, WARPS_N = wn)))
    end
    for (om, on, ok) in NEIGHBOUR_OPS
        add(merge(base, (; OP_M = om, OP_N = on, OP_K = ok)))
    end
    if REFINE_WIDE
        for f in (2, 1 // 2)
            8 <= base.BLOCK_M * f <= 512 && add(merge(base, (; BLOCK_M = Int(base.BLOCK_M * f))))
            8 <= base.BLOCK_N * f <= 512 && add(merge(base, (; BLOCK_N = Int(base.BLOCK_N * f))))
            8 <= base.BLOCK_K * f <= 128 && add(merge(base, (; BLOCK_K = Int(base.BLOCK_K * f))))
        end
        # (GK_REFINE_BLOCKS)
        for (dim, values) in pairs(REFINE_BLOCKS), v in values
            (own = getproperty(base, dim); v != own && own ÷ 2 <= v <= 2 * own) && add(merge(base, NamedTuple{(dim,)}((v,))))
        end
        foreach(k -> add(merge(base, (; kernel_str = k))), KERNEL_STRINGS)
        for n in REFINE_STAGES
            k = with_stages(base.kernel_str, n)
            k === nothing || add(merge(base, (; kernel_str = k)))
        end
        REFINE_SPLITS && for bm in unique((base.BLOCK_M, 2 * base.BLOCK_M, base.BLOCK_M ÷ 2)), bn in unique((base.BLOCK_N, 2 * base.BLOCK_N, base.BLOCK_N ÷ 2))
            32 <= bm <= 256 && 32 <= bn <= 256 || continue
            (bm, bn) == (base.BLOCK_M, base.BLOCK_N) || bm == base.BLOCK_M || bn == base.BLOCK_N || continue
            c = merge(base, (; BLOCK_M = bm, BLOCK_N = bn))
            foreach(v -> add(merge(c, (; SPLIT_K = v))), wave_splits(problem, c, gpu.sms))
        end
        foreach(s -> add(merge(base, (; cta_swizzle_str = s))), SWIZZLES)
        foreach(v -> add(merge(base, (; SPLIT_K = v))), split_k_values(problem))
        foreach(v -> add(merge(base, (; INDEXING = v))), INDEXING_VALUES)
        foreach(v -> add(merge(base, (; EDGE = v))), EDGE_VALUES)
        foreach(v -> add(merge(base, (; PERMUTE = v))), permute_values(problem))
        REFINE_LAYOUTS > 0 && for v in permute_values(problem)
            foreach(add, best_layouts(merge(base, (; PERMUTE = v)), p, gpu, REFINE_LAYOUTS))
        end
        # the ones the model estimates best (as the model's order does)
        sort!(candidates; by = first)
        length(candidates) > REFINE_MAX && resize!(candidates, REFINE_MAX)
    end
    foreach(c -> push!(queue, c[2]), candidates)
    return length(queue) - n
end

# how many thread blocks of a kernel fit on an SM, and what decides it
function blocks_per_sm(threads, registers, shared_bytes, gpu)
    by_registers = gpu.regs_per_sm ÷ (threads * 8 * cld(registers, 8))
    by_others = min(gpu.max_threads_per_sm ÷ threads, gpu.max_blocks_per_sm, gpu.smem_per_sm ÷ max(shared_bytes, 1))
    return max(1, min(by_registers, by_others)), by_registers < by_others
end
# the register limit with which one more block of the kernel would fit on an SM, or nothing if its
# registers are not what decides, or are too many for it
function next_register_limit(threads, registers, shared_bytes, gpu)
    blocks, by_registers = blocks_per_sm(threads, registers, shared_bytes, gpu)
    by_registers || return nothing
    limit = min(255, gpu.regs_per_sm ÷ (threads * (blocks + 1)) ÷ 8 * 8)
    REGISTER_LIMIT_SHARE * registers <= limit < registers || return nothing
    return limit, blocks / (blocks + 1)
end
const LIMITED_HASHES = Dict{String, Set{UInt}}()   # (for the source column)
# after a measurement (its time, the best one so far): queue the configuration with a register limit
# where that can make it the best; returns the limit, or nothing
function limit_registers!(problem, row, registers, shared_bytes, total_blocks, time, best_time)
    REGISTER_LIMITS && isempty(row.MAXREGS) && isfinite(time) || return nothing
    gpu = model_gpu()
    threads = 32 * row.WARPS_M * row.WARPS_N
    found = next_register_limit(threads, registers, shared_bytes, gpu)
    found === nothing && return nothing
    # (all of the kernel's blocks run at the same time already)
    total_blocks > gpu.sms * first(blocks_per_sm(threads, registers, shared_bytes, gpu)) || return nothing
    limit, gain = found
    time * gain < best_time || return nothing
    keys = Tuple(Symbol.(names(create_configs())))
    c = NamedTuple{keys}(Tuple(k in (:extents, :PERM_M, :PERM_N, :PERM_K) ? collect(Int, row[k]) :
                               k === :MAXREGS ? string(limit) : row[k] for k in keys))
    h = hash(c)
    seen = get!(Set{UInt}, REFINE_SEEN, problem.name)
    h in seen && return nothing
    push!(seen, h)
    push!(get!(Set{UInt}, LIMITED_HASHES, problem.name), h)
    pushfirst!(get!(Vector{Any}, REFINE_QUEUE, problem.name), c)
    return limit
end

# A warm start (GK_SEED_CONFIGS, 4 December 2026): the GK_SEED_COUNT (default 5) fastest
# configurations of each TC in earlier sweeps' configs.arrow files (comma-separated paths) are
# measured first, before the model's order. In p10's 5-minute sweeps, three TCs came out 3-6
# points worse than p5's sweep of the same TCs only because the search did not reach
# configurations p5 had found (TC20 on the RTX 2080 Ti, TC30 and TC9 on the RTX 4070). Only
# with GK_STRATEGY=model; a file whose columns do not match today's configurations is skipped.
const SEED_FILES = filter(!isempty, strip.(split(get(ENV, "GK_SEED_CONFIGS", ""), ",")))
const SEED_COUNT = parse(Int, get(ENV, "GK_SEED_COUNT", "5"))
const SEED_TABLES = Dict{String, Any}()
function seed_configs(problem)
    isempty(SEED_FILES) && return Any[]
    keys = Tuple(Symbol.(names(create_configs())))
    seeds = Any[]
    for file in SEED_FILES
        df = get!(SEED_TABLES, file) do
            try
                DataFrame(Main.Arrow.Table(file))
            catch err
                @warn "GK_SEED_CONFIGS: cannot read $file" exception = err
                nothing
            end
        end
        df === nothing && continue
        missing_columns = [k for k in keys if !(String(k) in names(df))]
        if !isempty(missing_columns)
            @warn "GK_SEED_CONFIGS: $file lacks the columns $(join(missing_columns, ", ")): skipped"
            continue
        end
        rows = df[(df.name .== problem.name) .& (df.status .== "success") .& isfinite.(df.time), :]
        sort!(rows, :time)
        for row in eachrow(first(rows, SEED_COUNT))
            push!(seeds, NamedTuple{keys}(Tuple(k in (:extents, :PERM_M, :PERM_N, :PERM_K) ? collect(Int, row[k]) : row[k]
                                                for k in keys)))
        end
    end
    related = filter(!in(seeds), related_seed_configs(problem, keys))
    RELATED_SEED_HASHES[problem.name] = Set(hash.(related))
    append!(seeds, related)
    return unique(seeds)
end

# Seeds from related problems (GK_SEED_RELATED=1, with GK_SEED_CONFIGS; 9 December 2026): the
# GK_SEED_RELATED_COUNT (default 2) fastest configurations of distinct shapes of every other
# problem in the seed files with the same extents per GEMM dimension (the same extents of the
# M, N and K modes, in any order), each with this problem's own layouts: per PERMUTE value, the
# layout of this problem's fastest configuration with it in the seed files, or else the model's
# best valid layout. At most GK_SEED_RELATED_MAX (default 12) of them, measured on the problem's
# clock after its own seeds: shapes seen with another related problem count once, and they come
# in the order of their time in the related problem, each shape's layouts in the order of this
# problem's fastest time with them (the model's layouts last). Same-sized TCCG contractions differ only in their layouts, and the 8-minute
# sweeps of p33 had not tried their siblings' best shapes: those transferred (p39) were 3-8%
# faster for TC23, 26, 27 and 30 on the RTX 4070 and TC25-28 on the RTX 2080 Ti.
const SEED_RELATED = get(ENV, "GK_SEED_RELATED", "0") == "1"
const SEED_RELATED_COUNT = parse(Int, get(ENV, "GK_SEED_RELATED_COUNT", "2"))
const SEED_RELATED_MAX = parse(Int, get(ENV, "GK_SEED_RELATED_MAX", "12"))
const SHAPE_KEYS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K,
                    :kernel_str, :SPLIT_K, :INDEXING, :EDGE, :cta_swizzle_str, keys(NO_LIMIT)...)
const LAYOUT_KEYS = (:PERMUTE, :is_A_col_major, :is_B_col_major, :is_D_col_major, :PERM_M, :PERM_N, :PERM_K)

# the extents of a problem's M, N and K modes, each sorted
function size_signature(name, extents)
    p = ModelOrder.Problem(name, collect(Int, extents))
    Tuple(sort(p.extents[m]) for m in (p.Mmodes, p.Nmodes, p.Kmodes))
end

# this problem's layouts per PERMUTE value: from its own fastest configurations in the seed
# rows, else the model's best layout that passes the pre-check with `shape`
function problem_layouts(problem, own_rows, shape)
    layouts = Dict{String, Any}()   # PERMUTE => (layout, this problem's time with it, or Inf)
    for row in eachrow(sort(own_rows, :time))
        haskey(layouts, row.PERMUTE) && continue
        layouts[row.PERMUTE] = (NamedTuple{LAYOUT_KEYS}(Tuple(k in (:PERM_M, :PERM_N, :PERM_K) ? collect(Int, row[k]) : row[k]
                                                            for k in LAYOUT_KEYS)), row.time)
    end
    p = ModelOrder.Problem(problem.name, collect(Int, problem.extents))
    gpu = model_gpu()
    for permute in permute_values(problem)
        haskey(layouts, permute) && continue
        best = nothing; best_score = Inf
        for pm in ModelOrder.permutations_of(p.Mmodes), pn in ModelOrder.permutations_of(p.Nmodes),
            pk in ModelOrder.permutations_of(p.Kmodes), a in (true, false), b in (true, false), d in (true, false)
            lay = (; PERMUTE = permute, is_A_col_major = a, is_B_col_major = b, is_D_col_major = d,
                     PERM_M = pm, PERM_N = pn, PERM_K = pk)
            c = merge((; name = problem.name, extents = collect(Int, problem.extents)), shape, lay)
            precheck_config(c; max_shmem = gpu.smem_per_block) == "config_error_during_prepare" && continue
            sc = ModelOrder.score(c; gpu, problem = p)
            sc < best_score && ((best, best_score) = (lay, sc))
        end
        best === nothing || (layouts[permute] = (best, Inf))
    end
    return layouts
end

function related_seed_configs(problem, keys)
    (SEED_RELATED && !isempty(SEED_FILES)) || return Any[]
    signature = size_signature(problem.name, problem.extents)
    candidates = Any[]   # (time in the related problem, this problem's time with the layout, config)
    for file in SEED_FILES
        df = get(SEED_TABLES, file, nothing)
        df === nothing && continue
        ok = (df.status .== "success") .& isfinite.(df.time)
        own = df[ok .& (df.name .== problem.name), :]
        others = unique(df[ok .& (df.name .!= problem.name), [:name, :extents]], :name)
        for donor in eachrow(others)
            size_signature(donor.name, donor.extents) == signature || continue
            rows = sort(df[ok .& (df.name .== donor.name), :], :time)
            picked, seen = Any[], Set()
            for row in eachrow(rows)
                shape = NamedTuple{SHAPE_KEYS}(Tuple(row[k] for k in SHAPE_KEYS))
                key = Base.structdiff(shape, NamedTuple{(:cta_swizzle_str, :MAXREGS)})
                key in seen && continue
                push!(seen, key); push!(picked, (shape, row.time))
                length(picked) == SEED_RELATED_COUNT && break
            end
            for (shape, t) in picked, (lay, own_time) in values(problem_layouts(problem, own, shape))
                c = merge((; name = problem.name, extents = collect(Int, problem.extents)), shape, lay)
                push!(candidates, (t, own_time, NamedTuple{keys}(Tuple(c[k] for k in keys))))
            end
        end
    end
    # shapes of several related problems once (the fastest), then capped
    sort!(candidates; by = c -> (c[1], c[2]))
    seeds, seen = Any[], Set{UInt}()
    for (_, _, c) in candidates
        h = hash(c)
        h in seen && continue
        push!(seen, h); push!(seeds, c)
        length(seeds) == SEED_RELATED_MAX && break
    end
    isempty(seeds) || @info "Seeds for $(problem.name) from related problems: $(length(seeds)) (of $(length(candidates)) candidates)"
    return seeds
end

function Base.iterate(it::ModelOrderIterator, state = nothing)
    # refinement first (see refine!); the model's order keeps its place
    if state !== nothing
        queue = get(REFINE_QUEUE, it.problem.name, nothing)
        if queue !== nothing && !isempty(queue)
            c = popfirst!(queue)
            CONFIG_SOURCE[] = seed_source(it.problem.name, c)
            return c, state
        end
    end
    if state === nothing
        # the warm start's configurations (GK_SEED_CONFIGS) go first, ahead of any refinement
        seeds = seed_configs(it.problem)
        if !isempty(seeds)
            queue = get!(Vector{Any}, REFINE_QUEUE, it.problem.name)
            seen = get!(Set{UInt}, REFINE_SEEN, it.problem.name)
            foreach(c -> push!(seen, hash(c)), seeds)
            REFINE_SEED_HASHES[it.problem.name] = Set(hash.(seeds))
            prepend!(queue, seeds)
            @info "Warm start for $(it.problem.name): $(length(seeds)) configurations of earlier sweeps first"
        end
        candidates, _ = model_order(it.problem)
        p = ModelOrder.Problem(it.problem.name, collect(it.problem.extents))
        # the best estimate (the first candidate's: the order starts with the lowest estimate)
        best = isempty(candidates) ? Inf : ModelOrder.score(first(candidates); gpu = model_gpu(), problem = p)
        # random phase 1: filtered by the model; phase 2: the rest, in a new random order
        state = (candidates, 1, 0, (1, it.random, nothing), (p, best))
        queue = get(REFINE_QUEUE, it.problem.name, nothing)
        if queue !== nothing && !isempty(queue)
            c = popfirst!(queue)
            CONFIG_SOURCE[] = seed_source(it.problem.name, c)
            return c, state
        end
    end
    candidates, i, n, (phase, random, rstate), (p, best) = state
    n += 1
    # every RANDOM_EVERY-th, and after the model's list, from the random order
    if n % RANDOM_EVERY == 0 || i > length(candidates)
        while true
            r = rstate === nothing ? iterate(random) : iterate(random, rstate)
            if r === nothing
                phase == 1 && isfinite(MODEL_FILTER) || return nothing
                phase, random, rstate = 2, random_config_iterator(it.problem), nothing
                continue
            end
            rstate = r[2]
            if phase == 1 && isfinite(MODEL_FILTER) &&
               !(ModelOrder.score(r[1]; gpu = model_gpu(), problem = p) <= MODEL_FILTER * best)
                continue
            end
            CONFIG_SOURCE[] = "random"
            return r[1], (candidates, i, n, (phase, random, rstate), (p, best))
        end
    end
    CONFIG_SOURCE[] = "model"
    return candidates[i], (candidates, i + 1, n, (phase, random, rstate), (p, best))
end

function random_config_iterator(problem)
    param_product = shuffle_product(
        2 .^ (3:9),
        2 .^ (3:9),
        2 .^ (3:7),
        2 .^ (0:3),
        2 .^ (0:3),
        collect(OP_SHAPES),
        KERNEL_STRINGS,
        split_k_values(problem),
        INDEXING_VALUES,
        EDGE_VALUES,
        permute_values(problem),

        [false, true],
        [false, true],
        [false, true],
        permutations(intersect(problem.modes[1], problem.modes[2])),
        permutations(intersect(problem.modes[1], problem.modes[3])),
        permutations(intersect(problem.modes[2], problem.modes[3])),

        SWIZZLES
    )

    return ((;
        problem.name,
        extents = [problem.extents...],

        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        WARPS_M,
        WARPS_N,
        OP_M, OP_N, OP_K,
        kernel_str,
        SPLIT_K,
        INDEXING,
        EDGE,
        PERMUTE,

        is_A_col_major,
        is_B_col_major,
        is_D_col_major,
        PERM_M,
        PERM_N,
        PERM_K,

        cta_swizzle_str,
        NO_LIMIT...
    ) for (
        BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
        (OP_M, OP_N, OP_K), kernel_str, SPLIT_K, INDEXING, EDGE, PERMUTE, is_A_col_major,
        is_B_col_major, is_D_col_major, PERM_M, PERM_N,
        PERM_K, cta_swizzle_str
    ) in param_product)
end

# Julia's type inference only handles tuples of up to `max_tuple_splat` elements (32 by default)
# precisely; beyond that, updating the tuple of accumulator fragments allocates, which a kernel
# can't (an `InvalidIRError`). The paper's results used a GPUCompiler patched to raise the limit
# (`max_tuple_splat = typemax(Int)` in its `inference_params`), so read the active value rather
# than assume the default.
const MAX_TUPLE_SPLAT = try
    GPUCompiler = GemmKernels.CUDA_INTERNALS.GPUCompiler
    job = GPUCompiler.CompilerJob(
        GPUCompiler.methodinstance(typeof(identity), Tuple{Int}),
        GemmKernels.kernel_compiler_config(v"8.0"))
    GPUCompiler.inference_params(job).max_tuple_splat
catch err
    @warn "Could not read GPUCompiler's max_tuple_splat; assuming Julia's default of 32" exception = err
    32
end
# The limit the pre-check and the cost model apply: at most 32 fragments per warp. Whatever
# max_tuple_splat says (the patched GPUCompiler on the RTX 2080 Ti and RTX 4070: typemax(Int)),
# no configuration with more has ever run: of about 860,000 rows with more in the configs.arrow
# of the sweeps since June 2025, about 38,000 failed to compile and the rest were configuration
# errors; in p10's sweeps (3 December 2026), all 66 such configurations, mostly neighbours that
# refinement queued, failed to compile (InvalidIRError: a call to gpu_gc_pool_alloc). Base's
# tuple functions switch to generic, allocating code beyond 32 elements.
const FRAGMENT_LIMIT = min(MAX_TUPLE_SPLAT, 32)

# Reject configurations that GemmKernels is certain to reject, without sending them to a
# compilation worker, where each costs over a second (setting up types and a plan). Every rule
# implies an error that the worker would raise: the ConfigErrors of `get_config` (block shape,
# operator shape, elements per thread, warp tile) and of `plan_matmul` (pipelined stages,
# shared memory, with a lower bound of the kernels' `shmem_size`), for the parameters that
# `prepare(::TensorContraction)` passes. Configurations with more accumulator fragments per warp
# than MAX_TUPLE_SPLAT fail to compile (an `InvalidIRError`: updating the tuple of fragments
# allocates). A split-K configuration whose split equals that of a smaller number of parts in
# the search space is a "duplicate". Returns the status to record, or `nothing` to compile the
# configuration.
# Checked against the outcomes in four sweeps (November 2026 trial, February 2026,
# December 2025): no configuration that compiled would have been rejected.
# A configuration's problem (its modes parsed from the name) and padded extents, for
# precheck_config: the cost model calls it for every layout it keeps (millions of times per TC,
# on several threads), and parsing the name each time made the ranking on the RTX 4070, where
# the async kernels need the modes, 2.4 times slower in the tuner than on its own (3 December
# 2026). Cached per task, as the ranking's threads share nothing.
function precheck_problem(config)
    cache = get!(() -> Dict{Tuple{String, Vector{Int}}, ModelOrder.Problem}(), task_local_storage(),
                 :precheck_problems)::Dict{Tuple{String, Vector{Int}}, ModelOrder.Problem}
    key = (config.name, config.extents isa Vector{Int} ? config.extents : collect(Int, config.extents))
    get!(() -> ModelOrder.Problem(config.name, key[2]), cache, key)
end
function precheck_permuted(config, permute)
    permute == "none" && return precheck_problem(config)
    cache = get!(() -> Dict{Tuple{String, Vector{Int}, String}, ModelOrder.Problem}(), task_local_storage(),
                 :precheck_permuted)::Dict{Tuple{String, Vector{Int}, String}, ModelOrder.Problem}
    p = precheck_problem(config)
    get!(() -> ModelOrder.permuted_problem(p, permute), cache, (p.name, p.extents, permute))
end
function precheck_padded(config, multiples)
    cache = get!(() -> Dict{Tuple{String, Vector{Int}, Int, Int, Int}, Vector{Int}}(), task_local_storage(),
                 :precheck_padded)::Dict{Tuple{String, Vector{Int}, Int, Int, Int}, Vector{Int}}
    p = precheck_problem(config)
    # (Configs.pad_extents returns a tuple)
    get!(() -> collect(Int, Configs.pad_extents(p.extents, p.modes, multiples)), cache,
         (p.name, p.extents, multiples.M, multiples.N, multiples.K))
end

function precheck_config(config; max_shmem)
    (; BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M, OP_N, OP_K, kernel_str) = config
    SPLIT_K = hasproperty(config, :SPLIT_K) ? config.SPLIT_K : 1
    INDEXING = hasproperty(config, :INDEXING) ? config.INDEXING : "default"
    EDGE = hasproperty(config, :EDGE) ? config.EDGE : "pad"
    PERMUTE = hasproperty(config, :PERMUTE) ? config.PERMUTE : "none"
    warps = WARPS_M * WARPS_N
    rejected = "config_error_during_prepare"

    # get_config: the block shape is too small
    (BLOCK_M * BLOCK_K < 128 || BLOCK_K * BLOCK_N < 128 || BLOCK_K < 8) && return rejected
    # get_config: mismatch between the block shape and the operator shape
    (BLOCK_M < 2 * OP_M || BLOCK_N < 2 * OP_N || BLOCK_K < OP_K) && return rejected
    # get_config: at least one element per thread for copying A, B and C
    (BLOCK_M * BLOCK_K < 32 * warps || BLOCK_K * BLOCK_N < 32 * warps ||
     BLOCK_M * BLOCK_N < 32 * warps) && return rejected
    # get_config: a block shape that is not a power of two must divide evenly over the warps, and
    # the warps must be able to share the copies of A, B and D evenly
    if !all(ispow2, (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N))
        (BLOCK_M % WARPS_M == 0 && BLOCK_N % WARPS_N == 0 && BLOCK_K % OP_K == 0) || return rejected
        col(k) = hasproperty(config, k) ? getproperty(config, k) : true
        all(((p, c),) -> GemmKernels.elements_per_thread(2, p, warps, c) > 0,
            (((M = BLOCK_M, K = BLOCK_K), col(:is_A_col_major)), ((K = BLOCK_K, N = BLOCK_N), col(:is_B_col_major)),
             ((M = BLOCK_M, N = BLOCK_N), col(:is_D_col_major)))) || return rejected
    end
    # get_config: the warp tile (BLOCK ÷ WARPS) must be a multiple of the operator shape
    warp_m, warp_n = BLOCK_M ÷ WARPS_M, BLOCK_N ÷ WARPS_N
    (warp_m == 0 || warp_n == 0 || warp_m % OP_M != 0 || warp_n % OP_N != 0) && return rejected
    # plan_matmul: the pipelined kernel needs at least two stages
    (kernel_base(kernel_str) == "pipelined" && BLOCK_K < 2 * OP_K) && return rejected
    # createGETTContractionPlan: known edge handling. The tensors are padded as `prepare` pads
    # them: with partial edge tiles only K is (setUpGETTKernel also requires M and N to be
    # multiples of the copy tiles, which is left to the worker: in the TCCG suite they are)
    EDGE in ("pad", "partial", "partialk") || return rejected
    # ContractionPlan: known operands to permute (ALGO_TGETT)
    PERMUTE == "none" || Symbol(PERMUTE) in GemmKernels.Tensors.PERMUTES || return rejected
    multiples = Configs.padding_multiples(BLOCK_M, BLOCK_N, BLOCK_K, EDGE)
    # partial K tiles only differ from partial edge tiles where K is not a multiple of BLOCK_K;
    # setUpGETTKernel requires K to be a multiple of the copies along K (8 elements at most)
    if EDGE == "partialk"
        K = prod(precheck_problem(config).extents[precheck_problem(config).Kmodes])
        K % BLOCK_K == 0 && return "duplicate"
        K % 8 == 0 || return rejected
    end
    # check_kernel: the sliced kernels need every fragment in one slice (block_shape.N / slices
    # a multiple of the operator's N, and so of the copy tiles of D, at most 8 wide); no split-K
    slices = kernel_slices(kernel_str)
    if slices > 1
        (BLOCK_N % slices != 0 || (BLOCK_N ÷ slices) % OP_N != 0 || SPLIT_K != 1) && return rejected
    end
    # check_kernel, plan_matmul: the direct kernels need mma.sync (operator shape 16 x 8) and no
    # split-K, and have no sliced variant
    direct = kernel_direct(kernel_str)
    direct && ((OP_M, OP_N) != (16, 8) || SPLIT_K != 1 || slices > 1) && return rejected
    # plan_matmul: split-K needs singlestage, a pipelined or an async kernel (not sliced or direct:
    # see above), and at most one part per K-tile
    if SPLIT_K != 1
        p = precheck_problem(config)
        padded = precheck_padded(config, multiples)
        k_tiles = cld(prod(padded[p.Kmodes]), BLOCK_K)
        (SPLIT_K < 1 || SPLIT_K > k_tiles) && return rejected
        # each part computes cld(k_tiles, SPLIT_K) K-tiles, and the parts beyond K are empty:
        # when a smaller number of parts in the search space gives the same split, only that
        # one is worth measuring
        per_part = cld(k_tiles, SPLIT_K)
        any(s -> 1 <= s < SPLIT_K && cld(k_tiles, s) == per_part, SPLIT_K_VALUES) &&
            return "duplicate"
    end
    # createGETTLayout: known address arithmetic; lean32 only for (padded) tensors with fewer
    # than 2^31 elements
    INDEXING in ("default", "lean32") || return rejected
    if INDEXING == "lean32"
        padded = precheck_padded(config, multiples)
        any(m -> prod(padded[m]) > typemax(Int32), precheck_problem(config).modes) && return rejected
    end
    # plan_matmul: shared memory. A and B are Float16, D is Float32. The shared layouts of A
    # and B are padded by 8 elements along their contiguous dimension (M or K for A, K or N for
    # B, as the tensor is column- or row-major); without the layout, a lower bound. (With the
    # padding, this caught all 3,700 configurations rejected for their shared memory on a
    # compilation worker in the 28 November sweep, and none of the 42,140 that compiled.)
    base = kernel_base(kernel_str)
    stages = base == "pipelined_ng" ? 2 :
             startswith(base, "pipelined_async_") ? async_stages(base) : 1
    pad_a, pad_b = 0, 0
    if hasproperty(config, :is_A_col_major) && hasproperty(config, :is_B_col_major)
        pad_a = 8 * (config.is_A_col_major ? BLOCK_K : BLOCK_M)
        pad_b = 8 * (config.is_B_col_major ? BLOCK_N : BLOCK_K)
    end
    # mma.sync pads row-major C and D by 8 elements per row (Operator.shared_cd_padding); the
    # direct kernels (_direct) keep C and D out of shared memory
    pad_d = operator_of(OP_M, OP_N) == "mma" && hasproperty(config, :is_D_col_major) && !config.is_D_col_major ?
            8 * BLOCK_M : 0
    shmem = max(direct ? 0 : 4 * (BLOCK_M * BLOCK_N ÷ slices + pad_d),
                stages * 2 * (BLOCK_M * BLOCK_K + pad_a + BLOCK_K * BLOCK_N + pad_b))
    shmem > max_shmem && return rejected

    # plan_matmul: the async kernels copy A or B (at least one) with cp.async, which needs a
    # non-strided GETT layout (the vectorised dimension starts with the tensor's stride-1 mode)
    # and 4, 8 or 16 bytes per thread. (This caught 16,838 of the 19,158 configurations
    # rejected on a compilation worker in the 28 November sweep, and none that compiled.)
    if startswith(kernel_str, "pipelined_async_") && hasproperty(config, :PERM_M) && hasproperty(config, :name)
        # with a pre-permuted operand (PERMUTE), the kernel copies it in GEMM order
        p = precheck_permuted(config, PERMUTE)
        _, A, B = p.modes
        nA = GemmKernels.elements_per_thread(2, (M = BLOCK_M, K = BLOCK_K), warps, config.is_A_col_major)
        nB = GemmKernels.elements_per_thread(2, (K = BLOCK_K, N = BLOCK_N), warps, config.is_B_col_major)
        dimsA = config.is_A_col_major ? ModelOrder.positions(A, collect(config.PERM_M)) :
                                        ModelOrder.positions(A, collect(config.PERM_K))
        dimsB = config.is_B_col_major ? ModelOrder.positions(B, collect(config.PERM_K)) :
                                        ModelOrder.positions(B, collect(config.PERM_N))
        async_a = dimsA[1] == 1 && nA in (2, 4, 8)
        async_b = dimsB[1] == 1 && nB in (2, 4, 8)
        (async_a || async_b) || return rejected
    end

    # more accumulator fragments per warp than MAX_TUPLE_SPLAT do not compile
    (warp_m ÷ OP_M) * (warp_n ÷ OP_N) > FRAGMENT_LIMIT && return "compilation_error"

    return nothing
end

function select_configs(configs, problem)
    filter([:name, :extents] => (name, extents) -> name == problem.name && (length(extents) == length(problem.extents)) && all(extents .== problem.extents), configs; view=true)
end

function repr_row(row)
    io = IOBuffer()

    # tccg benchmark parseable name
    print(io, "$(row.name)")

    # details
    print(io, " ($(row.BLOCK_M)×$(row.BLOCK_N)×$(row.BLOCK_K) block")
    print(io, ", $(row.WARPS_M)×$(row.WARPS_N) warp")
    print(io, ", $(row.OP_M)×$(row.OP_N)×$(row.OP_K) $(operator_of(row) == "mma" ? "mma " : "")operator")
    print(io, ", $(row.PERM_M)×$(row.PERM_N)×$(row.PERM_K) layout")
    if row.is_A_col_major || row.is_B_col_major || row.is_D_col_major
        print(io, ", ")
        row.is_A_col_major && print(io, "A ")
        row.is_B_col_major && print(io, "B ")
        row.is_D_col_major && print(io, "D ")
        print(io, "col-major")
    end
    print(io, ", $(row.cta_swizzle_str) swizzle")
    print(io, ", $(row.kernel_str) kernel")
    hasproperty(row, :SPLIT_K) && row.SPLIT_K != 1 && print(io, ", split-K $(row.SPLIT_K)")
    hasproperty(row, :INDEXING) && row.INDEXING != "default" && print(io, ", $(row.INDEXING) indexing")
    hasproperty(row, :EDGE) && row.EDGE != "pad" && print(io, ", $(row.EDGE) edge")
    hasproperty(row, :PERMUTE) && row.PERMUTE != "none" && print(io, ", $(row.PERMUTE) permuted")
    REGISTER_LIMITS && hasproperty(row, :MAXREGS) && !isempty(row.MAXREGS) && print(io, ", at most $(row.MAXREGS) registers")
    print(io, ")")

    return String(take!(io))
end

function create_params(row)
    BLOCK_M = row.BLOCK_M
    BLOCK_N = row.BLOCK_N
    BLOCK_K = row.BLOCK_K
    WARPS_M = row.WARPS_M
    WARPS_N = row.WARPS_N
    OP_M = row.OP_M
    OP_N = row.OP_N
    OP_K = row.OP_K
    # the sliced kernels' scheme of copies (COPIES, which phase 3 records; see Kernel.SLICE_COPIES);
    # configurations from before that dimension have no COPIES column
    COPIES = hasproperty(row, :COPIES) && !ismissing(row.COPIES) && !isempty(row.COPIES) ? Symbol(row.COPIES) : Kernel.SLICE_COPIES[]
    kernel = kernel_string_to_function(row.kernel_str; copies = COPIES)
    is_A_col_major = row.is_A_col_major
    is_B_col_major = row.is_B_col_major
    is_D_col_major = row.is_D_col_major
    PERM_M = row.PERM_M
    PERM_N = row.PERM_N
    PERM_K = row.PERM_K
    cta_swizzle = cta_swizzle_string_to_function(row.cta_swizzle_str)
    # configurations from before split-K have no SPLIT_K column
    SPLIT_K = hasproperty(row, :SPLIT_K) ? row.SPLIT_K : 1
    # the address arithmetic of the GETT layouts (see INDEXING_VALUES); configurations from
    # before that dimension have no INDEXING column
    INDEXING = hasproperty(row, :INDEXING) ? row.INDEXING : "default"
    # partial edge tiles instead of padding M and N (see EDGE_VALUES); configurations from
    # before that dimension have no EDGE column
    EDGE = hasproperty(row, :EDGE) ? row.EDGE : "pad"
    # pre-permuted operands (see PERMUTE_VALUES); configurations from before that dimension have
    # no PERMUTE column
    PERMUTE = hasproperty(row, :PERMUTE) ? row.PERMUTE : "none"

    # where α is applied (Tensors.ContractionPlan's alphaPlacement): phase 3 records its choice
    # per configuration (ALPHA); without that column, GK_ALPHA's (see ALPHA_PLACEMENT)
    ALPHA = hasproperty(row, :ALPHA) ? row.ALPHA : nothing

    # the tensor-core operator ("wmma", or "mma": Operator.MMAOp): the OPERATOR column where
    # there is one (phase 3), else what the operator shape implies (see OP_SHAPES)
    OPERATOR = operator_of(row)

    # rolled or counted tile loops, which the kernels follow when the tile loop mode is :tunable
    # (see TILE_LOOPS): the LOOPS column where there is one (phase 3), else TILE_LOOPS_SWEEP
    LOOPS = loops_of(row)

    # the shared layout of A and B, per configuration only when GK_SHARED_PADDING=tunable (see
    # SHARED_PADDING_MODE): the SHARED column where there is one (phase 3), else the sweep's
    # (GK_SHARED_PADDING_SWEEP); otherwise nothing, i.e. Tensors.SHARED_PADDING[] (as set below,
    # or by a script that compares paddings)
    SHARED = SHARED_PADDING_MODE === :tunable ? shared_of(row) : nothing

    # direct pointers (see DIRECT_POINTERS_MODE), per configuration only when tunable: the
    # DIRECT column where there is one (phase 3), else the sweep's; otherwise nothing, i.e.
    # Layout.direct_pointers() (as set below)
    DIRECT = DIRECT_POINTERS_MODE === :tunable ? direct_of(row) : nothing

    # a register limit (see MAXREGS_TUNE): the MAXREGS column where there is one, else nothing
    # (GemmKernels.MAXREGS[], as a script sets it)
    MAXREGS = maxregs_of(row)

    # the rest of the output in a second launch (Configs.parse_tail): the TAIL column where there is one
    TAIL = if hasproperty(row, :TAIL) && !ismissing(row.TAIL) && !isempty(row.TAIL)
        t = Configs.parse_tail(row.TAIL)
        (; t.dim, t.main, tail_kernel = kernel_string_to_function(t.kernel_str; copies = COPIES),
           tail_swizzle = cta_swizzle_string_to_function(t.cta_swizzle_str), tail = (; t.BLOCK_M, t.BLOCK_N, t.WARPS_M, t.WARPS_N))
    end

    (; TAIL, BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M, OP_N, OP_K, kernel,
       is_A_col_major, is_B_col_major, is_D_col_major, PERM_M, PERM_N, PERM_K, cta_swizzle, SPLIT_K,
       INDEXING, EDGE, PERMUTE, ALPHA, OPERATOR, LOOPS, SHARED, DIRECT, MAXREGS)
end

# Counted tile loops (10 December 2026; see GemmKernels.Tiling.tile_loop_mode). GK_TILE_LOOPS:
# on (the default since 11 December 2026: all of them counted, which LLVM unrolls fully: p50's
# retune was 4.4% faster in geomean than p33 on the RTX 2080 Ti, 3.8% on the RTX 4070), off (the
# kernels' loops over tile iterators as before), or tunable (as each configuration says: its
# LOOPS, rolled or counted; p51: rolled never more than 0.5% faster in phase 3, so an option).
# GK_COUNTED_TILE_LOOPS=1 (as in p47-p50) means on, =0 off. Every process that compiles kernels
# sets the mode when it loads this file.
const TILE_LOOPS = let v = get(ENV, "GK_TILE_LOOPS", get(ENV, "GK_COUNTED_TILE_LOOPS", "1") == "1" ? "on" : "off")
    v in ("off", "on", "tunable") || error("GK_TILE_LOOPS must be off, on or tunable, not $v")
    Symbol(v)
end
GemmKernels.Tiling.set_tile_loop_mode!(TILE_LOOPS)
# The shared layout of A and B (11 December 2026; Tensors.SHARED_PADDING): GK_SHARED_PADDING
# default (16 bytes of padding per column), auto (none for columns of 16, 32 or 64 bytes),
# swizzle (the tiles contiguous along K unpadded, their 16-byte chunks permuted within 128-byte
# lines: no bank conflicts; the others padded) or swizzle_all (all of them swizzled); the
# swizzles with the mma operator only, the default padding otherwise. Or tunable: as each
# configuration says (its SHARED); the sweep's configurations GK_SHARED_PADDING_SWEEP's (default
# default), and phase 3 times every candidate with each of GK_SHARED_PADDING_TUNE's (default
# default,swizzle) and keeps the fastest (SHARED). On p50's best configurations (p55), swizzle
# was 0.3% faster in geomean on an RTX 2080 Ti (5 TCs 2-5% faster, none 2% slower) and 0.3%
# slower on an RTX 4070; the faster of default and swizzle per TC 0.5% and 0.1% faster than
# default. Every process that compiles kernels sets it when it loads this file.
const SHARED_PADDING_VALUES = ("default", "auto", "swizzle", "swizzle_all")
const SHARED_PADDING_MODE = let v = get(ENV, "GK_SHARED_PADDING", "default")
    v in (SHARED_PADDING_VALUES..., "tunable") || error("GK_SHARED_PADDING must be default, auto, swizzle, swizzle_all or tunable, not $v")
    Symbol(v)
end
const SHARED_PADDING_SWEEP = let v = get(ENV, "GK_SHARED_PADDING_SWEEP", "default")
    v in SHARED_PADDING_VALUES || error("GK_SHARED_PADDING_SWEEP must be one of $(join(SHARED_PADDING_VALUES, ", ")), not $v")
    v
end
const SHARED_PADDING_TUNE = let v = String.(split(get(ENV, "GK_SHARED_PADDING_TUNE", "default,swizzle"), ','))
    all(in(SHARED_PADDING_VALUES), v) || error("GK_SHARED_PADDING_TUNE must list values of $(join(SHARED_PADDING_VALUES, ", ")), not $(join(v, ','))")
    v
end
GemmKernels.Tensors.SHARED_PADDING[] = SHARED_PADDING_MODE === :tunable ? Symbol(SHARED_PADDING_SWEEP) : SHARED_PADDING_MODE
# Direct pointers for the lean GETT layouts' vector accesses (11 December 2026; see
# GemmKernels.Layout.direct_pointers): GK_DIRECT_POINTERS off (or 0, the default), on (or 1), or
# tunable (12 December 2026): as each configuration says (its DIRECT); the sweep's configurations
# GK_DIRECT_POINTERS_SWEEP's (default off), and phase 3 times every candidate with lean32
# indexing both ways and keeps the faster (DIRECT; tune.jl's phase3_direct). On p50's best
# configurations (p57), on was 0.1% slower in geomean on an RTX 2080 Ti and 2.7% slower on an
# RTX 4070 (TC22-27 crossed 128 registers), the faster of both per TC 0.3% faster than off on
# both. Every process that compiles kernels sets the default when it loads this file.
const DIRECT_POINTERS_MODE = let v = get(ENV, "GK_DIRECT_POINTERS", "off")
    v = v == "1" ? "on" : v == "0" ? "off" : v
    v in ("off", "on", "tunable") || error("GK_DIRECT_POINTERS must be off, on or tunable, not $v")
    Symbol(v)
end
const DIRECT_POINTERS_SWEEP = let v = get(ENV, "GK_DIRECT_POINTERS_SWEEP", "off")
    v in ("off", "on") || error("GK_DIRECT_POINTERS_SWEEP must be off or on, not $v")
    v
end
GemmKernels.Layout.set_direct_pointers!(DIRECT_POINTERS_MODE === :tunable ? DIRECT_POINTERS_SWEEP == "on" :
                                        DIRECT_POINTERS_MODE === :on)
# a configuration's direct pointers: its DIRECT column where there is one, else the sweep's
direct_of(row) = hasproperty(row, :DIRECT) && !ismissing(row.DIRECT) && !isempty(row.DIRECT) ? String(row.DIRECT) : DIRECT_POINTERS_SWEEP
# the direct pointers a configuration's kernels get (only the lean layouts have them)
effective_direct(row) = DIRECT_POINTERS_MODE === :tunable ? direct_of(row) : string(DIRECT_POINTERS_MODE)
# A limit on a kernel's local memory per thread (21 December 2026; GemmKernels.LOCAL_MEMORY_LIMIT):
# a kernel above it is refused when it is linked (config_error_during_measure), before it runs.
# GK_LOCAL_MEMORY_LIMIT, in bytes; default 2048; "none": no limit.
let v = get(ENV, "GK_LOCAL_MEMORY_LIMIT", "2048")
    isdefined(GemmKernels, :LOCAL_MEMORY_LIMIT) && (GemmKernels.LOCAL_MEMORY_LIMIT[] = v == "none" ? nothing : parse(Int, v))
end

# A register limit per configuration (12 December 2026; GemmKernels.MAXREGS, ptxas's maxrregcount):
# GK_MAXREGS_TUNE, a list of limits (e.g. 128) phase 3 times every candidate with as well as
# without one, keeping the fastest (MAXREGS; tune.jl's phase3_maxregs); default none. A limit
# only where it can let more of the candidate's thread blocks share an SM than 255 registers
# do (128 with 256 threads: two instead of one), and only where the kernel without one uses
# more registers. In p58 (RTX 4070), 128 registers made the sliced asynchronous kernels with
# swizzled shared tiles 19-22% faster, but TC29's best kernel 87% and TC13/19's 9-11% slower.
const MAXREGS_TUNE = let v = filter(!isempty, strip.(split(get(ENV, "GK_MAXREGS_TUNE", ""), ',')))
    parse.(Int, v)
end
# GK_MAXREGS_KERNELS: only for the kernels whose names start with one of these (e.g. singlestage:
# also singlestage_sliced_2 and _4); default all. (p59: with 128 registers, the pipelined kernels
# were 2 to 39 times slower, the single-stage ones up to 29% faster.)
const MAXREGS_KERNELS = String.(filter(!isempty, strip.(split(get(ENV, "GK_MAXREGS_KERNELS", ""), ','))))
# The tuner runs its plans one after the other: they share their permuted operands' buffers
# (11 December 2026; see GemmKernels.Tensors.SHARE_PERMUTE_BUFFERS). GK_SHARE_PERMUTE_BUFFERS=0:
# a buffer per plan, as before (phase 3 with all of its options then ran out of GPU memory).
GemmKernels.Tensors.SHARE_PERMUTE_BUFFERS[] = get(ENV, "GK_SHARE_PERMUTE_BUFFERS", "1") != "0"
# a configuration's register limit: its MAXREGS column where there is one (an integer, or a
# string: "" for none), else none
function maxregs_of(row)
    hasproperty(row, :MAXREGS) || return nothing
    r = row.MAXREGS
    (r === nothing || ismissing(r)) && return nothing
    r isa Integer && return r > 0 ? Int(r) : nothing
    r = strip(string(r))
    return isempty(r) || r == "none" ? nothing : parse(Int, r)
end
# a configuration's shared layout: its SHARED column where there is one, else the sweep's
shared_of(row) = hasproperty(row, :SHARED) && !ismissing(row.SHARED) && !isempty(row.SHARED) ? String(row.SHARED) : SHARED_PADDING_SWEEP
# the shared layout a configuration's kernels get
effective_shared(row) = SHARED_PADDING_MODE === :tunable ? shared_of(row) : string(SHARED_PADDING_MODE)
# With GK_TILE_LOOPS=tunable, the loops of configurations without a LOOPS column, i.e. of the
# sweep's (GK_TILE_LOOPS_SWEEP, default counted: p50's sweep with counted loops found the
# better configurations); phase 3 then times each candidate with both and keeps the faster
# (LOOPS; see tune.jl's phase3_variants).
const TILE_LOOPS_SWEEP = let v = get(ENV, "GK_TILE_LOOPS_SWEEP", "counted")
    v in ("rolled", "counted") || error("GK_TILE_LOOPS_SWEEP must be rolled or counted, not $v")
    v
end
loops_of(row) = hasproperty(row, :LOOPS) && !ismissing(row.LOOPS) && !isempty(row.LOOPS) ? String(row.LOOPS) : TILE_LOOPS_SWEEP
# the loops a configuration's kernels actually get in this mode
effective_loops(row) = TILE_LOOPS === :off ? "rolled" : TILE_LOOPS === :on ? "counted" : loops_of(row)

# copies: the sliced kernels' scheme of passing C and D through shared memory (see
# Kernel.SLICE_COPIES; a configuration's COPIES, which tune.jl's phase 3 chooses)
function kernel_string_to_function(str; copies::Symbol = Kernel.SLICE_COPIES[])
    startswith(str, "hopper_ttgt") && return hopper_ttgt_kernel(str)
    if kernel_direct(str)
        return Kernel.matmul_direct(kernel_string_to_function(kernel_base(str)))
    elseif occursin("_sliced_", str)
        return Kernel.matmul_sliced(kernel_string_to_function(kernel_base(str)), kernel_slices(str); copies)
    elseif str == "singlestage"
        return Kernel.matmul_singlestage
    elseif str == "pipelined"
        return Kernel.matmul_pipelined
    elseif str == "pipelined_ng"
        return Kernel.matmul_pipelined_ng
    elseif startswith(str, "pipelined_async_")
        return Kernel.matmul_pipelined_async(async_stages(str); double_buffer = async_double_buffer(str))
    else
        error("Unknown kernel string: $str")
    end
end

# ALGO_TTGT on Hopper (Configs.HopperTTGT; phase 3 of tune.jl adds these configurations on GPUs
# where GemmKernels.Hopper.available()): hopper_ttgt_<layout>_s<stages> (layout keep, kmajor or
# auto: see ALGO_TTGT's `layout`), with _epiwg for an
# epilogue warpgroup of its own (setmaxnreg 40/56/208; without it, the producer warpgroup's other
# warps store D, 56/224), and _k<parts> for split-K (Hopper's SPLITK: the K-tiles in that many
# parts, summed by a second kernel). The tile is the configuration's BLOCK_M x BLOCK_N.
function hopper_ttgt_kernel(str)
    m = match(r"^hopper_ttgt_(keep|kmajor|auto)_s(\d+)(_epiwg)?(?:_k(\d+))?$", str)
    m === nothing && error("Unknown kernel string: $str")
    epiwg = m.captures[3] !== nothing
    config = epiwg ? (S = parse(Int, m.captures[2]), EPIWG = true, RDEC = 40, REPI = 56, RINC = 208) :
                     (S = parse(Int, m.captures[2]), EPIWG = false, RDEC = 56, REPI = 56, RINC = 224)
    m.captures[4] === nothing || (config = merge(config, (SPLITK = parse(Int, m.captures[4]),)))
    return Configs.HopperTTGT(Symbol(m.captures[1]), config)
end
is_hopper_ttgt(str) = startswith(String(str), "hopper_ttgt")

function cta_swizzle_string_to_function(str)
    if startswith(str, "horizontal-")
        N = parse(Int, chopprefix(str, "horizontal-"))
        return CTASwizzle.HorizontallyTiled{N}
    elseif startswith(str, "vertical-")
        N = parse(Int, chopprefix(str, "vertical-"))
        return CTASwizzle.VerticallyTiled{N}
    else
        error("Unknown CTA swizzle string: $str")
    end
end


## output

# Plots the best configuration of every problem relative to cuTENSOR with its GETT algorithm
# forced (baseline_times = 100%, as in the paper): the bars. If best_configs has the times of
# cuTENSOR with its own choice of algorithm (baseline_own_times), they are drawn relative to the
# same 100% as blue markers, so that higher is faster for both: a marker above a bar means that
# cuTENSOR's own choice beats our best configuration. Also writes both times per problem to
# <device>.csv.
function plot_best_configs(all_configs, best_configs)
    markershapes = Dict(
        "NN" => :circle,
        "NT" => :dtriangle,
        "TN" => :diamond,
        "TT" => :cross
    )

    p = plot()
    plot!(guidefontsize=8)
    ylabel!("Performance relative to cuTENSOR (GETT) [%]")
    own = hasproperty(best_configs, :baseline_own_times)
    own || @warn "best-configs.bin has no times for cuTENSOR with its own choice of algorithm; remove it to benchmark again"
    own_ratios = Float64[]   # cuTENSOR's own choice, relative to cuTENSOR with GETT forced

    problems = generate_problems()
    idx = 1:length(problems)

    labels = []
    ratios = []
    ratios_lo = []
    ratios_hi = []
    coverage = []

    for (i, problem) in enumerate(problems)
        name_idx = findfirst(el -> el["parseableName"] == problem.name, jsonData)
        name_idx == nothing && error("Unknown parseable name: $(problem.name)")
        push!(labels, "$name_idx")   # the TC's number, also when GK_PROBLEMS selects a subset

        best_config = select_configs(best_configs, problem)
        if isempty(best_config)
            push!(own_ratios, NaN)
            push!(coverage, 0)
            push!(ratios, 0)
            push!(ratios_lo, 0)
            push!(ratios_hi, 0)
            continue
        end
        best_config = best_config[1, :]
        configs = select_configs(all_configs, problem)

        push!(ratios, 100 * perf_ratio(best_config.gemmkernels_times, best_config.baseline_times))
        push!(ratios_lo, 100 * perf_ratio_lo(best_config.gemmkernels_times, best_config.baseline_times))
        push!(ratios_hi, 100 * perf_ratio_hi(best_config.gemmkernels_times, best_config.baseline_times))
        # (NaN, i.e. no marker, if cuTENSOR's own choice failed to run: its times are infinite)
        own_ratio = own ? 100 * perf_ratio(best_config.baseline_own_times, best_config.baseline_times) : NaN
        push!(own_ratios, isfinite(own_ratio) && own_ratio > 0 ? own_ratio : NaN)
        push!(coverage, 100 * size(configs, 1) / length(config_iterator(problem)))
    end

    # determine colors based on a gradient: 100 is white, over 100 becomes green, below 100 becomes red
    colors = map(ratios) do ratio
        if ratio > 100
            # turn green: 25% faster is full grean
            alpha = clamp((ratio - 100) / 25, 0, 1)
            return RGBA(0, 1, 0, alpha)
        else
            # turn red towards 25% performance
            alpha = clamp((100 - ratio) / 75, 0, 1)
            return RGBA(1, 0, 0, alpha)
        end
    end

    mean_speedup = geomean(filter(>=(1e-6), ratios))
    mean_speedup_combine = geomean(max.(ratios, 100))
    own_valid = filter(!isnan, own_ratios)
    mean_own = isempty(own_valid) ? NaN : geomean(own_valid)

    # Logarithmic y-axis, from just below the lowest to just above the highest bar, error bar or
    # diamond, so that nothing is cut off: on a log scale, 2x faster and 2x slower look alike, and
    # outliers (forced GETT is 10-14x slower than cuTENSOR's own choice on TC14, 28 and 30) don't
    # squash the other bars. Missing bars (no result for a TC) are left out.
    present(r) = r > 0 ? Float64(r) : NaN
    bars = present.(ratios)
    bars_lo = present.(ratios_lo)
    bars_hi = present.(ratios_hi)
    shown = filter(isfinite, vcat(bars, bars_lo, bars_hi, own_ratios, [mean_speedup, mean_speedup_combine, 100]))
    ylo, yhi = minimum(shown) / 1.15, maximum(shown) * 1.15

    # gridlines at round percentages: the densest set that gives at most 16 within the range
    tick_sets = (
        [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200, 250, 300,
         350, 400, 500, 600, 700, 800, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 7500, 10000],
        [10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 200, 250, 300, 400, 500, 700, 1000,
         1500, 2000, 3000, 5000, 10000],
        [10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000],
        [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    in_range(set) = filter(t -> ylo <= t <= yhi, set)
    k = findfirst(set -> length(in_range(set)) <= 16, tick_sets)
    ticks = in_range(tick_sets[something(k, length(tick_sets))])

    bar!(p, idx, legend=false,
         xticks=(idx, labels), xrotation=90, xtickfont=font(5),
         bars, err=(bars .- bars_lo, bars_hi .- bars), fillto=100,   # faster: up from 100%, slower: down
         color=colors, yscale=:log10, ylims=(ylo, yhi),
         yticks=(ticks, ["$(t)%" for t in ticks]), ytickfont=font(6),
         grid=:y, gridalpha=0.3, gridlinewidth=0.5,
         # xxx: work around title getting cut off
         left_margin=1Plots.cm, bottom_margin=1Plots.cm)
    hline!([100], color=:gray, linewidth=0.8)   # cuTENSOR with GETT forced

    # put our relative performance at the base of each bar (100%), running along the bar
    for (x, r) in zip(idx, ratios)
        r > 0 || continue
        label = " $(round(Int, r))% "
        if r >= 100
            annotate!(p, x, 100, text(label, 4, rotation=90, :left))
        else
            annotate!(p, x, 100, text(label, 4, rotation=90, :right))
        end
    end

    # draw geometric mean of speedup factors
    label_x = min(9, length(idx))
    hline!([mean_speedup], color=:black, linestyle=:dash)
    # GM2 >= GM1 (when every TC has a result): GM1's label goes below its line, GM2's above it
    annotate!(p, label_x, mean_speedup / 1.01, text(L"\mathrm{GM}_1: %$(round(Int, mean_speedup))\%", 7, rotation=0, :left, :top, color=:black))

    hline!([mean_speedup_combine], color=:red, linestyle=:dash)
    annotate!(p, label_x, mean_speedup_combine * 1.01, text(L"\mathrm{GM}_2: %$(round(Int, mean_speedup_combine))\%", 7, rotation=0, :left, :bottom, color=:red))

    # cuTENSOR with its own choice of algorithm, relative to the same 100%, and its geometric mean
    if !isempty(own_valid)
        scatter!(p, idx, own_ratios, marker=:diamond, markersize=2.5, markerstrokewidth=0, color=:blue)
        hline!([mean_own], color=:blue, linestyle=:dot)
        annotate!(p, max(1, length(idx) ÷ 2), mean_own * 1.01, text("cuTENSOR, own choice (diamonds), GM: $(round(Int, mean_own))%", 7, rotation=0, :left, :bottom, color=:blue))
    end

    plot!(size=(600, 325)) # default (600, 400)
    savefig(p, joinpath(@__DIR__, "$(name(device())).pdf"))

    # the same chart against cuTENSOR's own choice of algorithm (since 4 December 2026)
    if own && isdefined(Main, :plot_relative)
        pick(col) = [let bc = select_configs(best_configs, problem)
                         isempty(bc) ? Float64[] : Float64.(bc[1, col])
                     end for problem in problems]
        try
            Main.plot_relative(labels, pick(:gemmkernels_times), pick(:baseline_own_times);
                               ylabel = "Performance relative to cuTENSOR (own choice) [%]",
                               path = joinpath(@__DIR__, "$(name(device())) vs own.pdf"))
        catch err
            @warn "The chart against cuTENSOR's own choice failed" exception = err
        end
    end

    write_best_configs_csv(best_configs, joinpath(@__DIR__, "$(name(device())).csv"))
end

# One line per problem: our best time and both cuTENSOR times (minimum over the samples, in µs),
# our performance relative to each (pct_of_cutensor_gett is the plot's bar), and cuTENSOR's own
# choice relative to GETT forced (the plot's marker). Higher is faster throughout. (The kernels
# cuTENSOR ran are in baseline-data.bin.)
function write_best_configs_csv(best_configs, path)
    us(times) = round(1e6 * minimum(times); digits = 2)
    pct(ours, theirs) = round(100 * minimum(theirs) / minimum(ours); digits = 1)
    cols = [:kernel_str, :SPLIT_K, :INDEXING, :EDGE, :PERMUTE, :BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :ALPHA, :COPIES, :OPERATOR, :LOOPS, :SHARED, :DIRECT, :MAXREGS]
    cols = filter(c -> hasproperty(best_configs, c), cols)
    own = hasproperty(best_configs, :baseline_own_times)
    # the SM clock (MHz) right after the fastest run of each (results from before tune.jl
    # recorded clocks: NaN)
    clocked = hasproperty(best_configs, :gemmkernels_clocks)
    function mhz(r, times, clocks)
        (clocked && hasproperty(r, clocks)) || return NaN
        t, c = r[times], r[clocks]
        length(t) == length(c) && !isempty(t) ? c[argmin(t)] : NaN
    end
    open(path, "w") do io
        println(io, join(["tc", "name", "ours_us", "cutensor_gett_us", "cutensor_own_us",
                          "pct_of_cutensor_gett", "pct_of_cutensor_own", "cutensor_own_pct_of_gett",
                          string.(cols)...,
                          "ours_sm_clock_mhz", "cutensor_gett_sm_clock_mhz", "cutensor_own_sm_clock_mhz"], ","))
        for problem in generate_problems()
            i = findfirst(el -> el["parseableName"] == problem.name, jsonData)
            rows = select_configs(best_configs, problem)
            (rows === nothing || isempty(rows)) && continue
            r = rows[1, :]
            own_us = own ? us(r.baseline_own_times) : NaN
            own_pct = own ? pct(r.gemmkernels_times, r.baseline_own_times) : NaN
            own_gett_pct = own ? pct(r.baseline_own_times, r.baseline_times) : NaN
            println(io, join(Any[i, problem.name, us(r.gemmkernels_times), us(r.baseline_times), own_us,
                                 pct(r.gemmkernels_times, r.baseline_times), own_pct, own_gett_pct,
                                 (r[c] for c in cols)...,
                                 mhz(r, :gemmkernels_times, :gemmkernels_clocks),
                                 mhz(r, :baseline_times, :baseline_clocks),
                                 mhz(r, :baseline_own_times, :baseline_own_clocks)], ","))
        end
    end
    @info "Wrote $path"
end
