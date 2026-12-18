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

config_path = joinpath(@__DIR__, "../test/benchmark-suite.json")
fp = open(config_path, "r")
const jsonData = JSON.parse(read(fp, String))


## configurations

include("../configs/configs.jl")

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
        ## layout
        is_A_col_major=Bool[],
        is_B_col_major=Bool[],
        is_D_col_major=Bool[],
        PERM_M=Vector{Int}[],
        PERM_N=Vector{Int}[],
        PERM_K=Vector{Int}[],
        ## CTA swizzling
        cta_swizzle_str=String[]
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
const KERNEL_STRINGS = vcat(["singlestage", "pipelined", "pipelined_ng"],
                            TUNE_ASYNC ? ["pipelined_async_2", "pipelined_async_3", "pipelined_async_4"] : String[],
                            TUNE_ASYNC_DB ? ["pipelined_async_db_2", "pipelined_async_db_3", "pipelined_async_db_4"] : String[])

# The number of stages of an async kernel string (pipelined_async_<n> or
# pipelined_async_db_<n>), and whether it double-buffers the fragments
async_stages(str) = parse(Int, last(split(str, '_')))
async_double_buffer(str) = startswith(str, "pipelined_async_db_")

# Split-K (several thread blocks per output tile, each computing part of K) only helps when
# there are too few output tiles to fill the GPU and K is long enough to divide: it is tried for
# contractions with fewer than 256 output tiles of 128 × 128 (under two waves on a GPU with
# 108-142 SMs) and K of at least 1024 (in the TCCG suite: TC13, TC14 and TC19), with these
# numbers of parts (GK_SPLIT_K; "1" disables it). Only singlestage and the async kernels
# support it; precheck_config rejects the other combinations without a worker.
const SPLIT_K_VALUES = parse.(Int, split(get(ENV, "GK_SPLIT_K", "1,2,4,8,16"), ','))

# GPU memory a configuration allocates on top of the problem's tensors (tune.jl adds it to the
# measurement worker's memory limit): the split-K workspace, one partial tile per part and
# output tile, in the accumulator type (Float32), for the largest padding (as sizeof(problem))
# and the most parts; plus the counters, one Int32 per output tile of the smallest tile shape.
function extra_gpu_memory(problem)
    parts = maximum(split_k_values(problem))
    parts == 1 && return 0
    D, A, B = problem.modes
    padded = Configs.pad_extents(problem.extents, problem.modes)
    M = prod(padded[m] for m in intersect(D, A); init = 1)
    N = prod(padded[n] for n in intersect(D, B); init = 1)
    return parts * M * N * sizeof(Float32) + sizeof(Int32) * cld(M, 8) * cld(N, 8)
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
# restores the search space from before).
const EDGE_VALUES = String.(strip.(split(get(ENV, "GK_EDGE", "pad,partial"), ',')))

# The order in which configurations are tried (GK_STRATEGY): "random" (the default: a random
# permutation of the whole space), or "model" (first the configurations a cost model rates
# best, with every 10th one taken from the random order, then the rest in random order; see
# tuning/MODEL-ORDER.md).
const STRATEGY = get(ENV, "GK_STRATEGY", "random")
STRATEGY in ("random", "model") || error("GK_STRATEGY must be random or model, not $STRATEGY")

include(joinpath(@__DIR__, "model-order.jl"))

config_iterator(problem) = STRATEGY == "model" ? ModelOrderIterator(problem, random_config_iterator(problem)) :
                                                 random_config_iterator(problem)

const SWIZZLES = ["horizontal-1", "horizontal-2", "horizontal-4", "horizontal-8", "horizontal-16",
                  "vertical-1", "vertical-2", "vertical-4", "vertical-8", "vertical-16"]

# the GPU, as the cost model sees it (queried once, before tune.jl gives up the GPU)
const MODEL_GPU = Ref{Any}(nothing)
function model_gpu()
    MODEL_GPU[] === nothing || return MODEL_GPU[]
    dev = device()
    attr(a) = CUDA.attribute(dev, a)
    gpu = ModelOrder.GPUInfo(; sms = attr(CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
                         smem_per_sm = attr(CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR),
                         smem_per_block = attr(CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
                         regs_per_sm = attr(CUDA.DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR),
                         max_threads_per_sm = attr(CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR),
                         max_blocks_per_sm = attr(CUDA.DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR),
                         async = TUNE_ASYNC, max_tuple_splat = min(MAX_TUPLE_SPLAT, typemax(Int32)))
    MODEL_GPU[] = gpu
end

# The model's order, with every RANDOM_EVERY-th configuration from the random order. Its
# length is that of the whole space (as tune.jl reports coverage); configurations it yields
# twice are skipped by tune.jl.
# Revision 3 (see MODEL-ORDER.md): every 3rd configuration comes from the random order, and
# those random configurations are drawn first from the ones the model estimates within
# MODEL_FILTER (GK_MODEL_FILTER, default 3) times its best estimate; only when the random order
# has no more of those does it continue with the rest of the space (in a new random order).
const RANDOM_EVERY = ModelOrder.REVISION >= 3 ? 3 : 10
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
function model_order(problem)
    get!(MODEL_ORDERS, problem.name) do
        gpu = model_gpu()
        t = @elapsed candidates = ModelOrder.ordered_candidates(
            problem.name, [problem.extents...];
            kernels = KERNEL_STRINGS, split_k_values = split_k_values(problem),
            indexing_values = INDEXING_VALUES, edge_values = EDGE_VALUES, swizzles = SWIZZLES,
            gpu, valid = c -> precheck_config(c; max_shmem = gpu.smem_per_block) === nothing)
        @info "Cost model: $(length(candidates)) configurations of $(problem.name) in order, in $(round(t; digits = 1)) s"
        (candidates, t)
    end
end

function Base.iterate(it::ModelOrderIterator, state = nothing)
    if state === nothing
        candidates, _ = model_order(it.problem)
        p = ModelOrder.Problem(it.problem.name, collect(it.problem.extents))
        # the best estimate (the first candidate's: the order starts with the lowest estimate)
        best = isempty(candidates) ? Inf : ModelOrder.score(first(candidates); gpu = model_gpu(), problem = p)
        # random phase 1: filtered by the model; phase 2: the rest, in a new random order
        state = (candidates, 1, 0, (1, it.random, nothing), (p, best))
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
            return r[1], (candidates, i, n, (phase, random, rstate), (p, best))
        end
    end
    return candidates[i], (candidates, i + 1, n, (phase, random, rstate), (p, best))
end

function random_config_iterator(problem)
    param_product = shuffle_product(
        2 .^ (3:9),
        2 .^ (3:9),
        2 .^ (3:7),
        2 .^ (0:3),
        2 .^ (0:3),
        [(16, 16, 16), (8, 32, 16), (32, 8, 16)],
        KERNEL_STRINGS,
        split_k_values(problem),
        INDEXING_VALUES,
        EDGE_VALUES,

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

        is_A_col_major,
        is_B_col_major,
        is_D_col_major,
        PERM_M,
        PERM_N,
        PERM_K,

        cta_swizzle_str
    ) for (
        BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
        (OP_M, OP_N, OP_K), kernel_str, SPLIT_K, INDEXING, EDGE, is_A_col_major,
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
    job = CUDA.GPUCompiler.CompilerJob(
        CUDA.GPUCompiler.methodinstance(typeof(identity), Tuple{Int}),
        CUDA.compiler_config(nothing; cap = v"8.0"))
    CUDA.GPUCompiler.inference_params(job).max_tuple_splat
catch err
    @warn "Could not read GPUCompiler's max_tuple_splat; assuming Julia's default of 32" exception = err
    32
end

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
function precheck_config(config; max_shmem)
    (; BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M, OP_N, OP_K, kernel_str) = config
    SPLIT_K = hasproperty(config, :SPLIT_K) ? config.SPLIT_K : 1
    INDEXING = hasproperty(config, :INDEXING) ? config.INDEXING : "default"
    EDGE = hasproperty(config, :EDGE) ? config.EDGE : "pad"
    warps = WARPS_M * WARPS_N
    rejected = "config_error_during_prepare"

    # get_config: the block shape is too small
    (BLOCK_M * BLOCK_K < 128 || BLOCK_K * BLOCK_N < 128 || BLOCK_K < 8) && return rejected
    # get_config: mismatch between the block shape and the operator shape
    (BLOCK_M < 2 * OP_M || BLOCK_N < 2 * OP_N || BLOCK_K < OP_K) && return rejected
    # get_config: at least one element per thread for copying A, B and C
    (BLOCK_M * BLOCK_K < 32 * warps || BLOCK_K * BLOCK_N < 32 * warps ||
     BLOCK_M * BLOCK_N < 32 * warps) && return rejected
    # get_config: the warp tile (BLOCK ÷ WARPS) must be a multiple of the operator shape
    warp_m, warp_n = BLOCK_M ÷ WARPS_M, BLOCK_N ÷ WARPS_N
    (warp_m == 0 || warp_n == 0 || warp_m % OP_M != 0 || warp_n % OP_N != 0) && return rejected
    # plan_matmul: the pipelined kernel needs at least two stages
    (kernel_str == "pipelined" && BLOCK_K < 2 * OP_K) && return rejected
    # createGETTContractionPlan: known edge handling. The tensors are padded as `prepare` pads
    # them: with partial edge tiles only K is (setUpGETTKernel also requires M and N to be
    # multiples of the copy tiles, which is left to the worker: in the TCCG suite they are)
    EDGE in ("pad", "partial") || return rejected
    multiples = Configs.padding_multiples(BLOCK_M, BLOCK_N, BLOCK_K, EDGE)
    # plan_matmul: split-K needs singlestage or an async kernel, and at most one part per K-tile
    if SPLIT_K != 1
        kernel_str in ("pipelined", "pipelined_ng") && return rejected
        modes = [parse.(Int, split(m, '.')) for m in split(config.name, '-')]
        padded = Configs.pad_extents(config.extents, modes, multiples)
        k_tiles = prod(padded[intersect(modes[2], modes[3])]) ÷ BLOCK_K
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
        modes = [parse.(Int, split(m, '.')) for m in split(config.name, '-')]
        padded = Configs.pad_extents(config.extents, modes, multiples)
        any(m -> prod(padded[m]) > typemax(Int32), modes) && return rejected
    end
    # plan_matmul: shared memory. A and B are Float16, D is Float32. The shared layouts of A
    # and B are padded by 8 elements along their contiguous dimension (M or K for A, K or N for
    # B, as the tensor is column- or row-major); without the layout, a lower bound. (With the
    # padding, this caught all 3,700 configurations rejected for their shared memory on a
    # compilation worker in the 28 November sweep, and none of the 42,140 that compiled.)
    stages = kernel_str == "pipelined_ng" ? 2 :
             startswith(kernel_str, "pipelined_async_") ? async_stages(kernel_str) : 1
    pad_a, pad_b = 0, 0
    if hasproperty(config, :is_A_col_major) && hasproperty(config, :is_B_col_major)
        pad_a = 8 * (config.is_A_col_major ? BLOCK_K : BLOCK_M)
        pad_b = 8 * (config.is_B_col_major ? BLOCK_N : BLOCK_K)
    end
    shmem = max(4 * BLOCK_M * BLOCK_N,
                stages * 2 * (BLOCK_M * BLOCK_K + pad_a + BLOCK_K * BLOCK_N + pad_b))
    shmem > max_shmem && return rejected

    # plan_matmul: the async kernels copy A or B (at least one) with cp.async, which needs a
    # non-strided GETT layout (the vectorised dimension starts with the tensor's stride-1 mode)
    # and 4, 8 or 16 bytes per thread. (This caught 16,838 of the 19,158 configurations
    # rejected on a compilation worker in the 28 November sweep, and none that compiled.)
    if startswith(kernel_str, "pipelined_async_") && hasproperty(config, :PERM_M) && hasproperty(config, :name)
        p = ModelOrder.Problem(config.name, collect(config.extents))
        _, A, B = p.modes
        nA = min(8, BLOCK_M * BLOCK_K ÷ (32 * warps)); nB = min(8, BLOCK_K * BLOCK_N ÷ (32 * warps))
        dimsA = config.is_A_col_major ? ModelOrder.positions(A, collect(config.PERM_M)) :
                                        ModelOrder.positions(A, collect(config.PERM_K))
        dimsB = config.is_B_col_major ? ModelOrder.positions(B, collect(config.PERM_K)) :
                                        ModelOrder.positions(B, collect(config.PERM_N))
        async_a = dimsA[1] == 1 && nA in (2, 4, 8)
        async_b = dimsB[1] == 1 && nB in (2, 4, 8)
        (async_a || async_b) || return rejected
    end

    # more accumulator fragments per warp than MAX_TUPLE_SPLAT do not compile
    (warp_m ÷ OP_M) * (warp_n ÷ OP_N) > MAX_TUPLE_SPLAT && return "compilation_error"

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
    print(io, ", $(row.OP_M)×$(row.OP_N)×$(row.OP_K) operator")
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
    kernel = kernel_string_to_function(row.kernel_str)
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

    (; BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M, OP_N, OP_K, kernel,
       is_A_col_major, is_B_col_major, is_D_col_major, PERM_M, PERM_N, PERM_K, cta_swizzle, SPLIT_K,
       INDEXING, EDGE)
end

function kernel_string_to_function(str)
    if str == "singlestage"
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

    write_best_configs_csv(best_configs, joinpath(@__DIR__, "$(name(device())).csv"))
end

# One line per problem: our best time and both cuTENSOR times (minimum over the samples, in µs),
# our performance relative to each (pct_of_cutensor_gett is the plot's bar), and cuTENSOR's own
# choice relative to GETT forced (the plot's marker). Higher is faster throughout. (The kernels
# cuTENSOR ran are in baseline-data.bin.)
function write_best_configs_csv(best_configs, path)
    us(times) = round(1e6 * minimum(times); digits = 2)
    pct(ours, theirs) = round(100 * minimum(theirs) / minimum(ours); digits = 1)
    cols = [:kernel_str, :SPLIT_K, :INDEXING, :EDGE, :BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N]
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
