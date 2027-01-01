# A model-guided search order for the tuner (GK_STRATEGY=model): see tuning/MODEL-ORDER.md.
#
# This file has no dependencies beyond Base, so that it can also be used without a GPU (e.g.
# by tuning/replay-order.jl). Revision 1 uses no measured times: only the contraction, the code
# base's rules for which configurations are valid and how they copy data, and properties of the
# GPU. Revision 2 adds a few factors calibrated on measurements of the TCs that were not held
# out; revisions 3 and 4 (the default) refine the estimate (see MODEL-ORDER.md).

module ModelOrder

export GPUInfo, ada_6000, ordered_candidates, estimate

# ------------------------------------------------------------------------------------------
# The GPU

Base.@kwdef struct GPUInfo
    sms::Int = 142                      # multiprocessors
    smem_per_sm::Int = 102400           # bytes of shared memory per SM
    smem_per_block::Int = 101376        # bytes of shared memory a block can use (opt-in)
    regs_per_sm::Int = 65536
    max_threads_per_sm::Int = 1536
    max_blocks_per_sm::Int = 24
    async::Bool = true                  # cp.async (sm_80 or later)
    max_tuple_splat::Int = 32           # GPUCompiler's limit on accumulator fragments per warp
    # generic throughput ratios of an Ada/Ampere SM, per cycle
    tensor_macs::Float64 = 256.0        # FP16 multiply-adds with FP32 accumulation
    global_bytes::Float64 = 14.0        # share of the L2 bandwidth
    shared_bytes::Float64 = 128.0
    # bytes of DRAM bandwidth per SM-clock cycle for the whole GPU (RTX 6000 Ada: 960 GB/s at
    # 2.5 GHz), for the permutations of pre-permuted operands (PERMUTE)
    dram_bytes::Float64 = 384.0
end

const ada_6000 = GPUInfo()

# ------------------------------------------------------------------------------------------
# Padding, as configs/configs.jl's pad_extents (copied, so that this file stands alone)

function two_factors(n::Integer)
    r = 0
    while n % 2 == 0
        r += 1
        n ÷= 2
    end
    r
end

increase_two_factor(n) = (m = 2^(two_factors(n) + 1); cld(n, m) * m)

function power_two_sequence(start, multiple)
    s = [start]
    while s[end] % multiple != 0
        push!(s, increase_two_factor(s[end]))
    end
    s
end

function minimal_padding(extents, multiple)
    # as Configs.find_minimal_padding: with a block dimension that is not a power of two, every
    # extent is padded to a multiple of some divisor of it
    if !ispow2(multiple)
        divisors = filter(d -> multiple % d == 0, 1:multiple)
        res = [x for x in Iterators.product((unique(cld(e, d) * d for d in divisors) for e in extents)...)
               if prod(x) % multiple == 0]
        return res[argmin(map(prod, res))]
    end
    res = collect(Iterators.filter(x -> prod(x) % multiple == 0,
                                   Iterators.product(power_two_sequence.(extents, multiple)...)))
    _, idx = findmin(prod, res)
    res[idx]
end

function pad_extents(extents, modes, multiples)
    padded = [extents...]
    for (i1, i2, multiple) in ((1, 2, multiples.M), (3, 2, multiples.K), (1, 3, multiples.N))
        sel = intersect(modes[i1], modes[i2])
        isempty(sel) && continue
        padded[sel] .= minimal_padding(padded[sel], multiple)
    end
    padded
end

# ------------------------------------------------------------------------------------------
# The contraction

struct Problem
    name::String
    extents::Vector{Int}
    modes::Vector{Vector{Int}}       # D, A, B
    Mmodes::Vector{Int}
    Nmodes::Vector{Int}
    Kmodes::Vector{Int}
end

function Problem(name::AbstractString, extents)
    modes = [parse.(Int, split(m, '.')) for m in split(name, '-')]
    D, A, B = modes
    Problem(String(name), collect(Int, extents), modes, intersect(D, A), intersect(D, B), intersect(A, B))
end

# Pre-permuted operands (the configurations' PERMUTE, ALGO_TGETT in src/tensors/contraction.jl):
# with "A", "B" or "AB", that operand is first permuted into GEMM order, A as (M modes, K modes)
# and B as (K modes, N modes), M and N in D's order and K in A's (Tensors.gemm_order). The GETT
# kernel then sees the permuted problem; the permutation itself reads and writes the operand
# once, at about 80% of the DRAM bandwidth (a plain copy reached 78-88% on an RTX 2080 Ti and
# an RTX 4070, 2 December 2026).
const PERMUTE_EFFICIENCY = 0.8
function permuted_problem(p::Problem, permute::AbstractString)
    permute == "none" && return p
    D, A, B = p.modes
    M = filter(in(A), D); N = filter(in(B), D); K = filter(in(B), A)
    # (a t after the operand: transposed, Tensors.gemm_order)
    A2 = occursin("At", permute) ? vcat(K, M) : occursin('A', permute) ? vcat(M, K) : A
    B2 = occursin("Bt", permute) ? vcat(N, K) : occursin('B', permute) ? vcat(K, N) : B
    Problem(join(join.([D, A2, B2], '.'), '-'), p.extents)
end
# Measured permutations: the tuner times Tensors.permute_tensor! on each operand of a problem
# before its clock starts (tuning/tune.jl, measure_permutations), and the model then uses those
# times instead of the estimate above: problem name => "A" or "B" => (μs, elements of the
# measured tensor, SM clock in MHz during the measurement). Our permutation kernel ran 2-9 times
# slower than a copy at first (3 December 2026), which made the estimate rank permuted
# configurations too high and cost TC19 and TC20 part of their sweep time.
const MEASURED_PERMUTE = Dict{String, Dict{String, NTuple{3, Float64}}}()

# the cycles the permutations take (`padded`: the padded extents, per mode)
function permute_cycles(p::Problem, permute::AbstractString, padded, gpu::GPUInfo; elsize = 2)
    permute == "none" && return 0.0
    D, A, B = p.modes
    measured = get(MEASURED_PERMUTE, p.name, nothing)
    estimated = 0           # elements of the operands without a measurement
    cycles = 0.0            # of the operands with one, scaled to the padded size
    for (op, modes) in (("A", A), ("B", B))
        occursin(op, permute) || continue
        elements = prod(padded[modes])
        m = measured === nothing ? nothing : get(measured, op, nothing)
        if m === nothing
            estimated += elements
        else
            us, measured_elements, mhz = m
            cycles += us * mhz * elements / measured_elements
        end
    end
    (estimated == 0 ? 0.0 : 2 * estimated * elsize / (gpu.dram_bytes * PERMUTE_EFFICIENCY)) + cycles
end
# the PERMUTE values worth trying: an operand already in GEMM order is never permuted
function permute_options(p::Problem, values)
    D, A, B = p.modes
    filter(collect(values)) do v
        v == "none" && return true
        q = permuted_problem(p, v)
        (!occursin('A', v) || q.modes[2] != A) && (!occursin('B', v) || q.modes[3] != B)
    end
end

# ------------------------------------------------------------------------------------------
# How the GETT layouts copy a tensor (src/tensors/gett.jl, the override path of
# createGETTContractionPlan, and src/config.jl's copy tile heuristics)

# tensor positions of the modes, in the given order
positions(tensor_modes, ordered_modes) = [findfirst(==(m), tensor_modes) for m in ordered_modes]

# the leading run of memory-adjacent modes of a dimension (positions in a column-major
# tensor with these extents), as GETTLayout.copy_tile_crossing computes it
function leading_run(pos, ext)
    stride(p) = prod(@view ext[1:p-1]; init = 1)
    run = ext[pos[1]]
    for j in 2:length(pos)
        stride(pos[j]) == stride(pos[j-1]) * ext[pos[j-1]] || break
        run *= ext[pos[j]]
    end
    run
end

# Efficiency of copying one operand: returns (efficiency, valid). `dims` are the tensor
# positions of the modes of the copied (vector) dimension in layout order, `n` the elements
# of a thread's copy, `wv` the elements a warp covers along that dimension.
function copy_efficiency(dims, ext, unpadded_ext, n, wv, partial::Bool; elsize = 2)
    run = leading_run(dims, ext)
    n > 1 && run % n != 0 && return (0.0, false)      # would cross a mode boundary
    strided = dims[1] != 1
    strided && return (0.25, true)
    seg = min(run, wv) * elsize
    misaligned = (run * elsize) % 32 != 0
    eff = seg / (32 * cld(seg, 32) + (misaligned ? 16 : 0))
    if partial && (unpadded_ext[dims[1]] * elsize) % 32 != 0
        eff *= 0.9
    end
    (min(eff, 1.0), true)
end

# Revision 3: a strided copy (the copied dimension's first mode is not the tensor's stride-1
# mode) loads or stores element by element, so its cost depends on how many 32-byte sectors
# the warp's copy tile touches: none of its elements may share a sector, or the following
# modes of the copied dimension, or the other dimension, may bring memory-adjacent elements
# together (as for TCCG TC8's D, column-major with M ordered [5, 1, 3, 4]). Revision 1 rated
# every strided copy 1/4. Now the rating is 1/8 times the sector efficiency (the bytes used /
# the bytes of the sectors touched) relative to the worst case of one element per sector,
# capped at revision 1's 1/4: strided copies never look better than before (on the TCs that
# were not held out, they are slower than estimated), but the model can now tell them apart.
# Chosen with a layout study (tuning/layout-study.jl): on 16 good structures of TCs 9, 10, 11,
# 19, 27 and 28 the best 4 layouts by estimate still include the fastest; on 3 of TC8 they now
# do (before: 3.9-4.1 times slower than the fastest).
const STRIDED_BASE = 0.125
const STRIDED_CAP = 0.25
# A cache per task: ordered_candidates ranks on several threads, and one cache behind a lock
# made the threads wait for each other so much that ranking TCCG TC14 took over an hour
# (instead of under a minute on one thread). The cache only saves work, the values are the same.
sector_cache() = get!(() -> Dict{Any, Float64}(), task_local_storage(), :model_order_sector_cache)::Dict{Any, Float64}
function sector_efficiency(vec_dims, other_dims, ext, wv, wo; elsize = 2)
    key = (vec_dims, other_dims, Tuple(ext), wv, wo)
    cache = sector_cache()
    cached = get(cache, key, nothing)
    cached === nothing || return cached
    value = let
        function offsets(dims, count)
            strides = [prod(@view ext[1:q-1]; init = 1) for q in dims]
            exts = [ext[q] for q in dims]
            out = Vector{Int}(undef, count)
            for v in 0:count-1
                off, rest = 0, v
                for (e, st) in zip(exts, strides)
                    off += (rest % e) * st
                    rest ÷= e
                end
                out[v+1] = off
            end
            out
        end
        ov, oo = offsets(vec_dims, wv), offsets(other_dims, wo)
        sectors = Set{Int}(((a + b) * elsize) ÷ 32 for a in ov for b in oo)
        wv * wo * elsize / (32 * length(sectors))
    end
    cache[key] = value
    value
end
strided_efficiency(vec_dims, other_dims, ext, wv, wo) =
    min(STRIDED_CAP, STRIDED_BASE * sector_efficiency(vec_dims, other_dims, ext, wv, wo) / (2 / 32))

# adjacent_elements(num, (d1, d2), col_major): the elements along d1 and d2
function adjacent(num, d1, d2, col_major)
    span = min(num, col_major ? d1 & -d1 : d2 & -d2)
    return col_major ? (span, num ÷ span) : (num ÷ span, span)
end

# ------------------------------------------------------------------------------------------
# Kernels

# <kernel>_sliced_<n> (Kernel.matmul_singlestage_sliced, Kernel.matmul_sliced): the kernel with C
# and D passed through shared memory in n slices: its main loop is the base kernel's, its C and
# D tiles in shared memory are n times smaller
# (Without allocating: the model asks these for every structure and layout it ranks, and
# splitting the strings took a quarter of the ranking's time, 3 December 2026.)
is_sliced(k) = occursin("_sliced_", k)
# the number after a string's last `sep`
last_number(str, sep) = parse(Int, SubString(str, nextind(str, findlast(sep, str))))
slices(k) = is_sliced(k) ? last_number(k, '_') : 1
# <kernel>_direct (Kernel.matmul_direct): the kernel with C and D straight between the registers
# and global memory (mma.sync only). The model has no term for it: estimated as its base kernel.
is_direct(k) = endswith(k, "_direct")
base_kernel(k) = is_direct(k) ? base_kernel(SubString(k, 1, lastindex(k) - length("_direct"))) :
                 is_sliced(k) ? SubString(k, 1, prevind(k, first(findlast("_sliced_", k)))) : k
kernel_stages(k) = (b = base_kernel(k); b == "pipelined_ng" ? 2 :
                    startswith(b, "pipelined_async_") ? last_number(b, '_') : 1)
is_async(k) = startswith(k, "pipelined_async_")
double_buffered(k) = (b = base_kernel(k); b in ("pipelined", "pipelined_ng") || startswith(b, "pipelined_async_db_"))
overlaps(k) = base_kernel(k) != "singlestage"
needed_warps(k) = base_kernel(k) == "singlestage" ? 16 : startswith(k, "pipelined_async_db_") ? 4 : 8
# how many K-tiles ahead a kernel loads (to hide the latency of global memory), and its
# barriers per K-tile
prefetch_depth(k) = base_kernel(k) == "singlestage" ? 1 : is_async(k) ? kernel_stages(k) - 1 : 2
barriers(k) = (b = base_kernel(k); b == "singlestage" ? 2 : b == "pipelined" ? 3 : b == "pipelined_ng" ? 2 : 1)
const GLOBAL_LATENCY = 600.0    # cycles, an L2 hit
const BARRIER_CYCLES = 40.0

# The model's revision (see MODEL-ORDER.md): 4 (the default since 22 December 2026), 3, 2 or 1
# (GK_MODEL_REVISION).
const REVISION = parse(Int, get(ENV, "GK_MODEL_REVISION", "4"))
REVISION in (1, 2, 3, 4) || error("GK_MODEL_REVISION must be 1, 2, 3 or 4, not $REVISION")

# Revision 2: factors calibrated on the TCs that were not held out (9-14, 19-30; 8,936
# configurations timed in the 28 November 2026 sweep, robust regression of log(measured /
# estimated time) with an offset per TC): the time of each kernel relative to singlestage's,
# partial edge tiles, and no overhead for default indexing.
const KERNEL_FACTOR_REV2 = Dict("singlestage" => 1.0, "pipelined" => 1.938, "pipelined_ng" => 2.223,
                                "pipelined_async_2" => 1.788, "pipelined_async_3" => 1.788, "pipelined_async_4" => 1.788,
                                "pipelined_async_db_2" => 2.370, "pipelined_async_db_3" => 2.370, "pipelined_async_db_4" => 2.370)
const PARTIAL_FACTOR_REV2 = 0.868
# GK_MODEL_FACTORS=file (20 December 2026): these factors for another GPU, from a file of
# `name = value` lines (a kernel as in KERNEL_FACTOR_REV2, or `partial`), as
# tuning/calibrate-factors.jl writes them; kernels the file leaves out keep revision 2's factor.
# A relative path that does not exist is taken relative to this directory (as the tuner's own
# files for the GPUs it has them for, model-factors/*.txt; see wmma-contraction.jl). A line
# `throughputs = tensor,shared,global` gives the throughputs the factors were fitted with
# (`throughputs`; the tuner takes them unless GK_MODEL_THROUGHPUTS is set).
const MODEL_FACTORS = let f = get(ENV, "GK_MODEL_FACTORS", ""), d = copy(KERNEL_FACTOR_REV2), pf = PARTIAL_FACTOR_REV2, t = nothing
    if !isempty(f) && !isfile(f) && !isabspath(f) && isfile(joinpath(@__DIR__, f))
        f = joinpath(@__DIR__, f)
    end
    if !isempty(f)
        isfile(f) || error("GK_MODEL_FACTORS: no file $f")
        for l in eachline(f)
            mt = match(r"^\s*throughputs\s*=\s*([0-9.eE+-]+\s*,\s*[0-9.eE+-]+\s*,\s*[0-9.eE+-]+)\s*$", l)
            if mt !== nothing
                t = replace(mt[1], r"\s" => "")
                continue
            end
            m = match(r"^\s*([A-Za-z0-9_]+)\s*=\s*([0-9.eE+-]+)\s*$", l)
            m === nothing && continue
            v = parse(Float64, m[2])
            v > 0 || error("GK_MODEL_FACTORS: $(m[1]) = $v in $f")
            if m[1] == "partial"
                pf = v
            else
                haskey(d, m[1]) || error("GK_MODEL_FACTORS: no kernel $(m[1]) (in $f)")
                d[m[1]] = v
            end
        end
    end
    (; kernel = d, partial = pf, file = isempty(f) ? nothing : f, throughputs = t)
end
# (async kernels of more stages than were calibrated: as those of 4)
function kernel_factor(k)
    REVISION == 1 && return 1.0
    b = String(base_kernel(k))
    haskey(MODEL_FACTORS.kernel, b) && return MODEL_FACTORS.kernel[b]
    return MODEL_FACTORS.kernel[replace(b, r"^(pipelined_async_(?:db_)?)\d+$" => s"\g<1>4")]
end

# Revision 3: the estimate of registers per thread no longer rejects a structure (it rejected
# TCCG TC28's two fastest structures, with 4 x 8 warps, which run fine); a structure over it
# is estimated as if one block fits per SM, and 20% slower.
const SOFT_REGISTER_FACTOR = 1.2
register_soft(s, gpu) = registers(s) > 255 || registers(s) * 32 * s.WM * s.WN > gpu.regs_per_sm
partial_factor(edge) = REVISION == 1 || edge == "pad" ? 1.0 : MODEL_FACTORS.partial
# the multiples the tensors are padded to (as configs.jl's padding_multiples)
edge_multiples(edge, BM, BN, BK) = edge == "partialk" ? (M = 1, N = 1, K = 1) :
                                   edge == "partial" ? (M = 1, N = 1, K = BK) : (M = BM, N = BN, K = BK)
indexing_overhead(indexing) = REVISION == 1 && indexing == "default" ? 1.10 : 1.0

# ------------------------------------------------------------------------------------------
# The structural part of a configuration, and its estimate apart from the layout

# What the model needs of a kernel string, worked out once per structure rather than from the
# string for every layout it estimates (the string functions above took a quarter of the
# ranking's time, 3 December 2026)
struct KernelTraits
    base::String; slices::Int; stages::Int
    async::Bool; double_buffered::Bool; overlaps::Bool; staging::Bool
    needed_warps::Int; prefetch_depth::Int; barriers::Int; factor::Float64
end
KernelTraits(k::AbstractString) =
    KernelTraits(String(base_kernel(k)), slices(k), kernel_stages(k), is_async(k), double_buffered(k), overlaps(k),
                 base_kernel(k) in ("pipelined", "pipelined_ng"), needed_warps(k), prefetch_depth(k), barriers(k),
                 kernel_factor(k))

struct Structure
    BM::Int; BN::Int; BK::Int; WM::Int; WN::Int
    OPM::Int; OPN::Int; OPK::Int
    kernel::String; split_k::Int; indexing::String; edge::String
    traits::KernelTraits
end
Structure(BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge) =
    Structure(BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge, KernelTraits(kernel))

# a candidate while ranking: (estimate, index of its structure and permutation in the work
# list, index of its layout, index of its swizzle)
const CompactCandidate = Tuple{Float64, Int32, Int32, Int16}

# the copy efficiencies of the layouts, per task (see rank_item in ordered_candidates)
mutable struct EfficiencyCache
    prefix::NTuple{5, Int}
    efficiencies::Dict{Tuple{String, String, Int32}, NTuple{3, Float64}}
end
efficiency_cache() = get!(() -> EfficiencyCache((0, 0, 0, 0, 0), Dict{Tuple{String, String, Int32}, NTuple{3, Float64}}()),
                          task_local_storage(), :model_order_efficiency_cache)::EfficiencyCache

# GK_MODEL_THREADS=0: rank on one thread even when Julia has several
const THREADED = get(ENV, "GK_MODEL_THREADS", "1") != "0"

# validity as the tuner's pre-check decides it (tuning/wmma-contraction.jl), for the parts
# that do not depend on the layout
function structure_valid(s::Structure, p::Problem, gpu::GPUInfo, padded)
    warps = s.WM * s.WN
    (s.BM * s.BK < 128 || s.BK * s.BN < 128 || s.BK < 8) && return false
    (s.BM < 2 * s.OPM || s.BN < 2 * s.OPN || s.BK < s.OPK) && return false
    (s.BM * s.BK < 32 * warps || s.BK * s.BN < 32 * warps || s.BM * s.BN < 32 * warps) && return false
    wm, wn = s.BM ÷ s.WM, s.BN ÷ s.WN
    (wm == 0 || wn == 0 || wm % s.OPM != 0 || wn % s.OPN != 0) && return false
    (s.traits.base == "pipelined" && s.BK < 2 * s.OPK) && return false
    (s.traits.async && !gpu.async) && return false
    if is_sliced(s.kernel)
        # every fragment must lie in one slice; no split-K
        (s.BN % s.traits.slices != 0 || (s.BN ÷ s.traits.slices) % s.OPN != 0 || s.split_k != 1) && return false
    end
    # partial K tiles: only where K is not a multiple of BLOCK_K (elsewhere the same as partial
    # edge tiles), and K a multiple of the copies along K (8 elements at most)
    if s.edge == "partialk"
        K = prod(padded[p.Kmodes])
        (K % s.BK == 0 || K % 8 != 0) && return false
    end
    if s.split_k != 1
        s.kernel in ("pipelined", "pipelined_ng") && return false
        k_tiles = cld(prod(padded[p.Kmodes]), s.BK)
        s.split_k > k_tiles && return false
    end
    s.indexing == "lean32" && any(m -> prod(padded[m]) > typemax(Int32), p.modes) && return false
    shared_bytes(s) > gpu.smem_per_block && return false
    (wm ÷ s.OPM) * (wn ÷ s.OPN) > gpu.max_tuple_splat && return false
    if REVISION < 3
        registers(s) > 255 && return false
        registers(s) * 32 * warps > gpu.regs_per_sm && return false
    end
    true
end

# the pre-check's lower bound of the kernel's shared memory, with the padding of the shared
# layouts (8 elements per column)
shared_bytes(s::Structure) = max(4 * s.BM * s.BN ÷ s.traits.slices,
                                 s.traits.stages * 2 * ((s.BM + 8) * s.BK + s.BK * (s.BN + 8)))

# registers per thread: accumulators, fragments of A and B (twice when double-buffered), the
# pipelined kernels' staging registers for the next K-tile, and a base for addresses etc.
function registers(s::Structure)
    warps = s.WM * s.WN
    wm, wn = s.BM ÷ s.WM, s.BN ÷ s.WN
    acc = wm * wn ÷ 32
    frags = (wm * s.OPK + wn * s.OPK) ÷ 64
    s.traits.double_buffered && (frags *= 2)
    staging = s.traits.staging ? (s.BM * s.BK + s.BK * s.BN) ÷ (2 * 32 * warps) : 0
    r = acc + frags + staging + 40
    8 * cld(r, 8)
end

function resident_blocks(s::Structure, gpu::GPUInfo)
    threads = 32 * s.WM * s.WN
    by_smem = gpu.smem_per_sm ÷ (shared_bytes(s) + 1024)
    by_regs = REVISION < 3 ? gpu.regs_per_sm ÷ (registers(s) * threads) :
                             max(1, gpu.regs_per_sm ÷ (min(registers(s), 255) * threads))
    by_threads = gpu.max_threads_per_sm ÷ threads
    max(0, min(by_smem, by_regs, by_threads, gpu.max_blocks_per_sm))
end

# the estimated time of a configuration, given its copy efficiencies (A, B, D)
function estimate(s::Structure, p::Problem, gpu::GPUInfo, padded, effA, effB, effD)
    warps = s.WM * s.WN
    M = prod(padded[p.Mmodes]); N = prod(padded[p.Nmodes]); K = prod(padded[p.Kmodes])
    tiles = cld(M, s.BM) * cld(N, s.BN) * s.split_k
    per_sm = cld(tiles, gpu.sms)

    k_part = cld(cld(K, s.split_k), s.BK) * s.BK
    compute = s.BM * s.BN / gpu.tensor_macs
    shared = warps * 2 * (s.BM ÷ s.WM + s.BN ÷ s.WN) / gpu.shared_bytes
    globl = (2 * s.BM / effA + 2 * s.BN / effB) / gpu.global_bytes
    core = max(compute, shared)

    r = resident_blocks(s, gpu)
    r == 0 && return Inf
    r_eff = min(r, per_sm)
    # per K-tile: the larger of the tensor-core, shared-memory and global-memory time (for
    # singlestage, which does not overlap its own copies, plus the part other resident blocks
    # cannot hide), and of the latency of global memory, as far as loading ahead and other
    # resident blocks hide it; plus the barriers
    work = s.BK * max(core, globl)
    s.traits.overlaps || (work += s.BK * min(core, globl) / r_eff)
    tile = max(work, GLOBAL_LATENCY / (s.traits.prefetch_depth * r_eff)) + s.traits.barriers * BARRIER_CYCLES
    if REVISION >= 4
        # Revision 4 (21 December 2026): the kernel's factor on its main loop only (the prologue
        # and epilogue are the same for every kernel), the first K-tile's load counted once (in
        # the loop), and its latency shared by the blocks resident on the SM. For a short K (one
        # or two K-tiles, as TCCG TC31-48), revision 3 charged a pipelined kernel its factor
        # (1.4-1.8 on the A100 and H100) on the whole block and the first K-tile twice, and
        # rated their winners 1.6-2.3 times slower than its favourites (MODEL-ORDER.md)
        block = (k_part ÷ s.BK) * tile * s.traits.factor
        block += GLOBAL_LATENCY / r_eff                             # prologue: the first K-tile's latency
    else
        block = (k_part ÷ s.BK) * tile
        block += s.BK * globl + GLOBAL_LATENCY                      # prologue: the first K-tile
    end
    block += 2 * s.BM * s.BN / effD / gpu.global_bytes              # epilogue: storing D
    s.split_k > 1 && (block += 8 * s.BM * s.BN / gpu.global_bytes)  # partial tiles' round trip

    hiding = min(1.0, r_eff * warps / s.traits.needed_warps)
    overhead = indexing_overhead(s.indexing) * (REVISION >= 4 ? 1.0 : s.traits.factor) * partial_factor(s.edge)
    REVISION >= 3 && register_soft(s, gpu) && (overhead *= SOFT_REGISTER_FACTOR)
    per_sm * block / hiding * overhead
end

swizzle_factor(str) = 1 + 0.005 * log2(last_number(str, '-'))

# the estimated time of a structure with a layout (Inf if the layout is invalid)
function layout_estimate(s::Structure, p::Problem, gpu::GPUInfo, padded, a_col, b_col, d_col, pM, pN, pK)
    e = layout_efficiencies(s, p, padded, a_col, b_col, d_col, pM, pN, pK)
    e === nothing && return Inf
    estimate(s, p, gpu, padded, e...)
end

# the copy efficiencies of A, B and D of a structure with a layout (nothing if the layout is
# invalid): they depend on the block shape, the number of warps and the edge handling, not on
# the kernel, split-K, indexing or operator shape
function layout_efficiencies(s::Structure, p::Problem, padded, a_col, b_col, d_col, pM, pN, pK)
    D, A, B = p.modes
    BM, BN, BK = s.BM, s.BN, s.BK
    warps = s.WM * s.WN
    nA = min(8, BM * BK ÷ (32 * warps)); nB = min(8, BK * BN ÷ (32 * warps)); nC = min(8, BM * BN ÷ (32 * warps))
    partial = s.edge != "pad"
    Mtot = prod(padded[p.Mmodes]); Ntot = prod(padded[p.Nmodes])
    # A: (M, K); B: (K, N); D: (M, N)
    tA = adjacent(nA, BM, BK, a_col); wA = adjacent(32 * nA, BM, BK, a_col)
    effA, okA = a_col ? copy_efficiency(positions(A, pM), padded, p.extents, tA[1], wA[1], partial) :
                        copy_efficiency(positions(A, pK), padded, p.extents, tA[2], wA[2], partial)
    okA || return nothing
    tB = adjacent(nB, BK, BN, b_col); wB = adjacent(32 * nB, BK, BN, b_col)
    effB, okB = b_col ? copy_efficiency(positions(B, pK), padded, p.extents, tB[1], wB[1], partial) :
                        copy_efficiency(positions(B, pN), padded, p.extents, tB[2], wB[2], partial)
    okB || return nothing
    tD = adjacent(nC, BM, BN, d_col); wD = adjacent(32 * nC, BM, BN, d_col)
    effD, okD = d_col ? copy_efficiency(positions(D, pM), padded, p.extents, tD[1], wD[1], partial) :
                        copy_efficiency(positions(D, pN), padded, p.extents, tD[2], wD[2], partial)
    okD || return nothing
    # revision 3: strided copies rated by the 32-byte sectors a warp's copy tile touches
    if REVISION >= 3
        vA, oA = a_col ? (positions(A, pM), positions(A, pK)) : (positions(A, pK), positions(A, pM))
        vB, oB = b_col ? (positions(B, pK), positions(B, pN)) : (positions(B, pN), positions(B, pK))
        vD, oD = d_col ? (positions(D, pM), positions(D, pN)) : (positions(D, pN), positions(D, pM))
        vA[1] != 1 && (effA = strided_efficiency(vA, oA, padded, a_col ? wA[1] : wA[2], a_col ? wA[2] : wA[1]))
        vB[1] != 1 && (effB = strided_efficiency(vB, oB, padded, b_col ? wB[1] : wB[2], b_col ? wB[2] : wB[1]))
        vD[1] != 1 && (effD = strided_efficiency(vD, oD, padded, d_col ? wD[1] : wD[2], d_col ? wD[2] : wD[1]))
    end
    # partial edge tiles: M and N must be multiples of the copy tiles
    if partial
        (Mtot % tA[1] == 0 && Ntot % tB[2] == 0 && Mtot % tD[1] == 0 && Ntot % tD[2] == 0) || return nothing
    end

    (effA, effB, effD)
end

"""
    score(config; gpu = ada_6000)

The model's estimate for one configuration (a NamedTuple or row with the tuner's fields; missing
SPLIT_K, INDEXING and EDGE default to 1, "default" and "pad"), including the swizzle; Inf if the
model considers it invalid. With PERMUTE, the permuted problem's estimate plus the permutation.
"""
function score(c; gpu::GPUInfo = ada_6000, problem = Problem(c.name, collect(c.extents)))
    p = problem
    get_(f, d) = hasproperty(c, f) ? getproperty(c, f) : d
    edge = get_(:EDGE, "pad")
    permute = get_(:PERMUTE, "none")
    s = Structure(c.BLOCK_M, c.BLOCK_N, c.BLOCK_K, c.WARPS_M, c.WARPS_N, c.OP_M, c.OP_N, c.OP_K,
                  c.kernel_str, get_(:SPLIT_K, 1), get_(:INDEXING, "default"), edge)
    padded = pad_extents(p.extents, p.modes, edge_multiples(edge, s.BM, s.BN, s.BK))
    structure_valid(s, p, gpu, padded) || return Inf
    t = layout_estimate(s, permuted_problem(p, permute), gpu, padded, c.is_A_col_major, c.is_B_col_major,
                        c.is_D_col_major, collect(c.PERM_M), collect(c.PERM_N), collect(c.PERM_K))
    (t + permute_cycles(p, permute, padded, gpu)) * swizzle_factor(c.cta_swizzle_str)
end

# ------------------------------------------------------------------------------------------
# The order

"""
    ordered_candidates(name, extents; kernels, split_k_values, indexing_values, edge_values,
                       permute_values = ["none"], swizzles, gpu = ada_6000,
                       layouts_per_structure = 4, limit = 200_000, valid = nothing,
                       op_shapes = WMMA_SHAPES)

The configurations of a contraction in increasing order of estimated time, as NamedTuples with
the fields of the tuner's configurations (tuning/wmma-contraction.jl). Every valid structural
part (block shape, warps, operator shape, kernel, split-K, edge, indexing) and pre-permuted
operands (`permute_values`, as far as permute_options allows them) is combined with its
`layouts_per_structure` best layouts and every swizzle. `valid(config)`, if given, is an extra
validity check (the tuner passes its pre-check). At most `limit` configurations are returned.
`op_shapes` are the tensor-core operator shapes (M, N, K) to combine: WMMA's by default, and
mma.sync's (16, 8, 16) and (16, 8, 8) where the tuner searches the operator too. The estimate
does not distinguish operators (it has no term for them), so a structure's operators come
together in the order; their fragments count in the validity and the register estimate.
"""
const WMMA_SHAPES = ((16, 16, 16), (8, 32, 16), (32, 8, 16))
function ordered_candidates(name, extents; kernels, split_k_values, indexing_values = ["default"],
                            edge_values = ["pad"], permute_values = ["none"],
                            swizzles = ["horizontal-1", "horizontal-2", "horizontal-4", "horizontal-8", "horizontal-16",
                                        "vertical-1", "vertical-2", "vertical-4", "vertical-8", "vertical-16"],
                            gpu::GPUInfo = ada_6000, layouts_per_structure = 4, limit = 200_000,
                            valid = nothing, with_estimates = false, op_shapes = WMMA_SHAPES)
    p = Problem(name, extents)
    perms_M = collect(permutations_of(p.Mmodes))
    perms_N = collect(permutations_of(p.Nmodes))
    perms_K = collect(permutations_of(p.Kmodes))
    permutes = permute_options(p, permute_values)
    problems = Dict(pv => permuted_problem(p, pv) for pv in permutes)

    # the valid structures (cheap), then their layouts on several threads (when Julia has them:
    # tune.sh starts the tuner with up to 8), as this is most of the time the ranking takes
    padded_cache = Dict{Tuple{Int, Int, Int, String}, Vector{Int}}()
    work = Tuple{Structure, String, Vector{Int}}[]
    traits = Dict(k => KernelTraits(k) for k in kernels)
    for BM in 2 .^ (3:9), BN in 2 .^ (3:9), BK in 2 .^ (3:7), WM in 2 .^ (0:3), WN in 2 .^ (0:3),
        (OPM, OPN, OPK) in op_shapes,
        kernel in kernels, split_k in split_k_values, indexing in indexing_values, edge in edge_values

        s = Structure(BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge, traits[kernel])
        padded = get!(padded_cache, (BM, BN, BK, edge)) do
            pad_extents(p.extents, p.modes, edge_multiples(edge, BM, BN, BK))
        end
        structure_valid(s, p, gpu, padded) || continue
        for pv in permutes
            push!(work, (s, pv, padded))
        end
    end

    # the layouts, numbered in the order the loop below visits them
    layouts = [(a_col, b_col, d_col, pM, pN, pK)
               for a_col in (false, true) for b_col in (false, true) for d_col in (false, true)
               for pM in perms_M for pN in perms_N for pK in perms_K]
    # A candidate is kept compactly while ranking, as (estimate, work item, layout, swizzle): a
    # Candidate object per candidate took tens of GB and most of an hour for TCCG TC14 with
    # the PERMUTE dimension (tens of millions of candidates). The order is the same.
    swizzle_factors = swizzle_factor.(swizzles)
    function rank_item(i)
        s, pv, padded = work[i]
        q = problems[pv]
        extra = permute_cycles(p, pv, padded, gpu)
        out = CompactCandidate[]
        # the layouts: estimate each, keep the best few. The copy efficiencies of a layout do not
        # depend on the kernel, split-K, indexing or operator shape: they are computed once per
        # block shape, warps, edge handling and permutation, and kept while the work items of
        # one block shape and warps follow each other (they are consecutive in the work list).
        # With the sliced kernels (33 kernels on an RTX 4070), TC20's ranking took 53 s of its
        # 5 minutes before (3 December 2026). The estimates are the same.
        cache = efficiency_cache()
        prefix = (s.BM, s.BN, s.BK, s.WM, s.WN)
        if cache.prefix != prefix
            empty!(cache.efficiencies)
            cache.prefix = prefix
        end
        best = Tuple{Float64, Int32}[]
        for (li, (a_col, b_col, d_col, pM, pN, pK)) in enumerate(layouts)
            e = get!(cache.efficiencies, (s.edge, pv, Int32(li))) do
                r = layout_efficiencies(s, q, padded, a_col, b_col, d_col, pM, pN, pK)
                r === nothing ? (NaN, NaN, NaN) : r
            end
            isnan(e[1]) && continue
            t = estimate(s, q, gpu, padded, e...)
            isfinite(t) || continue
            push!(best, (t + extra, Int32(li)))
        end
        if !isempty(best)
            sort!(best; by = first)
            # the best few layouts that pass the extra check (the tuner's pre-check, which does
            # not depend on the swizzle, so one swizzle per layout tells)
            kept = 0
            for (t, li) in best
                kept == layouts_per_structure && break
                valid === nothing ||
                    valid(to_config(p, Candidate(s, layouts[li]..., swizzles[1], pv))) ||
                    continue
                kept += 1
                for si in eachindex(swizzles)
                    push!(out, (t * swizzle_factors[si], Int32(i), li, Int16(si)))
                end
            end
        end
        out
    end
    found = Vector{Vector{CompactCandidate}}(undef, length(work))
    if THREADED
        Threads.@threads :dynamic for i in eachindex(work)
            found[i] = rank_item(i)
        end
    else
        for i in eachindex(work)
            found[i] = rank_item(i)
        end
    end
    # (not reduce(vcat, found; init): with init, that concatenates one vector at a time,
    # which for over a million work items copies for hours)
    candidates = CompactCandidate[]
    sizehint!(candidates, sum(length, found; init = 0))
    foreach(f -> append!(candidates, f), found)

    candidate(x) = (w = work[x[2]]; Candidate(w[1], layouts[x[3]]..., swizzles[x[4]], w[2]))
    ordered = [(x[1], to_config(p, candidate(x)))
               for x in diversify(candidates, limit; object = x -> work[x[2]][1])]
    with_estimates ? ordered : [c for (_, c) in ordered]
end

# a candidate while ordering (lighter than the tuner's NamedTuple, built only for the result)
struct Candidate
    s::Structure
    a_col::Bool; b_col::Bool; d_col::Bool
    pM::Vector{Int}; pN::Vector{Int}; pK::Vector{Int}
    sw::String
    permute::String
end

# in the order of the tuner's columns (create_configs in tuning/wmma-contraction.jl): the tuner
# adds a configuration to its table by position
to_config(p::Problem, c::Candidate) =
    (; name = p.name, extents = copy(p.extents),
       BLOCK_M = c.s.BM, BLOCK_N = c.s.BN, BLOCK_K = c.s.BK, WARPS_M = c.s.WM, WARPS_N = c.s.WN,
       OP_M = c.s.OPM, OP_N = c.s.OPN, OP_K = c.s.OPK, kernel_str = c.s.kernel, SPLIT_K = c.s.split_k,
       INDEXING = c.s.indexing, EDGE = c.s.edge, PERMUTE = c.permute,
       is_A_col_major = c.a_col, is_B_col_major = c.b_col, is_D_col_major = c.d_col,
       PERM_M = c.pM, PERM_N = c.pN, PERM_K = c.pK, cta_swizzle_str = c.sw)

# Many candidates have equal or nearly equal estimates (e.g. they differ only in the number of
# stages, a swizzle or a layout that the model cannot tell apart), and trying them one after
# the other would spend the budget on near-duplicates. So candidates of the same tile shape
# (block shape, warps, operator shape) are penalised by 3% for every earlier one: the order
# visits the most promising tile shapes first and comes back to their variants later.
const REPEAT_PENALTY = 0.03

#
# Revision 1 (after inspecting the model's own order, before any measurement with it): with
# only tile shapes as groups, the first 200 configurations of TC1 and TC13 covered just 3-4
# block shapes, as the model barely tells warp and operator shapes apart (a replay against a
# sparse sample of the space cannot show this). So the penalty now counts earlier candidates
# at three levels: of the same block shape (BM, BN, BK), of the same tile shape (block shape,
# warps, operator shape) and of the same tile shape and kernel, 3% for each. The order thus
# spreads over block shapes first, then over their tile shapes and kernels.
# GK_MODEL_GROUP=tile restores revision 0.
const GROUPING = get(ENV, "GK_MODEL_GROUP", "levels")
GROUPING in ("levels", "tile") || error("GK_MODEL_GROUP must be levels or tile, not $GROUPING")

# Revision 2: the penalty grows with the logarithm of the count, 1 + 0.2 log2(1 + count),
# instead of 3% per earlier candidate. With 3% per candidate, popular block shapes reached
# factors of 10-25 after a few thousand candidates, so that their best configurations came
# after poorly rated ones of rare block shapes (in a replay against the 28 November sweep, only
# 14 of the 52 configurations within 10% of their TC's best made it into the order of the
# non-held-out TCs, against 17 with the logarithmic penalty). The spreading over block shapes
# at the start of the order remains. (Revision 1 had 9 of the 52 in its order.)
penalty_factor(count) = REVISION == 1 ? 1 + REPEAT_PENALTY * count : 1 + 0.2 * log2(1 + count)

block_of(c) = (c.BLOCK_M, c.BLOCK_N, c.BLOCK_K)
group_of(c) = (c.BLOCK_M, c.BLOCK_N, c.BLOCK_K, c.WARPS_M, c.WARPS_N, c.OP_M, c.OP_N, c.OP_K)
kernel_group_of(c) = (group_of(c)..., c.kernel_str)
block_of(c::Candidate) = (c.s.BM, c.s.BN, c.s.BK)
group_of(c::Candidate) = (c.s.BM, c.s.BN, c.s.BK, c.s.WM, c.s.WN, c.s.OPM, c.s.OPN, c.s.OPK)
kernel_group_of(c::Candidate) = (group_of(c)..., c.s.kernel)
block_of(s::Structure) = (s.BM, s.BN, s.BK)
group_of(s::Structure) = (s.BM, s.BN, s.BK, s.WM, s.WN, s.OPM, s.OPN, s.OPK)
kernel_group_of(s::Structure) = (group_of(s)..., s.kernel)

# `object(candidate)`: what block_of, group_of and kernel_group_of take (by default the
# candidate's second element)
function diversify(candidates, limit; object = c -> c[2])
    sort!(candidates; by = first)
    isempty(candidates) && return similar(candidates, 0)
    leaf = GROUPING == "tile" ? group_of : kernel_group_of
    # The dictionaries have concretely typed keys, and each group's candidates are a range of
    # one array (`members`): with Dict{Any} and a vector per group, grown one push at a time,
    # this part, which runs on one thread, took most of TC14's ranking (3 December 2026).
    # `groups` gets its keys in the same order as before, so it iterates in the same order, and
    # the order of the result is the same.
    o = object(first(candidates))
    groups = Dict{typeof(leaf(o)), Int}()
    group = Vector{Int32}(undef, length(candidates))
    sizes = Int[]
    for (i, c) in enumerate(candidates)
        g = get!(groups, leaf(object(c))) do
            push!(sizes, 0)
            length(sizes)
        end
        group[i] = g
        sizes[g] += 1
    end
    first_member = cumsum([1; sizes])
    members = Vector{Int}(undef, length(candidates))
    filled = copy(first_member)
    for i in eachindex(candidates)
        members[filled[group[i]]] = i
        filled[group[i]] += 1
    end
    group_members(g) = view(members, first_member[g]:first_member[g + 1] - 1)
    # how many candidates have been taken, per group at each level
    taken_block = Dict{typeof(block_of(o)), Int}()
    taken_group = Dict{typeof(group_of(o)), Int}()
    taken_kernel = Dict{typeof(kernel_group_of(o)), Int}()
    function penalty(c)
        GROUPING == "tile" && return get(taken_group, group_of(c), 0)
        get(taken_block, block_of(c), 0) + get(taken_group, group_of(c), 0) +
            get(taken_kernel, kernel_group_of(c), 0)
    end
    # a heap of (penalised estimate, group, position within the group, penalty used): the
    # penalties only grow, so a popped entry whose penalty is stale is pushed back updated
    heap = [(candidates[members[first_member[g]]][1], g, 1, 0) for g in values(groups)]
    heapify!(heap)
    out = similar(candidates, 0)
    while !isempty(heap) && length(out) < limit
        (_, g, k, used) = heappop!(heap)
        idx = group_members(g)
        t = candidates[idx[k]][1]
        c = object(candidates[idx[k]])
        pen = penalty(c)
        if pen != used
            heappush!(heap, (t * penalty_factor(pen), g, k, pen))
            continue
        end
        push!(out, candidates[idx[k]])
        for (taken, key) in ((taken_block, block_of(c)), (taken_group, group_of(c)),
                             (taken_kernel, kernel_group_of(c)))
            taken[key] = get(taken, key, 0) + 1
        end
        if k < length(idx)
            t2 = candidates[idx[k+1]][1]
            pen2 = penalty(object(candidates[idx[k+1]]))
            heappush!(heap, (t2 * penalty_factor(pen2), g, k + 1, pen2))
        end
    end
    out
end

# a minimal binary heap on the first element of tuples (to avoid a dependency)
function heapify!(h)
    for i in length(h) ÷ 2:-1:1
        siftdown!(h, i)
    end
    h
end
function siftdown!(h, i)
    n = length(h)
    while true
        l = 2i; r = 2i + 1; m = i
        l <= n && h[l][1] < h[m][1] && (m = l)
        r <= n && h[r][1] < h[m][1] && (m = r)
        m == i && return
        h[i], h[m] = h[m], h[i]
        i = m
    end
end
function heappop!(h)
    top = h[1]
    h[1] = h[end]
    pop!(h)
    isempty(h) || siftdown!(h, 1)
    top
end
function heappush!(h, x)
    push!(h, x)
    i = length(h)
    while i > 1 && h[i][1] < h[i ÷ 2][1]
        h[i], h[i ÷ 2] = h[i ÷ 2], h[i]
        i ÷= 2
    end
end

# all permutations of a vector (small: at most 4 modes per dimension in the TCCG suite)
function permutations_of(v::Vector{Int})
    length(v) <= 1 && return [copy(v)]
    out = Vector{Vector{Int}}()
    for i in eachindex(v)
        rest = [v[j] for j in eachindex(v) if j != i]
        for r in permutations_of(rest)
            push!(out, [v[i]; r])
        end
    end
    out
end

end # module
