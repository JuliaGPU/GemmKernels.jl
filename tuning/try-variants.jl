# Time hand-picked variants of the thesis's best configurations next to cuTENSOR, in one
# session: the tile shapes, warps, kernels and splits that cuTENSOR's own kernels use according
# to the Nsight Compute profiles (tuning/profile-best.jl), and tile heights that need no
# padding. Each variant keeps the thesis configuration's layout parameters (permutations,
# column-major flags, CTA swizzle) and overrides the rest. Every result is verified; rejected
# variants are reported with GemmKernels' reason, and a crashing variant restarts the worker.
#
# usage (from the repository root, on the GPU machine, with nothing else on the GPU):
#   julia +1.11 --project=tuning tuning/try-variants.jl <thesis configs.arrow> [TCs] [out.csv] [set]
#
# TCs defaults to 9,10,11,12,13,14,19,20,22,24. With set = gap, see gap_variants (given a
# sweep's configs.arrow, the fastest configuration per TC), likewise set = async (async_variants),
# set = dbtop (dbtop_variants), set = transfer (transfer_variants),
# set = partialk and
# set = permute. With set =
# indexing, the variants are instead
# the thesis configuration, the same with pipelined_async_3, and the best variant found so
# far for TC12/20/22/24, each with both address arithmetics of the GETT layouts
# (INDEXING = default, lean32). With set = edge, the variants are the thesis configuration
# with both edges (EDGE = pad, partial) and both address arithmetics. With set = asyncdb, the
# thesis configuration and the async kernel with single and double-buffered fragments
# (pipelined_async_<n> and pipelined_async_db_<n>), each with both address arithmetics.
# Like tune.jl, compiling and profiling happen in separate remote calls: compiling after
# CUDA.@profile within the same call fails with CUDA.jl 5.11.

using Distributed

const CONFIGS = ARGS[1]
const TCS = parse.(Int, split(get(ARGS, 2, "9,10,11,12,13,14,19,20,22,24"), ','))
const OUT = get(ARGS, 3, "try-variants.csv")
const SET = get(ARGS, 4, "shapes")
const SAMPLES = 10
const DIR = @__DIR__

# (label, overrides of the thesis configuration, number of split-K parts; nothing: the
# configuration's own SPLIT_K, 1 for the thesis configurations, which have none)
v(label, split_k = nothing; o...) = (; label, overrides = (; o...), split_k)
const ASYNC = ("pipelined_async_3", "pipelined_async_4")
op16 = (OP_M = 16, OP_N = 16, OP_K = 16)
op8 = (OP_M = 8, OP_N = 32, OP_K = 16)

function variants(tc)
    list = Any[v("thesis"), v("thesis, async 3"; kernel_str = "pipelined_async_3")]
    if tc in (12, 20, 22, 24)
        # cuTENSOR: 128×128×32 tiles, 2×2 warps, cp.async; for TC12 also split-K 3
        for k in ("pipelined_async_2", ASYNC..., "singlestage")
            push!(list, v("cuTENSOR shape, $k"; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 2, op16..., kernel_str = k))
        end
        for k in ASYNC
            push!(list, v("128×128×32, 2×4 warps, $k"; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 4, op16..., kernel_str = k))
            push!(list, v("128×64×32, 2×2 warps, $k"; BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 2, op16..., kernel_str = k))
        end
        if tc == 12
            for k in ASYNC, s in (2, 3, 4)
                push!(list, v("cuTENSOR shape, $k", s; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32,
                              WARPS_M = 2, WARPS_N = 2, op16..., kernel_str = k))
            end
        end
    elseif tc in (13, 14)
        # cuTENSOR: 64×64×32 tiles, 2×1 warps, ~28 parts (700 blocks for 25 tiles)
        for k in (ASYNC..., "singlestage"), s in (8, 16, 32)
            push!(list, v("cuTENSOR shape, $k", s; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 1, op16..., kernel_str = k))
        end
        for s in (16, 32)
            push!(list, v("128×64×32, 8×1 warps, async 4", s; BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 32,
                          WARPS_M = 8, WARPS_N = 1, op8..., kernel_str = "pipelined_async_4"))
        end
    elseif tc == 19
        # cuTENSOR: 64×64×32 tiles, 2×1 warps, split-K 4 (648 blocks); N = 72, so a BLOCK_N of
        # 64 pads N to 128 and one of 32 to 96
        for k in ASYNC, s in (1, 2, 4, 8)
            push!(list, v("cuTENSOR shape, $k", s; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 1, op16..., kernel_str = k))
        end
        for s in (1, 2, 4)
            push!(list, v("64×32×32, 2×1 warps, async 3", s; BLOCK_M = 64, BLOCK_N = 32, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 1, op16..., kernel_str = "pipelined_async_3"))
        end
    elseif tc in (9, 10, 11)
        # cuTENSOR covers all of M = 72 with one block (128×128); we pad M to a multiple of
        # BLOCK_M (128: D writes 1.8× larger), unless BLOCK_M is 72 or 80
        for k in ("singlestage", "pipelined_async_3")
            push!(list, v("128×128×16, 2×2 warps, $k"; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 16,
                          WARPS_M = 2, WARPS_N = 2, op16..., kernel_str = k))
            push!(list, v("128×64×16, 2×2 warps, $k"; BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 16,
                          WARPS_M = 2, WARPS_N = 2, op16..., kernel_str = k))
            push!(list, v("80×64×32, 1×1 warps, $k"; BLOCK_M = 80, BLOCK_N = 64, BLOCK_K = 32,
                          WARPS_M = 1, WARPS_N = 1, op16..., kernel_str = k))
            push!(list, v("80×128×32, 1×2 warps, $k"; BLOCK_M = 80, BLOCK_N = 128, BLOCK_K = 32,
                          WARPS_M = 1, WARPS_N = 2, op16..., kernel_str = k))
            push!(list, v("72×64×32, 1×1 warps, $k"; BLOCK_M = 72, BLOCK_N = 64, BLOCK_K = 32,
                          WARPS_M = 1, WARPS_N = 1, op8..., kernel_str = k))
        end
    end
    return list
end

function indexing_variants(tc)
    bases = Any[v("thesis"), v("thesis, async 3"; kernel_str = "pipelined_async_3")]
    tc in (12, 20, 22, 24) &&
        push!(bases, v("128×128×32, 2×4 warps, async 4"; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32,
                       WARPS_M = 2, WARPS_N = 4, op16..., kernel_str = "pipelined_async_4"))
    return Any[v("$(b.label), $ix", b.split_k; b.overrides..., INDEXING = ix)
               for b in bases for ix in ("default", "lean32")]
end

# the async kernel with single and double-buffered fragments, at the thesis tile and (for
# TC12/20/22/24) at 128 × 128 × 32 with 2 × 4 warps, against the thesis configuration
function asyncdb_variants(tc)
    list = Any[v("thesis, $ix"; INDEXING = ix) for ix in ("default", "lean32")]
    for ix in ("default", "lean32"), k in ("pipelined_async_3", "pipelined_async_db_3")
        push!(list, v("thesis, $k, $ix"; kernel_str = k, INDEXING = ix))
    end
    if tc in (12, 20, 22, 24)
        for ix in ("default", "lean32"), k in ("pipelined_async_4", "pipelined_async_db_4")
            push!(list, v("128×128×32, 2×4 warps, $k, $ix"; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32,
                          WARPS_M = 2, WARPS_N = 4, op16..., kernel_str = k, INDEXING = ix))
        end
    end
    return list
end

edge_variants(tc) = Any[v("thesis, $e, $ix"; EDGE = e, INDEXING = ix)
                        for e in ("pad", "partial") for ix in ("default", "lean32")]

# set = gap (3 December 2026): where our GEMM kernels lose instructions to cuBLAS. Given the best
# configuration of a sweep (not a thesis file), the same with a register limit (MAXREGS, see
# GemmKernels.MAXREGS: the best TC12 kernel on the RTX 4070 got 64 registers and spilled), with
# α on the accumulators, and with other warp arrangements of the same block (larger warp tiles
# load fewer fragments per MMA: our best TC12 kernel ran 64 × 16 warp tiles and executed 2.5
# times cuBLAS's ldmatrix, whose warp tiles are 64 × 64)
# set = partialk (3 December 2026): a sweep's best configuration per TC with partial K tiles
# (EDGE = "partialk": K not padded, A and B load zeros beyond it), at its own BLOCK_K and at the
# others; "duplicate" where K is a multiple of BLOCK_K (then it is the same as "partial")
function partialk_variants(tc, base)
    list = Any[v("best"), v("best, partial K tiles"; EDGE = "partialk")]
    for bk in (16, 32, 64, 128)
        bk == base.BLOCK_K && continue
        push!(list, v("best, BLOCK_K $bk"; BLOCK_K = bk))
        push!(list, v("best, BLOCK_K $bk, partial K tiles"; BLOCK_K = bk, EDGE = "partialk"))
    end
    return list
end

# set = permute (4 December 2026): a sweep's best configuration per TC with the variant of the
# permutation kernel chosen for the size it permutes (as the tuner does now), the one chosen on
# the problem's data padded to the largest padding (as the tuner did; TCCG TC14's B: 320 × 320
# × 512 instead of 312 × 312 × 296), and the default. The same configuration for TCs whose best
# permutes nothing.
permute_variants(tc, base) = Any[v("best, permutation chosen for its size"; PERMVAR = "size"),
                                 v("best, permutation chosen on the padded data"; PERMVAR = "padded"),
                                 v("best, default permutation"; PERMVAR = "default"),
                                 v("best, permutation chosen for its size (again)"; PERMVAR = "size")]

# set = edges (4 December 2026, for TCCG TC9 on the RTX 2080 Ti): a sweep's best configuration
# per TC with block heights of 32, 64 and 128 and each edge handling (padding, partial edge
# tiles, partial K tiles), the rest as it is; the times of a matched pair show what the
# padding of M (TC9's best pads M from 72 to 96, a third more writes of D) and of K costs.
function edge_variants(tc, base)
    list = Any[v("best")]
    for bm in (32, 64, 128), edge in ("pad", "partial", "partialk")
        (bm, edge) == (base.BLOCK_M, base.EDGE) && continue
        push!(list, v("best, BLOCK_M $bm, $edge"; BLOCK_M = bm, EDGE = edge))
    end
    return list
end

# set = fuse (4 December 2026): a sweep's best configuration per TC with and without mode
# fusion (GETTLayout.FUSE_MODES), twice each, alternating
fuse_variants(tc, base) = Any[v("best"), v("best, modes fused"; FUSE = true),
                              v("best (again)"), v("best, modes fused (again)"; FUSE = true)]

# set = copies (4 December 2026): a sweep's best configuration per TC with the sliced kernels'
# schemes of passing C and D through shared memory (Kernel.SLICE_COPIES: GK_COPIES, default
# block,slice), twice each, alternating
copies_variants(tc, base) = Any[[v("best, $c copies"; COPIES = c) for c in COPY_SCHEMES];
                                [v("best, $c copies (again)"; COPIES = c) for c in COPY_SCHEMES]]
const COPY_SCHEMES = String.(split(get(ENV, "GK_COPIES", "block,slice"), ','))

# set = mma (4 December 2026): a sweep's best configuration per TC with WMMA (as tuned) and with
# mma.sync (Operator.MMAOp), 16 x 8 x 16 and 16 x 8 x 8; twice each. (Until p23 also the block
# shape of cuBLAS's kernel for TC9 on the RTX 2080 Ti, 128 x 128 x 32 with 2 x 2 warps: never
# faster than the best with either operator, so dropped.) A variant that does not fit (warp tile,
# fragments, shared memory) is reported as rejected.
const MMA_OP = (OPERATOR = "mma", OP_M = 16, OP_N = 8, OP_K = 16)
const MMA8_OP = (OPERATOR = "mma", OP_M = 16, OP_N = 8, OP_K = 8)
function mma_variants(tc, base)
    list = Any[v("best"), v("best, mma"; MMA_OP...), v("best, mma 16×8×8"; MMA8_OP...)]
    return vcat(list, [v(l.label * " (again)", l.split_k; l.overrides...) for l in list])
end

# set = direct (4 December 2026): a sweep's best configuration per TC with mma.sync, with C and D
# through shared memory (as tuned) and straight between the registers and global memory
# (Kernel.matmul_direct: <kernel>_direct, of the base kernel if the best is sliced), each also
# with lean indexing (which the direct kernels' per-element addresses of D need more: TC9's
# kernel with partial edge tiles has 5 instead of 15 instructions per element of D, sm_75); twice
# each. A variant that does not fit (split-K, warp tile) is reported as rejected.
function direct_variants(tc, base)
    k = String(kernel_base(base.kernel_str)) * "_direct"
    list = Any[v("best"), v("best, mma"; MMA_OP...), v("best, mma, $k"; MMA_OP..., kernel_str = k),
               v("best, mma, lean32"; MMA_OP..., INDEXING = "lean32"),
               v("best, mma, $k, lean32"; MMA_OP..., kernel_str = k, INDEXING = "lean32")]
    return vcat(list, [v(l.label * " (again)", l.split_k; l.overrides...) for l in list])
end

function gap_variants(tc, base)
    list = Any[v("best"), v("best, α on the accumulators"; ALPHA = "accumulators")]
    threads = 32 * base.WARPS_M * base.WARPS_N
    for r in sort(unique([96, 128, 65536 ÷ threads]))
        r <= 255 && push!(list, v("best, at most $r registers"; MAXREGS = r))
    end
    for (wm, wn) in ((2, 2), (1, 4), (4, 1), (2, 4), (4, 2), (1, 8), (8, 1), (4, 4))
        (wm, wn) == (base.WARPS_M, base.WARPS_N) && continue
        bm, bn = base.BLOCK_M ÷ wm, base.BLOCK_N ÷ wn
        (bm >= base.OP_M && bn >= base.OP_N && bm % base.OP_M == 0 && bn % base.OP_N == 0) || continue
        push!(list, v("best, $(wm)×$(wn) warps ($(bm)×$(bn) warp tiles)"; WARPS_M = wm, WARPS_N = wn))
    end
    return list
end

# set = async (9 December 2026): per TC, a sweep's fastest configuration (and, if its kernel is
# not asynchronous, the same with an async kernel of 2, 3 and 4 stages), its fastest with an
# asynchronous kernel without and with double-buffered fragments, and each of those two with 2,
# 3 and 4 stages; every variant twice. For comparing versions of the asynchronous kernels: run
# it once with each version, on the same sweep's configs.arrow.
const CONFIG_COLUMNS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K,
                        :kernel_str, :SPLIT_K, :INDEXING, :EDGE, :PERMUTE, :is_A_col_major,
                        :is_B_col_major, :is_D_col_major, :PERM_M, :PERM_N, :PERM_K, :cta_swizzle_str)
function async_variants(tc, base, sel)
    list = Any[v("best ($(base.kernel_str))")]
    # the best configuration itself with an async kernel (2, 3 and 4 stages, sliced as it is),
    # where it has none
    if !occursin("async", base.kernel_str)
        m = match(r"^(singlestage|pipelined)(_sliced_\d+)?$", base.kernel_str)
        if m !== nothing
            for st in 2:4
                k = "pipelined_async_$st" * something(m.captures[2], "")
                push!(list, v("best, $k"; kernel_str = k))
            end
        end
    end
    for (label, db) in (("async", false), ("async db", true))
        rows = filter(r -> occursin("async", r.kernel_str) && occursin("async_db", r.kernel_str) == db, sel)
        nrow(rows) == 0 && continue
        r = NamedTuple(rows[argmin(rows.time), :])
        cfg = NamedTuple{filter(c -> hasproperty(r, c), CONFIG_COLUMNS)}(r)
        split_k = Int(coalesce(get(r, :SPLIT_K, 1), 1))
        push!(list, v("best $label ($(r.kernel_str))", split_k; cfg...))
        for st in 2:4
            k = replace(r.kernel_str, r"async_(db_)?\d" => (db ? "async_db_" : "async_") * string(st))
            k == r.kernel_str && continue
            push!(list, v("best $label, $k", split_k; merge(cfg, (; kernel_str = k))...))
        end
    end
    return vcat(list, [v(l.label * " (again)", l.split_k; l.overrides...) for l in list])
end

# set = dbtop (9 December 2026): per TC, a sweep's fastest configuration and its GK_TV_TOP (default
# 10) fastest successful configurations with a double-buffered async kernel, once each: for
# checking a change to that kernel on many configurations (each result is verified).
const TOP = parse(Int, get(ENV, "GK_TV_TOP", "10"))
function dbtop_variants(tc, base, sel)
    list = Any[v("best ($(base.kernel_str))")]
    rows = sort(filter(r -> occursin("async_db", r.kernel_str), sel), :time)
    for (i, r) in enumerate(eachrow(first(rows, TOP)))
        r = NamedTuple(r)
        cfg = NamedTuple{filter(c -> hasproperty(r, c), CONFIG_COLUMNS)}(r)
        push!(list, v("db #$i ($(r.kernel_str))", Int(coalesce(get(r, :SPLIT_K, 1), 1)); cfg...))
    end
    return list
end

# GK_TV_OCC_FROM=<the CSV of an earlier run of the same set on the same configurations>
# (10 December 2026): every variant gets a register limit (MAXREGS) that keeps at least as many
# of its thread blocks on an SM as it had in that run, e.g. a run without the unrolling options
# (p47: with -jump-threading-uniform, the RTX 2080 Ti's best kernel for TC28 went from 124 to
# 158 registers, from 2 thread blocks of 256 threads per SM to 1, and 37% slower). A variant
# whose limit would be 255 or more, or that the earlier run did not report, gets none.
const OCC_FROM = get(ENV, "GK_TV_OCC_FROM", "")
const OCC_ROWS = Ref{Any}(nothing)
function occupancy_caps(tc, base, list)
    isempty(OCC_FROM) && return list
    if OCC_ROWS[] === nothing
        OCC_ROWS[] = CSV.read(OCC_FROM, DataFrame; types = Dict(:registers => String, :label => String))
    end
    rows = OCC_ROWS[]
    out = Any[]
    for var in list
        r = rows[(rows.tc .== tc) .& (rows.label .== var.label), :]
        regs = nrow(r) == 0 ? "" : coalesce(r.registers[1], "")
        cfg = merge(base, var.overrides)
        threads = 32 * cfg.WARPS_M * cfg.WARPS_N
        m = match(r"(\d+) blocks per SM", regs)
        blocks = if m !== nothing
            parse(Int, m[1])
        elseif (mr = match(r"^(\d+) registers", regs)) !== nothing
            # (no occupancy reported: the blocks that its registers alone allow, 8 per thread at a time)
            max(1, 65536 ÷ (cld(parse(Int, mr[1]), 8) * 8 * threads))
        else
            println("   $(var.label): not in $OCC_FROM, no register limit")
            push!(out, var)
            continue
        end
        cap = (65536 ÷ (blocks * threads)) ÷ 8 * 8
        push!(out, cap >= 255 ? var :
                   v(var.label * ", at most $cap registers ($blocks blocks per SM)", var.split_k; var.overrides..., MAXREGS = cap))
    end
    return out
end

# set = transfer (9 December 2026): is a TC's best configuration limited by the search or by
# the kernels? Per TC, a sweep's fastest configuration, and the GK_TV_TOP (default 3) fastest
# configurations of distinct shapes of each donor TC (same shapes, no permutation needed: TC14 takes TC13's, TC21-30
# take TC20's, TC22's and TC24's; GK_TV_DONORS=21:20+22,... overrides) with this TC's own layout
# parameters: those of its fastest configuration for each PERMUTE value the sweep found
# successful configurations for. The shape parameters (blocks, warps, operator, kernel, split-K,
# indexing, edge, swizzle) come from the donor.
const SHAPE_COLUMNS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K,
                       :kernel_str, :SPLIT_K, :INDEXING, :EDGE, :cta_swizzle_str)
const LAYOUT_COLUMNS = (:PERMUTE, :is_A_col_major, :is_B_col_major, :is_D_col_major, :PERM_M, :PERM_N, :PERM_K)
const DONORS = let d = Dict{Int, Vector{Int}}(14 => [13]), v = strip(get(ENV, "GK_TV_DONORS", ""))
    for tc in 21:30
        d[tc] = [20, 22, 24]
    end
    for item in split(v, ',', keepempty = false)
        tc, ds = split(item, ':')
        d[parse(Int, tc)] = parse.(Int, split(ds, '+'))
    end
    d
end
const TRANSFER_TOP = parse(Int, get(ENV, "GK_TV_TOP", "3"))
function transfer_variants(tc, base, sel, configs, problems)
    list = Any[v("best ($(base.PERMUTE), $(base.kernel_str))")]
    haskey(DONORS, tc) || return list
    layouts = [NamedTuple{LAYOUT_COLUMNS}(NamedTuple(r)) for r in
               (g[argmin(g.time), :] for g in groupby(sel, :PERMUTE))]
    for donor in DONORS[tc]
        rows = filter(:name => ==(problems[donor].name), configs)
        "status" in names(rows) && (rows = filter(:status => ==("success"), rows))
        rows = filter(:PERMUTE => ==("none"), rows)
        # the fastest of each distinct shape (not counting the swizzle)
        picked, seen = [], Set()
        for r in eachrow(sort(rows, :time))
            key = Tuple(r[c] for c in SHAPE_COLUMNS if c != :cta_swizzle_str)
            key in seen && continue
            push!(seen, key); push!(picked, r)
            length(picked) == TRANSFER_TOP && break
        end
        for (i, r) in enumerate(picked)
            shape = NamedTuple{SHAPE_COLUMNS}(NamedTuple(r))
            for lay in layouts
                push!(list, v("TC$donor #$i ($(round(r.time * 1e6; digits = 0)) μs there), $(lay.PERMUTE) layout",
                              Int(coalesce(shape.SPLIT_K, 1)); merge(shape, lay)...))
            end
        end
    end
    return list
end

# set = bk (9 December 2026): why large K-tiles lose on some contractions. Per contraction,
# its best configuration's shape (block M and N, warps, operator, layout, split-K) with each
# BLOCK_K of GK_TV_BK (default 16, 32, 64) and each kernel of GK_TV_BK_KERNELS (default
# singlestage, singlestage_sliced_2, pipelined, pipelined_sliced_4 and, on sm_80 and later,
# pipelined_async_2, _3 and _4 and pipelined_async_3_sliced_4). Each result also reports the
# kernel's thread blocks per SM and dynamic shared memory. Contractions beyond the TCCG ones
# (GK_SUITE, e.g. from tuning/bk-suite.jl) may name a "source" TCCG contraction, whose
# configurations they take, and a "layout" (PERM_M, PERM_N, PERM_K) of their own modes: e.g. a
# plain GEMM of the same size, whose K-tiles never cross a mode boundary.
const BK_VALUES = parse.(Int, split(get(ENV, "GK_TV_BK", "16,32,64"), ','))
const BK_KERNELS = String.(split(get(ENV, "GK_TV_BK_KERNELS",
    "singlestage,singlestage_sliced_2,pipelined,pipelined_sliced_4,pipelined_async_2,pipelined_async_3,pipelined_async_4,pipelined_async_3_sliced_4"), ','))
const SOURCE_SUITE = Ref{Any}(nothing)
function source_entry(tc)
    haskey(ENV, "GK_SUITE") || return nothing
    SOURCE_SUITE[] === nothing && (SOURCE_SUITE[] = JSON.parsefile(ENV["GK_SUITE"]))
    suite = SOURCE_SUITE[]
    return (tc <= length(suite) && haskey(suite[tc], "source")) ? suite[tc] : nothing
end
# (11 December 2026) A "layout" may also set the column-major choices (is_A_col_major,
# is_B_col_major, is_D_col_major) and PERMUTE: e.g. tuning/layout-suite.jl's GEMMs and TCCG
# contractions with another contraction's structure in each contiguity of A and B.
layout_overrides(entry) = entry === nothing ? (;) :
    (; (Symbol(k) => (v isa AbstractVector ? Int.(v) : v) for (k, v) in entry["layout"])...)
function bk_variants(tc, base, entry, cap)
    lay = layout_overrides(entry)
    kernels = cap < v"8.0" ? filter(k -> !occursin("async", k), BK_KERNELS) : BK_KERNELS
    list = Any[v("best ($(base.kernel_str), BLOCK_K $(base.BLOCK_K))"; lay...)]
    for bk in BK_VALUES, k in kernels
        (bk == base.BLOCK_K && k == base.kernel_str) && continue
        push!(list, v("BLOCK_K $bk, $k"; lay..., BLOCK_K = bk, kernel_str = k))
    end
    return list
end

const WORKER_CODE = quote
    # a kernel cache of this run's own (GK_TV_KERNEL_CACHE), e.g. to compare compiler settings
    # that the cache's key does not cover
    haskey(ENV, "GK_TV_KERNEL_CACHE") && (GemmKernels.KERNEL_CACHE_DIR[] = mkpath(ENV["GK_TV_KERNEL_CACHE"]))
    device_time(prof) = (events = DataFrame(prof.device); sum(events.stop .- events.start))
    const STATE = Ref{Any}(nothing)
    const VARIANT = Ref{Any}(nothing)

    function setup_problem(problem)
        data = allocate_data(problem)
        initialize_data(problem, data...)
        reference = Array(calculate_reference(problem, data...))
        # cuTENSOR twice: GETT forced (as in the paper) and its own choice of algorithm
        baseline_args = prepare_baseline(problem, data...; algo = :gett)
        execute_baseline(problem, data...; baseline_args...)
        own_args = prepare_baseline(problem, data...; algo = :default)
        execute_baseline(problem, data...; own_args...)
        synchronize()
        # the fastest variant of the permutation kernel for the operands the configurations
        # permute, as the tuner's phase 3 and profile-best.jl do
        choose_permutations!(problem, data)
        STATE[] = (; problem, data, reference, baseline_args, own_args)
        return
    end

    # create the parameters of a variant and compile it: (:ok, (params, args)), (:rejected,
    # reason) or (:error, message)
    function prepare_args(problem, data, config, split_k)
        # the sliced kernels' copies of C and D (set = copies), for the kernel create_params creates
        copies = isdefined(GemmKernels.Kernel, :SLICE_COPIES)
        copies && (GemmKernels.Kernel.SLICE_COPIES[] = Symbol(get(config, :COPIES, "block")))
        # GK_TV_LOOPS=rolled|counted (10 December 2026): every variant with those tile loops, which
        # the kernels follow when GK_TILE_LOOPS=tunable (see wmma-contraction.jl's TILE_LOOPS)
        haskey(ENV, "GK_TV_LOOPS") && (config = merge(config, (; LOOPS = ENV["GK_TV_LOOPS"])))
        # GK_TV_SHARED=default|auto|swizzle|swizzle_all (11 December 2026): every variant with
        # that shared layout of A and B, which the kernels follow when GK_SHARED_PADDING=tunable
        haskey(ENV, "GK_TV_SHARED") && (config = merge(config, (; SHARED = ENV["GK_TV_SHARED"])))
        # GK_TV_MAXREGS=<n> (11 December 2026): every variant without a register limit of its own
        # gets n (e.g. 128, for two blocks of 256 threads per SM)
        haskey(ENV, "GK_TV_MAXREGS") && get(config, :MAXREGS, nothing) === nothing &&
            (config = merge(config, (; MAXREGS = parse(Int, ENV["GK_TV_MAXREGS"]))))
        params = try
            create_params(merge(config, (; SPLIT_K = split_k)))
        finally
            copies && (GemmKernels.Kernel.SLICE_COPIES[] = :block)
        end
        # a register limit (set = gap), for the compilation only
        isdefined(GemmKernels, :MAXREGS) && (GemmKernels.MAXREGS[] = get(config, :MAXREGS, nothing))
        # mode fusion (set = fuse), for the layouts prepare creates
        fuses = isdefined(GemmKernels.Tensors.GETTLayout, :FUSE_MODES)
        fuses && (GemmKernels.Tensors.GETTLayout.FUSE_MODES[] = get(config, :FUSE, false) === true)
        args = try
            prepare(problem, data...; params...)
        catch err
            err isa GemmKernels.ConfigError && return (:rejected, sprint(showerror, err))
            return (:error, first(sprint(showerror, err), 300))
        finally
            GemmKernels.Tensors.OVERRIDE_do_override = false
            isdefined(GemmKernels, :MAXREGS) && (GemmKernels.MAXREGS[] = nothing)
            fuses && (GemmKernels.Tensors.GETTLayout.FUSE_MODES[] = false)
        end
        return (:ok, (params, args))
    end

    # Compile a variant ahead, on a compilation worker (start_compile_worker), with fake data
    # and without a CUDA context, as the tuner's compilation workers do: the kernel lands in
    # GemmKernels' kernel disk cache, where prepare_variant on the measuring worker finds it.
    # Returns the status only (the measuring worker reports rejections and errors).
    const FAKE_DATA = Ref{Any}(nothing)
    function compile_variant(problem, config, split_k)
        if FAKE_DATA[] === nothing || FAKE_DATA[][1] != problem.name
            GemmKernels.OVERRIDE_max_shmem[] = @something GemmKernels.OVERRIDE_max_shmem[] attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            GemmKernels.OVERRIDE_cap[] = @something GemmKernels.OVERRIDE_cap[] capability(device())
            FAKE_DATA[] = (problem.name, allocate_data(problem; fake = true))
        end
        status, _ = prepare_args(problem, FAKE_DATA[][2], config, split_k)
        return status
    end

    # compile and verify one variant: (:ok, valid), (:rejected, reason) or (:error, message)
    function prepare_variant(config, split_k)
        (; problem, data, reference) = STATE[]
        VARIANT[] = nothing
        status, info = prepare_args(problem, data, config, split_k)
        status == :ok || return (status, info)
        params, args = info
        # set = permute: which variant of the permutation kernel (see set_permute_variants!)
        haskey(config, :PERMVAR) && set_permute_variants!(problem, data, params, args.plan, config.PERMVAR)
        initialize_data(problem, data...; params...)
        valid = true
        for _ in 1:3
            valid &= verify(problem, reference, adapt(Array, execute(problem, data...; args...)))
        end
        synchronize()
        VARIANT[] = args
        # the GEMM kernel's registers and local memory (spills), once it has run
        regs = try
            mp = args.plan.matmulPlan
            hk = mp.linked
            # (and how many of its thread blocks fit on an SM, with its dynamic shared memory)
            # (mp.threads is a CuDim: an integer, a tuple or a CuDim3; p45-p47 reported nothing,
            # mp.threads.x failing on an integer)
            occ = try
                t = CUDA.CuDim3(mp.threads)
                "; $(CUDA.active_blocks(hk.fun, t.x * t.y * t.z; shmem = mp.shmem)) blocks per SM with $(mp.shmem ÷ 1024) KiB of shared memory"
            catch err
                "; blocks per SM unknown ($(typeof(err)))"
            end
            "$(CUDA.registers(hk)) registers, $(CUDA.memory(hk).local) bytes of local memory$occ"
        catch
            ""
        end
        return (:ok, (valid, regs))
    end

    # Set the variant of the permutation kernel for the tensors this configuration permutes (at
    # its own padding): how = "size", the fastest for that size; "padded", the one chosen on the
    # problem's data, padded to the largest padding (what the tuner used until 4 December 2026);
    # "default", PERMUTE_VARIANT_DEFAULT. Logs the times of every variant.
    function set_permute_variants!(problem, data, params, plan, how)
        T = GemmKernels.Tensors
        D, A, B = problem.modes
        padded = Configs.pad_extents(problem.extents, problem.modes,
                                     Configs.padding_multiples(params.BLOCK_M, params.BLOCK_N, params.BLOCK_K, params.EDGE))
        for (op, x, modes, perm) in (("A", data[1], A, plan.permA), ("B", data[2], B, plan.permB))
            perm === nothing && continue
            perm = Tuple(Int.(perm))
            src = Configs.padded_view(x, Tuple(padded[modes]))
            key = (eltype(x), perm, size(src))
            choose(y) = let dst = CuArray{eltype(y)}(undef, ntuple(i -> size(y, perm[i]), ndims(y)))
                try
                    timed = T.choose_permute_variant!(dst, y, perm)
                    println(stderr, "      $op ($(join(size(y), "×"))): ", join(["$(v.qmerge ? "merged" : "unmerged") $(v.shape)$(v.pairs ? " pairs" : ""): $(round(1e6 * t; digits = 1)) μs" for (v, t) in timed], ", "))
                    copyto!(vec(dst), vec(y))   # a plain copy of as many elements, for comparison
                    synchronize()
                    tc = minimum(CUDA.@elapsed(copyto!(vec(dst), vec(y))) for _ in 1:5)
                    println(stderr, "      $op ($(join(size(y), "×"))): a copy, $(round(1e6 * tc; digits = 1)) μs")
                    T.PERMUTE_VARIANT[(eltype(y), perm, size(y))]
                finally
                    CUDA.unsafe_free!(dst)
                end
            end
            v = how == "size" ? choose(src) : how == "padded" ? choose(x) : T.PERMUTE_VARIANT_DEFAULT
            T.PERMUTE_VARIANT[key] = v
            println(stderr, "      $op: permuting $(join(size(src), "×")) with $(v.qmerge ? "merged" : "unmerged") $(v.shape)$(v.pairs ? " pairs" : "") ($how)")
        end
    end

    function measure_variant(samples)
        (; problem, data) = STATE[]
        args = VARIANT[]
        return minimum(1:samples) do _
            device_time(CUDA.@profile concurrent=false execute(problem, data...; args...))
        end
    end

    # own = true: cuTENSOR with its own choice of algorithm instead of GETT forced
    function measure_baseline(samples, own = false)
        (; problem, data, baseline_args, own_args) = STATE[]
        args = own ? own_args : baseline_args
        return minimum(1:samples) do _
            device_time(CUDA.@profile concurrent=false execute_baseline(problem, data...; args...))
        end
    end

    function release_problem()
        STATE[] === nothing && return
        foreach(CUDA.unsafe_free!, STATE[].data)
        STATE[] = nothing; VARIANT[] = nothing
        GC.gc(true); CUDA.reclaim()
        return
    end
end

# package loading and definitions in separate evaluations: macros such as CUDA.@profile
# must be defined before the code that uses them is parsed
function start_worker()
    w = addprocs(1; exeflags = "--project=$(Base.active_project())")[1]
    Distributed.remotecall_eval(Main, w, :(using CUDA, GemmKernels, DataFrames, Adapt; import Arrow))
    Distributed.remotecall_eval(Main, w, :(include($(joinpath(DIR, "wmma-contraction.jl")))))
    Distributed.remotecall_eval(Main, w, WORKER_CODE)
    return w
end

# Workers that compile a TC's variants ahead, in parallel (compile_variant), while the measuring
# worker prepares, verifies and times them one by one. GK_TV_COMPILE_WORKERS: how many (default
# half the CPU threads, at most 8, and at most one per 3 GB of free memory; 0: none, every
# variant compiled by the measuring worker in turn, as before).
const COMPILE_WORKERS = parse(Int, get(ENV, "GK_TV_COMPILE_WORKERS",
    string(clamp(min(Sys.CPU_THREADS ÷ 2, Int(Sys.free_memory() ÷ (3 * 2^30))), 0, 8))))
function start_compile_worker()
    w = addprocs(1; exeflags = "--project=$(Base.active_project())")[1]
    Distributed.remotecall_eval(Main, w, :(using CUDA, GemmKernels, DataFrames, Adapt; import Arrow))
    Distributed.remotecall_eval(Main, w, :(include($(joinpath(DIR, "wmma-contraction.jl")))))
    Distributed.remotecall_eval(Main, w, WORKER_CODE)
    return w
end
# compile the variants ahead: the number compiled and the seconds it took (a worker that dies,
# e.g. ptxas crashing, is dropped; the measuring worker compiles what is left)
function compile_ahead!(pool, problem, list)
    isempty(pool) && return (0, 0.0)
    todo = Channel{Any}(length(list)); foreach(x -> put!(todo, x), list); close(todo)
    done = Threads.Atomic{Int}(0)
    t = @elapsed @sync for w in copy(pool)
        @async for (config, split_k) in todo
            try
                remotecall_fetch(compile_variant, w, problem, config, split_k) == :ok && Threads.atomic_add!(done, 1)
            catch err
                println("   compilation worker $w failed ($(first(replace(sprint(showerror, err), r"\s+" => " "), 120))); dropped")
                filter!(!=(w), pool); try rmprocs(w; waitfor = 10) catch end
                break
            end
        end
    end
    return (done[], t)
end

# the master needs the same definitions: remote calls refer to the functions by name
using CUDA, GemmKernels, DataFrames, Adapt
import CSV
import Arrow
include(joinpath(DIR, "wmma-contraction.jl"))
eval(WORKER_CODE)

function main()
    w = start_worker()
    pool = asyncmap(_ -> start_compile_worker(), 1:COMPILE_WORKERS)
    println("$(length(pool)) compilation workers")
    configs = DataFrame(Arrow.Table(CONFIGS))
    delete!(ENV, "GK_PROBLEMS")   # problems[tc] must be TCCG contraction tc
    problems = generate_problems()
    rows = []
    for tc in TCS
        problem = problems[tc]
        # set = bk: a contraction beyond the TCCG ones takes its source's configurations
        entry = SET == "bk" ? source_entry(tc) : nothing
        sel = filter(:name => ==(entry === nothing ? problem.name : problems[entry["source"]].name), configs)
        # a sweep: its fastest successful configuration (set = gap)
        "status" in names(sel) && (sel = filter(:status => ==("success"), sel))
        (nrow(sel) == 1 || (SET in ("gap", "partialk", "permute", "edges", "fuse", "copies", "mma", "direct", "async", "dbtop", "transfer", "bk") && nrow(sel) > 1)) ||
            (@warn "TC$tc: $(nrow(sel)) configurations in $CONFIGS; skipped"; continue)
        thesis = NamedTuple(sel[argmin(sel.time), :])
        println("== TC$tc $(problem.name): thesis configuration $(repr_row(thesis)), $(round(thesis.time * 1e6; digits=1)) μs in the thesis")

        remotecall_fetch(setup_problem, w, problem)
        cutensor = remotecall_fetch(measure_baseline, w, SAMPLES)
        cutensor_own = remotecall_fetch(measure_baseline, w, SAMPLES, true)
        println("   cuTENSOR: $(round(cutensor * 1e6; digits=1)) μs with GETT forced, $(round(cutensor_own * 1e6; digits=1)) μs with its own choice")

        list = (SET == "indexing" ? indexing_variants(tc) : SET == "edge" ? edge_variants(tc) :
                    SET == "asyncdb" ? asyncdb_variants(tc) : SET == "gap" ? gap_variants(tc, thesis) :
                    SET == "partialk" ? partialk_variants(tc, thesis) :
                    SET == "permute" ? permute_variants(tc, thesis) :
                    SET == "edges" ? edge_variants(tc, thesis) :
                    SET == "fuse" ? fuse_variants(tc, thesis) :
                    SET == "copies" ? copies_variants(tc, thesis) :
                    SET == "mma" ? mma_variants(tc, thesis) :
                    SET == "direct" ? direct_variants(tc, thesis) :
                    SET == "async" ? async_variants(tc, thesis, sel) :
                    SET == "dbtop" ? dbtop_variants(tc, thesis, sel) :
                    SET == "transfer" ? transfer_variants(tc, thesis, sel, configs, problems) :
                    SET == "bk" ? bk_variants(tc, thesis, entry, remotecall_fetch(Core.eval, w, Main, :(capability(device())))) :
                    variants(tc))
        list = occupancy_caps(tc, thesis, list)
        own_split_k = coalesce(get(thesis, :SPLIT_K, 1), 1)
        n, t = compile_ahead!(pool, problem,
                              unique([(merge(thesis, var.overrides), something(var.split_k, Int(own_split_k))) for var in list]))
        isempty(pool) || println("   compiled $n variants ahead in $(round(t; digits = 1)) s on $(length(pool)) workers")
        for var in list
            (; label, overrides) = var
            # a variant without its own number of parts keeps the configuration's (the sets
            # best/partialk/gap on a split-K configuration: TC14's best on the RTX 2080 Ti,
            # split-K 8, ran with 1 part before, 3247 instead of 763 μs, 3 December 2026)
            own_split_k = coalesce(get(thesis, :SPLIT_K, 1), 1)
            split_k = something(var.split_k, Int(own_split_k))
            config = merge(thesis, overrides)
            desc = repr_row(merge(config, (; SPLIT_K = split_k)))
            row = (; tc, label, split_k, config = desc, ours_us = NaN, cutensor_us = round(cutensor * 1e6; digits = 1),
                     relative_pct = NaN, cutensor_own_us = round(cutensor_own * 1e6; digits = 1),
                     relative_own_pct = NaN, valid = false, outcome = "", registers = "", prepare_s = NaN)
            try
                # (the seconds to compile or load from the kernel cache, verify and run once; not
                # with @elapsed, whose hygiene makes status and info local to it on Julia 1.13)
                t0 = time()
                status, info = remotecall_fetch(prepare_variant, w, config, split_k)
                prep = time() - t0
                row = merge(row, (; prepare_s = round(prep; digits = 1)))
                if status == :ok
                    valid, regs = info
                    ours = remotecall_fetch(measure_variant, w, SAMPLES)
                    row = merge(row, (; ours_us = round(ours * 1e6; digits = 1),
                                        relative_pct = round(100 * cutensor / ours; digits = 1),
                                        relative_own_pct = round(100 * cutensor_own / ours; digits = 1),
                                        valid, outcome = valid ? "ok" : "invalid result", registers = regs))
                else
                    row = merge(row, (; outcome = "$status: $(replace(info, r"\s+" => " "))"))
                end
            catch err
                # a crash (e.g. an illegal memory access) leaves the CUDA context unusable
                row = merge(row, (; outcome = "crashed: $(first(replace(sprint(showerror, err), r"\s+" => " "), 200))"))
                try rmprocs(w; waitfor = 30) catch end
                w = start_worker()
                remotecall_fetch(setup_problem, w, problem)
            end
            println("   $(rpad(label * (split_k > 1 ? ", split-K $split_k" : ""), 48)) ",
                    isnan(row.ours_us) ? row.outcome : "$(row.ours_us) μs ($(row.relative_pct)% of cuTENSOR's speed, $(row.relative_own_pct)% of its own choice's)$(row.valid ? "" : ", INVALID")$(isempty(row.registers) ? "" : "; " * row.registers)$(isnan(row.prepare_s) ? "" : "; prepared in $(row.prepare_s) s")")
            push!(rows, row)
        end
        remotecall_fetch(release_problem, w)
    end
    return DataFrame(rows)
end

df = main()
println("\nBest valid variant per contraction:")
for g in groupby(filter(r -> r.valid, df), :tc)
    best = g[argmin(g.ours_us), :]
    println("  TC$(best.tc): $(best.config): $(best.ours_us) μs, $(best.relative_pct)% of cuTENSOR's speed")
end
csvfield(x) = x isa AbstractString ? "\"" * replace(x, "\"" => "\"\"") * "\"" : string(x)
open(OUT, "w") do io
    println(io, join(names(df), ","))
    foreach(r -> println(io, join(csvfield.(collect(r)), ",")), eachrow(df))
end
println("\nwritten to $OUT")
