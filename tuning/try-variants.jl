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
# sweep's configs.arrow, the fastest configuration per TC), likewise set = partialk and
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

const WORKER_CODE = quote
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

    # compile and verify one variant: (:ok, valid), (:rejected, reason) or (:error, message)
    function prepare_variant(config, split_k)
        (; problem, data, reference) = STATE[]
        VARIANT[] = nothing
        # the sliced kernels' copies of C and D (set = copies), for the kernel create_params creates
        copies = isdefined(GemmKernels.Kernel, :SLICE_COPIES)
        copies && (GemmKernels.Kernel.SLICE_COPIES[] = Symbol(get(config, :COPIES, "block")))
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
            hk = args.plan.matmulPlan.linked
            "$(CUDA.registers(hk)) registers, $(CUDA.memory(hk).local) bytes of local memory"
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

# the master needs the same definitions: remote calls refer to the functions by name
using CUDA, GemmKernels, DataFrames, Adapt
import Arrow
include(joinpath(DIR, "wmma-contraction.jl"))
eval(WORKER_CODE)

function main()
    w = start_worker()
    configs = DataFrame(Arrow.Table(CONFIGS))
    delete!(ENV, "GK_PROBLEMS")   # problems[tc] must be TCCG contraction tc
    problems = generate_problems()
    rows = []
    for tc in TCS
        problem = problems[tc]
        sel = filter(:name => ==(problem.name), configs)
        # a sweep: its fastest successful configuration (set = gap)
        "status" in names(sel) && (sel = filter(:status => ==("success"), sel))
        (nrow(sel) == 1 || (SET in ("gap", "partialk", "permute", "edges", "fuse", "copies", "mma", "direct") && nrow(sel) > 1)) ||
            (@warn "TC$tc: $(nrow(sel)) configurations in $CONFIGS; skipped"; continue)
        thesis = NamedTuple(sel[argmin(sel.time), :])
        println("== TC$tc $(problem.name): thesis configuration $(repr_row(thesis)), $(round(thesis.time * 1e6; digits=1)) μs in the thesis")

        remotecall_fetch(setup_problem, w, problem)
        cutensor = remotecall_fetch(measure_baseline, w, SAMPLES)
        cutensor_own = remotecall_fetch(measure_baseline, w, SAMPLES, true)
        println("   cuTENSOR: $(round(cutensor * 1e6; digits=1)) μs with GETT forced, $(round(cutensor_own * 1e6; digits=1)) μs with its own choice")

        for var in (SET == "indexing" ? indexing_variants(tc) : SET == "edge" ? edge_variants(tc) :
                    SET == "asyncdb" ? asyncdb_variants(tc) : SET == "gap" ? gap_variants(tc, thesis) :
                    SET == "partialk" ? partialk_variants(tc, thesis) :
                    SET == "permute" ? permute_variants(tc, thesis) :
                    SET == "edges" ? edge_variants(tc, thesis) :
                    SET == "fuse" ? fuse_variants(tc, thesis) :
                    SET == "copies" ? copies_variants(tc, thesis) :
                    SET == "mma" ? mma_variants(tc, thesis) :
                    SET == "direct" ? direct_variants(tc, thesis) :
                    variants(tc))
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
                     relative_own_pct = NaN, valid = false, outcome = "", registers = "")
            try
                status, info = remotecall_fetch(prepare_variant, w, config, split_k)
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
                    isnan(row.ours_us) ? row.outcome : "$(row.ours_us) μs ($(row.relative_pct)% of cuTENSOR's speed, $(row.relative_own_pct)% of its own choice's)$(row.valid ? "" : ", INVALID")$(isempty(row.registers) ? "" : "; " * row.registers)")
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
