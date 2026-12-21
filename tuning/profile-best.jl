# Profile the best configuration of some TCCG contractions, and cuTENSOR on the same data,
# with Nsight Compute: one launch each, inside an NVTX range "TC<n> ours", "TC<n> cutensor"
# (cuTENSOR with its GETT algorithm forced, as in the paper) or "TC<n> cutensor own" (cuTENSOR
# with its own choice of algorithm).
#
# usage (on the GPU machine, with nothing else running on the GPU; Nsight Compute needs access
# to the GPU performance counters, i.e. root, unless the driver allows it for all users):
#
#   ncu --profile-from-start off --nvtx --set full --target-processes all -o profile-best \
#       julia +1.11 --project=tuning tuning/profile-best.jl <configs.arrow> [9,10,11,...]
#   ncu --import profile-best.ncu-rep --csv --page raw > profile-best.csv
#
# <configs.arrow> holds one configuration per contraction (e.g. the thesis's best ones), or a
# whole sweep: then the fastest successful configuration per contraction is profiled. The
# second argument selects contractions by their TCCG number (default: all 48). The script
# also prints, per contraction, which configuration it profiled and whether its result is
# correct; profile-best-manifest.csv keeps the same information.
#
# With GK_PROFILE_INDEXING=default,lean32, each contraction's configuration is profiled once
# per address arithmetic of the GETT layouts, in ranges "TC<n> ours default" etc. Likewise
# GK_PROFILE_EDGE=pad,partial profiles it with padding and with partial edge tiles; with both,
# every combination is profiled ("TC<n> ours lean32 partial" etc.). GK_PROFILE_KERNELS (kernel
# strings as in the tuner, e.g. pipelined,pipelined_async_3) profiles the configuration with
# each of those kernels instead of its own, in the same combinations. GK_PROFILE_PADDING (e.g.
# default,auto) profiles it with each padding of the shared tiles of A and B
# (Tensors.SHARED_PADDING), in ranges "TC<n> ours ... auto" etc. GK_PROFILE_OPERATORS (wmma, mma)
# profiles it with the WMMA operator as tuned and with mma.sync (Operator.MMAOp, 16 x 8 x 16), in
# ranges "TC<n> ours ... wmma" and "... mma".
#
# Nsight Compute locks the clocks to the base clock by default (--clock-control base), so
# the kernel durations it reports are not those of the tuner.

using CUDA, GemmKernels, DataFrames, Adapt, JSON
import Arrow
include(joinpath(@__DIR__, "wmma-contraction.jl"))

# (CUDA.jl 6: in CUDATools)
const NVTX = isdefined(CUDA, :NVTX) ? getfield(CUDA, :NVTX) : getfield(getfield(CUDA, :CUDATools), :NVTX)

configs = DataFrame(Arrow.Table(ARGS[1]))
if "status" in names(configs)
    configs = filter(:status => ==("success"), configs)
end
selected = length(ARGS) >= 2 ? parse.(Int, split(ARGS[2], ',')) : collect(1:length(jsonData))

function best_config(configs, name)
    rows = filter(:name => ==(name), configs)
    nrow(rows) == 0 && return nothing
    return NamedTuple(rows[argmin(rows.time), :])
end

const INDEXINGS = filter(!isempty, String.(strip.(split(get(ENV, "GK_PROFILE_INDEXING", ""), ','))))
const EDGES = filter(!isempty, String.(strip.(split(get(ENV, "GK_PROFILE_EDGE", ""), ','))))
const KERNELS = filter(!isempty, String.(strip.(split(get(ENV, "GK_PROFILE_KERNELS", ""), ','))))
const PADDINGS = filter(!isempty, String.(strip.(split(get(ENV, "GK_PROFILE_PADDING", ""), ','))))
const OPERATORS = filter(!isempty, String.(strip.(split(get(ENV, "GK_PROFILE_OPERATORS", ""), ','))))

function profile_tc(tc, problem, config)
    data = allocate_data(problem)
    # the permutation kernel's fastest variant per operand, as in the tuner
    choose_permutations!(problem, data)
    initialize_data(problem, data...)
    reference = Array(calculate_reference(problem, data...))

    baseline_args = prepare_baseline(problem, data...; algo = :gett)
    execute_baseline(problem, data...; baseline_args...)
    own_args = prepare_baseline(problem, data...; algo = :default)
    execute_baseline(problem, data...; own_args...)

    # each variant: compile, warm up and verify outside the profiled range, then profile
    valid = true
    for indexing in (isempty(INDEXINGS) ? [nothing] : INDEXINGS),
        edge in (isempty(EDGES) ? [nothing] : EDGES),
        kernel in (isempty(KERNELS) ? [nothing] : KERNELS),
        padding in (isempty(PADDINGS) ? [nothing] : PADDINGS),
        operator in (isempty(OPERATORS) ? [nothing] : OPERATORS)
        variant = config
        operator == "mma" && (variant = merge(variant, (; OPERATOR = "mma", OP_M = 16, OP_N = 8, OP_K = 16)))
        kernel === nothing || (variant = merge(variant, (; kernel_str = kernel)))
        indexing === nothing || (variant = merge(variant, (; INDEXING = indexing)))
        edge === nothing || (variant = merge(variant, (; EDGE = edge)))
        params = create_params(variant)
        GemmKernels.Tensors.SHARED_PADDING[] = padding === nothing ? SHARED_PADDING_MODE : Symbol(padding)
        args = try
            prepare(problem, data...; params...)
        catch err
            # (11 December 2026) a kernel of GK_PROFILE_KERNELS may not fit the configuration
            err isa GemmKernels.ConfigError || rethrow()
            println("TC$tc $(join(filter(!isnothing, [kernel, indexing, edge, padding, operator]), ' ')): rejected: $(sprint(showerror, err))")
            nothing
        finally
            GemmKernels.Tensors.OVERRIDE_do_override = false
            GemmKernels.Tensors.SHARED_PADDING[] = SHARED_PADDING_MODE   # (GK_SHARED_PADDING)
        end
        args === nothing && continue
        initialize_data(problem, data...; params...)
        valid &= verify(problem, reference, adapt(Array, execute(problem, data...; args...)))
        synchronize()
        label = join(filter(!isnothing, ["TC$tc ours", kernel, indexing, edge, padding, operator]), ' ')
        CUDA.@profile external=true NVTX.@range label execute(problem, data...; args...)
    end
    CUDA.@profile external=true NVTX.@range "TC$tc cutensor" execute_baseline(problem, data...; baseline_args...)
    CUDA.@profile external=true NVTX.@range "TC$tc cutensor own" execute_baseline(problem, data...; own_args...)

    foreach(CUDA.unsafe_free!, data)
    return valid
end

# (11 December 2026) A contraction beyond the TCCG ones in GK_SUITE (e.g. tuning/layout-suite.jl's)
# may name a "source" TCCG contraction, whose best configuration it takes, with the overrides of
# its "layout" (PERM_M, PERM_N, PERM_K, is_A_col_major, is_B_col_major, PERMUTE), as
# try-variants.jl's set bk does.
const SUITE = haskey(ENV, "GK_SUITE") ? JSON.parsefile(ENV["GK_SUITE"]) : nothing
source_entry(tc) = (SUITE !== nothing && tc <= length(SUITE) && haskey(SUITE[tc], "source")) ? SUITE[tc] : nothing

manifest = []
const PROBLEMS = generate_problems()
for (tc, problem) in enumerate(PROBLEMS)
    tc in selected || continue
    entry = source_entry(tc)
    config = best_config(configs, entry === nothing ? problem.name : PROBLEMS[entry["source"]].name)
    if config !== nothing && entry !== nothing
        config = merge(config, (; (Symbol(k) => (v isa AbstractVector ? Int.(v) : v) for (k, v) in entry["layout"])...))
    end
    if config === nothing
        @warn "TC$tc ($(problem.name)): no configuration in $(ARGS[1]); skipped"
        continue
    end
    valid = profile_tc(tc, problem, config)
    println("TC$tc: $(repr_row(config)), $(round(config.time * 1e6; digits=1)) μs in the tuner, valid: $valid")
    push!(manifest, (; tc, name = problem.name, config = repr_row(config),
                       tuner_us = round(config.time * 1e6; digits = 1), valid))
    GC.gc(true); CUDA.reclaim()
end

open("profile-best-manifest.csv", "w") do io
    println(io, "tc,name,config,tuner_us,valid")
    for m in manifest
        println(io, join((m.tc, m.name, "\"$(m.config)\"", m.tuner_us, m.valid), ","))
    end
end
