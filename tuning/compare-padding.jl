# Compares the two paddings of the shared tiles of A and B (Tensors.SHARED_PADDING: :default,
# 16 bytes per column, and :auto, none for columns of 16, 32 or 64 bytes; see src/tensors/gett.jl)
# on the fastest configurations of a sweep: each configuration is timed with both, interleaved,
# and its results verified with both.
#
# usage (on the GPU machine, with nothing else running on the GPU):
#
#   julia --project=tuning tuning/compare-padding.jl <configs.arrow> 12,9,20,1 [top = 15] > padding.csv
#
# Output: one CSV row per configuration: TC, rank in the sweep, the configuration, its time in
# the sweep, the minimum of 10 runs with each padding (μs, CUDA events), and whether both results
# are correct.

using CUDA, GemmKernels, DataFrames, Adapt, Printf
import Arrow
include(joinpath(@__DIR__, "wmma-contraction.jl"))

configs = DataFrame(Arrow.Table(ARGS[1]))
configs = filter(:status => ==("success"), configs)
selected = parse.(Int, split(ARGS[2], ','))
top = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 15

function timed(problem, data, args; runs = 10)
    execute(problem, data...; args...)
    synchronize()
    minimum(1e6 * CUDA.@elapsed(execute(problem, data...; args...)) for _ in 1:runs)
end

println("tc,rank,config,sweep_us,default_us,auto_us,auto_vs_default,valid")
for (tc, problem) in enumerate(generate_problems())
    tc in selected || continue
    rows = filter(:name => ==(problem.name), configs)
    nrow(rows) == 0 && continue
    rows = sort(rows, :time)[1:min(top, nrow(rows)), :]
    data = allocate_data(problem)
    initialize_data(problem, data...)
    reference = Array(calculate_reference(problem, data...))
    for (rank, row) in enumerate(eachrow(rows))
        config = NamedTuple(row)
        params = create_params(config)
        variants = Dict{Symbol, Any}()
        valid = true
        for padding in (:default, :auto)
            GemmKernels.Tensors.SHARED_PADDING[] = padding
            args = try
                prepare(problem, data...; params...)
            catch err
                @warn "TC$tc rank $rank, $padding padding: $(sprint(showerror, err))"
                nothing
            finally
                GemmKernels.Tensors.OVERRIDE_do_override = false
                GemmKernels.Tensors.SHARED_PADDING[] = :default
            end
            args === nothing && continue
            initialize_data(problem, data...; params...)
            valid &= verify(problem, reference, adapt(Array, execute(problem, data...; args...)))
            variants[padding] = args
        end
        # interleaved: default, auto, default, auto, ... (the minimum of each)
        t = Dict(p => Inf for p in keys(variants))
        for _ in 1:3, p in (:default, :auto)
            haskey(variants, p) && (t[p] = min(t[p], timed(problem, data, variants[p])))
        end
        td, ta = get(t, :default, NaN), get(t, :auto, NaN)
        @printf("%d,%d,\"%s\",%.1f,%.1f,%.1f,%.3f,%s\n", tc, rank, repr_row(config), 1e6 * config.time,
                td, ta, ta / td, valid)
        flush(stdout)
    end
    foreach(CUDA.unsafe_free!, data)
    GC.gc(true); CUDA.reclaim()
end
