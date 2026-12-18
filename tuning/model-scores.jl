# Exports the model order's numbers (revision 1) for every TC of a sweep, for checking a port of
# the model and for analysing its errors offline:
#
#   <out>-rows.csv: for every row of the sweep, the model's estimate (Inf if the model considers
#                   it invalid) and its rank in the tuner's model order (0 if not in it);
#   <out>-top.csv:  each TC's first GK_SCORES_TOP (default 3000) configurations of the model
#                   order, with their estimates and fields.
#
# Runs nothing on the GPU (loading the tuner's code only queries the device, as the tuner does).
# From the repository root:
#   nice -n 19 julia +1.11 --project=tuning tuning/model-scores.jl tuning/verify/configs.arrow model-scores
# Takes about 10-15 minutes (the order of 48 TCs).

using CUDA, GemmKernels, DataFrames, Printf
import Arrow

include(joinpath(@__DIR__, "wmma-contraction.jl"))

const SWEEP = ARGS[1]
const OUT = get(ARGS, 2, "model-scores")
const TOP = parse(Int, get(ENV, "GK_SCORES_TOP", "3000"))

const FIELDS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K, :kernel_str,
                :SPLIT_K, :INDEXING, :EDGE, :is_A_col_major, :is_B_col_major, :is_D_col_major,
                :PERM_M, :PERM_N, :PERM_K, :cta_swizzle_str)
key(c) = Tuple(f in (:PERM_M, :PERM_N, :PERM_K) ? Tuple(getproperty(c, f)) : getproperty(c, f) for f in FIELDS)
field_str(v) = v isa AbstractVector || v isa Tuple ? join(v, ' ') : string(v)

const GPU = ModelOrder.GPUInfo(; async = TUNE_ASYNC, max_tuple_splat = min(MAX_TUPLE_SPLAT, typemax(Int32)))
println("GPU as the model sees it: $GPU; model revision $(ModelOrder.REVISION)")
println("kernels: $KERNEL_STRINGS; indexing: $INDEXING_VALUES; edge: $EDGE_VALUES")

df = DataFrame(Arrow.Table(read(SWEEP)))
delete!(ENV, "GK_PROBLEMS")
problems = Dict(p.name => p for p in generate_problems())

rows_io = open("$OUT-rows.csv", "w")
println(rows_io, "row,name,estimate,rank")
top_io = open("$OUT-top.csv", "w")
println(top_io, "name,rank,estimate,", join(FIELDS, ','))

for (k, name) in enumerate(unique(df.name))
    problem = problems[name]
    p = ModelOrder.Problem(name, collect(problem.extents))
    t = @elapsed order = ModelOrder.ordered_candidates(name, collect(problem.extents);
        kernels = KERNEL_STRINGS, split_k_values = split_k_values(problem),
        indexing_values = INDEXING_VALUES, edge_values = EDGE_VALUES, swizzles = SWIZZLES,
        gpu = GPU, with_estimates = true,
        valid = c -> precheck_config(c; max_shmem = GPU.smem_per_block) === nothing)
    rank_of = Dict(key(c) => i for (i, (_, c)) in enumerate(order))
    for (i, (e, c)) in enumerate(first(order, TOP))
        println(top_io, name, ',', i, ',', e, ',', join((field_str(getproperty(c, f)) for f in FIELDS), ','))
    end
    idx = findall(==(name), df.name)
    for i in idx
        r = df[i, :]
        e = ModelOrder.score(r; gpu = GPU, problem = p)
        println(rows_io, i, ',', name, ',', e, ',', get(rank_of, key(r), 0))
    end
    n = length(idx)
    println("[$k] $name: split-K $(split_k_values(problem)), $(length(order)) in order ($(round(t; digits = 1)) s), $n rows")
    flush(stdout); flush(rows_io); flush(top_io)
end
close(rows_io); close(top_io)
run(`gzip -f $OUT-rows.csv $OUT-top.csv`)
println("written: $OUT-rows.csv.gz, $OUT-top.csv.gz")
