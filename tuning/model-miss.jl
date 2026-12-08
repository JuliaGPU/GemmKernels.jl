# Why didn't the model order find what the random order found? For a TC tuned with both
# orders, this compares the model's estimates with the times measured in the random run:
#
#  1. the random run's best configurations: the model's estimate for each, and its rank in the
#     tuner's model order (or why it is not in it: rejected by the model's validity rules, or
#     valid but dropped as not among its structure's best layouts or beyond the order's limit);
#  2. how well the estimates rank the random run's measured configurations (Spearman), and the
#     ratio of measured to estimated time per kernel, edge, indexing and split-K, i.e. which of
#     the model's terms are off;
#  3. with the model run's file too: where that run's best ranks and what the model estimated.
#
# Runs nothing on the GPU (loading the tuner's code only queries the device, as the tuner does).
# Run from the repository root:
#   nice -n 19 julia +1.11 --project=tuning tuning/model-miss.jl RANDOM.arrow [MODEL.arrow] [top]
#   nice -n 19 julia +1.11 --project=tuning tuning/model-miss.jl DIR [top]
# With a directory (e.g. tuning/orders), every random+events-tc<N>-r<R>.arrow in it is paired
# with model+events-tc<N>-r<R>.arrow. The model's estimates are in its own units (cycles):
# only their ratios mean something.
#
# This only evaluates the model on the TC; changing its rules from what this shows touches the
# held-out TCs (see the report's to-do on rule changes).

using CUDA, GemmKernels, DataFrames, Statistics, Printf
import Arrow

include(joinpath(@__DIR__, "wmma-contraction.jl"))

const PAIRS, TOP = if isdir(ARGS[1])
    files = filter(f -> startswith(f, "random+events-tc") && endswith(f, ".arrow"), readdir(ARGS[1]))
    pairs = [(joinpath(ARGS[1], f), let m = joinpath(ARGS[1], replace(f, "random+" => "model+"))
                                        isfile(m) ? m : nothing end) for f in files]
    sort!(pairs; by = p -> parse(Int, match(r"tc(\d+)", p[1])[1]))
    pairs, parse(Int, get(ARGS, 2, "15"))
else
    [(ARGS[1], length(ARGS) >= 2 && !isempty(ARGS[2]) ? ARGS[2] : nothing)], parse(Int, get(ARGS, 3, "15"))
end

const FIELDS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K, :kernel_str,
                :SPLIT_K, :INDEXING, :EDGE, :is_A_col_major, :is_B_col_major, :is_D_col_major,
                :PERM_M, :PERM_N, :PERM_K, :cta_swizzle_str)
key(c) = Tuple(f in (:PERM_M, :PERM_N, :PERM_K) ? Tuple(getproperty(c, f)) : getproperty(c, f) for f in FIELDS)

# the GPU as the tuner's model sees it on the RTX 6000 Ada (model_gpu() reads the same values
# from the device)
const GPU = ModelOrder.GPUInfo(; async = TUNE_ASYNC, max_tuple_splat = min(MAX_TUPLE_SPLAT, typemax(Int32)))
const MAX_SHMEM = GPU.smem_per_block

us(t) = @sprintf("%.1f", 1e6 * t)
est(e) = @sprintf("%.3g", e)   # the model's units
timed(df) = filter(r -> r.status in ("success", "slow") && isfinite(r.time) && r.time > 0, df)

function spearman(x, y)
    rank(v) = (p = sortperm(v); r = similar(v, Float64); r[p] = 1:length(v); r)
    cor(rank(x), rank(y))
end

delete!(ENV, "GK_PROBLEMS")
problems = Dict(p.name => p for p in generate_problems())

for (RANDOM_RUN, MODEL_RUN) in PAIRS
random_df = DataFrame(Arrow.Table(read(RANDOM_RUN)))
println("#### $RANDOM_RUN", MODEL_RUN === nothing ? "" : " and $MODEL_RUN")
for name in unique(random_df.name)
    problem = problems[name]
    rdf = timed(filter(r -> r.name == name, random_df))
    p = ModelOrder.Problem(name, collect(problem.extents))
    println("== $name: $(nrow(rdf)) timed configurations in the random run")

    # the tuner's model order, with estimates
    t = @elapsed order = ModelOrder.ordered_candidates(name, collect(problem.extents);
        kernels = KERNEL_STRINGS, split_k_values = split_k_values(problem),
        indexing_values = INDEXING_VALUES, edge_values = EDGE_VALUES, swizzles = SWIZZLES,
        gpu = GPU, with_estimates = true,
        valid = c -> precheck_config(c; max_shmem = MAX_SHMEM) === nothing)
    rank_of = Dict(key(c) => i for (i, (_, c)) in enumerate(order))
    estimates = sort([e for (e, _) in order])
    println("   model order: $(length(order)) configurations ($(round(t; digits = 1)) s); its top 3:")
    for (e, c) in first(order, 3)
        println("     est $(est(e))  $(repr_row(c))")
    end

    # 1. the random run's best configurations
    rdf.estimate = [ModelOrder.score(r; gpu = GPU, problem = p) for r in eachrow(rdf)]
    sort!(rdf, :time)
    println("   the random run's best $TOP: measured, model estimate, rank in the model order")
    for r in first(eachrow(rdf), TOP)
        rk = get(rank_of, key(r), nothing)
        where_ = if rk !== nothing
            "rank $rk"
        elseif !isfinite(r.estimate)
            "not in the order: invalid for the model"
        else
            pos = searchsortedfirst(estimates, r.estimate)
            "not in the order (estimate would rank ~$pos): not among its structure's best layouts, or the pre-check"
        end
        println("     $(us(r.time)) μs  est $(est(r.estimate))  $where_  $(repr_row(r))")
    end

    # 2. how well the estimates rank what was measured, and per-term ratios
    fin = filter(r -> isfinite(r.estimate), rdf)
    println(@sprintf("   Spearman(estimate, measured) over %d configurations: %.2f (%d invalid for the model)",
                     nrow(fin), spearman(fin.estimate, fin.time), nrow(rdf) - nrow(fin)))
    best10 = filter(r -> r.time <= 1.1 * minimum(rdf.time), rdf)
    println("   within 10% of the random run's best: $(nrow(best10)); of these in the model order: ",
            count(r -> haskey(rank_of, key(r)), eachrow(best10)))
    fin.ratio = fin.time ./ fin.estimate
    for col in (:kernel_str, :EDGE, :INDEXING, :SPLIT_K)
        g = combine(groupby(fin, col), :ratio => median => :median_ratio, :time => minimum => :best,
                    nrow => :n)
        sort!(g, :median_ratio)
        println("   measured/estimated by $col: ",
                join(["$(getproperty(r, col)) $(round(r.median_ratio; sigdigits = 3)) (n $(r.n), best $(us(r.best)) μs)"
                      for r in eachrow(g)], "; "))
    end

    # 3. the model run
    if MODEL_RUN !== nothing
        mdf = timed(filter(r -> r.name == name, DataFrame(Arrow.Table(read(MODEL_RUN)))))
        if nrow(mdf) > 0
            sort!(mdf, :time)
            println("   the model run: $(nrow(mdf)) timed; its best 5:")
            for r in first(eachrow(mdf), 5)
                rk = get(rank_of, key(r), nothing)
                println("     $(us(r.time)) μs  est $(est(ModelOrder.score(r; gpu = GPU, problem = p)))  ",
                        rk === nothing ? "random slot" : "rank $rk", "  $(repr_row(r))")
            end
        end
    end
    println()
end
end
