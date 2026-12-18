# Checks that the model order of tuning/model-order.jl is the same as that of an earlier
# version of the file (e.g. after a change to how it computes the order), and times the
# current version on the largest ranking of the TCCG suite (TC14: split-K, the PERMUTE
# dimension). Needs no GPU: model-order.jl only uses Base.
#
#   git show f23bc8a:tuning/model-order.jl > /tmp/old-model-order.jl
#   julia --threads=8 tuning/check-model-order.jl /tmp/old-model-order.jl
#
# Exits with status 1 if an order differs.

# the earlier version on one thread, and with its candidates concatenated in linear time
# (its reduce(vcat, found; init) took hours for TC14; neither changes the order)
module Old end
Base.include_string(Old, replace(read(ARGS[1], String),
                                 "Threads.@threads :dynamic for i in eachindex(work)" => "for i in eachindex(work)",
                                 "candidates = reduce(vcat, found; init = Tuple{Float64, Candidate}[])" =>
                                     "candidates = foldl(append!, found; init = Tuple{Float64, Candidate}[])"),
                    ARGS[1])
include(joinpath(@__DIR__, "model-order.jl"))
using .ModelOrder
using Printf

const SUITE = joinpath(@__DIR__, "..", "test", "benchmark-suite.json")

function tc(n)
    # parse the suite without a JSON package: name and extents per entry
    text = read(SUITE, String)
    names = [m[1] for m in eachmatch(r"\"parseableName\"\s*:\s*\"([^\"]+)\"", text)]
    extents = [parse.(Int, strip.(split(m[1], ','))) for m in eachmatch(r"\"extents\"\s*:\s*\[([^\]]*)\]", text)]
    names[n], extents[n]
end

const KERNELS = ["singlestage", "pipelined", "pipelined_ng", "pipelined_async_2", "pipelined_async_3",
                 "pipelined_async_4", "pipelined_async_db_2", "pipelined_async_db_3", "pipelined_async_db_4"]
const SWIZZLES = ["horizontal-1", "horizontal-2", "horizontal-4", "horizontal-8", "horizontal-16",
                  "vertical-1", "vertical-2", "vertical-4", "vertical-8", "vertical-16"]
# a cheap stand-in for the tuner's pre-check, so that the `valid` path is exercised too
valid(c) = c.BLOCK_M * c.BLOCK_N <= 128 * 128 || c.PERMUTE != "none"

function rank_with(mod, n, permute, split_k; limit = 200_000)
    name, extents = tc(n)
    gpu = mod.GPUInfo(; async = true)
    stats = @timed mod.ordered_candidates(name, extents; kernels = KERNELS, split_k_values = split_k,
                                          indexing_values = ["default", "lean32"],
                                          edge_values = ["pad", "partial"], permute_values = permute,
                                          swizzles = SWIZZLES, gpu, valid, limit, with_estimates = true)
    stats.value, stats.time, stats.bytes
end

# the same configurations with the same estimates in the same order (field by field: the earlier
# version may order the fields differently)
same_config(x, y) = sort(collect(keys(x))) == sort(collect(keys(y))) && all(x[k] == y[k] for k in keys(x))
same(a, b) = length(a) == length(b) && all(x[1] == y[1] && same_config(x[2], y[2]) for (x, y) in zip(a, b))

ok = true
cases = [(1, ["none"], [1]), (20, ["none", "A", "B", "AB"], [1]), (28, ["none", "A", "B", "AB"], [1]),
         (14, ["none"], [1, 2]), (13, ["none", "AB"], [1])]
println("Threads: $(Threads.nthreads())"); flush(stdout)
for (n, permute, split_k) in cases
    old, t_old, b_old = rank_with(Old.ModelOrder, n, permute, split_k)
    new, t_new, b_new = rank_with(ModelOrder, n, permute, split_k)
    s = same(old, new)
    global ok = ok && s
    @printf("TC%-2d permute %-14s split-K %-10s: %s, %7d configurations; old %6.1f s, %6.1f GB allocated; new %6.1f s, %6.1f GB\n",
            n, join(permute, ','), join(split_k, ','), s ? "same order" : "ORDER DIFFERS", length(new),
            t_old, b_old / 1e9, t_new, b_new / 1e9)
    if !s
        i = findfirst(i -> !same(old[i:i], new[i:i]), 1:min(length(old), length(new)))
        println("   first difference at $i: old $(get(old, something(i, 1), nothing))\n   new $(get(new, something(i, 1), nothing))")
    end
    flush(stdout)
end

# the current version on TC14 as the tuner ranks it on an RTX 4070 (split-K 1-16, PERMUTE, the
# kernels the tuner slices by default)
GC.gc()
name, extents = tc(14)
SLICED = [k * "_sliced_$n" for k in ("singlestage", "pipelined", "pipelined_async_2", "pipelined_async_3",
                                     "pipelined_async_4") for n in (2, 4)]
stats = @timed ordered_candidates(name, extents; kernels = vcat(KERNELS, SLICED),
                                  split_k_values = [1, 2, 4, 8, 16], indexing_values = ["default", "lean32"],
                                  edge_values = ["pad", "partial"], permute_values = ["none", "A", "B", "AB"],
                                  swizzles = SWIZZLES, gpu = GPUInfo(; async = true), valid)
@printf("TC14 as the tuner ranks it, current version: %d configurations in %.1f s (%.1f GB allocated, max RSS %.1f GB)\n",
        length(stats.value), stats.time, stats.bytes / 1e9, Sys.maxrss() / 1e9)

ok || (println("THE ORDER DIFFERS"); exit(1))
println("all orders the same")
