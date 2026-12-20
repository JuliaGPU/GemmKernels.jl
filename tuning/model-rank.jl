# Where the cost model's order puts a sweep's winners, with an Ada SM's throughputs (as the tuner
# had them before GK_MODEL_THROUGHPUTS) and with this GPU's own (GK_MODEL_THROUGHPUTS, from
# tuning/gpu-throughputs.jl): per TC, the rank of phase 3's winner (best-configs.bin) in the
# model's order of the whole space (as model-scores.jl computes it), 0 if not among its first
# 200,000. A winner ranked earlier is found sooner by a sweep from scratch. The GPU's other
# properties come from the device, as the tuner's model_gpu() reads them. Run with the sweep's
# settings in the environment (GK_TILE_LOOPS, GK_DIRECT_POINTERS, ... as gk-sweep.pbs sets them),
# which decide the kernels, indexing and edge values the order covers. Runs nothing on the GPU.
#
#     GK_MODEL_THROUGHPUTS=1024,128,30 julia --project=tuning tuning/model-rank.jl best-configs.bin
#
# About 20-40 minutes (the order of 48 TCs, twice; GK_MODEL_THREADS ranks on several threads).

using CUDA, GemmKernels, DataFrames, Serialization, Printf, Statistics
import Arrow, CSV          # (types that best-configs.bin holds)

include(joinpath(@__DIR__, "wmma-contraction.jl"))

MODEL_THROUGHPUTS === nothing && error("set GK_MODEL_THROUGHPUTS (tuning/gpu-throughputs.jl prints it)")
const BEST = ARGS[1]
function load_best(p)
    for attempt in 1:10
        b = try
            deserialize(p)
        catch err
            (err isa KeyError && err.key isa Base.PkgId && attempt < 10) || rethrow()
            Base.require(err.key); continue
        end
        return b isa DataFrame ? b : DataFrame(b)
    end
end
best = load_best(BEST)

const FIELDS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K, :kernel_str,
                :SPLIT_K, :INDEXING, :EDGE, :is_A_col_major, :is_B_col_major, :is_D_col_major,
                :PERM_M, :PERM_N, :PERM_K, :cta_swizzle_str, :PERMUTE)
field(c, f) = f in (:PERM_M, :PERM_N, :PERM_K) ? Tuple(getproperty(c, f)) :
              f === :PERMUTE && !hasproperty(c, f) ? "none" : getproperty(c, f)
key(c) = Tuple(field(c, f) for f in FIELDS)

measured = model_gpu()
ada = ModelOrder.GPUInfo(; (f => getfield(measured, f) for f in fieldnames(ModelOrder.GPUInfo))...,
                         tensor_macs = ModelOrder.ada_6000.tensor_macs, shared_bytes = ModelOrder.ada_6000.shared_bytes,
                         global_bytes = ModelOrder.ada_6000.global_bytes)
println("the GPU: $(CUDA.name(device())), $(measured.sms) SMs")
println("Ada's throughputs:  $(ada.tensor_macs), $(ada.shared_bytes), $(ada.global_bytes)")
println("this GPU's:         $(measured.tensor_macs), $(measured.shared_bytes), $(measured.global_bytes)")
println("per-kernel factors: ", isempty(get(ENV, "GK_MODEL_FACTORS", "")) ? "revision 2's (the RTX 6000 Ada's)" : ENV["GK_MODEL_FACTORS"],
        " (", join(("$k $(round(v; digits = 3))" for (k, v) in sort(collect(ModelOrder.MODEL_FACTORS.kernel))), ", "),
        "; partial $(round(ModelOrder.MODEL_FACTORS.partial; digits = 3)))")
println("kernels: $KERNEL_STRINGS; indexing: $INDEXING_VALUES; edge: $EDGE_VALUES")
delete!(ENV, "GK_PROBLEMS")
problems = Dict(p.name => p for p in generate_problems())
suite = Dict(p.name => i for (i, p) in enumerate(generate_problems()))

const SHAPE = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K, :kernel_str)
shape(c) = Tuple(getproperty(c, f) for f in SHAPE)
# the winner's rank, its tile shape's first rank (any layout, swizzle, split-K, ...), the order's
# length, and the winner's estimate over the order's best (how much slower the model thinks it is)
function rank_of(name, winner, gpu)
    problem = problems[name]
    order = ModelOrder.ordered_candidates(name, collect(problem.extents);
        kernels = KERNEL_STRINGS, split_k_values = split_k_values(problem),
        indexing_values = INDEXING_VALUES, edge_values = EDGE_VALUES,
        permute_values = permute_values(problem), swizzles = SWIZZLES, op_shapes = OP_SHAPES,
        gpu, valid = c -> precheck_config(c; max_shmem = gpu.smem_per_block) === nothing, with_estimates = true)
    k = key(winner); sh = shape(winner)
    r = something(findfirst(x -> key(x[2]) == k, order), 0)
    rs = something(findfirst(x -> shape(x[2]) == sh, order), 0)
    e = ModelOrder.score(winner; gpu, problem = ModelOrder.Problem(name, collect(problem.extents)))
    r, rs, length(order), isempty(order) ? NaN : e / first(order)[1]
end
rankstr(r, n) = r == 0 ? ">$n" : string(r)

@printf("%-5s %-26s %9s %9s %6s %9s %9s %6s  %s\n", "TC", "contraction", "Ada rank", "shape", "est", "own rank", "shape", "est", "winner")
ra, ro, sa, so, tcn = Int[], Int[], Int[], Int[], Int[]
for r in sort(eachrow(best), by = r -> get(suite, r.name, 0))
    a, as, na, ea = rank_of(r.name, r, ada)
    o, os, no, eo = rank_of(r.name, r, measured)
    push!(ra, a); push!(ro, o); push!(sa, as); push!(so, os); push!(tcn, get(suite, r.name, 0))
    @printf("TC%-3d %-26s %9s %9s %6.2f %9s %9s %6.2f  %s %dx%dx%d %dx%d op %dx%dx%d\n", get(suite, r.name, 0), first(r.name, 26),
            rankstr(a, na), rankstr(as, na), ea, rankstr(o, no), rankstr(os, no), eo,
            r.kernel_str, r.BLOCK_M, r.BLOCK_N, r.BLOCK_K, r.WARPS_M, r.WARPS_N, r.OP_M, r.OP_N, r.OP_K)
    flush(stdout)
end
println("(rank: the winner's; shape: the first configuration of its tile shape and kernel; est: the model's estimate of the winner over its best)")
both = [(a, o) for (a, o) in zip(ra, ro) if a > 0 && o > 0]
gm(x) = exp(mean(log.(x)))
println()
@printf("over %d TCs ranked by both: geometric mean rank %.0f with Ada's throughputs, %.0f with this GPU's; earlier for %d TCs, later for %d\n",
        length(both), gm(first.(both)), gm(last.(both)), count(x -> x[2] < x[1], both), count(x -> x[2] > x[1], both))
@printf("not in the first 200,000: %d with Ada's, %d with this GPU's; their tile shapes not: %d and %d\n", count(==(0), ra), count(==(0), ro), count(==(0), sa), count(==(0), so))
bs = [(a, o) for (a, o) in zip(sa, so) if a > 0 && o > 0]
isempty(bs) || @printf("the winners' tile shapes, over %d TCs ranked by both: geometric mean rank %.0f with Ada's throughputs, %.0f with this GPU's; earlier for %d TCs, later for %d\n",
                       length(bs), gm(first.(bs)), gm(last.(bs)), count(x -> x[2] < x[1], bs), count(x -> x[2] > x[1], bs))

# the design TCs (8-14, 19-30, on which calibrate-factors.jl fits) and the held-out ones apart
for (label, sel) in (("design TCs (8-14, 19-30)", t -> t in 8:14 || t in 19:30), ("held-out TCs", t -> !(t in 8:14 || t in 19:30)))
    idx = findall(sel, tcn)
    @printf("%s: winners not in the first 200,000: %d with Ada's throughputs, %d with this GPU's; tile shapes not: %d and %d",
            label, count(i -> ra[i] == 0, idx), count(i -> ro[i] == 0, idx), count(i -> sa[i] == 0, idx), count(i -> so[i] == 0, idx))
    b2 = [(sa[i], so[i]) for i in idx if sa[i] > 0 && so[i] > 0]
    isempty(b2) ? println() : @printf("; tile shapes ranked by both (%d): geometric mean %.0f and %.0f\n", length(b2), gm(first.(b2)), gm(last.(b2)))
end
