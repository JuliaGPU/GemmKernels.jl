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
println("kernels: $KERNEL_STRINGS; indexing: $INDEXING_VALUES; edge: $EDGE_VALUES")
delete!(ENV, "GK_PROBLEMS")
problems = Dict(p.name => p for p in generate_problems())
suite = Dict(p.name => i for (i, p) in enumerate(generate_problems()))

function rank_of(name, winner, gpu)
    problem = problems[name]
    order = ModelOrder.ordered_candidates(name, collect(problem.extents);
        kernels = KERNEL_STRINGS, split_k_values = split_k_values(problem),
        indexing_values = INDEXING_VALUES, edge_values = EDGE_VALUES,
        permute_values = permute_values(problem), swizzles = SWIZZLES, op_shapes = OP_SHAPES,
        gpu, valid = c -> precheck_config(c; max_shmem = gpu.smem_per_block) === nothing)
    k = key(winner)
    something(findfirst(c -> key(c) == k, order), 0), length(order)
end

@printf("%-5s %-28s %10s %10s  %s\n", "TC", "contraction", "rank Ada", "rank own", "winner")
ra, ro = Int[], Int[]
for r in sort(eachrow(best), by = r -> get(suite, r.name, 0))
    a, na = rank_of(r.name, r, ada)
    o, no = rank_of(r.name, r, measured)
    push!(ra, a); push!(ro, o)
    @printf("TC%-3d %-28s %10s %10s  %s %dx%dx%d %dx%d\n", get(suite, r.name, 0), first(r.name, 28),
            a == 0 ? ">$na" : string(a), o == 0 ? ">$no" : string(o), r.kernel_str, r.BLOCK_M, r.BLOCK_N, r.BLOCK_K, r.WARPS_M, r.WARPS_N)
    flush(stdout)
end
both = [(a, o) for (a, o) in zip(ra, ro) if a > 0 && o > 0]
gm(x) = exp(mean(log.(x)))
println()
@printf("over %d TCs ranked by both: geometric mean rank %.0f with Ada's throughputs, %.0f with this GPU's; earlier for %d TCs, later for %d\n",
        length(both), gm(first.(both)), gm(last.(both)), count(x -> x[2] < x[1], both), count(x -> x[2] > x[1], both))
@printf("not in the first 200,000: %d with Ada's, %d with this GPU's\n", count(==(0), ra), count(==(0), ro))
