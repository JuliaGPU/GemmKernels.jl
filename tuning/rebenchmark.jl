# Run only tune.jl's phase 3 again on saved results: benchmark the best configurations of every
# problem in a configs file next to both cuTENSOR variants, and write best-configs.bin, the plot
# and the CSV, without tuning anything. For when phase 3 failed, or its code changed, after a
# sweep. GK_PROBLEMS must select the same TCs as the sweep did (unset: all 48). Like phase 3, it
# needs the GPU to itself; use the same clock settings as the sweep.
#
# usage: julia +1.11 --project=tuning tuning/rebenchmark.jl [tuning/configs.arrow]
# Writes best-configs.bin, <device>.pdf and <device>.csv next to tune.jl; an existing
# best-configs.bin is renamed to best-configs.bin.old.

using Serialization, DataFrames
import Arrow

# load tune.jl's functions without starting a sweep
src = read(joinpath(@__DIR__, "tune.jl"), String)
call = "if !isinteractive() && myid() == 1\n    main()\nend"
occursin(call, src) || error("tune.jl no longer ends with its usual call of main(): update rebenchmark.jl")
include_string(Main, replace(src, call => ""), joinpath(@__DIR__, "tune.jl"))

path = get(ARGS, 1, joinpath(@__DIR__, "configs.arrow"))
all_configs = copy(DataFrame(Arrow.Table(path)))
# as tune.jl: Arrow turns nested vectors into subarrays
for col in names(all_configs)
    if eltype(all_configs[!, col]) <: SubArray
        all_configs[!, col] = map(Vector, all_configs[!, col])
    end
end
@info "Loaded $(nrow(all_configs)) configurations from $path"

best_path = joinpath(@__DIR__, "best-configs.bin")
isfile(best_path) && mv(best_path, best_path * ".old"; force = true)
# a kernel cache of its own, deleted when Julia exits, instead of the shared scratch folder
kernel_cache_run = KERNEL_CACHE_CLEANUP ? mktempdir(get_scratch!(GemmKernels, "matmul_cache"); prefix = "rebenchmark-") : nothing
compile_phase3_ahead(all_configs; kernel_cache_run)
best_configs = benchmark_configs(copy(all_configs); kernel_cache_run)
serialize(best_path, best_configs)
@info "Wrote $best_path"
plot_best_configs(all_configs, best_configs)
