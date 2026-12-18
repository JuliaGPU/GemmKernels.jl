# Draw the plot and write the CSV of tune.jl's phase 3 again from saved results, without
# tuning or benchmarking anything: for a new plot layout, or when plotting failed at the end of
# a sweep. GK_PROBLEMS must select the same TCs as the sweep did (unset: all 48).
#
# usage: julia +1.11 --project=tuning tuning/replot.jl tuning/best-configs.bin [tuning/configs.arrow]
# The configs file only gives the coverage per TC; without it the plot is the same.
# Writes <device>.pdf and <device>.csv next to tune.jl, like phase 3.

using Serialization, DataFrames
import Arrow

# load tune.jl's functions without starting a sweep
src = read(joinpath(@__DIR__, "tune.jl"), String)
call = "if !isinteractive() && myid() == 1\n    main()\nend"
occursin(call, src) || error("tune.jl no longer ends with its usual call of main(): update replot.jl")
include_string(Main, replace(src, call => ""), joinpath(@__DIR__, "tune.jl"))

best_configs = deserialize(ARGS[1])
all_configs = length(ARGS) >= 2 ? copy(DataFrame(Arrow.Table(ARGS[2]))) : best_configs
plot_best_configs(all_configs, best_configs)
