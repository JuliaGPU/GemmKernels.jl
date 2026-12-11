# Our best time per TC relative to cuTENSOR's own choice of algorithm (CUTENSOR_ALGO_DEFAULT),
# from a sweep's best-configs.bin, in the style of the tuner's chart against cuTENSOR with GETT
# forced (4 December 2026). Needs no GPU: Serialization, DataFrames, JSON and what
# plot-relative.jl needs (Plots, StatsBase, LaTeXStrings).
#
#   julia --project=tuning tuning/plot-vs-own.jl best-configs.bin out.pdf [title]
using Serialization, DataFrames, JSON
include(joinpath(@__DIR__, "plot-relative.jl"))

best = deserialize(ARGS[1])
out = ARGS[2]
suite = JSON.parsefile(joinpath(@__DIR__, "..", "benchmarks", "tensor-contractions", "benchmark-suite.json"))
number(name) = findfirst(el -> el["parseableName"] == name, suite)
best.tc = number.(best.name)
sort!(best, :tc)
gm1, gm2 = plot_relative(string.(best.tc), best.gemmkernels_times, best.baseline_own_times;
                         ylabel = "Performance relative to cuTENSOR (own choice) [%]", path = out)
println("$out: GM1 $(round(gm1; digits = 1))%, GM2 $(round(gm2; digits = 1))% against cuTENSOR's own choice, $(nrow(best)) TCs")
