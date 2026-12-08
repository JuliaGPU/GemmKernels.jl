# Ranks TCs with the cost model exactly as the tuner does (model_order: this GPU's kernels and
# properties, and the tuner's own pre-check), outside a sweep: a quick check that the ranking
# and the pre-check work before a sweep depends on them, and how long the ranking takes.
#
# usage (on the GPU machine):
#   julia --project=tuning --threads=8 tuning/rank-check.jl [TCs, default 14,19]
#
# Exits with status 1 if a ranking fails.

using CUDA, GemmKernels, DataFrames
import Arrow
include(joinpath(@__DIR__, "wmma-contraction.jl"))

delete!(ENV, "GK_PROBLEMS")
const TCS = parse.(Int, split(get(ARGS, 1, "14,19"), ','))
problems = generate_problems()
ok = true
for tc in TCS
    problem = problems[tc]
    try
        t = @elapsed ((candidates, _) = model_order(problem))
        println("TC$tc: ranked $(length(candidates)) configurations in $(round(t; digits = 1)) s ",
                "($(Threads.nthreads()) threads, $(length(KERNEL_STRINGS)) kernels)")
    catch err
        println("TC$tc: the ranking failed: ", sprint(showerror, err, catch_backtrace()))
        global ok = false
    end
    flush(stdout)
end
ok || exit(1)
