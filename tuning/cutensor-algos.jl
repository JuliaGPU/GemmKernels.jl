# Time cuTENSOR on every TCCG contraction twice: with its GETT algorithm forced (the baseline
# of the paper and of tune.jl) and with the algorithm it chooses itself with its own heuristic
# (CUTENSOR_ALGO_DEFAULT, which may pick TTGT: transpose, GEMM, transpose). Prints a table, with
# the kernels each variant ran, and writes it as CSV. Times are the minimum over SAMPLES
# profiled runs (CUDA.@profile, kernel time only, summed over the kernels of one run).
#
# usage (from the repository root, on the GPU machine, with nothing else running on the GPU):
#   julia +1.11 --project=tuning tuning/cutensor-algos.jl [out.csv] [samples]
# GK_PROBLEMS selects contractions by their TCCG number, as in tune.jl.

using Distributed

const OUT = get(ARGS, 1, "cutensor-algos.csv")
const SAMPLES = parse(Int, get(ARGS, 2, "10"))
const DIR = @__DIR__

addprocs(1; exeflags = "--project=$(Base.active_project())")

# load the packages first, in their own @everywhere: a macro like CUDA.@profile below is
# expanded before a `using CUDA` in the same block would have run
@everywhere begin
    using CUDA, GemmKernels, DataFrames
end
@everywhere include($(joinpath(DIR, "wmma-contraction.jl")))

@everywhere begin
    device_time(prof) = (events = DataFrame(prof.device); sum(events.stop .- events.start))

    const STATE = Ref{Any}(nothing)

    # allocate, plan both variants and warm them up (outside any CUDA.@profile)
    function prepare_problem(problem)
        data = allocate_data(problem)
        initialize_data(problem, data...)
        gett = prepare_baseline(problem, data...; algo = :gett)
        execute_baseline(problem, data...; gett...)
        own = prepare_baseline(problem, data...; algo = :default)
        execute_baseline(problem, data...; own...)
        synchronize()
        STATE[] = (; problem, data, gett, own)
        return
    end

    function measure_problem(samples)
        (; problem, data, gett, own) = STATE[]
        measure(args) = minimum(1:samples) do _
            device_time(CUDA.@profile concurrent=false execute_baseline(problem, data...; args...))
        end
        kernels(args) = unique(DataFrame((CUDA.@profile concurrent=false execute_baseline(problem, data...; args...)).device).name)
        return measure(gett), measure(own), kernels(gett), kernels(own)
    end

    function release_problem()
        state = STATE[]
        state === nothing && return
        foreach(CUDA.unsafe_free!, state.data)
        STATE[] = nothing
        GC.gc(true); CUDA.reclaim()
        return
    end
end

w = workers()[1]
short(names) = join((first(replace(n, r"\s+" => " "), 60) for n in names), " | ")
rows = []
for problem in generate_problems()
    tc = findfirst(el -> el["parseableName"] == problem.name, jsonData)
    row = try
        remotecall_fetch(prepare_problem, w, problem)
        gett, own, gett_kernels, own_kernels = remotecall_fetch(measure_problem, w, SAMPLES)
        (; tc, name = problem.name, gett_us = round(gett * 1e6; digits = 1),
           own_us = round(own * 1e6; digits = 1), own_vs_gett_pct = round(100 * gett / own; digits = 1),
           same_kernels = gett_kernels == own_kernels, own_kernels = short(own_kernels),
           gett_kernels = short(gett_kernels), error = "")
    catch err
        (; tc, name = problem.name, gett_us = NaN, own_us = NaN, own_vs_gett_pct = NaN,
           same_kernels = false, own_kernels = "", gett_kernels = "",
           error = first(replace(sprint(showerror, err), r"\s+" => " "), 200))
    finally
        remotecall_fetch(release_problem, w)
    end
    println(row)
    push!(rows, row)
end

df = DataFrame(rows)
println()
show(stdout, MIME("text/plain"), select(df, Not([:own_kernels, :gett_kernels])); allrows = true, allcols = true)
println()
open(OUT, "w") do io
    println(io, join(names(df), ","))
    for r in eachrow(df)
        println(io, join((replace(string(x), "," => ";") for x in r), ","))
    end
end
println("\nown_vs_gett_pct > 100: cuTENSOR's own choice is faster than GETT forced. Written to $OUT")
