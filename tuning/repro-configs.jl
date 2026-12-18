# Reruns configurations of a sweep one by one, outside the tuner, to diagnose failures: by
# default those that crashed or failed with an unknown error. For each, in a fresh worker
# without the tuner's GPU memory limit: compile it (timed), run it once (timed), verify the
# result, and time it with the profiler (minimum of 5). A step that takes longer than the time
# limit is reported as such (a hang, or a very slow compilation or kernel), and the worker is
# replaced.
#
# usage (from the repository root, on the GPU machine, with nothing else on the GPU):
#   julia +1.11 --project=tuning tuning/repro-configs.jl <configs.arrow> [statuses] [out.csv]
#   statuses: comma-separated (default crashed_during_measure,crashed_during_compile,
#             unknown_error_during_measure,unknown_error_during_prepare)
#   GK_REPRO_LIMIT: seconds per step (default 600)
#   GK_REPRO_STACK: if set, compile on a task with a stack of this many bytes (to test whether
#             a StackOverflowError in LLVM's code generation goes away with a larger stack)

using Distributed

const CONFIGS = ARGS[1]
const STATUSES = split(get(ARGS, 2, "crashed_during_measure,crashed_during_compile,unknown_error_during_measure,unknown_error_during_prepare"), ',')
const OUT = get(ARGS, 3, "repro-configs.csv")
const LIMIT = parse(Float64, get(ENV, "GK_REPRO_LIMIT", "600"))
const DIR = @__DIR__

const WORKER_CODE = quote
    device_time(prof) = (events = DataFrame(prof.device); sum(events.stop .- events.start))
    const STATE = Ref{Any}(nothing)

    function setup(problem)
        data = allocate_data(problem)
        initialize_data(problem, data...)
        reference = Array(calculate_reference(problem, data...))
        synchronize()
        STATE[] = (; problem, data, reference, args = nothing, params = nothing)
        return
    end

    # compile: (:ok, seconds) or (:rejected / :error, message)
    function compile(config)
        (; problem, data, reference) = STATE[]
        params = create_params(config)
        stack = parse(Int, get(ENV, "GK_REPRO_STACK", "0"))
        t = @elapsed args = try
            if stack > 0
                task = Task(() -> prepare(problem, data...; params...), stack)
                schedule(task)
                fetch(task)
            else
                prepare(problem, data...; params...)
            end
        catch err
            err isa TaskFailedException && (err = err.task.result)
            msg = first(replace(sprint(showerror, err), r"\s+" => " "), 300)
            return (err isa GemmKernels.ConfigError ? :rejected : :error, msg)
        finally
            GemmKernels.Tensors.OVERRIDE_do_override = false
        end
        STATE[] = (; problem, data, reference, args, params)
        return (:ok, t)
    end

    # the first run (includes compiling the kernel if prepare did not), verified
    function first_run()
        (; problem, data, reference, args, params) = STATE[]
        initialize_data(problem, data...; params...)
        t = @elapsed result = adapt(Array, execute(problem, data...; args...))
        return (t, verify(problem, reference, result))
    end

    function measure(samples)
        (; problem, data, args) = STATE[]
        return minimum(1:samples) do _
            device_time(CUDA.@profile concurrent=false execute(problem, data...; args...))
        end
    end
end

function start_worker()
    w = addprocs(1; exeflags = "--project=$(Base.active_project())")[1]
    Distributed.remotecall_eval(Main, w, :(using CUDA, GemmKernels, DataFrames, Adapt; import Arrow))
    Distributed.remotecall_eval(Main, w, :(include($(joinpath(DIR, "wmma-contraction.jl")))))
    Distributed.remotecall_eval(Main, w, WORKER_CODE)
    return w
end

using CUDA, GemmKernels, DataFrames, Adapt
import Arrow
include(joinpath(DIR, "wmma-contraction.jl"))
eval(WORKER_CODE)

# a remote call with a time limit: (:ok, value), (:timeout, nothing) or (:crashed, message)
function call(f, w, args...)
    fut = remotecall(f, w, args...)
    t0 = time()
    while !isready(fut)
        time() - t0 > LIMIT && return (:timeout, nothing)
        sleep(0.5)
    end
    try
        return (:ok, fetch(fut))
    catch err
        return (:crashed, first(replace(sprint(showerror, err), r"\s+" => " "), 300))
    end
end

function main()
    df = DataFrame(Arrow.Table(read(CONFIGS)))
    sel = df[in(STATUSES).(df.status), :]
    println("$(nrow(sel)) configurations with status $(join(STATUSES, ", ")) in $CONFIGS")
    delete!(ENV, "GK_PROBLEMS")
    problems = Dict(p.name => p for p in generate_problems())
    cols = filter(c -> !(c in ("status", "time", "found_after")), names(df))
    rows = []
    w = start_worker()
    for g in groupby(sel, :name)
        problem = problems[g.name[1]]
        println("== $(problem.name)"); flush(stdout)
        remotecall_fetch(setup, w, problem)
        for r in eachrow(g)
            config = NamedTuple{Tuple(Symbol.(cols))}(Tuple(r[c] for c in cols))
            row = (; name = problem.name, status = r.status, config = repr_row(config),
                     compile_s = NaN, first_run_s = NaN, valid = missing, time_us = NaN, outcome = "")
            st, v = call(compile, w, config)
            if st == :ok && v[1] == :ok
                row = merge(row, (; compile_s = round(v[2]; digits = 1)))
                st, v = call(first_run, w)
                if st == :ok
                    row = merge(row, (; first_run_s = round(v[1]; digits = 2), valid = v[2]))
                    st, v = call(measure, w, 5)
                    st == :ok && (row = merge(row, (; time_us = round(v * 1e6; digits = 1), outcome = "ok")))
                    st != :ok && (row = merge(row, (; outcome = "measuring: $st $(something(v, ""))")))
                else
                    row = merge(row, (; outcome = "first run: $st $(something(v, ""))"))
                end
            elseif st == :ok
                row = merge(row, (; outcome = "compiling: $(v[1]) $(v[2])"))
            else
                row = merge(row, (; outcome = "compiling: $st $(something(v, ""))"))
            end
            println("   $(r.status): $(row.config)\n      -> compile $(row.compile_s) s, first run $(row.first_run_s) s, valid $(row.valid), $(row.time_us) μs: $(row.outcome)")
            push!(rows, row)
            flush(stdout)
            if row.outcome != "ok" && !startswith(row.outcome, "compiling: rejected")
                # a time-out or crash may leave the worker or its CUDA context unusable
                try rmprocs(w; waitfor = 30) catch end
                w = start_worker()
                remotecall_fetch(setup, w, problem)
            end
        end
    end
    return DataFrame(rows)
end

out = main()
csvfield(x) = x isa AbstractString ? "\"" * replace(x, "\"" => "\"\"") * "\"" : string(x)
open(OUT, "w") do io
    println(io, join(names(out), ','))
    for r in eachrow(out)
        println(io, join(csvfield.(collect(r)), ','))
    end
end
println("written: $OUT")
