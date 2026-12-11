# What cuTENSOR chooses and what it has to choose from, per TCCG contraction, for comparing
# the variety of its kernels with that of our best configurations (4 December 2026).
#
# For every TC: cuTENSOR's own choice (CUTENSOR_ALGO_DEFAULT), and each algorithm forced
# (GETT, TGETT = transpose A or B + GETT, TTGT) at kernel rank 0, 1, 2, ... (the plan preference
# CUTENSOR_PLAN_PREFERENCE_KERNEL_RANK: rank r is the (r+1)-th best kernel of that algorithm
# according to cuTENSOR's performance model), until planning fails, a rank repeats the kernels
# of an earlier one, MAX_RANK is reached or the algorithm has used RANK_SECONDS. Per plan: the
# time (the minimum of SAMPLES profiled runs, kernel time only) and every kernel it launched,
# with its full name and launch shape (grid, block, registers, shared memory) as CUDA.@profile
# reports them, and the plan's workspace. One CSV row per plan. Then the kernel symbols in
# libcutensor (cuobjdump), the universe cuTENSOR picks from, unless GK_SKIP_SYMBOLS=1.
#
# usage (from the repository root, on the GPU machine, with nothing else on the GPU):
#   julia --project=tuning tuning/cutensor-candidates.jl [out.csv] [samples] [max rank]
# GK_PROBLEMS selects contractions by their TCCG number, as in tune.jl.
#
# The kernel rank is set by redefining cuTENSOR.jl's cutensorCreatePlanPreference (which
# plan_contraction calls) to also set that attribute, and the plan cache off for those plans,
# so that the plans of different ranks are not taken from it. If the redefinition fails, only
# rank 0 is measured (the log says so).

using Distributed

const OUT = get(ARGS, 1, "cutensor-candidates.csv")
const SAMPLES = parse(Int, get(ARGS, 2, "3"))
const MAX_RANK = parse(Int, get(ARGS, 3, "16"))
const RANK_SECONDS = parse(Float64, get(ENV, "GK_RANK_SECONDS", "45"))
const DIR = @__DIR__

const WORKER_SETUP = quote
    using CUDA, GemmKernels, DataFrames, cuTENSOR
end

const WORKER_CODE = quote
    const KERNEL_RANK = Ref{Int32}(-1)

    # plan_contraction with the kernel rank set (see above); returns whether it took
    const RANK_OK = Ref(false)
    try
        @eval cuTENSOR function cutensorCreatePlanPreference(handle, pref, algo, jitMode)
            st = ccall((:cutensorCreatePlanPreference, libcutensor), cutensorStatus_t,
                       (cutensorHandle_t, Ptr{cutensorPlanPreference_t}, cutensorAlgo_t, cutensorJitMode_t),
                       handle, pref, algo, jitMode)
            st == CUTENSOR_STATUS_SUCCESS || error("cutensorCreatePlanPreference: $st")
            r = Main.KERNEL_RANK[]
            if r >= 0
                st = ccall((:cutensorPlanPreferenceSetAttribute, libcutensor), cutensorStatus_t,
                           (cutensorHandle_t, cutensorPlanPreference_t, cutensorPlanPreferenceAttribute_t, Ptr{Cvoid}, Csize_t),
                           handle, pref[], CUTENSOR_PLAN_PREFERENCE_KERNEL_RANK, Ref{Int32}(r), sizeof(Int32))
                st == CUTENSOR_STATUS_SUCCESS || error("kernel rank $r: $st")
                # no plan cache for these plans (else a rank could come back as another's plan)
                ccall((:cutensorPlanPreferenceSetAttribute, libcutensor), cutensorStatus_t,
                      (cutensorHandle_t, cutensorPlanPreference_t, cutensorPlanPreferenceAttribute_t, Ptr{Cvoid}, Csize_t),
                      handle, pref[], CUTENSOR_PLAN_PREFERENCE_CACHE_MODE, Ref(CUTENSOR_CACHE_MODE_NONE),
                      sizeof(CUTENSOR_CACHE_MODE_NONE))
            end
            return nothing
        end
        RANK_OK[] = true
    catch err
        @warn "Could not set cuTENSOR's kernel rank: only rank 0 is measured" exception = err
    end

    const ALGOS = Dict("default" => cuTENSOR.CUTENSOR_ALGO_DEFAULT, "gett" => cuTENSOR.CUTENSOR_ALGO_GETT,
                       "tgett" => cuTENSOR.CUTENSOR_ALGO_TGETT, "ttgt" => cuTENSOR.CUTENSOR_ALGO_TTGT)

    const STATE = Ref{Any}(nothing)
    function setup_problem(problem)
        data = allocate_data(problem)
        initialize_data(problem, data...)
        synchronize()
        STATE[] = (; problem, data)
        return
    end

    # as configs.jl's prepare_baseline, with any algorithm and kernel rank
    function plan_for(algo, rank)
        (; problem, data) = STATE[]
        tc = problem
        a, b, c, d = data
        a = Configs.padded_view(a, tc.extents[tc.modes[2]])
        b = Configs.padded_view(b, tc.extents[tc.modes[3]])
        c = Configs.padded_view(c, tc.extents[tc.modes[1]])
        d = Configs.padded_view(d, tc.extents[tc.modes[1]])
        copy!(d, c)
        KERNEL_RANK[] = rank
        try
            cuTENSOR.plan_contraction(
                a, tc.modes[2], cuTENSOR.CUTENSOR_OP_IDENTITY,
                b, tc.modes[3], cuTENSOR.CUTENSOR_OP_IDENTITY,
                d, tc.modes[1], cuTENSOR.CUTENSOR_OP_IDENTITY,
                cuTENSOR.CUTENSOR_OP_IDENTITY;
                algo = ALGOS[algo], compute_type = tc.accumulate_type)
        finally
            KERNEL_RANK[] = -1
        end
    end

    const PLAN = Ref{Any}(nothing)
    # plan and warm up (compilation and planning outside any CUDA.@profile): (:ok, workspace
    # bytes) or (:failed, message)
    function prepare_plan(algo, rank)
        (; problem, data) = STATE[]
        PLAN[] = nothing
        plan = try
            plan_for(algo, rank < 0 ? -1 : rank)
        catch err
            return (:failed, first(replace(sprint(showerror, err), r"\s+" => " "), 200))
        end
        try
            execute_baseline(problem, data...; plan)
            synchronize()
        catch err
            return (:failed, first(replace(sprint(showerror, err), r"\s+" => " "), 200))
        end
        PLAN[] = plan
        ws = try length(plan.workspace) catch; -1 end
        return (:ok, ws)
    end

    col(df, c) = c in names(df) ? string.(df[!, c]) : fill("", nrow(df))
    # (time in s, kernels as "name [grid=…, block=…, registers=…, shared=…]" joined by " || ")
    function measure_plan(samples)
        (; problem, data) = STATE[]
        plan = PLAN[]
        best = Inf
        lastdf = nothing
        for _ in 1:samples
            prof = CUDA.@profile concurrent=false execute_baseline(problem, data...; plan)
            df = DataFrame(prof.device)
            best = min(best, sum(df.stop .- df.start))
            lastdf = df
        end
        g, bl, r, s = col(lastdf, "grid"), col(lastdf, "block"), col(lastdf, "registers"), col(lastdf, "shared_mem")
        kernels = [replace(string(lastdf.name[i]), r"\s+" => " ") *
                   " [grid=$(g[i]); block=$(bl[i]); registers=$(r[i]); shared=$(s[i])]" for i in 1:nrow(lastdf)]
        return best, join(kernels, " || "), join(names(lastdf), " ")
    end

    function release_problem()
        STATE[] === nothing && return
        foreach(CUDA.unsafe_free!, STATE[].data)
        STATE[] = nothing; PLAN[] = nothing
        GC.gc(true); CUDA.reclaim()
        return
    end

    cutensor_version() = try string(cuTENSOR.version()) catch; "unknown" end
    cutensor_library() = try
        string(cuTENSOR.CUTENSOR_jll.libcutensor_path)
    catch
        try string(cuTENSOR.libcutensor) catch; "" end
    end
end

function start_worker()
    w = addprocs(1; exeflags = "--project=$(Base.active_project())")[1]
    remotecall_eval(Main, w, WORKER_SETUP)
    remotecall_eval(Main, w, :(include($(joinpath(DIR, "wmma-contraction.jl")))))
    remotecall_eval(Main, w, WORKER_CODE)
    return w
end

# the master needs the same definitions: remote calls refer to the functions by name
eval(WORKER_SETUP)
using CSV
include(joinpath(DIR, "wmma-contraction.jl"))
eval(WORKER_CODE)

function main()
    w = start_worker()
    println("cuTENSOR $(remotecall_fetch(cutensor_version, w)), kernel rank settable: $(remotecall_fetch(() -> RANK_OK[], w))")
    rows = []
    shown_columns = false
    for problem in generate_problems()
        tc = findfirst(el -> el["parseableName"] == problem.name, jsonData)
        println("== TC$tc $(problem.name)")
        try
            remotecall_fetch(setup_problem, w, problem)
        catch err
            println("   setup failed: ", first(sprint(showerror, err), 200))
            w in workers() && rmprocs(w); w = start_worker()
            continue
        end
        for algo in ("default", "gett", "tgett", "ttgt")
            seen = Set{String}()
            t0 = time()
            for rank in (algo == "default" ? (-1:-1) : (0:MAX_RANK-1))
                row = (; tc, name = problem.name, algo, rank, status = "", time_us = NaN, workspace = -1,
                         kernels = "", message = "")
                status, info = try
                    remotecall_fetch(prepare_plan, w, algo, rank)
                catch err
                    (:failed, first(replace(sprint(showerror, err), r"\s+" => " "), 200))
                end
                if status == :ok
                    t, kernels, cols = remotecall_fetch(measure_plan, w, SAMPLES)
                    shown_columns || (println("   (profile columns: $cols)"); shown_columns = true)
                    # the kernel names without the launch shapes, to see a repeat
                    sig = join(sort([first(split(k, " [")) * "|" * split(k, " [")[end] for k in split(kernels, " || ")]), ";")
                    repeat = sig in seen
                    push!(seen, sig)
                    row = merge(row, (; status = repeat ? "repeat" : "ok", time_us = round(1e6 * t; digits = 1),
                                        workspace = info, kernels, message = repeat ? "same kernels as an earlier rank" : ""))
                    println("   $algo rank $rank: $(round(1e6 * t; digits = 1)) μs, $(length(split(kernels, " || "))) kernel(s)",
                            repeat ? " (repeat)" : "", rank <= 0 ? ": " * first(kernels, 160) : "")
                    push!(rows, row)
                    repeat && break
                else
                    push!(rows, merge(row, (; status = "failed", message = info)))
                    println("   $algo rank $rank: $(first(info, 120))")
                    # the worker may be in a bad state after a CUDA error
                    if occursin("CUDA error", info) || !(w in workers())
                        w in workers() && rmprocs(w); w = start_worker()
                        remotecall_fetch(setup_problem, w, problem)
                    end
                    break
                end
                time() - t0 > RANK_SECONDS && (println("   $algo: stopped after $(round(time() - t0; digits = 0)) s"); break)
                remotecall_fetch(() -> RANK_OK[], w) || break
            end
        end
        remotecall_fetch(release_problem, w)
        CSV.write(OUT, DataFrame(rows))
    end
    CSV.write(OUT, DataFrame(rows))
    println("written to $OUT ($(length(rows)) plans)")

    # the universe: every kernel symbol in libcutensor (cuobjdump), unless skipped
    if get(ENV, "GK_SKIP_SYMBOLS", "0") != "1"
        lib = remotecall_fetch(cutensor_library, w)
        dump = something(Sys.which("cuobjdump"), joinpath(dirname(something(Sys.which("nvcc"), "/usr/local/cuda/bin/nvcc")), "cuobjdump"))
        sym_out = replace(OUT, r"\.csv$" => "") * "-symbols.txt"
        if isfile(lib) && isfile(dump)
            println("kernel symbols of $lib with $dump into $sym_out")
            try
                run(pipeline(`timeout 1200 $dump -symbols $lib`, `grep -a STT_FUNC`, sym_out))
                println("   $(countlines(sym_out)) function symbols")
            catch err
                println("   cuobjdump failed: ", first(sprint(showerror, err), 200))
            end
        else
            println("no cuobjdump ($dump) or no libcutensor ($lib): symbols skipped")
        end
    end
end

main()
