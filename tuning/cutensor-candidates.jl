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
# GK_PROBLEMS selects contractions by their TCCG number, as in tune.jl. GK_FLUSH_L2=1 flushes the
# L2 before every timed run, as tune.jl does then (13 December 2026).
#
# cuTENSOR at its best (p78, 13 December 2026): besides its own choice as a user gets it (the
# default workspace preference, no JIT: variant "default"), every plan with the largest
# workspace preference (CUTENSOR_WORKSPACE_MAX: "all algorithms will be available"; where that
# workspace cannot be allocated, the default one, and the workspace_pref column says so): its own
# choice ("default-max") and GETT, TGETT and TTGT at every kernel rank; on GPUs of compute
# capability 8.0 and up also all of those with just-in-time compiled kernels (CUTENSOR_JIT_MODE_DEFAULT,
# variants "*-jit"; their compilation happens while planning, which is not timed). cuTENSOR's
# incremental autotuning picks among the same ranked candidates, each timed once, so the fastest
# plan here bounds what it can find. The plan cache is off for every plan here, so that no plan
# comes from another's cache entry. GK_SAMPLES (default 5) runs per plan, the minimum counts.
#
# The clocks (21 December 2026): after every timed run the SM clock (NVML), and per plan the SM
# clock of its fastest run, the lowest and highest over its runs, and the power and temperature
# after them (columns sm_clock_mhz, sm_clock_min, sm_clock_max, power_w, temp_c); at the end, the
# plans whose fastest run had an SM clock below GK_CLOCK_CHECK (default 0.9) times the highest
# seen, which a throttled or idle-clocked GPU would show (on the HPC the clocks cannot be locked).
#
# The kernel rank is set by redefining cuTENSOR.jl's cutensorCreatePlanPreference (which
# plan_contraction calls) to also set that attribute, and the plan cache off for those plans,
# so that the plans of different ranks are not taken from it. If the redefinition fails, only
# rank 0 is measured (the log says so).

using Distributed

const OUT = get(ARGS, 1, "cutensor-candidates.csv")
const SAMPLES = parse(Int, get(ARGS, 2, get(ENV, "GK_SAMPLES", "5")))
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
            end
            # no plan cache for any plan here (else a rank, a workspace preference or a JIT
            # plan could come back as another's plan)
            st = ccall((:cutensorPlanPreferenceSetAttribute, libcutensor), cutensorStatus_t,
                       (cutensorHandle_t, cutensorPlanPreference_t, cutensorPlanPreferenceAttribute_t, Ptr{Cvoid}, Csize_t),
                       handle, pref[], CUTENSOR_PLAN_PREFERENCE_CACHE_MODE, Ref(CUTENSOR_CACHE_MODE_NONE),
                       sizeof(CUTENSOR_CACHE_MODE_NONE))
            st == CUTENSOR_STATUS_SUCCESS || error("plan cache off: $st")
            return nothing
        end
        RANK_OK[] = true
    catch err
        @warn "Could not set cuTENSOR's kernel rank: only rank 0 is measured" exception = err
    end

    const ALGOS = Dict("default" => cuTENSOR.CUTENSOR_ALGO_DEFAULT, "gett" => cuTENSOR.CUTENSOR_ALGO_GETT,
                       "tgett" => cuTENSOR.CUTENSOR_ALGO_TGETT, "ttgt" => cuTENSOR.CUTENSOR_ALGO_TTGT)
    const WORKSPACES = Dict("default" => cuTENSOR.CUTENSOR_WORKSPACE_DEFAULT, "max" => cuTENSOR.CUTENSOR_WORKSPACE_MAX)
    const JITS = Dict(false => cuTENSOR.CUTENSOR_JIT_MODE_NONE, true => cuTENSOR.CUTENSOR_JIT_MODE_DEFAULT)
    # JIT: compute capability 8.0 and up only
    jit_supported() = CUDA.capability(device()) >= v"8.0"

    # GK_FLUSH_L2=1 (or dirty): twice the L2's size of other data read and written before every
    # timed run; GK_FLUSH_L2=clean: only read, leaving no modified lines in the L2 (see tune.jl)
    const FLUSH_L2_MODE = get(ENV, "GK_FLUSH_L2", "0")
    const FLUSH_L2 = FLUSH_L2_MODE != "0"
    const L2_FLUSH_BUFFER = Ref{Any}(nothing)
    function l2_flush_buffer()
        if L2_FLUSH_BUFFER[] === nothing
            l2 = CUDA.attribute(device(), CUDA.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
            L2_FLUSH_BUFFER[] = CUDA.zeros(UInt32, 2 * l2 ÷ 4)
        end
        return L2_FLUSH_BUFFER[]
    end
    l2_read_pass() = (sum(l2_flush_buffer()); nothing)
    function flush_l2()
        FLUSH_L2 || return
        FLUSH_L2_MODE == "clean" ? l2_read_pass() : (l2_flush_buffer() .+= UInt32(1))
        synchronize()
        return
    end
    # GK_WRITEBACK=1 (15 December 2026): per plan also its time including writing its output back
    # to DRAM, as tune.jl's GK_PHASE3_WRITEBACK: after a read-only pass, the run and another read-only
    # pass together, less that pass alone (the minimum of each over the samples)
    const WRITEBACK = get(ENV, "GK_WRITEBACK", "0") == "1"

    # the GPU's SM clock (MHz), power (W) and temperature (C) from NVML; NaN where it cannot tell
    const NVDEV = Ref{Any}(nothing)
    nvdev() = NVDEV[] === nothing ? (NVDEV[] = NVML.Device(parent_uuid(device()))) : NVDEV[]
    sm_clock() = try Float64(get(NVML.clock_info(nvdev()), :sm, NaN)) catch; NaN end
    power_w() = try Float64(NVML.power_usage(nvdev())) catch; NaN end
    temp_c() = try Float64(NVML.temperature(nvdev())) catch; NaN end
    # (times count only at the GPU's normal clock)
    include(joinpath($DIR, "normal-clock.jl"))

    const STATE = Ref{Any}(nothing)
    function setup_problem(problem)
        data = allocate_data(problem)
        initialize_data(problem, data...)
        flush_l2()   # (compiles its kernel before any CUDA.@profile)
        WRITEBACK && l2_read_pass()
        synchronize()
        STATE[] = (; problem, data)
        return
    end

    # as configs.jl's prepare_baseline, with any algorithm and kernel rank
    function plan_for(algo, rank, ws, jit)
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
                algo = ALGOS[algo], compute_type = tc.accumulate_type,
                workspace = WORKSPACES[ws], jit = JITS[jit])
        finally
            KERNEL_RANK[] = -1
        end
    end

    const PLAN = Ref{Any}(nothing)
    # plan and warm up (compilation and planning outside any CUDA.@profile): (:ok, (workspace
    # bytes, the workspace preference used, seconds of planning)) or (:failed, message). With
    # the largest workspace preference, where that plan fails (e.g. its workspace does not fit),
    # the default one.
    function prepare_plan(algo, rank, ws, jit)
        (; problem, data) = STATE[]
        PLAN[] = nothing
        msg(err) = first(replace(sprint(showerror, err), r"\s+" => " "), 200)
        plan = nothing; used = ws; secs = 0.0; failure = ""
        for w in (ws == "max" ? ("max", "default") : (ws,))
            PLAN[] = nothing; GC.gc(false); CUDA.reclaim()
            try
                t0 = time()
                plan = plan_for(algo, rank < 0 ? -1 : rank, w, jit)
                secs = time() - t0
                execute_baseline(problem, data...; plan)
                synchronize()
                used = w
                break
            catch err
                plan = nothing
                failure = isempty(failure) ? msg(err) : failure
            end
        end
        plan === nothing && return (:failed, failure)
        PLAN[] = plan
        bytes = try length(plan.workspace) catch; -1 end
        return (:ok, (bytes, used, secs))
    end

    col(df, c) = c in names(df) ? string.(df[!, c]) : fill("", nrow(df))
    # (time in s, kernels as "name [grid=…, block=…, registers=…, shared=…]" joined by " || ")
    function measure_plan(samples)
        (; problem, data) = STATE[]
        plan = PLAN[]
        best = Inf
        lastdf = nothing
        clocks = Float64[]; clock_best = NaN
        # (this process's first readings of the clock, for its normal clock)
        t0 = time()
        while length(CLOCK_READINGS) < 9 && time() - t0 < 2
            execute_baseline(problem, data...; plan); synchronize()
            time() - t0 > 0.1 && note_clock(sm_clock())
        end
        for _ in 1:samples
            local df
            t, c = at_normal_clock(; again = () -> sleep(0.05)) do
                flush_l2()
                prof = CUDA.@profile concurrent=false execute_baseline(problem, data...; plan)
                clock = sm_clock()
                df = DataFrame(prof.device)
                sum(df.stop .- df.start), clock
            end
            push!(clocks, c)
            t < best && (clock_best = c)
            best = min(best, t)
            lastdf = df
        end
        okc = filter(!isnan, clocks)
        clk = (clock_best, isempty(okc) ? NaN : minimum(okc), isempty(okc) ? NaN : maximum(okc), power_w(), temp_c())
        wb = NaN
        if WRITEBACK
            alone, together = Inf, Inf
            for _ in 1:samples
                alone = min(alone, first(at_normal_clock(; again = () -> sleep(0.05)) do
                    l2_read_pass(); synchronize()
                    sum(begin df = DataFrame((CUDA.@profile concurrent=false l2_read_pass()).device); df.stop .- df.start end), sm_clock()
                end))
                together = min(together, first(at_normal_clock(; again = () -> sleep(0.05)) do
                    l2_read_pass(); synchronize()
                    sum(begin df = DataFrame((CUDA.@profile concurrent=false begin
                        execute_baseline(problem, data...; plan)
                        l2_read_pass()
                    end).device); df.stop .- df.start end), sm_clock()
                end))
            end
            wb = together - alone
        end
        g, bl, r, s = col(lastdf, "grid"), col(lastdf, "block"), col(lastdf, "registers"), col(lastdf, "shared_mem")
        kernels = [replace(string(lastdf.name[i]), r"\s+" => " ") *
                   " [grid=$(g[i]); block=$(bl[i]); registers=$(r[i]); shared=$(s[i])]" for i in 1:nrow(lastdf)]
        return best, join(kernels, " || "), join(names(lastdf), " "), wb, clk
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
    jit_ok = remotecall_fetch(jit_supported, w)
    println("cuTENSOR $(remotecall_fetch(cutensor_version, w)), kernel rank settable: $(remotecall_fetch(() -> RANK_OK[], w)), " *
            "JIT: $(jit_ok ? "yes" : "no (compute capability below 8.0)"), $SAMPLES runs per plan")
    # (variant, algorithm, workspace preference, JIT): its own choice as a user gets it first
    variants = [("default", "default", "default", false), ("default-max", "default", "max", false),
                ("gett", "gett", "max", false), ("tgett", "tgett", "max", false), ("ttgt", "ttgt", "max", false)]
    jit_ok && append!(variants, [("default-jit", "default", "max", true), ("gett-jit", "gett", "max", true),
                                 ("tgett-jit", "tgett", "max", true), ("ttgt-jit", "ttgt", "max", true)])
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
        for (variant, algo, ws, jit) in variants
            seen = Set{String}()
            t0 = time()
            for rank in (algo == "default" ? (-1:-1) : (0:MAX_RANK-1))
                row = (; tc, name = problem.name, algo, rank, status = "", time_us = NaN, workspace = -1,
                         kernels = "", message = "", variant, workspace_pref = ws, jit, plan_s = NaN, time_wb_us = NaN,
                         sm_clock_mhz = NaN, sm_clock_min = NaN, sm_clock_max = NaN, power_w = NaN, temp_c = NaN)
                status, info = try
                    remotecall_fetch(prepare_plan, w, algo, rank, ws, jit)
                catch err
                    (:failed, first(replace(sprint(showerror, err), r"\s+" => " "), 200))
                end
                if status == :ok
                    t, kernels, cols, wb, clk = remotecall_fetch(measure_plan, w, SAMPLES)
                    shown_columns || (println("   (profile columns: $cols)"); shown_columns = true)
                    # the kernel names without the launch shapes, to see a repeat
                    sig = join(sort([first(split(k, " [")) * "|" * split(k, " [")[end] for k in split(kernels, " || ")]), ";")
                    repeat = sig in seen
                    push!(seen, sig)
                    bytes, used, secs = info
                    row = merge(row, (; status = repeat ? "repeat" : "ok", time_us = round(1e6 * t; digits = 1),
                                        workspace = bytes, kernels, message = repeat ? "same kernels as an earlier rank" : "",
                                        workspace_pref = used, plan_s = round(secs; digits = 3), time_wb_us = round(1e6 * wb; digits = 1),
                                        sm_clock_mhz = clk[1], sm_clock_min = clk[2], sm_clock_max = clk[3], power_w = clk[4], temp_c = clk[5]))
                    println("   $variant rank $rank: $(round(1e6 * t; digits = 1)) μs, $(length(split(kernels, " || "))) kernel(s)",
                            used == ws ? "" : " (workspace $used)", secs > 1 ? " (planned in $(round(secs; digits = 1)) s)" : "",
                            repeat ? " (repeat)" : "", rank <= 0 ? ": " * first(kernels, 160) : "")
                    push!(rows, row)
                    repeat && break
                else
                    push!(rows, merge(row, (; status = "failed", message = info)))
                    println("   $variant rank $rank: $(first(info, 120))")
                    # the worker may be in a bad state after a CUDA error
                    if occursin("CUDA error", info) || !(w in workers())
                        w in workers() && rmprocs(w); w = start_worker()
                        remotecall_fetch(setup_problem, w, problem)
                    end
                    break
                end
                time() - t0 > RANK_SECONDS && (println("   $variant: stopped after $(round(time() - t0; digits = 0)) s"); break)
                remotecall_fetch(() -> RANK_OK[], w) || break
            end
        end
        remotecall_fetch(release_problem, w)
        CSV.write(OUT, DataFrame(rows))
    end
    CSV.write(OUT, DataFrame(rows))
    println("written to $OUT ($(length(rows)) plans)")

    # the clocks: plans whose fastest run ran below GK_CLOCK_CHECK times the highest clock seen
    frac = parse(Float64, get(ENV, "GK_CLOCK_CHECK", "0.9"))
    timed = [r for r in rows if r.status in ("ok", "repeat") && !isnan(r.sm_clock_mhz)]
    if isempty(timed)
        println("clock check: no SM clocks (NVML)")
    else
        top = maximum(r.sm_clock_max for r in timed)
        low = [r for r in timed if r.sm_clock_mhz < frac * top]
        println("clock check: SM clock of the plans' fastest runs $(minimum(r.sm_clock_mhz for r in timed))-$(top) MHz " *
                "(median $(sort([r.sm_clock_mhz for r in timed])[cld(length(timed), 2)])); $(length(low)) of $(length(timed)) " *
                "plans below $(frac) times $(top) MHz; power $(minimum(r.power_w for r in timed))-$(maximum(r.power_w for r in timed)) W, " *
                "temperature up to $(maximum(r.temp_c for r in timed)) C")
        for r in low[1:min(end, 30)]
            println("   TC$(r.tc) $(r.variant) rank $(r.rank): $(r.time_us) us at $(r.sm_clock_mhz) MHz ($(r.sm_clock_min)-$(r.sm_clock_max))")
        end
    end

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
