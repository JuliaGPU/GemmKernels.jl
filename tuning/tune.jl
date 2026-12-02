using CUDA, GemmKernels
using DataFrames
using DataStructures: counter
using Dates
using Distributed
using Logging
using LoggingExtras
using ProgressMeter: Progress, ProgressUnknown, @showprogress,
                     next!, update!, finish!, cancel
import Arrow
using Serialization
using Statistics
using StatsBase: percentile
using Random
using Profile
using Adapt
using Scratch
using Profile
using ProfileSVG

# Total time of the kernels in a CUDA.@profile result. Older CUDA.jl versions return the
# device events as a DataFrame, newer ones as a NamedTuple of columns; DataFrame() takes both.
device_time(prof) = (events = DataFrame(prof.device); sum(events.stop .- events.start))

if myid() == 1
    using Plots
end

if "GK_PEEK_DURATION" ∈ keys(ENV)
    Profile.set_peek_duration(parse(Float64, ENV["GK_PEEK_DURATION"]))
    Profile.init(; n = 10^7, delay = 0.001)
end

const PROGRESS_OUTPUT = if "GK_PROGRESS_OUTPUT" ∈ keys(ENV)
    io = open(ENV["GK_PROGRESS_OUTPUT"], "w")
    IOContext(io, :color => true)
else
    stderr
end

function custom_peek_report()
    tag = get(ENV, "GEMMKERNELS_WORKER_TAG", "main")

    open("profile.$tag.$(getpid()).log", "w") do io
        iob = IOBuffer()
        ioc = IOContext(IOContext(iob, io), :displaysize=>(99999, 99999))
        Profile.print(ioc, groupby = [:thread, :task], noisefloor = 3.)
        Base.print(io, String(take!(iob)))
    end

    ProfileSVG.save("profile.$tag.$(getpid()).svg")
end

Profile.peek_report[] = custom_peek_report

############################################################################################

# interface for tuning modules:
#
# The interface uses 3 kinds of objects:
# - a problem, representing the details of the operation we're performing
#   (e.g., a 2048x2048x2048 Float32xFloat32xFloat32 WMMA GEMM)
# - the (input and output) data used when executing the problem
# - the parameters used to customize the execution (e.g. the operator, block shape, etc)
#
# This interface is mostly defined in `configs/configs.jl`. The tuning script layers
# some additional abstraction on top of this for the purpose of iteration & serialization:
# - generate_problems(): return a list of input problems
# - create_configs(): create an empty database for configurations
# - config_iterator(problem): a generator that yields configurations for a specific problem.
#   each configuration should also identify the problem it belongs to.
# - select_configs(configs, problem): from a pre-existing list of configurations, list
#   those matching a specific problem.
# - repr_row(config): pretty-print a configuration
# - create_params(row): create configuration parameters for this row
#
# output
# - plot_best_configs(best_configs): plot the results
isinteractive() || include("wmma-contraction.jl")

############################################################################################

# Whether we stop after beating the baseline, or continue until we've tested every config
# (or reached the time limit). GK_EXHAUSTIVE=1 continues, e.g. to compare search orders.
const EXHAUSTIVE = get(ENV, "GK_EXHAUSTIVE", "0") == "1"

# The time limit for the entire sweep, in seconds.
# This will be used to determine a per-problem time limit.
const SWEEP_TIME_LIMIT = 24*3600

# GK_PROBLEM_TIME_LIMIT (seconds), if set, gives every problem the same time limit instead,
# e.g. to compare search orders with equal budgets.
const PROBLEM_TIME_LIMIT = let v = strip(get(ENV, "GK_PROBLEM_TIME_LIMIT", ""))
    isempty(v) ? nothing : parse(Float64, v)
end

# GK_SEED (an integer), if set, seeds the random order of every problem (and the model order's
# random slots), so that runs are reproducible and repetitions with different seeds can be
# compared; unset, every run draws a different random order, as before.
const SEED = let v = strip(get(ENV, "GK_SEED", ""))
    isempty(v) ? nothing : parse(Int, v)
end

# How the first measurement of a configuration filters out slow ones (GK_FILTER):
# - "profiler" (the default, as before): one measurement with the profiler; slower than 3x the
#   baseline (cuTENSOR) -> "slow", otherwise measured in full.
# - "events": two measurements with CUDA events, which cost far less than starting the
#   profiler; the faster one decides. A configuration slower than 3x the baseline, or whose
#   event time exceeds FILTER_FACTOR x the event time of the best configuration found so far
#   in this run (event times include launch overheads, so they are compared with event times),
#   is "slow" (with its event time);
#   only the others are measured in full with the profiler, as before, and verified. Their final
#   times come from the profiler only, as with "profiler". The measurement worker's log
#   (tuning.log.<id>.measurement) records both times of every fully measured configuration
#   ("Filter check"), to check that the events never make a fast configuration look slow.
# - "check": as "profiler", but also takes the two event measurements first, and logs both
#   times ("Filter check") for every configuration: an unbiased check of the events filter
#   (with "events", configurations the events misjudge as slow are never measured in full).
const FILTER = get(ENV, "GK_FILTER", "profiler")
FILTER in ("profiler", "events", "check") || error("GK_FILTER must be profiler, events or check, not $FILTER")
const FILTER_FACTOR = parse(Float64, get(ENV, "GK_FILTER_FACTOR", "1.5"))

# Which measured configurations are verified (GK_VERIFY): "measured" (the default, as before:
# those measured in full) or "all" (also those found slow, which costs one more run and a
# copy each), e.g. for a sweep that doubles as a correctness test of the kernels and options.
const VERIFY = get(ENV, "GK_VERIFY", "measured")
VERIFY in ("measured", "all") || error("GK_VERIFY must be measured or all, not $VERIFY")

# The time limit for each single step (preparation, measurement, verification), in seconds.
const CONFIG_TIME_LIMIT = 60

# The time limit for compiling a configuration on a compilation worker, in seconds. Higher than
# CONFIG_TIME_LIMIT: with many workers compiling at the same time, a compilation can take over
# a minute (a time-out restarts the worker and records the configuration as crashed).
const COMPILE_TIME_LIMIT = 180

# The number of compilation workers: at most this many (default: half the CPU threads, as
# compilations share the CPU, and the single measurement worker limits the throughput anyway),
# and further limited by memory and by the number of configurations to try.
const MAX_COMPILE_WORKERS = parse(Int, get(ENV, "GK_COMPILE_WORKERS", string(max(1, Sys.CPU_THREADS ÷ 2))))

# Retry configurations with these categories.
const RETRY_STATUSSES = ["oom", "crashed_during_compile", "crashed_during_measure"]

# When benchmarking the best configurations, how many candidates to consider.
const BENCHMARK_CANDIDATES = 3

# When benchmarking the best configurations, how many samples to take.
const BENCHMARK_SAMPLES = 5
# phases 1 and 3 (cuTENSOR, and the benchmarks for the plot): pause before every profiled run,
# in seconds, plus BENCHMARK_COOLING times the variant's previous run time, so that the GPU
# stays cool as during the sweep
const BENCHMARK_PAUSE = parse(Float64, get(ENV, "GK_BENCHMARK_PAUSE", "0.2"))
const BENCHMARK_COOLING = 3.0

############################################################################################

"""
    shuffle_product(components...)

Create an iterator that iterates over the Cartesian product of the given components,
but shuffles the order in which the elements are visited. Every element is visited
exactly once, with performance and memory use significantly better than a first
generating all elements and then shuffling them.
"""
function shuffle_product(components...)
    components = collect.(components)
    indices = CartesianIndices(ntuple(i -> 1:length(components[i]), length(components)))
    return ShuffledProductIterator(components, indices)
end

struct ShuffledProductIterator{T,I}
    components::T   # the parameters to iterate over
    indices::I      # for converting linear indices to component indices
end

Base.length(iter::ShuffledProductIterator) = length(iter.indices)

function Base.iterate(iter::ShuffledProductIterator,
                      state=(0, falses(prod(length, iter.components))))
    # num is the number of elements we have visited so far, used to terminate the iteration.
    # seen is a bitarray that tells us whether we have seen a particular element yet.
    num, seen = state

    if num == length(seen)
        @assert all(seen)
        return nothing
    end

    while true
        i = rand(1:length(seen))
        if !seen[i]
            seen[i] = true

            I = iter.indices[i]
            vals = Tuple((iter.components[j][k] for (j,k) in enumerate(Tuple(I))))

            new_state = (num+1, seen)
            return vals, new_state
        end

        # near the end, we might be doing lots of retries.
        # consider doing a linear scan then?
    end
end

############################################################################################

function timescale(time)
    if time < 1e-6
        1e9, "ns"
    elseif time < 1e-3
        1e6, "μs"
    elseif time < 1
        1e3, "ms"
    else
        1, "s"
    end
end

function prettytime(time)
    time == Inf && return "Inf"

    # timescale
    scale, unit = timescale(time)

    rnd_time = round(time * scale; sigdigits=3)
    return "$rnd_time $unit"
end

perf_ratio(gemmkernels, baseline) = percentile(baseline, 0) / percentile(gemmkernels, 0)
perf_ratio_lo(gemmkernels, baseline) = percentile(baseline, 0) / percentile(gemmkernels, 75)
perf_ratio_hi(gemmkernels, baseline) = percentile(baseline, 75) / percentile(gemmkernels, 0)

function wait_if_throttling(dev=NVML.Device(parent_uuid(device())))
    # make sure we're reading accurate data
    # (for when this function is called in a loop)
    sleep(0.01)

    cer = NVML.clock_event_reasons(dev)

    while cer.hw_power_brake || cer.sw_power_cap || cer.hw_slow || cer.sw_thermal || cer.hw_thermal
        sleep(0.1)
        cer = NVML.clock_event_reasons(dev)
    end
end

const systemd_slice = Ref{String}()
function addworkers(X; gpu_mem_target=nothing, cpu_mem_target=nothing, tag="")
    env = [
        "JULIA_NUM_THREADS" => "1",
        "OPENBLAS_NUM_THREADS" => "1",
        "GEMMKERNELS_WORKER_TAG" => tag,
        "GK_TARGET_PERFS" => get(ENV, "GK_TARGET_PERFS", "")
    ]
    if gpu_mem_target !== nothing
        push!(env, "JULIA_CUDA_HARD_MEMORY_LIMIT" => string(gpu_mem_target))
    end

    exeflags = [
        "--project=$(Base.active_project())"
    ]
    if cpu_mem_target !== nothing
        push!(exeflags, "--heap-size-hint=$(trunc(Int, cpu_mem_target))")
    end

    exename = first(Base.julia_cmd().exec)
    if isassigned(systemd_slice)
        runner = `systemd-run --quiet --user --scope --slice $(systemd_slice[])`
        exename = `$runner $exename`
    end

    procs = addprocs(X; exename, exeflags, env)
    @everywhere procs include($(joinpath(@__DIR__, "tune.jl")))
    procs
end

############################################################################################

const prepared_state = Ref{Any}(nothing)
cached_data = nothing

# whether two problems are the same contraction (a problem arrives as a copy with every remote
# call, so === does not tell)
same_problem(a, b) = typeof(a) == typeof(b) &&
                     all(getfield(a, f) == getfield(b, f) for f in fieldnames(typeof(a)))

# the reference result the measurement worker verifies against, read once per problem from the
# file phase 1 wrote, so that results and references no longer travel between processes
const reference_cache = Ref{Any}((nothing, nothing))
function load_reference(path)
    reference_cache[][1] == path || (reference_cache[] = (path, deserialize(path)))
    return reference_cache[][2]
end

# allocate data and compile kernels
function prepare_config(problem, config, fake=false)
    @info "Preparing $(repr_row(config))"
    state = prepared_state[]

    # the measurement worker now serves several problems in turn: free the previous problem's
    # data when the problem changes
    if state !== nothing && hasproperty(state, :problem) && !same_problem(state.problem, problem)
        foreach(CUDA.unsafe_free!, state.data)
        prepared_state[] = state = nothing
        GC.gc(true)
        CUDA.reclaim()
    end

    # (re)allocate data
    data = if state === nothing
        # make plan_matmul work without a context
        GemmKernels.OVERRIDE_max_shmem[] = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        GemmKernels.OVERRIDE_cap[] = capability(device())

        try
            # this is the only place where we allocate device memory.
            # other allocation failures will be reported as crashes.
            allocate_data(problem; fake)
        catch err
            log = sprint(Base.showerror, err)

            if isa(err, OutOfGPUMemoryError)
                @error "Not enough memory\n$log"
                return "oom"
            else
                rethrow()
            end
        finally
            if fake
                CUDA.device_reset!()
            end
        end
    else
        state.data
    end
    prepared_state[] = (; problem, data)

    # compile and warm-up
    params = create_params(config)
    try
        args = prepare(problem, data...; params...)

        prepared_state[] = (; problem, data, params, args)
    catch err
        is_sticky_cuda_error(err) && rethrow()
        log = sprint(Base.showerror, err)

        # determine the cause of the error
        if isa(err, GemmKernels.ConfigError)
            @warn "Configuration is invalid\n$log"
            return "config_error_during_prepare"
        end
        if isa(err, CUDA.InvalidIRError)
            @warn "Configuration failed to compile\n$log"
            return "compilation_error"
        end

        log *= sprint(Base.show_backtrace, catch_backtrace())
        @error "Unknown error\n$log"
        return "unknown_error_during_prepare"
    end

    return "success"
end

# A kernel that faults (an illegal or misaligned address, an illegal instruction, a trap, ...)
# leaves the worker's CUDA context unusable: every later CUDA call on that worker fails with the
# same error. Such errors are rethrown, so that the main process replaces the worker. Before,
# they were recorded as an unknown error and the worker was kept: in a test on a branch where
# row-major D still crashed, every configuration after the first crash then failed to prepare
# (5,316 configurations of TC1 in 5 minutes, all with the same CUDA error).
const STICKY_CUDA_ERRORS = (700, 702, 710, 714, 715, 716, 717, 718, 719)
is_sticky_cuda_error(err) = err isa CuError && Int(err.code) in STICKY_CUDA_ERRORS

# Stop the processes a worker started, such as a ptxas compiling a huge kernel: removing a
# worker that timed out does not stop them (in the 28 November sweep a ptxas kept running
# for over 20 minutes after its worker was gone).
function kill_children(worker)
    try
        ospid = Distributed.worker_from_id(worker).config.ospid
        ospid === nothing || run(ignorestatus(`pkill -KILL -P $ospid`))
    catch err
        @warn "Could not stop the processes of worker $worker: $(sprint(showerror, err))"
    end
end

# take time measurements
function measure_config(problem, config, max_time, filter = "profiler", verify_all = false,
                        reference_path = nothing)
    @info "Measuring $(repr_row(config))"
    state = prepared_state[]
    @assert state !== nothing
    (; data, args, params) = state

    # With a reference (reference_path), results are verified here and only the verdict is
    # returned (true or false, in place of the result).
    verify_here(result) = reference_path === nothing ? result :
                          verify(problem, load_reference(reference_path), result)

    # a result to verify, for a configuration found slow (GK_VERIFY=all)
    function slow_result()
        verify_all || return nothing
        CUDA.@sync initialize_data(problem, data...; params...)
        verify_here(adapt(Array, execute(problem, data...; args...)))
    end

    # warm-up
    first_run = 0.0
    warmup = @elapsed begin
        try
            first_run = @elapsed begin
                execute(problem, data...; args...)
                synchronize()
            end
        catch err
            is_sticky_cuda_error(err) && rethrow()
            log = sprint(Base.showerror, err)

            # NOTE: normally we would expect any configuration here to be executable,
            #       since we perform all validation during planning, however to make it
            #       possible to plan without a CUDA context we moved the linking step to
            #       the execution phase, resulting in some errors only getting caught here.

            # determine the cause of the error
            if isa(err, GemmKernels.ConfigError)
                @warn "Configuration is invalid\n$log"
                return "config_error_during_measure", Float64[], nothing, (), nothing
            end

            log *= sprint(Base.show_backtrace, catch_backtrace())
            @error "Unknown error\n$log"
            return "unknown_error_during_measure", Float64[], nothing, (), nothing
        end

        # A configuration whose first run (which also loads the kernel) takes seconds is
        # hopelessly slow: stop here rather than run it six more times, which overran the
        # 60 s time limit for 7 pipelined configurations of TC20-27 in the 28 November sweep
        # (about 10 s per run, against 2 ms for the best).
        if first_run > max(2.0, 10 * max_time)
            @info "Configuration is far too slow: first run $(prettytime(first_run))"
            return "slow", [first_run], slow_result(), (; warmup = first_run), nothing
        end

        # compile every other GPU kernel this function launches *before* the first
        # CUDA.@profile below. With CUDA.jl 5.11 / GPUCompiler 1.17, compiling a new kernel
        # after CUDA.@profile within the same call fails with
        # `AssertionError: haskey(compiled, job.source)`; in the tuner this hit the RNG
        # kernels of `initialize_data` on the padded views, for the first configuration
        # that passed the `slow` check. Running them here puts them in the compile cache.
        initialize_data(problem, data...; params...)
        adapt(Array, execute(problem, data...; args...))
        synchronize()
    end

    # first measurement: check if the configuration is even worth measuring
    measurements = Float64[]
    event_time = nothing
    filtering = measuring = 0.0
    if filter in ("events", "check")
        # with CUDA events (see GK_FILTER), the faster of two runs; not part of the
        # measurements, which come from the profiler only
        filtering = @elapsed begin
            event_time = min(CUDA.@elapsed(execute(problem, data...; args...)),
                             CUDA.@elapsed(execute(problem, data...; args...)))
        end
    end
    if filter == "events"
        if event_time > max_time
            @info "Configuration is too slow: $(prettytime(event_time)) (events) > $(prettytime(max_time))"
            return "slow", [event_time], slow_result(), (; filtering), event_time
        end
    else
        measuring = @elapsed begin
            prof = CUDA.@profile concurrent=false execute(problem, data...; args...)
            cur_time = device_time(prof)
        end
        push!(measurements, cur_time)
        if cur_time > max_time
            @info "Configuration is too slow"
            event_time === nothing ||
                @info "Filter check: events $(event_time) s, profiler $(cur_time) s, ratio $(event_time / cur_time) (slow, one profiler measurement)"
            return "slow", measurements, slow_result(), (; filtering, measuring), event_time
        end
    end

    # make sure we're starting with an idle device
    settling = @elapsed wait_if_throttling()

    # second measurement: fetch results to verify
    initializing = @elapsed CUDA.@sync initialize_data(problem, data...; params...)
    settling += @elapsed wait_if_throttling()
    measuring += @elapsed begin
        prof = CUDA.@profile concurrent=false begin
            result = execute(problem, data...; args...)
        end
        cur_time = device_time(prof)
        push!(measurements, cur_time)
    end
    copying = @elapsed begin
        # NOTE: we adapt, since the result may be a non-contiguous view,
        #       and copying those allocates GPU memory.
        result = adapt(Array, result)
    end

    # subsequent measurements: keep going until time doesn't improve
    measuring += @elapsed begin
        while need_more_measurements(measurements)
            prof = CUDA.@profile concurrent=false execute(problem, data...; args...)
            cur_time = device_time(prof)
            push!(measurements, cur_time)
        end
    end

    verifying = @elapsed result = verify_here(result)
    @info "Measured $(prettytime(minimum(measurements))) in $(length(measurements)) measurements"
    if event_time !== nothing
        # the evidence that the events filter is safe: events vs profiler, per configuration
        @info "Filter check: events $(event_time) s, profiler $(minimum(measurements)) s, ratio $(event_time / minimum(measurements))"
    end
    return "success", measurements, result, (; warmup, filtering, initializing, settling, measuring, copying, verifying), event_time
end

function get_MNK(extents, modes)
    MNK = []

    # modes: [C_modes_MN, A_modes_MK, B_modes_KN]

    for (idx1, idx2) in [(1, 2), # M
                         (1, 3), # N
                         (3, 2), # K
                        ]
        # Set of dimensions that contribute to M, N, or K.
        intersection = intersect(modes[idx1], modes[idx2])
        push!(MNK, prod(extents[intersection]))
    end

    return MNK
end

# Phase 3 for one problem: measures cuTENSOR and our candidate configurations (see below) and
# returns the cuTENSOR times and the best candidate. A function of its own, so that every
# plan, prepared argument and workspace is unreachable once it returns, and phase 3 can free
# the problem's memory before the next problem (with these still in scope, GC.gc could not
# collect them, and the next problem ran out of memory on an 11 GB RTX 2080 Ti).
function benchmark_problem(problem, problem_idx, data, candidate_configs, p)
    # Measure cuTENSOR (GETT forced, and its own choice of algorithm) and our candidate
    # configurations interleaved: one run of each per round, BENCHMARK_SAMPLES rounds, the
    # order rotating every round, with a pause before every run so that the GPU doesn't
    # heat up. Measured one after the other with no pauses, as before, the later variants ran
    # on a warmer GPU; with unlocked clocks a GeForce card then boosts less, and our
    # configurations (measured after cuTENSOR) came out 11% slower than during the sweep on
    # median, up to 42% (RTX 2080 Ti, 1 December).
    variants = []   # (; kind, config, run, times)

    # Override baseline in plot.
    TARGET_PERF_FILE = get(ENV, "GK_TARGET_PERFS", "")
    @assert (TARGET_PERF_FILE === "") || isfile(TARGET_PERF_FILE)
    baseline_times = Float64[]
    if TARGET_PERF_FILE !== ""
        println("! Using reference times from old run instead of cuTENSOR times as baseline.")
        best_configs_reference = open(TARGET_PERF_FILE) do io
            deserialize(io)
        end

        best_configs_reference_times = minimum.(best_configs_reference.gemmkernels_times)

        push!(baseline_times, best_configs_reference_times[problem_idx])
    else
        gett_args = prepare_baseline(problem, data...; algo = :gett)
        push!(variants, (; kind = :gett, config = nothing, times = baseline_times,
                           run = () -> execute_baseline(problem, data...; gett_args...)))
    end
    baseline_own_times = Float64[]
    try
        own_args = prepare_baseline(problem, data...; algo = :default)
        execute_baseline(problem, data...; own_args...)
        push!(variants, (; kind = :own, config = nothing, times = baseline_own_times,
                           run = () -> execute_baseline(problem, data...; own_args...)))
    catch err
        @error "cuTENSOR with its own choice of algorithm failed on $problem: $(sprint(showerror, err))"
        append!(baseline_own_times, fill(Inf, BENCHMARK_SAMPLES))
    end
    for config in eachrow(select_configs(candidate_configs, problem))
        params = create_params(config)
        args = prepare(problem, data...; params...)
        push!(variants, (; kind = :ours, config, times = Float64[],
                           run = () -> execute(problem, data...; args...)))
    end

    # warm-up: compile everything before the profiled runs
    for v in variants
        v.run()
    end
    synchronize()

    for r in 1:BENCHMARK_SAMPLES, j in 0:length(variants)-1
        v = variants[mod1(r + j, length(variants))]
        # pause, longer after long runs, and wait out any throttling
        sleep(BENCHMARK_PAUSE + BENCHMARK_COOLING * (isempty(v.times) ? 0.0 : last(v.times)))
        wait_if_throttling()
        prof = CUDA.@profile concurrent=false v.run()
        push!(v.times, device_time(prof))
        next!(p)
    end

    # the best of our candidates
    best_config = nothing
    for v in variants
        v.kind == :ours || continue
        config, times = v.config, v.times
        if best_config === nothing || minimum(times) < minimum(best_config.gemmkernels_times)
            padded_extents = Configs.pad_extents(problem.extents, problem.modes, (M = config.BLOCK_M, N = config.BLOCK_N, K = config.BLOCK_K))

            unpadded_MNK = get_MNK(problem.extents, problem.modes)
            padded_MNK = get_MNK(padded_extents, problem.modes)

            best_config = (; gemmkernels_times = times,
                             padded_extents = collect(padded_extents),
                             unpadded_MNK = unpadded_MNK,
                             padded_MNK = padded_MNK,
                             copy(config)...)
        end
    end

    return baseline_times, baseline_own_times, best_config
end

function benchmark_configs(all_configs)
    # we only care about successful configurations
    all_configs = all_configs[all_configs[!, "status"] .== "success", :]
    select!(all_configs, Not(:status))

    problems = generate_problems()

    # gather the best configurations for each problem
    candidate_configs = similar(all_configs, 0)
    for problem in problems
        configs = select_configs(all_configs, problem)
        configs ===  nothing && continue
        append!(candidate_configs, first(sort(configs, :time), BENCHMARK_CANDIDATES))
    end

    # get rid of the old time measurements
    select!(all_configs, Not(:time))
    select!(candidate_configs, Not(:time))

    # benchmark
    nbenchmarks = size(candidate_configs, 1) + 2 * size(problems, 1)
    p = Progress(nbenchmarks * BENCHMARK_SAMPLES; desc="Benchmarking:", showspeed=true, output=PROGRESS_OUTPUT)
    best_configs = similar(all_configs, 0)

    best_configs.gemmkernels_times = Vector{Float64}[]
    best_configs.baseline_times = Vector{Float64}[]       # cuTENSOR, GETT forced
    best_configs.baseline_own_times = Vector{Float64}[]   # cuTENSOR, its own choice of algorithm
    best_configs.padded_extents = Vector{Int}[]
    best_configs.padded_MNK = Vector{Int}[]
    best_configs.unpadded_MNK = Vector{Int}[]

    for (problem_idx, problem) in enumerate(problems)
        select_configs(candidate_configs, problem) === nothing && continue

        data = allocate_data(problem)

        baseline_times, baseline_own_times, best_config =
            benchmark_problem(problem, problem_idx, data, candidate_configs, p)

        if best_config !== nothing
            best_config = (; baseline_times, baseline_own_times, best_config...)
            push!(best_configs, best_config)
        end

        # free this problem's tensors before allocating the next problem's: TC6, TC7 and TC8 need
        # 5 GiB each, so on an 11 GB RTX 2080 Ti TC7 found TC6's tensors still allocated, and
        # cuTENSOR's own choice (TTGT, with a workspace) ran out of memory on TC7 and TC8
        for arr in data
            CUDA.unsafe_free!(arr)
        end
        GC.gc(true)
        CUDA.reclaim()
    end

    return best_configs
end

function need_more_measurements(times)
    if length(times) < 3
        return true
    end

    # check that the last two measurements didn't improve the minimum
    best_time = minimum(times)
    return times[end-1] < best_time || times[end] < best_time
end

# returns both the elapsed time, and the result
function remotecall_until(f, worker, args...; timeout::Real=CONFIG_TIME_LIMIT)
    output = remotecall(worker) do
        time = @elapsed begin
            ret = f(args...)
        end
        time, ret
    end
    # XXX: output is a Future, which doesn't support close,
    #      so we need to throw an exception to end `fetch`
    #timer = Timer(timeout) do t
    #    isready(output) || close(output)
    #end
    #try
    #    return fetch(output)
    #finally
    #    close(timer)
    #end
    waiter = @async try
        fetch(output)
    catch e
        isa(e, InterruptException) && return nothing
        rethrow()
    end
    timer = Timer(timeout) do t
        isready(output) || Base.throwto(waiter, InterruptException())
    end
    try
        fetch(waiter)
    finally
        close(timer)
    end
end

function main()
    @info "Started tuning script."
    @isdefined(MAX_TUPLE_SPLAT) &&
        @info "GPUCompiler's max_tuple_splat is $MAX_TUPLE_SPLAT: configurations with more accumulator fragments per warp are not compiled."

    #
    # Phase 1: Prepare
    #

    # Get the device we're working on
    cuda_dev = device()
    mig = uuid(cuda_dev) != parent_uuid(cuda_dev)
    nvml_dev = NVML.Device(uuid(cuda_dev); mig)

    # Determine out available memory
    cpu_memory_available = Sys.free_memory()

    # ZFS ARC cache is not counted as available memory (https://github.com/openzfs/zfs/issues/10255), so add the size manually here.
    try
        arc_size = parse(Int, first(filter(L -> L[1] == "size", split.(readlines(open("/proc/spl/kstat/zfs/arcstats")))))[end])
        arc_min_size = parse(Int, first(filter(L -> L[1] == "c_min", split.(readlines(open("/proc/spl/kstat/zfs/arcstats")))))[end])

        # ARC will not grow smaller than its minimum size.
        cpu_memory_available += max(0, arc_size - arc_min_size)
    catch
    end

    gpu_memory_available = NVML.memory_info(nvml_dev).free
    memory_margin = 0.9
    ## the parent process uses some memory too
    cpu_memory_available -= 5000*2^20
    ## pool the remaining memory in a systemd slice
    if get(ENV, "GK_NO_SYSTEMD", 0) == 0
        systemd_config = joinpath(homedir(), ".config", "systemd", "user")
        mkpath(systemd_config)
        write(joinpath(systemd_config, "gemmkernels.slice"),
                """[Slice]
                    MemoryMax=$(floor(Int, cpu_memory_available * memory_margin))
                    MemorySwapMax=0""")
        run(`systemctl --user daemon-reload`)
        systemd_slice[] = "gemmkernels.slice"
    end

    problems = generate_problems()

    # Gather baseline performance and results. cuTENSOR is measured twice: with its GETT
    # algorithm forced (the baseline of the paper, and the tuner's target) and with the
    # algorithm it chooses itself with its own heuristic (which may be TTGT: transpose, GEMM,
    # transpose). Both are reported; only the forced-GETT time drives the tuning.
    baseline_performances = Dict()
    baseline_own_performances = Dict()
    baseline_data = Dict()
    reference_result_dir = get_scratch!(GemmKernels, "reference_results")
    reference_results = Dict()
    let
        worker = addworkers(1; tag="baseline")[1]
        @showprogress desc="Measuring baselines:" for problem in problems
            path = tempname(reference_result_dir)
            baseline_performances[problem], baseline_own_performances[problem], baseline_data["$problem"] =
            remotecall_fetch(worker) do
                data = allocate_data(problem)
                initialize_data(problem, data...)

                # calculate
                result = Array(calculate_reference(problem, data...))
                serialize(path, result)

                function measure_baseline(algo)
                    # warm-up
                    args = prepare_baseline(problem, data...; algo)
                    execute_baseline(problem, data...; args...)
                    wait_if_throttling()

                    # measure, with a pause before every run so that the GPU stays cool, as in
                    # phase 3 and during the sweep
                    measurements = []
                    while need_more_measurements(measurements)
                        sleep(BENCHMARK_PAUSE + BENCHMARK_COOLING * (isempty(measurements) ? 0.0 : last(measurements)))
                        wait_if_throttling()
                        prof = CUDA.@profile concurrent=false execute_baseline(problem, data...; args...)
                        cur_time = device_time(prof)
                        push!(measurements, cur_time)
                    end

                    prof = CUDA.@profile concurrent=false execute_baseline(problem, data...; args...)
                    measurements, unique(prof.device.name)
                end
                gett_times, gett_kernels = measure_baseline(:gett)
                own_times, own_kernels = try
                    measure_baseline(:default)
                catch err
                    @error "cuTENSOR with its own choice of algorithm failed on $problem: $(sprint(showerror, err))"
                    [Inf], String[]
                end

                # free this problem's tensors, and cuTENSOR's plans and workspaces (unreachable
                # now that measure_baseline has returned), before the next problem
                for arr in data
                    CUDA.unsafe_free!(arr)
                end
                GC.gc(true)
                CUDA.reclaim()

                minimum(gett_times), minimum(own_times),
                Dict("times" => gett_times, "kernels" => gett_kernels,
                     "own_times" => own_times, "own_kernels" => own_kernels)
            end
            @assert isfile(path)
            reference_results[problem] = path
            @info "cuTENSOR on $problem: $(prettytime(baseline_performances[problem])) with GETT forced, " *
                  "$(prettytime(baseline_own_performances[problem])) with its own choice " *
                  "($(join(baseline_data["$problem"]["own_kernels"], ", ")))"
        end
        try
            rmprocs(worker; waitfor=30)
        catch err
            log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
            @error "Failed to stop worker $worker\n$log"
        end
    end
    serialize(joinpath(@__DIR__, "baseline-data.bin"), baseline_data)

    # Override baseline_performances.
    TARGET_PERF_FILE = get(ENV, "GK_TARGET_PERFS", "")
    @assert (TARGET_PERF_FILE === "") || isfile(TARGET_PERF_FILE)
    if TARGET_PERF_FILE !== ""
        println("! Using reference times from old run instead of cuTENSOR times as baseline.")
        # the reference times are stored per contraction number, for all of them
        isempty(strip(get(ENV, "GK_PROBLEMS", ""))) ||
            error("GK_TARGET_PERFS cannot be combined with GK_PROBLEMS")

        best_configs_reference = open(TARGET_PERF_FILE) do io
            deserialize(io)
        end

        best_configs_reference_times = minimum.(best_configs_reference.gemmkernels_times)

        for (i, problem) in enumerate(problems)
            baseline_performances[problem] = best_configs_reference_times[i]
        end
    end

    # Load previous results from disk
    # GK_CONFIGS: another file for the results, e.g. one per search order when comparing them
    config_path = abspath(get(ENV, "GK_CONFIGS", joinpath(@__DIR__, "configs.arrow")))
    ## transition from Serialization to Arrow
    old_config_path = joinpath(@__DIR__, "configs.bin")
    if isfile(old_config_path) && !isfile(config_path)
        df = deserialize(old_config_path)
        Arrow.write("configs.arrow", df)
        mv(old_config_path, "$(old_config_path).old")
    end
    ## results of earlier runs become stale when GemmKernels changes: e.g. a configuration
    ## that failed because of a since-fixed bug would never be tried again. Remember the
    ## code version (the module build id changes whenever GemmKernels or a dependency is
    ## recompiled), and start a new sweep when it differs, unless GK_KEEP_CONFIGS=1.
    code_version = string(Base.module_build_id(GemmKernels))
    version_path = "$(config_path).version"
    if isfile(config_path) && get(ENV, "GK_KEEP_CONFIGS", "0") != "1" &&
       (!isfile(version_path) || readchomp(version_path) != code_version)
        stale_path = "$(config_path).stale-$(Dates.format(now(), "yyyymmddHHMM"))"
        @warn "$config_path was produced by another version of GemmKernels; moving it to $stale_path and starting a new sweep (set GK_KEEP_CONFIGS=1 to keep it)"
        mv(config_path, stale_path)
        # the best configurations benchmarked for the plots came from those results too
        best_path = joinpath(@__DIR__, "best-configs.bin")
        isfile(best_path) && mv(best_path, "$(best_path).stale-$(Dates.format(now(), "yyyymmddHHMM"))")
    end
    write(version_path, code_version)
    ## load the new format
    all_configs = create_configs()
    if isfile(config_path)
        @info "Loading configurations from disk..."
        try
            read_time = @elapsed begin
                all_configs = copy(DataFrame(Arrow.Table(config_path)))
            end

            # for some reason Arrow converts nested vectors into subarrays.
            # this complicates us pushing vectors later, so convert them back.
            for col in names(all_configs)
                if eltype(all_configs[!, col]) <: SubArray
                    all_configs[!, col] = map(Vector, all_configs[!, col])
                end
            end

            # configurations from before split-K: add the column, after kernel_str
            if !("SPLIT_K" in names(all_configs)) && "kernel_str" in names(all_configs)
                insertcols!(all_configs, findfirst(==("kernel_str"), names(all_configs)) + 1,
                            :SPLIT_K => ones(Int, nrow(all_configs)))
            end
            # configurations from before the INDEXING dimension: add it, after SPLIT_K
            if !("INDEXING" in names(all_configs)) && "SPLIT_K" in names(all_configs)
                insertcols!(all_configs, findfirst(==("SPLIT_K"), names(all_configs)) + 1,
                            :INDEXING => fill("default", nrow(all_configs)))
            end
            # configurations from before the EDGE dimension: add it, after INDEXING
            if !("EDGE" in names(all_configs)) && "INDEXING" in names(all_configs)
                insertcols!(all_configs, findfirst(==("INDEXING"), names(all_configs)) + 1,
                            :EDGE => fill("pad", nrow(all_configs)))
            end

            @info "Loaded $(size(all_configs, 1)) configurations in $(prettytime(read_time))."
        catch err
            @error "Error while loading configurations from disk: $(sprint(Base.showerror, err)))"
            mv(config_path, "$(config_path).broken-$(Dates.format(now(), "yyyymmddHHMM"))")
        end

        # Reorder the status, time, and found_after columns.
        select!(all_configs, Not(["found_after", "status", "time"]), "status", "time", "found_after")

        # Convert found_after data.
        all_configs[!, :found_after] = Float64.(all_configs[!, :found_after])
    else
        all_configs.status = String[]
        all_configs.time = Float64[]
        all_configs.found_after = Float64[]
    end
    function checkpoint()
        temp_path = "$(config_path).$(getpid())"
        # write a copy: Arrow.write yields to other tasks, and the sweep's tasks add rows and
        # change statuses meanwhile, which left the column lengths in the file's metadata out
        # of step with the data written (unreadable string and list columns); copy does not yield
        Arrow.write(temp_path, copy(all_configs))
        mv(temp_path, config_path; force=true)
    end

    # Give configurations that ran into an unknown error another chance
    # (note that we don't retry them within a run)
    @info "Deleting configurations that ran into an unknown error..."
    deleteat!(all_configs, in.(all_configs.status,
                               Ref([["unknown_error_during_prepare", "unknown_error_during_measure", "pending", "promising"];
                                    RETRY_STATUSSES])))

    # Find the best times so far
    @info "Determining best times found so far for each problem..."
    best_times = Dict()
    num_done = Dict()
    for problem in problems
        configs = select_configs(all_configs, problem)
        num_done[problem] = size(configs, 1)
        best_times[problem] = minimum(filter(:status => ==("success"), configs; view=true).time; init=Inf)
    end

    # Determine per-problem time limits
    @info "Determining per-problem weights..."
    weights = Dict()
    for problem in problems
        # Total search space size.
        S = length(config_iterator(problem))

        # Number of tried configurations.
        T = num_done[problem]

        # Best performance found so far.
        Pbest = 1 / best_times[problem]

        # Target performance
        Ptarget = 1 / baseline_performances[problem]

        weights[problem] = if Pbest >= Ptarget
                                0
                            else
                                (S - T) * (1 - Pbest / Ptarget)
                            end
    end
    total_weight = sum(values(weights))
    time_limits = Dict()
    for problem in problems
        time_limits[problem] = PROBLEM_TIME_LIMIT === nothing ?
                               SWEEP_TIME_LIMIT * weights[problem] / total_weight : PROBLEM_TIME_LIMIT
    end

    # For precheck_config: the shared memory a kernel can use on this GPU.
    max_shmem = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)

    # The model-guided search order needs the GPU's properties, which it can only query now.
    STRATEGY == "model" && model_gpu()

    # Get rid of the CUDA context on the master process
    # NOTE: don't use CUDA API's after this point!
    CUDA.device_reset!()


    #
    # Phase 2: Sweep parameters
    #

    @info "Starting phase 2: Sweep parameters..."

    # One measurement worker serves all problems (until it crashes), sized for the largest:
    # starting a new one for every problem, at the same time as 64 compilation workers, took
    # about 140 s per problem in the 28 November sweep.
    #
    # Its memory limits need headroom: with only 32 MiB of GPU memory beyond the problem's
    # tensors (and a heap-size hint of 3x their size), measuring slowed down fivefold after
    # about 3,000 configurations in a run on TC1 on 29 November (0.05 -> 0.27 s per
    # configuration, while preparing stayed at 0.035 s): every measurement allocates temporary
    # copies of the output, and once the limit is reached each allocation forces a full garbage
    # collection, whose cost grows with the worker's heap. GK_MEASURE_GPU_HEADROOM and
    # GK_MEASURE_HEAP_MIN (MiB) set the headroom; GK_MEASURE_GPU_HEADROOM=32 and
    # GK_MEASURE_HEAP_MIN=0 restore the old limits.
    measurement_gpu_headroom = parse(Int, get(ENV, "GK_MEASURE_GPU_HEADROOM", "2048")) * 2^20
    measurement_heap_min = parse(Int, get(ENV, "GK_MEASURE_HEAP_MIN", "4096")) * 2^20
    measurement_gpu_mem_target = maximum(p -> sizeof(p) + extra_gpu_memory(p), problems) + measurement_gpu_headroom
    measurement_cpu_mem_target = max(3*maximum(sizeof, problems), measurement_heap_min)
    measurement_worker = Ref{Any}(nothing)

    for (problem_idx, problem) in enumerate(problems)
        println("\nProcessing $problem [$problem_idx/$(length(problems))]...")
        configs = select_configs(all_configs, problem)
        if STRATEGY == "model"
            candidates, t_model = model_order(problem)
            println(" - cost model: $(length(candidates)) configurations in order, in $(round(t_model; digits = 1)) s")
        end
        sweep_start = time()
        sweep_start_date = now()

        # Determine time we already spent on this problem on previous runs.
        time_spent_for_problem = maximum(configs.found_after; init=0)
        println(" - already spent $time_spent_for_problem seconds on this problem in previous runs")

        num_compilation_workers_started = 0
        num_measurement_workers_started = 0

        # See if there's anything we need to do
        best_time = minimum(filter(:status => ==("success"), configs, view=true).time; init=Inf)
        # for the events filter (GK_FILTER=events): the event time of the best configuration
        # measured in this run, and that configuration's (profiler) time
        best_event_time = Ref(Inf)
        best_event_config_time = Ref(Inf)
        target_time = baseline_performances[problem]
        println(" - target time: $(prettytime(target_time)) (cuTENSOR with GETT forced; " *
                "with its own choice of algorithm: $(prettytime(baseline_own_performances[problem])))")
        if best_time != Inf
            perf_percentage = round(100 * target_time / best_time; digits=2)
            println(" - best time so far: $(prettytime(best_time)) ($perf_percentage%)")
            if !EXHAUSTIVE && best_time < target_time
                println("   fast enough already")
                continue
            end
        end

        initial_count = size(configs, 1)
        total_count = length(config_iterator(problem))
        println(" - have processed $(round(100*initial_count/total_count; digits=2))% ($initial_count/$total_count) of configurations already")

        njobs = total_count - initial_count
        if (njobs > 0) && (parse(Int, get(ENV, "GK_PLOT_ONLY", "0")) == 0)
            # Determine memory requirement
            println(" - problem memory requirement: $(Base.format_bytes(sizeof(problem)))")
            problem_cpu_memory_available = cpu_memory_available * memory_margin
            problem_gpu_memory_available = gpu_memory_available * memory_margin

            # Spawn measurement workers
            measurement_workers, add_measurement_worker = let
                # the problem's tensors plus what the configurations allocate themselves (the
                # split-K workspace: its absence made all split-K 8/16 configurations with wide
                # tiles of TC19 run out of memory in the 28 November sweep), for the largest
                # problem, as the worker serves all of them; plus minimal unaccounted allocations
                gpu_mem_target = measurement_gpu_mem_target
                gpu_mem_limit = gpu_mem_target + 1000*2^20      # size of (reasonable) CUDA context
                cpu_mem_target = measurement_cpu_mem_target     # 2 for the data, 1 for the comparison
                cpu_mem_limit = cpu_mem_target + 1500*2^20      # headroom for CUPTI
                problem_cpu_memory_available -= cpu_mem_limit
                problem_gpu_memory_available -= gpu_mem_limit

                1, (X) -> begin
                    # reuse the measurement worker of the previous problem, if it is still alive
                    if X == 1 && measurement_worker[] !== nothing && measurement_worker[] in workers()
                        [measurement_worker[]]
                    else
                        num_measurement_workers_started += X
                        new = addworkers(X; gpu_mem_target, cpu_mem_target, tag="measurement")
                        measurement_worker[] = first(new)
                        new
                    end
                end
            end

            # start (or keep) the measurement worker before the compilation workers start
            # competing for the CPU
            initial_measurement_worker = nothing
            if measurement_worker[] === nothing || !(measurement_worker[] in workers())
                try
                    startup = @elapsed initial_measurement_worker = add_measurement_worker(1)[1]
                    println(" - started the measurement worker in $(prettytime(startup))")
                catch err
                    @error "Failed to add measurement worker: $(sprint(Base.showerror, err))"
                end
            else
                initial_measurement_worker = measurement_worker[]
                println(" - reusing the measurement worker")
            end

            # Spawn compilation workers
            compile_workers, add_compile_worker = let
                cpu_mem_target = 1500*2^20  # reasonable size of the heap
                cpu_mem_limit = 2500*2^20   # compilation headroom

                max_workers_cpu_mem = floor(Int, problem_cpu_memory_available / cpu_mem_limit)
                max_workers_cpu_threads = MAX_COMPILE_WORKERS
                max_workers_njobs = njobs+1

                max_workers = min(
                    max_workers_cpu_mem,
                    max_workers_cpu_threads,
                    max_workers_njobs
                )

                println(" - max # of compilation workers: $max_workers")
                println("   limit determined by CPU memory: $max_workers_cpu_mem")
                println("   limit determined by #CPU threads (GK_COMPILE_WORKERS): $max_workers_cpu_threads")
                println("   limit determined by #jobs: $max_workers_njobs")

                max_workers, (X) -> begin
                    num_compilation_workers_started += X
                    addworkers(X; cpu_mem_target, tag="compilation")
                end
            end

            # Functionality to quickly detect already seen configurations, by hashing
            # all columns except the status/time/found_after ones added by the tuning script.
            problem_cols = Symbol.(filter(!in(["status", "time", "found_after"]), names(all_configs)))
            hash_config(config) = hash(((getproperty(config, col) for col in problem_cols)...,))
            seen_configs = Set(hash_config.(eachrow(configs)))

            # determine time limits and intervals
            println(" - time limit: $(prettytime(time_limits[problem]))")
            checkpoint_duration = @elapsed checkpoint()
            checkpoint_interval = max(300, 20 * checkpoint_duration)
            println(" - checkpointing every $(prettytime(checkpoint_interval))")

            # Process jobs!
            reference_result = deserialize(reference_results[problem])
            initial_category_counters = Dict(counter(configs[!, "status"]))
            p = Progress(njobs; desc="Measuring configurations:", showspeed=true, output=PROGRESS_OUTPUT)

            compilation_times_worker = Dict{Symbol, Float64}()
            measurement_times_worker = Dict{Symbol, Float64}()

            compilation_times_master = Dict{Symbol, Float64}()
            measurement_times_master = Dict{Symbol, Float64}()

            function note_time(collection, key, value)
                collection[key] = get(collection, key, 0.0) + value
                return value
            end
            results = Channel(Inf)
            initial_jobs = Channel(100)
            promising_jobs = Channel(2 * compile_workers)
            @sync begin
                # Job queue
                job_submitter = errormonitor(@async begin
                    # the task's own random number generator draws the random order
                    SEED === nothing || Random.seed!(SEED)
                    for config in config_iterator(problem)
                        try
                            # only process new configurations
                            if !in(hash_config(config), seen_configs)
                                push!(all_configs, (config..., "pending", Inf, -Inf))
                                i = size(all_configs, 1)
                                # reject what is certain to fail here, without a worker
                                prechecked = precheck_config(config; max_shmem)
                                if prechecked === nothing
                                    put!(initial_jobs, i)
                                else
                                    all_configs[i, :status] = prechecked
                                    all_configs[i, :found_after] = time_spent_for_problem + time() - sweep_start
                                    push!(results, ("master (pre-check)", i))
                                end
                            end
                        catch err
                            isa(err, EOFError) || rethrow()
                            break
                        end
                    end
                end)

                # Compilation tasks
                compilation_time_worker = 0
                compilation_time_master = 0
                compilation_time_master_per_status = Dict{Symbol, Float64}()

                for _ in 1:compile_workers
                    errormonitor(@async begin
                        worker = nothing
                        while isopen(initial_jobs)
                            # keep track of the time spend on the master, and on the workers
                            master_t0 = time()
                            worker_elapsed = 0.0
                            wait_t0 = master_t0

                            # get a job
                            wait_t0 = time()
                            i = try
                                take!(initial_jobs)
                            catch err
                                isa(err, EOFError) || rethrow()
                                break
                            end
                            wait_t1 = time(); note_time(compilation_times_master, :wait_for_take_initial_jobs, wait_t1 - wait_t0); wait_t0 = wait_t1
                            config = all_configs[i, :]

                            # ensure we still have a worker
                            while worker === nothing
                                try
                                    startup = @elapsed begin
                                        worker = add_compile_worker(1)[1]
                                    end
                                    worker_elapsed += note_time(compilation_times_worker, :startup, startup)
                                catch err
                                    # give up for this problem
                                    @error "Failed to add compilation worker: $(sprint(Base.showerror, err))"
                                    break
                                end
                            end

                            wait_t1 = time(); note_time(compilation_times_master, :wait_for_worker_startup, wait_t1 - wait_t0); wait_t0 = wait_t1

                            status = try
                                # prepare
                                preparing, status = @something(
                                    remotecall_until(prepare_config, worker, problem, NamedTuple(config), true; timeout=COMPILE_TIME_LIMIT),
                                    error("Time-out preparing configuration")
                                )
                                worker_elapsed += note_time(compilation_times_worker, :preparing, preparing)
                                wait_t1 = time(); note_time(compilation_times_master, :wait_for_worker_preparing, wait_t1 - wait_t0); wait_t0 = wait_t1

                                if status != "success"
                                    config.status = status
                                    continue
                                end

                                config.status = "promising"
                            catch err
                                config.status = "crashed_during_compile"
                                log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                                @error "Unexpected exception on worker $worker\n$log"
                                kill_children(worker)
                                try
                                    rmprocs(worker; waitfor=30)
                                catch err
                                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                                    @error "Failed to stop worker $worker\n$log"
                                end
                                worker = nothing
                                wait_t1 = time(); note_time(compilation_times_master, :wait_for_removing_crashed_worker, wait_t1 - wait_t0); wait_t0 = wait_t1
                            finally
                                if config.status == "promising"
                                    # submit for further processing
                                    try
                                        wait_t0 = time()
                                        put!(promising_jobs, i)
                                        wait_t1 = time(); note_time(compilation_times_master, :wait_for_put_promising_jobs, wait_t1 - wait_t0); wait_t0 = wait_t1
                                    catch err
                                        isa(err, EOFError) || rethrow()
                                        break
                                    end
                                else
                                    wait_t0 = time()
                                    config.found_after = time_spent_for_problem + time() - sweep_start
                                    push!(results, (worker, i))
                                    wait_t1 = time(); note_time(compilation_times_master, :wait_for_push_results, wait_t1 - wait_t0); wait_t0 = wait_t1
                                end

                                master_elapsed = time() - master_t0
                                compilation_time_master += master_elapsed
                                note_time(compilation_time_master_per_status, Symbol(config.status), master_elapsed)
                                compilation_time_worker += worker_elapsed
                            end
                        end
                    end)
                end

                # Measurement tasks
                measuring_time_worker = 0
                measuring_time_master = 0
                measuring_time_master_per_status = Dict{Symbol, Float64}()

                for _ in 1:measurement_workers
                    errormonitor(@async begin
                        worker = initial_measurement_worker
                        while isopen(promising_jobs)
                            # keep track of the time spend on the master, and on the workers
                            master_t0 = time()
                            worker_elapsed = 0.0
                            wait_t0 = master_t0

                            # get a job
                            i = try
                                take!(promising_jobs)
                            catch err
                                isa(err, EOFError) || rethrow()
                                break
                            end
                            wait_t1 = time(); note_time(measurement_times_master, :wait_for_take_promising_jobs, wait_t1 - wait_t0); wait_t0 = wait_t1
                            config = all_configs[i, :]

                            # ensure we still have a worker
                            while worker === nothing
                                try
                                    startup = @elapsed begin
                                        worker = add_measurement_worker(1)[1]
                                    end
                                    worker_elapsed += note_time(measurement_times_worker, :startup, startup)
                                catch err
                                    # give up for this problem
                                    @error "Failed to add measurement worker: $(sprint(Base.showerror, err))"
                                    break
                                end
                            end
                            wait_t1 = time(); note_time(measurement_times_master, :wait_for_worker_startup, wait_t1 - wait_t0); wait_t0 = wait_t1

                            try
                                # prepare
                                preparing, status = @something(
                                    remotecall_until(prepare_config, worker, problem, NamedTuple(config)),
                                    error("Time-out preparing configuration")
                                )
                                worker_elapsed += note_time(measurement_times_worker, :preparing, preparing)
                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_worker_preparing, wait_t1 - wait_t0); wait_t0 = wait_t1

                                if status != "success"
                                    config.status = status
                                    continue
                                end

                                # measure
                                max_time = 3 * target_time
                                # with the events filter, compare event times with event times: the
                                # event time of the best configuration so far (event times include
                                # launch overheads the profiler does not: up to 1.85x the profiler's
                                # time for kernels under 50 us in the 28 November sweep, but within
                                # 1.3x of each other for configurations within 10% of the best)
                                FILTER == "events" && (max_time = min(max_time, FILTER_FACTOR * best_event_time[]))
                                measuring, (status, measurements, result, times, event_time) = @something(
                                    remotecall_until(measure_config, worker, problem, NamedTuple(config), max_time, FILTER, VERIFY == "all",
                                                     reference_results[problem]),
                                    error("Time-out measuring configuration")
                                )
                                worker_elapsed += measuring
                                ## measure_config returns subtimes
                                for (k,v) in pairs(times)
                                    note_time(measurement_times_worker, k, v)
                                end
                                config.time = minimum(measurements; init=Inf)
                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_worker_measuring, wait_t1 - wait_t0); wait_t0 = wait_t1

                                if status != "success" && !(status == "slow" && result !== nothing)
                                    config.status = status
                                    continue
                                end

                                # verify results (with GK_VERIFY=all also of slow configurations): the
                                # measurement worker verified them itself and returned the verdict
                                verified = if result isa Bool
                                    result
                                else
                                    verifying, v = @something(
                                        remotecall_until(verify, worker, problem, reference_result, result),
                                        error("Time-out verifying results")
                                    )
                                    worker_elapsed += note_time(measurement_times_worker, :verifying, verifying)
                                    v
                                end
                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_worker_verify, wait_t1 - wait_t0); wait_t0 = wait_t1
                                if !verified
                                    @warn "Configuration produced invalid result: $(repr_row(config))"
                                    config.status = "invalid_result"
                                    continue
                                end

                                config.status = status
                                # the event time of the best configuration so far (see GK_FILTER)
                                if status == "success" && event_time !== nothing && config.time < best_event_config_time[]
                                    best_event_config_time[] = config.time
                                    best_event_time[] = event_time
                                end
                            catch err
                                config.status = "crashed_during_measure"
                                log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                                @error "Unexpected exception on worker $worker\n$log"
                                kill_children(worker)
                                try
                                    rmprocs(worker; waitfor=30)
                                catch err
                                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                                    @error "Failed to stop worker $worker\n$log"
                                end
                                worker = nothing
                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_removing_crashed_worker, wait_t1 - wait_t0); wait_t0 = wait_t1
                            finally
                                config.found_after = time_spent_for_problem + time() - sweep_start
                                push!(results, (worker, i))

                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_push_results, wait_t1 - wait_t0); wait_t0 = wait_t1

                                master_elapsed = wait_t1 - master_t0
                                measuring_time_master += master_elapsed
                                note_time(measuring_time_master_per_status, Symbol(config.status), master_elapsed)
                                measuring_time_worker += worker_elapsed
                            end
                        end
                    end)
                end

                # Result processing task
                errormonitor(@async begin
                    ## to avoid excessive checkpointing
                    t_checkpoint = 0
                    ## for reporting purposes
                    nfinished = 0
                    new_configs = similar(all_configs, 0)

                    while true
                        # process results
                        if isready(results)
                            while isready(results)
                                worker, i = take!(results)
                                config = all_configs[i, :]
                                # found_after is recorded where the outcome is decided: results that
                                # are decided but not yet processed when the sweep stops (a checkpoint
                                # saves them) then still carry the time they were found, not -Inf
                                isfinite(config.found_after) ||
                                    (config.found_after = time_spent_for_problem + time() - sweep_start)
                                push!(new_configs, config)
                                nfinished += 1

                                # Update configuration
                                if config.status == "success"
                                    best_time = min(best_time, config.time)
                                end
                                @info "Result from worker $worker for $(repr_row(config)): $(config.status) -- $(prettytime(config.time)) (found after $(config.found_after) seconds of sweeping)"
                            end

                            # save results every minute
                            if time() - t_checkpoint > checkpoint_interval
                                checkpoint()
                                t_checkpoint = time()
                            end
                        end

                        # update the progress bar
                        function showvalues()
                            vals = []

                            current_count = initial_count + nfinished

                            push!(vals, ("problem", "$(problem) [$problem_idx/$(length(problems))]"))
                            push!(vals, ("sweep for problem started at", Dates.format(sweep_start_date, "yyyy-mm-dd HH:MM:SS")))
                            push!(vals, ("sweep has been running for", "$((now() - sweep_start_date) / Second(1)) s"))
                            push!(vals, ("sweeping until at most", Dates.format(sweep_start_date + Second(trunc(time_limits[problem])), "yyyy-mm-dd HH:MM:SS")))
                            push!(vals, ("current coverage", "$current_count / $total_count ($(round(100 * current_count / total_count; sigdigits=4))%)"))
                            total_workers = compile_workers + measurement_workers
                            push!(vals, ("workers", "$(length(workers())) / $(total_workers)"))

                            push!(vals, ("", ""))

                            # configuration times
                            push!(vals, ("target time", prettytime(target_time)))
                            if !isinf(best_time)
                                perf_percentage = round(100 * target_time / best_time; digits=2)
                                push!(vals, ("best time", "$(prettytime(best_time)) ($perf_percentage%)"))
                            end

                            push!(vals, ("", ""))

                            # helper functions to print subtimings
                            function key_sort_order(key)
                                order = [
                                    # worker
                                    :startup,
                                    :preparing,
                                    :warmup,
                                    :filtering,
                                    :initializing,
                                    :settling,
                                    :measuring,
                                    :copying,
                                    :verifying,

                                    # master
                                    :wait_for_take_promising_jobs,
                                    :wait_for_take_initial_jobs,
                                    :wait_for_worker_startup,
                                    :wait_for_worker_preparing,
                                    :wait_for_worker_measuring,
                                    :wait_for_worker_verify,
                                    :wait_for_removing_crashed_worker,
                                    :wait_for_push_results,
                                    :wait_for_put_promising_jobs,
                                ]

                                idx = findfirst(==(key), order)

                                if idx === nothing
                                    return (2, key)
                                else
                                    return (1, idx)
                                end
                            end
                            function print_subtimings(header::Tuple{String, String}, subtimes::Dict, total_time::Number)
                                push!(vals, header)

                                if !isempty(subtimes)
                                    for k in sort(collect(keys(subtimes)), by=key_sort_order)
                                        v = subtimes[k]
                                        v_rel = round(100 * v / total_time; sigdigits=3)
                                        push!(vals, (k, "$(prettytime(v)) ($v_rel%)"))
                                    end
                                end

                                push!(vals, ("", ""))
                            end

                            # compilation timings on the worker
                            compilation_time_ratio = round(100 * compilation_time_worker / compilation_time_master; sigdigits=3)
                            header = ("compilation times (worker)", "$(prettytime(compilation_time_worker)) worker / $(prettytime(compilation_time_master)) master ($compilation_time_ratio%)")
                            print_subtimings(header, compilation_times_worker, compilation_time_worker)

                            # measurement timings on the worker
                            measuring_time_ratio = round(100 * measuring_time_worker / measuring_time_master; sigdigits=3)
                            header = ("measuring times (worker)", "$(prettytime(measuring_time_worker)) worker / $(prettytime(measuring_time_master)) master ($measuring_time_ratio%)")
                            print_subtimings(header, measurement_times_worker, measuring_time_worker)

                            # compilation timings on the master
                            header = ("compilation times (master)", "$(prettytime(compilation_time_master)) master total")
                            print_subtimings(header, compilation_times_master, compilation_time_master)

                            # measuring timings on the master
                            header = ("measuring times (master)", "$(prettytime(measuring_time_master)) master total")
                            print_subtimings(header, measurement_times_master, measuring_time_master)

                            # job state
                            category_counters = Dict(counter(new_configs[!, "status"]))
                            for k in keys(initial_category_counters)
                                if !haskey(category_counters, k)
                                    category_counters[k] = 0
                                end
                            end
                            for k in sort(collect(keys(category_counters));
                                          by=k->category_counters[k])
                                initial = get(initial_category_counters, k, 0)
                                current = category_counters[k]
                                relative = round(100 * (current+initial) / (sum(values(category_counters))+sum(values(initial_category_counters))); sigdigits=3)
                                push!(vals, (k, "$(current) + $(initial) ($(relative)%)"))
                            end

                            push!(vals, ("", ""))

                            # wall time per job (compilation)
                            header = ("compilation times (master, per config status)", "$(prettytime(compilation_time_master)) master total")
                            print_subtimings(header, compilation_time_master_per_status, compilation_time_master)

                            # wall time per job (measuring)
                            header = ("measuring times (master, per config status)", "$(prettytime(measuring_time_master)) master total")
                            print_subtimings(header, measuring_time_master_per_status, measuring_time_master)

                            # num workers started
                            push!(vals, ("# of compilation workers started", num_compilation_workers_started))
                            push!(vals, ("# of measurement workers started", num_measurement_workers_started))

                            push!(vals, ("", ""))

                            # gpu stats
                            push!(vals, ("power usage", "$(NVML.power_usage(nvml_dev)) W"))
                            push!(vals, ("temperature", "$(NVML.temperature(nvml_dev)) °C"))
                            meminfo = NVML.memory_info(nvml_dev)
                            push!(vals, ("memory usage", "$(Base.format_bytes(meminfo.used)) / $(Base.format_bytes(meminfo.total))"))
                            utilization = NVML.utilization_rates(nvml_dev)
                            push!(vals, ("utilization", "$(round(100*utilization.compute; sigdigits=3))% compute, $(round(100*utilization.memory; sigdigits=3))% memory"))

                            vals
                        end
                        update!(p, nfinished; showvalues, valuecolor=:normal)

                        # see if we need to stop
                        if istaskdone(job_submitter)
                            finish!(p)
                            println(" - tested all configurations")
                            break
                        end
                        if !EXHAUSTIVE && best_time < target_time
                            finish!(p)
                            println(" - found a configuration that beats the baseline")
                            break
                        end
                        if (time() - sweep_start) > time_limits[problem]
                            cancel(p)
                            println(" - reached time limit")
                            break
                        end

                        sleep(5)
                    end

                    # Clean-up
                    close(initial_jobs, EOFError())
                    close(promising_jobs, EOFError())

                    # Print a summary
                    new_count = size(new_configs, 1)
                    perf_percentage = round(100 * target_time / best_time; digits=2)
                    println(" - final result: $(prettytime(best_time)) / $(prettytime(target_time)) ($perf_percentage%), after processing $(round(100*(new_count)/total_count; digits=2))% ($(new_count)/$(total_count)) additional configurations")
                end)
            end

            checkpoint()
        end

        # Remove workers, except the measurement worker, which serves the next problem too
        if workers() != [myid()]
            for worker in workers()
                worker == measurement_worker[] && continue
                try
                    rmprocs(worker; waitfor=30)
                catch err
                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                    @error "Failed to stop worker $worker\n$log"
                end
            end
        end
    end

    # the measurement worker outlived its problems: remove it now
    if measurement_worker[] !== nothing && measurement_worker[] in workers()
        try
            rmprocs(measurement_worker[]; waitfor=30)
        catch err
            @error "Failed to stop the measurement worker: $(sprint(Base.showerror, err))"
        end
    end


    # GK_SWEEP_ONLY=1: stop after the sweep, e.g. when comparing search orders (phase 3 would
    # benchmark the best configurations for plots, into files shared by all runs)
    if get(ENV, "GK_SWEEP_ONLY", "0") == "1"
        @info "GK_SWEEP_ONLY=1: skipping phase 3"
        return
    end

    #
    # Phase 3: Process results
    #

    @info "Starting phase 3: Process results..."

    write_padding_data = (get(ENV, "GK_WRITE_PADDING_DATA", "0") == "1")

    # Select best configurations, and benchmark.
    best_configs_path = joinpath(@__DIR__, "best-configs.bin")
    best_configs = nothing
    if isfile(best_configs_path)
        try
            @info "Loading best configurations from disk..."
            best_configs = deserialize(best_configs_path)
        catch err
            @error "Error while loading best configurations from disk: $(sprint(Base.showerror, err)))"
            mv(best_configs_path, "$(best_configs_path).broken")
        end
    end
    if best_configs === nothing
        @info "Benchmarking configurations for plot..."
        best_configs = let
            worker = addworkers(1; tag="best-configs-benchmarker")[1]
            try
                remotecall_fetch(worker) do
                    benchmark_configs(all_configs)
                end
            finally
                try
                    rmprocs(worker; waitfor=30)
                catch err
                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                    @error "Failed to stop worker $worker\n$log"
                end
            end
        end

        serialize(best_configs_path, best_configs)
    end

    # Plotting results
    @info "Plotting results..."
    plot_best_configs(all_configs, best_configs)

    write_padding_data = false
end

# Write logging messages to file for persistence.
timestamp_logger(logger) = TransformerLogger(logger) do log
    merge(log, (; message = "$(Dates.format(now(), "yyyy-mm-dd HH:MM:SS")) $(log.message)"))
end
function log_filename()
    path = joinpath(@__DIR__, "tuning.log")
    if myid() != 1
        tag = get(ENV, "GEMMKERNELS_WORKER_TAG", "main")
        path = "$(path).$(myid()).$tag"
    end
    path
end
FileLogger(log_filename(); append=true) |> timestamp_logger |> (x -> MinLevelLogger(x, Logging.Info)) |> global_logger

if !isinteractive() && myid() == 1
    main()
end
