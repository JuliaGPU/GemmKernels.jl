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
    # plot_relative: the chart against cuTENSOR's own choice (plot_best_configs)
    include(joinpath(@__DIR__, "plot-relative.jl"))
end

if "GK_PEEK_DURATION" ∈ keys(ENV)
    Profile.set_peek_duration(parse(Float64, ENV["GK_PEEK_DURATION"]))
    Profile.init(; n = 10^7, delay = 0.001)
end

# (only in the tuner's own process: every worker includes this file too, and opening the file
# for writing there emptied it each time a worker started)
const PROGRESS_OUTPUT = if "GK_PROGRESS_OUTPUT" ∈ keys(ENV) && myid() == 1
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

# What "beating the baseline" means, i.e. when a problem is fast enough (without GK_EXHAUSTIVE):
# GK_TARGET=gett (the default, as for the paper's sweeps): faster than cuTENSOR with GETT
# forced; own: faster than cuTENSOR with its own choice of algorithm (its heuristics); best:
# faster than both. cuTENSOR with GETT forced can be far slower than its own choice (22.2 ms
# against 0.86 ms for TCCG TC14 on an RTX 2080 Ti, 3 December 2026), so with gett a sweep could
# stop long before reaching cuTENSOR's best. Only this decision changes: the limit beyond which
# a configuration counts as slow stays 3 times the forced-GETT time.
const TARGET = get(ENV, "GK_TARGET", "gett")
TARGET in ("gett", "own", "best") || error("GK_TARGET must be gett, own or best, not $TARGET")
stop_target(gett, own) = TARGET == "gett" || !isfinite(own) ? gett :
                         TARGET == "own" ? own : min(gett, own)

# The time limit for the entire sweep, in seconds.
# This will be used to determine a per-problem time limit.
const SWEEP_TIME_LIMIT = 24*3600

# GK_PROBLEM_TIME_LIMIT (seconds), if set, gives every problem the same time limit instead,
# e.g. to compare search orders with equal budgets.
const PROBLEM_TIME_LIMIT = let v = strip(get(ENV, "GK_PROBLEM_TIME_LIMIT", ""))
    isempty(v) ? nothing : parse(Float64, v)
end

# GK_PATIENCE="WINDOW:PERCENT:MAX" (seconds, %, seconds), e.g. "60:2:900", if set, lets a
# problem run past its time limit while it is still improving: it stops at the first moment
# after the limit at which its best time has not improved by PERCENT% or more in the last
# WINDOW seconds, and at MAX seconds at the latest (4 December 2026). In the full sweeps of 3-4
# December (8 minutes per TC), 5 TCs on the RTX 2080 Ti and 7 on the RTX 4070 still improved by
# 2% or more after 6 minutes, and the final best came after 6 minutes for 8 and 19 TCs. Unset,
# every problem stops at its limit, as before.
const PATIENCE = let v = strip(get(ENV, "GK_PATIENCE", ""))
    if isempty(v)
        nothing
    else
        w, pct, mx = parse.(Float64, split(v, ":"))
        (; window = w, factor = 1 - pct / 100, max = mx)
    end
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

# The memory (GiB) the tuner always leaves to the machine's other users (GK_MEMORY_RESERVE;
# default: 10% of the memory, at least 4 GiB). Memory is checked at the start of every problem
# (fewer compilation workers when what others use has grown, or the workers kept have grown)
# and every 10 seconds during a problem (compilation workers stop, one per task, between
# configurations, while less is available): on 4 December 2026, 64 compilation workers of up
# to 3.3 GB each, without the systemd slice (--no-systemd), exhausted rapper's memory and swap.
const MEMORY_RESERVE = round(Int, 2^30 * parse(Float64, get(ENV, "GK_MEMORY_RESERVE",
    string(max(4, 0.1 * Sys.total_memory() / 2^30)))))

# The memory all of the tuner's processes together may use (GK_MEMORY_LIMIT: GiB, or a
# percentage of the memory; default 75% since 10 December 2026, 50% before: in p50, with nobody
# else on the machines, this process and the measurement worker took 14-18 GiB of it, which left
# hydor 4 of its 8 compilation workers and ripper 18 of 32), so that the machine stays usable
# for others (who also keep MEMORY_RESERVE, and get it back within 10 seconds): fewer
# compilation workers at the start of a problem, and workers stopped during a problem, rather
# than more. (The time a problem lacks workers is made up for: see TC_MAX_EXTENSION.)
const MEMORY_LIMIT = let v = strip(get(ENV, "GK_MEMORY_LIMIT", "75%"))
    endswith(v, "%") ? round(Int, Sys.total_memory() * parse(Float64, chop(v)) / 100) :
                       round(Int, 2^30 * parse(Float64, v))
end

# A problem's time limit counts compilation work, not just time: its clock runs at the rate of
# the compilation workers it has, relative to the number it would have without memory limits
# (GK_COMPILE_WORKERS, at most one per configuration left). With all of them, that is the time
# itself, as before; with fewer (the memory limits, workers stopped or being replaced), the
# problem lasts longer, so that it never gets less compilation work than without limits. At
# most TC_MAX_EXTENSION times its time limit, though (GK_TC_MAX_EXTENSION, default 3).
# GK_TC_CPU_CONTENTION=1 also makes up for the time the workers waited for a CPU because
# others used them (/proc/<pid>/schedstat).
const TC_MAX_EXTENSION = parse(Float64, get(ENV, "GK_TC_MAX_EXTENSION", "3"))
const TC_CPU_CONTENTION = get(ENV, "GK_TC_CPU_CONTENTION", "0") == "1"
# a diagnostic: more checks of the results table for invalid entries (see check_table)
const CHECK_TABLE = get(ENV, "GK_CHECK_TABLE", "0") == "1"
const CHECK_TABLE_EVERY = parse(Float64, get(ENV, "GK_CHECK_TABLE_EVERY", "5"))
const CHECK_TABLE_WINDOW = parse(Float64, get(ENV, "GK_CHECK_TABLE_WINDOW", "180"))
# (a compilation worker is replaced during a problem once it has compiled this many
# configurations in it and has grown beyond GK_COMPILE_WORKER_MAX_RSS)
const RECYCLE_MIN_JOBS = parse(Int, get(ENV, "GK_RECYCLE_MIN_JOBS", "20"))
# the measurement worker's heap capped per problem (see limit_heap; GK_MEASUREMENT_HEAP_PER_PROBLEM=0
# leaves it at its heap-size hint, as before 5 December 2026)
const MEASUREMENT_HEAP_PER_PROBLEM = get(ENV, "GK_MEASUREMENT_HEAP_PER_PROBLEM", "1") == "1"

# the resident memory of a process on this machine, in bytes (0 if it is gone)
function proc_rss(pid)
    try
        for line in eachline("/proc/$pid/status")
            startswith(line, "VmRSS:") && return 1024 * parse(Int, split(line)[2])
        end
    catch
    end
    return 0
end
# the seconds a process's main thread was ready to run but waited for a CPU
function proc_run_delay(pid)
    try
        return parse(Int, split(read("/proc/$pid/schedstat", String))[2]) / 1e9
    catch
        return 0.0
    end
end
worker_ospid(w) = try Distributed.worker_from_id(w).config.ospid catch; nothing end
# the memory of all of the tuner's processes: this one and its workers
own_memory() = proc_rss(getpid()) +
    sum(w -> (pid = worker_ospid(w); pid === nothing ? 0 : proc_rss(pid)), filter(!=(1), workers()); init = 0)

# This process's memory, at the start of every problem: collected and handed back to the system
# (malloc_trim, as the measurement worker does), and reported (10 December 2026: in p50, after
# about 35 TCs, it was at 7.4 GB on hydor and 11.4 GB on ripper, despite --heap-size-hint=5G;
# the report tells how much of that Julia still holds (live), how much it had freed without
# returning it, and how much lies outside Julia's heap (CUDA, LLVM, compiled code)).
function trim_own_memory()
    before = proc_rss(getpid())
    GC.gc(true)
    try
        ccall(:malloc_trim, Cint, (Csize_t,), 0)
    catch
    end
    after = proc_rss(getpid())
    live = Base.gc_live_bytes()
    println(" - this process: $(Base.format_bytes(before)), $(Base.format_bytes(after)) after collecting and trimming; " *
            "Julia's live heap $(Base.format_bytes(live)), outside it $(Base.format_bytes(max(0, after - live)))")
    return after
end

# A check of the results table before every checkpoint, for entries that would crash
# Arrow.write: on ripper the tuner crashed twice (5 and 6 December 2026) with a segmentation fault
# in Arrow.jl's ToList, on the length of a string or vector of the table's copy, i.e. on an entry
# that does not point to a valid object. The check reads no entry it has not first found readable
# (process_vm_readv), so that it cannot crash itself, and checks each object's type tag. Found
# entries are logged (<configs>.invalid.log), and replaced in the table by a placeholder, with
# the row's status set to invalid_entry, so that the checkpoint can be written.
struct IOVec
    base::Ptr{Cvoid}
    len::Csize_t
end
const PROBE = zeros(UInt8, 64)
# whether n bytes at p can be read, without touching them (process_vm_readv on this process
# fails with EFAULT instead of a segmentation fault)
function readable(p::Ptr{Cvoid}, n::Integer)
    n <= length(PROBE) || throw(ArgumentError("at most $(length(PROBE)) bytes"))
    GC.@preserve PROBE begin
        here = Ref(IOVec(pointer(PROBE), n))
        there = Ref(IOVec(p, n))
        return ccall(:process_vm_readv, Cssize_t, (Cint, Ref{IOVec}, Culong, Ref{IOVec}, Culong, Culong),
                     getpid(), here, 1, there, 1, 0) == n
    end
end
function invalid_entries(df)
    bad = Tuple{String, Int, UInt, String}[]   # column, row, pointer, what is wrong
    for name in names(df)
        col = df[!, name]
        T = eltype(col)
        (col isa Vector && !isbitstype(T) && !Base.isbitsunion(T)) || continue
        types = Base.uniontypes(T)
        # the type tags allowed (read from a fresh instance of each type: Julia stores small
        # integer tags for some types, such as String, instead of a pointer to the type), and
        # what each is: a string (its length, then its bytes), a vector (a pointer to its data,
        # its memory, its length; Julia 1.11 and later) or something else (missing)
        instances = Any[S === String ? String(UInt8['a']) : S === Missing ? missing :
                        S isa DataType && S <: Vector && isconcretetype(S) ? S() : nothing for S in types]
        kinds = any(isnothing, instances) ? nothing :
            Dict{UInt, Tuple{Symbol, Int}}(
                GC.@preserve(x, unsafe_load(Ptr{UInt}(pointer_from_objref(x)) - 8) & ~UInt(15)) =>
                    (x isa String ? (:string, 1) :
                     x isa Vector ? (:vector, isbitstype(eltype(x)) ? sizeof(eltype(x)) : sizeof(Ptr{Cvoid})) :
                     (:other, 0))
                for x in instances)
        valid = Set{UInt}()
        GC.@preserve col for i in eachindex(col)
            p = unsafe_load(Ptr{Ptr{Cvoid}}(pointer(col)), i)
            u = UInt(p)
            u == 0 && (push!(bad, (name, i, u, "unassigned")); continue)
            u in valid && continue
            why = ""
            if u % 8 != 0 || !readable(p - 8, 32)
                why = "unreadable"
            elseif kinds !== nothing
                kind = get(kinds, unsafe_load(Ptr{UInt}(p - 8)) & ~UInt(15), nothing)
                if kind === nothing
                    why = "wrong type"
                elseif kind[1] === :string
                    len = unsafe_load(Ptr{UInt}(p))
                    why = len > 1 << 16 ? "length $len" : len > 0 && !readable(p + 8, min(len, 64)) ? "unreadable bytes" : ""
                elseif kind[1] === :vector
                    data = unsafe_load(Ptr{Ptr{Cvoid}}(p))
                    len = unsafe_load(Ptr{UInt}(p), 3)
                    why = len > 1 << 16 ? "length $len" :
                          len > 0 && !readable(data, min(len * kind[2], 64)) ? "unreadable data" : ""
                end
            end
            isempty(why) ? push!(valid, u) : push!(bad, (name, i, u, why))
        end
    end
    return bad
end

# whether a row of the results holds the placeholders of an invalid entry (see invalid_entries):
# such a row is no configuration, and must never be prepared, refined or chosen (on ripper, on
# 6 December 2026, a row whose status a measurement set after the repair was refined, and its
# neighbours, with kernel "invalid", failed to prepare)
placeholder_row(row) = row.status == "invalid_entry" ||
    any(c -> (v = row[c]; (v isa AbstractString && v == "invalid") || (v isa AbstractVector && isempty(v))),
        names(row))

# the memory available now (MemAvailable), plus what the ZFS ARC cache can give back
function memory_available()
    avail = nothing
    try
        for line in eachline("/proc/meminfo")
            if startswith(line, "MemAvailable:")
                avail = 1024 * parse(Int, split(line)[2])
                break
            end
        end
    catch
    end
    avail = something(avail, Int(Sys.free_memory()))
    # ZFS ARC cache is not counted as available memory (https://github.com/openzfs/zfs/issues/10255), so add the size manually here.
    try
        stats = split.(readlines("/proc/spl/kstat/zfs/arcstats"))
        arc_size = parse(Int, first(filter(L -> L[1] == "size", stats))[end])
        arc_min_size = parse(Int, first(filter(L -> L[1] == "c_min", stats))[end])
        # ARC will not grow smaller than its minimum size.
        avail += max(0, arc_size - arc_min_size)
    catch
    end
    return avail
end

# Retry configurations with these categories.
const RETRY_STATUSSES = ["oom", "crashed_during_compile", "crashed_during_measure"]

# When benchmarking the best configurations, how many candidates to consider (per problem; more
# candidates let phase 3, which measures them all under the same conditions, correct a ranking
# that luck with the GPU clock decided, see GK_RANK).
const BENCHMARK_CANDIDATES = parse(Int, get(ENV, "GK_BENCHMARK_CANDIDATES", "3"))

# The compiled kernels (GemmKernels' kernel cache, see KERNEL_CACHE_DIR in src/matmul.jl): the
# compilation workers store every configuration they compile there, and the measurement
# worker loads it from there. With GK_KERNEL_CACHE_CLEANUP=1 (the default), each run uses a
# folder of its own, with one per problem; at the end of a problem, its kernels are deleted
# except those of its candidates for the final benchmarks (phase 3, which reuses them), and at
# the end of the run the whole folder is deleted. Before (GK_KERNEL_CACHE_CLEANUP=0), all runs
# shared one folder in the Julia depot that was never cleaned up: 8.8 GB on hydor after two
# days of test sweeps (2 December), of kernels no later run could use (an entry is specific
# to the GemmKernels build that compiled it).
const KERNEL_CACHE_CLEANUP = get(ENV, "GK_KERNEL_CACHE_CLEANUP", "1") == "1"
kernel_cache_dir(run, problem) = run === nothing ? nothing : joinpath(run, "tc-$(problem.name)")

# A run's folders in GemmKernels' scratch space (its kernel cache, its reference results) are
# named run-<host>-<pid>-<time> and deleted when the run ends; a run that crashed or was killed
# leaves them behind (with the reference results never deleted before, 25 GB on ripper and 16 GB
# on hydor on 8 December 2026). At the start of a run, such leftovers are deleted: folders of
# this host whose process no longer runs (and those named run-<pid>-<time>, from before the host
# was in the name), and reference results from before they had folders, older than a day.
run_folder_name() = "run-$(gethostname())-$(getpid())-$(round(Int, time()))"
function remove_leftover_runs(dir)
    isdir(dir) || return 0
    freed = 0
    for name in readdir(dir)
        path = joinpath(dir, name)
        m = match(r"^run-(?:(.+)-)?(\d+)-\d+$", name)
        gone = if m !== nothing
            (m[1] === nothing || m[1] == gethostname()) && !isdir("/proc/$(m[2])")
        else
            # (a reference result from before the runs had folders of their own)
            isfile(path) && time() - mtime(path) > 24 * 3600
        end
        gone || continue
        try
            freed += isdir(path) ? sum((filesize(joinpath(r, f)) for (r, _, fs) in walkdir(path) for f in fs); init = 0) : filesize(path)
        catch
        end
        rm(path; recursive = true, force = true)
    end
    return freed
end
function set_kernel_cache(dir)
    dir === nothing && return
    mkpath(dir)
    GemmKernels.KERNEL_CACHE_DIR[] = dir
    return
end
kernel_cache_path() = GemmKernels.LAST_KERNEL_CACHE_PATH[]

# GK_CANDIDATES_DIFFER (24 December 2026; default 0: off): phase 3 takes candidates that differ in
# their block shape, their warps or the ordering of the operands and D, each the fastest of its
# kind and at most that share slower than the fastest of all (0.1: 10%), before it takes several of one
# kind. Phase 3's options (COPIES, ALPHA, DIRECT, SHARED) help one kind more than another, and without
# this its candidates are often one kind three times, with other kernels or swizzles.
const CANDIDATES_DIFFER = parse(Float64, get(ENV, "GK_CANDIDATES_DIFFER", "0"))
function different_candidates(configs, key, count, share)
    order = sortperm(key)
    isempty(order) && return order
    kind(i) = Tuple(configs[i, c] for c in (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :PERMUTE, :is_A_col_major,
                                            :is_B_col_major, :is_D_col_major, :PERM_M, :PERM_N, :PERM_K))
    picked, seen = Int[], Set()
    for i in order
        length(picked) == count && break
        key[i] <= (1 + share) * key[order[1]] || break
        kind(i) in seen && continue
        push!(seen, kind(i)); push!(picked, i)
    end
    # (not enough kinds: the fastest others)
    for i in order
        length(picked) >= count && break
        i in picked || push!(picked, i)
    end
    return picked
end

# the configurations of a problem that phase 3 benchmarks: the best BENCHMARK_CANDIDATES, by
# time or, with GK_RANK=cycles, by cycles (a configuration without a clock counts at the
# median clock, one with a clock below half the highest at the highest, see normalize_time);
# returns their row numbers in `configs`
function benchmark_candidates(configs)
    key = if RANK == "cycles" && hasproperty(configs, :sm_clock) && any(!isnan, configs.sm_clock)
        median_clock = median(filter(!isnan, configs.sm_clock))
        max_clock = maximum(filter(!isnan, configs.sm_clock))
        [t * (isnan(c) ? median_clock : c < max_clock / 2 ? max_clock : c)
         for (t, c) in zip(configs.time, configs.sm_clock)]
    else
        configs.time
    end
    CANDIDATES_DIFFER > 0 || return first(sortperm(key), BENCHMARK_CANDIDATES)
    return different_candidates(configs, key, BENCHMARK_CANDIDATES, CANDIDATES_DIFFER)
end

# How configurations are ranked (GK_RANK):
# - "time" (the default, as before): by their measured time.
# - "cycles": by their measured time times the GPU's SM clock during the measurement (see
#   sm_clock), i.e. by GPU clock cycles: the time they would take at one same clock. With
#   unlocked clocks the clock varies between measurements, and the fastest times are mostly
#   measurements that happened to run at a boost clock: on the RTX 2080 Ti (smoke test,
#   2 December), 90% of the measurements ran at its base clock of 1350 MHz, yet all
#   configurations within 10% of the best of TC1 and TC8 ran at 1755-1950 MHz, and phase 3
#   (at 1350 MHz) measured TC8's best 1.39x slower than the sweep had (clock ratio 1.42). The
#   conversion is nearly exact for compute-bound kernels, but over-corrects for memory-bound
#   ones (memory runs on its own clock): TC1's best took 1.26x longer at 1350 than at 1935 MHz,
#   for a clock ratio of 1.43. Ranking applies to the best time so far, the filters (slow
#   compared to cuTENSOR, and GK_FILTER=events) and the choice of candidates for phase 3; the
#   times stored and reported stay the measured times. Times are normalized to the GPU's
#   maximum SM clock. With locked clocks, both rankings are the same.
const RANK = get(ENV, "GK_RANK", "time")
RANK in ("time", "cycles") || error("GK_RANK must be time or cycles, not $RANK")

# Phase 3 times each candidate with α on A's fragments and on the accumulators (where that
# applies) and keeps the faster (GK_ALPHA_CHOICE=1, the default; see benchmark_problem); with 0,
# only GK_ALPHA's placement. With split-K, only with GK_ALPHA_SPLITK=1 (16 December 2026: the
# accumulators of each part scaled before the parts are summed; off by default for now).
const ALPHA_CHOICE = get(ENV, "GK_ALPHA_CHOICE", "1") == "1"
const ALPHA_SPLITK = get(ENV, "GK_ALPHA_SPLITK", "0") == "1"
# Likewise, phase 3 times each candidate whose kernel is sliced with each of these schemes of
# passing C and D through shared memory (Kernel.SLICE_COPIES; GK_COPIES_CHOICE, default
# block,slice,interleaved; block alone restores the earlier phase 3), skipping a scheme that
# falls back to one already timed for the configuration (Kernel.slice_scheme), and keeps the
# fastest (COPIES). None is faster everywhere: against block, slice and interleaved were 3-7%
# faster for some TCs and up to 37% slower for others (p16, p17, 4 December 2026).
const COPIES_CHOICE = Symbol.(split(get(ENV, "GK_COPIES_CHOICE", "block,slice,interleaved"), ','))
# And with each of these tensor-core operators (GK_OPERATOR_CHOICE, default wmma: the configuration's
# own operator only): wmma (as tuned), mma (Operator.MMAOp, 16 x 8 x 16) and mma8 (16 x 8 x 8),
# skipping an operator that does not fit the configuration (warp tile not a multiple of 16 x 8,
# too many fragments, or a ConfigError, e.g. too much shared memory with MMAOp's padding of C and
# D). Neither operator is faster everywhere (p23: mma.sync 16 x 8 x 16 up to 4% faster than WMMA on
# 7 TCs of an RTX 4070 and up to 7.7% on 8 of an RTX 2080 Ti, but up to 23-27% slower on others), so
# phase 3 keeps the faster per configuration, in the OPERATOR and OP_* columns.
const OPERATOR_CHOICE = String.(split(get(ENV, "GK_OPERATOR_CHOICE", "wmma"), ','))
const OPERATOR_SHAPES = Dict("wmma" => nothing,
                             "mma" => (OPERATOR = "mma", OP_M = 16, OP_N = 8, OP_K = 16),
                             "mma8" => (OPERATOR = "mma", OP_M = 16, OP_N = 8, OP_K = 8))
all(in(keys(OPERATOR_SHAPES)), OPERATOR_CHOICE) ||
    error("GK_OPERATOR_CHOICE: unknown operator in $(join(OPERATOR_CHOICE, ',')) (wmma, mma, mma8)")
# a configuration (a DataFrame row, or a NamedTuple made from one) as a NamedTuple
as_namedtuple(config::NamedTuple) = config
as_namedtuple(config) = copy(config)
# the configuration with the operator `op`, or nothing if it does not fit
function with_operator(config, op)
    shape = OPERATOR_SHAPES[op]
    shape === nothing && return config
    warp_m, warp_n = config.BLOCK_M ÷ config.WARPS_M, config.BLOCK_N ÷ config.WARPS_N
    (warp_m % shape.OP_M == 0 && warp_n % shape.OP_N == 0 && config.BLOCK_K % shape.OP_K == 0) || return nothing
    (warp_m ÷ shape.OP_M) * (warp_n ÷ shape.OP_N) > FRAGMENT_LIMIT && return nothing
    return merge(as_namedtuple(config), shape)
end

# When benchmarking the best configurations, how many samples to take.
const BENCHMARK_SAMPLES = 5
const PHASE3_LOG = get(ENV, "GK_PHASE3_LOG", "")
# see benchmark_problem
const PHASE3_DROP = parse(Float64, get(ENV, "GK_PHASE3_DROP", "2"))
# see benchmark_problem: rounds, the profile (as GK_MACHINE_PROFILE names one), the log
const PHASE3_CONFIRM = parse(Int, get(ENV, "GK_PHASE3_CONFIRM", "0"))
const PHASE3_CONFIRM_PROFILE = PHASE3_CONFIRM > 0 ? machine_profile(get(ENV, "GK_PHASE3_CONFIRM_PROFILE", "none")) :
                                                     Dict{String, String}()
const PHASE3_CONFIRM_LOG = get(ENV, "GK_PHASE3_CONFIRM_LOG", "")

# GK_PHASE3_WRITEBACK=N (15 December 2026; default 0, none), with GK_PHASE3_WRITEBACK_LOG=<file.csv>:
# after phase 3, the best of our variants, cuTENSOR with GETT forced and cuTENSOR's own choice,
# timed N rounds interleaved, each run on freshly filled tensors after a read-only pass over twice
# the L2's size (see GK_FLUSH_L2=clean): alone ("clean"), and together with another such pass,
# which forces what the run left modified in the L2 (its output) back to DRAM, less that pass
# alone after the same (its median over the N rounds): the time including writing its output back
# ("writeback"). Neither is the one right time: the clean time is what the kernel takes; the
# write-back is paid by whatever runs next, so in a sequence of contractions each costs about its
# writeback time. On the RTX 6000 Ada (96 MB of L2), TC31 (75 MB written): ours 48 us clean, 122 us
# with the write-back, cuTENSOR's own choice 207 and 280 us; for large contractions the two
# differ by 1-2%. One row per kernel and problem in the log, and a line in the output.
const PHASE3_WRITEBACK = parse(Int, get(ENV, "GK_PHASE3_WRITEBACK", "0"))
const PHASE3_WRITEBACK_LOG = get(ENV, "GK_PHASE3_WRITEBACK_LOG", "")
# cuTENSOR's fastest plan, for the progress report only (15 December 2026): GK_CUTENSOR_FASTEST
# names a CSV of cuTENSOR's plans as cutensor-candidates.jl writes it (columns name, status and
# time_us; one row per plan). Per problem, the fastest of its plans with status ok or repeat is
# shown beside the forced GETT and heuristics targets, and the best time as a percentage of it.
# It ranks nothing and stops nothing: it was timed in another process, perhaps at another clock.
# (The plans' kernel names hold commas, in quoted fields: csv_fields splits a line around them.)
function csv_fields(line)
    fields, field, quoted, i = String[], IOBuffer(), false, firstindex(line)
    while i <= lastindex(line)
        c = line[i]
        if quoted && c == '"' && i < lastindex(line) && line[nextind(line, i)] == '"'
            print(field, '"'); i = nextind(line, i)
        elseif c == '"'
            quoted = !quoted
        elseif c == ',' && !quoted
            push!(fields, String(take!(field)))
        else
            print(field, c)
        end
        i = nextind(line, i)
    end
    push!(fields, String(take!(field)))
    return fields
end
const CUTENSOR_FASTEST_FILE = get(ENV, "GK_CUTENSOR_FASTEST", "")
const CUTENSOR_FASTEST = let fastest = Dict{String, Float64}()
    if !isempty(CUTENSOR_FASTEST_FILE)
        isfile(CUTENSOR_FASTEST_FILE) || error("GK_CUTENSOR_FASTEST: no file $CUTENSOR_FASTEST_FILE")
        lines = readlines(CUTENSOR_FASTEST_FILE)
        header = csv_fields(first(lines))
        cols = Dict(c => findfirst(==(c), header) for c in ("name", "status", "time_us"))
        any(isnothing, values(cols)) &&
            error("GK_CUTENSOR_FASTEST: $CUTENSOR_FASTEST_FILE has no name, status or time_us column")
        for line in lines[2:end]
            f = csv_fields(line)
            length(f) == length(header) || continue
            f[cols["status"]] in ("ok", "repeat") || continue
            t = tryparse(Float64, f[cols["time_us"]])
            (t === nothing || !isfinite(t)) && continue
            name = f[cols["name"]]
            fastest[name] = min(get(fastest, name, Inf), 1e-6 * t)
        end
    end
    fastest
end
cutensor_fastest(problem) = get(CUTENSOR_FASTEST, problem.name, NaN)
# phases 1 and 3 (cuTENSOR, and the benchmarks for the plot): pause before every profiled run,
# GK_BENCHMARK_PAUSE seconds plus GK_BENCHMARK_COOLING times the variant's previous run time.
# Meant to keep the GPU as cool as during the sweep, but the medians did not change with them
# (1 December), so they only cost time. (The RTX 2080 Ti ran most of phase 3 at its base clock
# of 1350 MHz with and without them, 2 December.) Default: no pause (until 2 December: 0.2 s
# plus 3 times the previous run time).
const BENCHMARK_PAUSE = parse(Float64, get(ENV, "GK_BENCHMARK_PAUSE", "0"))
const BENCHMARK_COOLING = parse(Float64, get(ENV, "GK_BENCHMARK_COOLING", "0"))
benchmark_pause(times) = BENCHMARK_PAUSE + BENCHMARK_COOLING * (isempty(times) ? 0.0 : last(times))

# GK_PHASE3_DATA (14 December 2026): what phase 3 (benchmark_problem) times its variants on.
# random (the default): before every timed run, the tensors are filled as the sweep fills them
# for that variant (initialize_data with its parameters: random values, the padding zero), and as
# phase 1 fills them for cuTENSOR's (random values throughout). allocated: as before, the tensors
# as allocate_data returns them, never filled, which in practice are all zeros. Values do not
# change how many instructions run, but they do change the power drawn, and at a power limit the
# clock: on an RTX 6000 Ada (300 W), our kernels of TC20-30 took 25-34% longer on random values
# than on zeros, cuTENSOR's own choice 6-9%; an RTX 4070 and an RTX 2080 Ti did not change.
# Phase 3 thus timed on zeros what the sweep had ranked on random values, chose among the
# variants at a power draw no real input has, and timed cuTENSOR on zeros as well.
const PHASE3_DATA = lowercase(strip(get(ENV, "GK_PHASE3_DATA", "random")))
PHASE3_DATA in ("random", "allocated") || error("GK_PHASE3_DATA must be random or allocated, not $PHASE3_DATA")
# (before a timed run: the variant's tensors filled, and done, so that none of that is timed)
fill_phase3_data(v) = PHASE3_DATA == "random" ? (v.init(); synchronize()) : nothing

# Idle-clock measurements (GK_CLOCK_CHECK=1, the default; 0 turns this off). With unlocked
# clocks, a GPU that has been idle for a while runs the next kernel at a low clock: in the 2
# December sweep on the RTX 6000 Ada, the first measurement of 17 of the 48 TCs (the one the
# cost model ranked highest; the GPU idles while a TC is prepared and ranked) ran with the
# clock at 210-1400 MHz instead of 2505-2685, up to 3 times too slow. So the measurement worker
# - runs the configuration's kernel for CLOCK_SPIN seconds before measuring after more than
#   IDLE_GAP seconds without measuring (with locked clocks, this costs CLOCK_SPIN at the start
#   of each TC, within its time); and
# - measures again (up to twice, after running the kernel for CLOCK_SPIN seconds) when the SM
#   clock read right after a measurement is below GK_LOW_CLOCK (default 0.6) times the highest
#   clock it has seen. The RTX 2080 Ti's base clock of 1350 MHz is 0.69 times its highest
#   (1950 MHz), so it does not count as low. With locked clocks, this never happens.
const CLOCK_CHECK = get(ENV, "GK_CLOCK_CHECK", "1") == "1"
const LOW_CLOCK = parse(Float64, get(ENV, "GK_LOW_CLOCK", "0.6"))
const CLOCK_SPIN = 0.2
const IDLE_GAP = 5.0
const MAX_CLOCK_SEEN = Ref(0.0)     # on this worker, in MHz
const LAST_MEASURED = Ref(0.0)      # on this worker, time()
include(joinpath(@__DIR__, "normal-clock.jl"))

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

# LLVM's options for the workers, which compile and run the kernels: JULIA_LLVM_ARGS as given, and
# LLVM's own pragma unroll threshold unless GK_UNROLL_THRESHOLD sets one (e.g. 262144; "llvm" or
# unset: LLVM's own). From 21 December 2026 the workers raised it to 262144 by default, so that the
# fragment loops of kernels with few warps per tile were unrolled (TCCG TC19 with 256 x 32 tiles and
# 2 warps: 28 ms instead of 0.84 on the A100). The fragment loops now carry full-unroll metadata of
# their own (kernel.jl), and the raised threshold did more harm than good with CUDA.jl 6.6 (p212,
# 22 December 2026): it made the compilation of the large TCs' kernels 5-10 times slower, so that
# 151 configurations of TC12 and TC20-30 in an A100 sweep hit the 180-second compile limit (each
# restarting a worker) and those TCs got 65-99 configurations measured in 12 minutes (on the H100
# 44-91, against 256-406 in its first sweep); and on the H100 it made the first sweep's best kernels
# for TC12, TC20 and TC28 up to 2.6 times slower.
# With LLVM's own threshold and the full-unroll metadata, TC19's 2-warp kernel keeps 1 KB of local
# memory (under the tuner's limit) and runs as fast as with the raised threshold.
function worker_llvm_args()
    args = get(ENV, "JULIA_LLVM_ARGS", "")
    threshold = get(ENV, "GK_UNROLL_THRESHOLD", "llvm")
    (threshold == "llvm" || occursin("pragma-unroll-threshold", args)) && return args
    return strip("$args -pragma-unroll-threshold=$threshold")
end

const systemd_slice = Ref{String}()
function addworkers(X; gpu_mem_target=nothing, cpu_mem_target=nothing, tag="")
    env = [
        "JULIA_NUM_THREADS" => "1",
        "OPENBLAS_NUM_THREADS" => "1",
        "GEMMKERNELS_WORKER_TAG" => tag,
        "GK_TARGET_PERFS" => get(ENV, "GK_TARGET_PERFS", ""),
        "JULIA_LLVM_ARGS" => worker_llvm_args()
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

# Allocate a problem's data, once per problem: the workers serve several problems in turn, so
# free the previous problem's data (and the reference it was verified against) first. tune.jl
# calls this before a problem's clock starts, so that allocating the data and loading the
# reference (seconds for the largest problems) do not count as sweeping time; with a reference
# path (the measurement worker), it loads the reference too.
function prepare_problem(problem, fake=false, reference_path=nothing)
    state = prepared_state[]
    if state !== nothing && hasproperty(state, :problem) && !same_problem(state.problem, problem)
        foreach(CUDA.unsafe_free!, state.data)
        prepared_state[] = state = nothing
        reference_cache[] = (nothing, nothing)
        GC.gc(true)
        # a compilation worker (fake data) only has a CUDA context while allocating, and
        # CUDA.reclaim would create one
        fake || CUDA.reclaim()
    end

    if state === nothing
        # make plan_matmul work without a context
        GemmKernels.OVERRIDE_max_shmem[] = attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        GemmKernels.OVERRIDE_cap[] = capability(device())

        data = try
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
        prepared_state[] = (; problem, data)
    end

    reference_path === nothing || load_reference(reference_path)
    return "success"
end

# allocate data (if not done yet for this problem) and compile kernels
function prepare_config(problem, config, fake=false, kernel_cache=nothing)
    @info "Preparing $(repr_row(config))"
    set_kernel_cache(kernel_cache)
    status = prepare_problem(problem, fake)
    status == "success" || return status
    data = prepared_state[].data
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
    worker in procs() || return     # gone already
    try
        ospid = Distributed.worker_from_id(worker).config.ospid
        ospid === nothing || run(ignorestatus(`pkill -KILL -P $ospid`))
    catch err
        @warn "Could not stop the processes of worker $worker: $(sprint(showerror, err))"
    end
end

# Stop a worker at once: its child processes (see kill_children), then the worker process
# itself, with SIGKILL. A worker busy compiling or running a kernel does not handle rmprocs's
# request to exit, and rmprocs then waits 15 s before sending SIGQUIT and another 15 s before
# SIGKILL, during which the task that called it waits too.
# The worker is first marked as being removed, as rmprocs does: Distributed then removes it
# quietly when its connection closes, instead of printing "Worker N terminated." and an
# "UNHANDLED TASK ERROR: EOFError" with a stack trace, as for a worker that died by itself
# (which it still does for those).
function kill_worker(worker)
    kill_children(worker)
    try
        w = Distributed.worker_from_id(worker)
        try
            Distributed.set_worker_state(w, Distributed.W_TERMINATING)
        catch err
            @warn "Could not mark worker $worker as being removed: $(sprint(showerror, err))"
        end
        ospid = w.config.ospid
        ospid === nothing || run(ignorestatus(`kill -KILL $ospid`))
    catch
        # the worker is gone already
    end
end

# Stop a worker at once (see kill_worker) and remove it.
function remove_worker(worker)
    kill_worker(worker)
    try
        rmprocs(worker; waitfor=30)
    catch err
        log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
        @error "Failed to stop worker $worker\n$log"
    end
end

# Saving the results (the checkpoints) in a helper process: on ripper (RTX 4070, 64 CPU threads)
# the tuner hung for good in Arrow.write (6 December 2026, 21:35, after 8 bytes of the file, with
# all of its threads idle), as it seems to have hung before, and it crashed twice in Arrow.write.
# With more than one thread, Arrow.write hands the writing to a task on another thread; the
# helper process has one thread, so Arrow.write writes in the task that calls it. The tuner
# waits for the helper at most GK_SAVE_TIMEOUT seconds (default 600): when the helper takes
# longer, fails or crashes, it is stopped (a new one starts for the next save), the error is
# logged, and the results stay in memory for the next checkpoint. GK_SAVE_HELPER=0 saves in the
# tuner's own process, as before.
const SAVE_HELPER = get(ENV, "GK_SAVE_HELPER", "1") == "1"
const SAVE_TIMEOUT = parse(Float64, get(ENV, "GK_SAVE_TIMEOUT", "600"))
const saver = Ref(0)
# what the helper runs (defined there by start_saver; here so that a remote call can name it)
save_arrow(table, path) = (Arrow.write(path, table); filesize(path))
function start_saver()
    exename = first(Base.julia_cmd().exec)
    if isassigned(systemd_slice)
        runner = `systemd-run --quiet --user --scope --slice $(systemd_slice[])`
        exename = `$runner $exename`
    end
    w = only(addprocs(1; exename, exeflags = ["--project=$(Base.active_project())", "--threads=1"],
                      env = ["JULIA_NUM_THREADS" => "1", "OPENBLAS_NUM_THREADS" => "1"]))
    remotecall_eval(Main, w, quote
        using DataFrames
        import Arrow
        save_arrow(table, path) = (Arrow.write(path, table); filesize(path))
    end)
    return w
end
function stop_saver()
    saver[] == 0 && return
    saver[] in workers() && remove_worker(saver[])
    saver[] = 0
end
# write `table` to `path` (Arrow); whether it worked
function save_table(table, path)
    SAVE_HELPER || (Arrow.write(path, table); return true)
    for attempt in 1:2
        if saver[] == 0 || !(saver[] in workers())
            saver[] = 0
            t0 = time()
            try
                saver[] = start_saver()
                println(" - started the helper process that saves the results (worker $(saver[])) in $(prettytime(time() - t0))")
            catch err
                @error "Could not start the helper process that saves the results: $(sprint(showerror, err))"
                break
            end
        end
        w = saver[]
        task = @async remotecall_fetch(save_arrow, w, table, path)
        if timedwait(() -> istaskdone(task), SAVE_TIMEOUT; pollint = 0.5) === :ok
            try
                fetch(task)
                return true
            catch err
                msg = sprint(showerror, err isa TaskFailedException ? err.task.exception : err)
                @error "Saving the results failed in the helper process (worker $w, attempt $attempt): " *
                       join(first(split(msg, '\n'), 3), " | ")
            end
        else
            @error "Saving the results took the helper process (worker $w, attempt $attempt) over " *
                   "$(prettytime(SAVE_TIMEOUT)): stopping it"
        end
        stop_saver()
    end
    return false
end

# The resident memory of this process, in bytes: compilation workers serve several problems in
# turn, and are replaced between problems once their memory has grown too much.
# On the measurement worker, at the start of every problem: collect the garbage (the previous
# problem's data among it), and bound its memory during the problem at its size then (with this
# problem's data and reference) plus `margin`. Julia collects garbage according to its own heap:
# memory allocated outside it (by CUDA, for the host) makes it collect too seldom, and it only
# starts to collect seriously near its heap-size hint (three times the largest problem, as the
# worker serves all of them). In p30 on hydor it grew by up to 9 GB within one TC. The heap is
# capped at what is alive plus `margin` too (a soft cap: Julia collects more often near it).
# Returns the live heap and the resident set after collecting.
const MEMORY_BOUND = Ref(0)
const MEMORY_BOUND_MARGIN = Ref(0)
function collect_garbage()
    GC.gc(true)
    try
        ccall(:malloc_trim, Cint, (Csize_t,), 0)    # (glibc: return the freed memory)
    catch
    end
end
function limit_heap(margin)
    collect_garbage()
    live = Base.gc_live_bytes()
    ccall(:jl_gc_set_max_memory, Cvoid, (UInt64,), UInt64(live + margin))
    rss = worker_rss()
    MEMORY_BOUND[] = rss + margin
    MEMORY_BOUND_MARGIN[] = margin
    return live, rss
end
# measure_config, after which the garbage is collected when the worker grew beyond its bound
# (outside the measurement); when that does not bring it back, the bound moves up (no
# collecting after every configuration)
function measure_config_bounded(args...; kwargs...)
    try
        return measure_config(args...; kwargs...)
    finally
        if MEMORY_BOUND[] > 0 && worker_rss() > MEMORY_BOUND[]
            collect_garbage()
            rss = worker_rss()
            rss > MEMORY_BOUND[] && (MEMORY_BOUND[] = rss + MEMORY_BOUND_MARGIN[])
        end
    end
end

function worker_rss()
    try
        for line in eachline("/proc/self/status")
            startswith(line, "VmRSS:") && return 1024 * parse(Int, split(line)[2])
        end
    catch
    end
    return Int(Sys.maxrss())
end

# The GPU's SM clock, in MHz (NaN if NVML cannot tell), read right after every profiled run in
# all three phases. With unlocked clocks, GeForce cards ran the same kernel at two clock levels
# (times of our kernels and of cuTENSOR alike varied by up to 1.4x between runs, December 2026);
# the clock tells which level a measurement ran at.
const NVML_DEVICE = Ref{Any}(nothing)
function sm_clock()
    try
        dev = NVML_DEVICE[]
        if dev === nothing
            dev = NVML_DEVICE[] = NVML.Device(parent_uuid(device()))
        end
        return Float64(get(NVML.clock_info(dev), :sm, NaN))
    catch
        return NaN
    end
end

# a time normalized to the reference clock `ref` (see GK_RANK); unchanged without a reference
# (ranking by time), without a clock, or with a clock below half the reference. The RTX 6000
# Ada sometimes reports its idle clock of 210 MHz right after a measurement: normalized, such
# a measurement looked 15 times faster, became a TC's best, and the filters then rejected
# nearly every other configuration as slow (TC34, 2 December: 778 of 779). Left unnormalized,
# such a measurement only counts as slower than it may be, as when ranking by time.
normalize_time(t, clock, ref) = (isnan(ref) || isnan(clock) || clock < ref / 2) ? t : t * clock / ref

# the SM clock of the fastest of a series of measurements
clock_of_best(times, clocks) = length(clocks) == length(times) && !isempty(times) ? clocks[argmin(times)] : NaN

# GK_FLUSH_L2=1 (12 December 2026; default 0): before every timed execution (the sweep's, phase
# 1's, phase 3's and its confirmation's), twice the L2's size of other data is read and written,
# so that no execution finds its data in the L2 from the one before. Back to back, the small
# contractions on an RTX 6000 Ada (96 MB of L2) ran up to 2.7 times faster than flushed, and our
# speed as a share of cuTENSOR's changed by up to 70 points, more in some processes than in
# others; on an RTX 2080 Ti and an RTX 4070 by at most 4 points. Each process allocates its own
# buffer, the first time it flushes (call it once before the first CUDA.@profile of a function:
# see the note on compiling after CUDA.@profile in measure_config).
# GK_FLUSH_L2=clean (15 December 2026): the buffer is only read (summed), not written. The flush
# above (GK_FLUSH_L2=1, or dirty) leaves the L2 full of modified lines, which the next run has to
# write back to DRAM as it writes its own output into the L2; when the L2 does that, and how much
# of it it has already done by itself (it does, over some 100 ms), varies from run to run. On an
# RTX 6000 Ada, whose 96 MB L2 can hold the 75 MB output of the small, write-bound TC31-48 (TC31
# reads 0.7 MB), their times after the dirty flush spread from 66 to 90 us for one kernel, the
# median up to 1.34 times the minimum, so that the minimum of a few runs (the sweep's time) was
# mostly luck; after a read-only flush, which writes whatever the L2 holds modified back to DRAM
# during the flush, 48 us and 1.01-1.03. The run's own output then stays in the L2 and is written
# back after the run, untimed: see GK_PHASE3_WRITEBACK for the time including that. On an RTX 2080
# Ti and an RTX 4070 the spread is 1.00-1.04 either way.
const FLUSH_L2_MODE = get(ENV, "GK_FLUSH_L2", "0")
FLUSH_L2_MODE in ("0", "1", "dirty", "clean") || error("GK_FLUSH_L2=$(FLUSH_L2_MODE): 0, 1 (the same as dirty) or clean")
const FLUSH_L2 = FLUSH_L2_MODE != "0"
const L2_FLUSH_BUFFER = Ref{Any}(nothing)
function l2_flush_buffer()
    if L2_FLUSH_BUFFER[] === nothing
        l2 = CUDA.attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
        L2_FLUSH_BUFFER[] = CUDA.zeros(UInt32, 2 * l2 ÷ 4)
    end
    return L2_FLUSH_BUFFER[]
end
# a read-only pass over twice the L2's size (returns when it is done)
l2_read_pass() = (sum(l2_flush_buffer()); nothing)
function flush_l2()
    FLUSH_L2 || return
    if FLUSH_L2_MODE == "clean"
        l2_read_pass()
    else
        l2_flush_buffer() .+= UInt32(1)
    end
    synchronize()
    return
end

# GK_REGISTERS_LOG=<path prefix> (22 December 2026): each measurement worker notes, for every kernel it
# runs, the registers per thread, bytes of local memory and bytes of shared memory, with the
# contraction's name and the configuration (repr_row), in <path prefix>-<process id>.tsv. A kernel
# with a few registers too many for one more of its thread blocks on an SM is much slower than it
# would be with a register limit (MAXREGS); this tells which of a sweep's configurations those are,
# without compiling them again. Never fails a measurement.
const REGISTERS_LOG = get(ENV, "GK_REGISTERS_LOG", "")
# the registers, shared memory and number of blocks of the kernel this worker measured last (for limit_registers!)
const LAST_KERNEL = Ref{Any}(nothing)
last_kernel() = LAST_KERNEL[]
function note_registers(problem, config, args)
    LAST_KERNEL[] = nothing
    try
        plan = args.plan.matmulPlan
        LAST_KERNEL[] = (Int(CUDA.registers(plan.linked)), Int(plan.shmem), prod(Int.(Tuple(plan.blocks))))
        isempty(REGISTERS_LOG) && return
        line = join((problem.name, CUDA.registers(plan.linked), CUDA.memory(plan.linked).local, plan.shmem, repr_row(config)), '\t')
        open(io -> println(io, line), "$(REGISTERS_LOG)-$(getpid()).tsv", "a")
    catch err
        err isa InterruptException && rethrow()
    end
    return
end

# take time measurements; also returns the SM clock after every measurement (see sm_clock)
function measure_config(problem, config, max_time, filter = "profiler", verify_all = false,
                        reference_path = nothing, ref_clock = NaN)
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
                return "config_error_during_measure", Float64[], nothing, (), nothing, Float64[]
            end

            log *= sprint(Base.show_backtrace, catch_backtrace())
            @error "Unknown error\n$log"
            return "unknown_error_during_measure", Float64[], nothing, (), nothing, Float64[]
        end

        note_registers(problem, config, args)

        # A configuration whose first run (which also loads the kernel) takes seconds is
        # hopelessly slow: stop here rather than run it six more times, which overran the
        # 60 s time limit for 7 pipelined configurations of TC20-27 in the 28 November sweep
        # (about 10 s per run, against 2 ms for the best).
        if first_run > max(2.0, 10 * max_time)
            @info "Configuration is far too slow: first run $(prettytime(first_run))"
            return "slow", [first_run], slow_result(), (; warmup = first_run), nothing, [sm_clock()]
        end

        # compile every other GPU kernel this function launches *before* the first
        # CUDA.@profile below. With CUDA.jl 5.11 / GPUCompiler 1.17, compiling a new kernel
        # after CUDA.@profile within the same call fails with
        # `AssertionError: haskey(compiled, job.source)`; in the tuner this hit the RNG
        # kernels of `initialize_data` on the padded views, for the first configuration
        # that passed the `slow` check. Running them here puts them in the compile cache.
        initialize_data(problem, data...; params...)
        adapt(Array, execute(problem, data...; args...))
        flush_l2()
        synchronize()
    end

    # idle-clock measurements (see GK_CLOCK_CHECK): run the kernel for a moment to raise the
    # GPU's clock, after a while without measuring, and measure again when the clock read
    # after a measurement is far below the highest seen
    function spin()
        t0 = time()
        while time() - t0 < CLOCK_SPIN || (length(CLOCK_READINGS) < 9 && time() - t0 < 2)
            execute(problem, data...; args...)
            synchronize()
            # (this process's first readings: see normal-clock.jl)
            length(CLOCK_READINGS) < 9 && time() - t0 > CLOCK_SPIN / 2 && note_clock(sm_clock())
        end
    end
    spinning = 0.0
    if CLOCK_CHECK && time() - LAST_MEASURED[] > IDLE_GAP
        spinning += @elapsed spin()
    end
    # one measurement (`measure` returns a time) and the SM clock right after it
    clock_who = (problem.name, repr_row(config), hasproperty(config, :MAXREGS) ? string(config.MAXREGS) : "")
    checked(measure) = at_normal_clock(() -> checked_low(measure); who = clock_who, again = () -> (spinning += @elapsed spin()))
    function checked_low(measure)
        local t, c
        for attempt in 1:3
            t = measure()
            c = sm_clock()
            LAST_MEASURED[] = time()
            (!CLOCK_CHECK || isnan(c) || c >= LOW_CLOCK * MAX_CLOCK_SEEN[]) && break
            if attempt == 3
                @warn "SM clock still at $c MHz (highest seen: $(MAX_CLOCK_SEEN[]) MHz) after measuring three times"
                break
            end
            @info "SM clock at $c MHz (highest seen: $(MAX_CLOCK_SEEN[]) MHz) after a measurement of $(prettytime(t)): measuring again"
            spinning += @elapsed spin()
        end
        isnan(c) || (MAX_CLOCK_SEEN[] = max(MAX_CLOCK_SEEN[], c))
        return t, c
    end
    profiled() = (flush_l2(); device_time(CUDA.@profile concurrent=false execute(problem, data...; args...)))

    # first measurement: check if the configuration is even worth measuring; with a reference
    # clock (GK_RANK=cycles), on times normalized to it, and the event time returned is too
    measurements = Float64[]
    clocks = Float64[]
    event_time = nothing
    event_raw = nothing
    filtering = measuring = 0.0
    if filter in ("events", "check")
        # with CUDA events (see GK_FILTER), the faster of two runs; not part of the
        # measurements, which come from the profiler only
        filtering = @elapsed begin
            event_raw, event_clock = checked() do
                min((flush_l2(); CUDA.@elapsed(execute(problem, data...; args...))),
                    (flush_l2(); CUDA.@elapsed(execute(problem, data...; args...))))
            end
        end
        event_time = normalize_time(event_raw, event_clock, ref_clock)
    end
    if filter == "events"
        if event_time > max_time
            @info "Configuration is too slow: $(prettytime(event_time)) (events) > $(prettytime(max_time))"
            return "slow", [event_raw], slow_result(), (; filtering, spinning), event_time, [event_clock]
        end
    else
        measuring = @elapsed begin
            cur_time, clock = checked(profiled)
        end
        push!(measurements, cur_time)
        push!(clocks, clock)
        if normalize_time(cur_time, last(clocks), ref_clock) > max_time
            @info "Configuration is too slow"
            event_raw === nothing ||
                @info "Filter check: events $(event_raw) s, profiler $(cur_time) s, ratio $(event_raw / cur_time) (slow, one profiler measurement)"
            return "slow", measurements, slow_result(), (; filtering, measuring, spinning), event_time, clocks
        end
    end

    # make sure we're starting with an idle device
    settling = @elapsed wait_if_throttling()

    # second measurement: fetch results to verify
    initializing = @elapsed CUDA.@sync initialize_data(problem, data...; params...)
    settling += @elapsed wait_if_throttling()
    measuring += @elapsed begin
        flush_l2()
        prof = CUDA.@profile concurrent=false begin
            result = execute(problem, data...; args...)
        end
        cur_time = device_time(prof)
        # (not repeated here: it does not count at another clock than the normal one)
        clock = note_clock(sm_clock())
        if !clock_is_off(clock)
            push!(measurements, cur_time)
            push!(clocks, clock)
        end
    end
    copying = @elapsed begin
        # NOTE: we adapt, since the result may be a non-contiguous view,
        #       and copying those allocates GPU memory.
        result = adapt(Array, result)
    end

    # subsequent measurements: keep going until time doesn't improve
    measuring += @elapsed begin
        while need_more_measurements(measurements)
            cur_time, clock = checked(profiled)
            push!(measurements, cur_time)
            push!(clocks, clock)
        end
    end

    verifying = @elapsed result = verify_here(result)
    @info "Measured $(prettytime(minimum(measurements))) in $(length(measurements)) measurements"
    if event_raw !== nothing
        # the evidence that the events filter is safe: events vs profiler, per configuration
        @info "Filter check: events $(event_raw) s, profiler $(minimum(measurements)) s, ratio $(event_raw / minimum(measurements))"
    end
    return "success", measurements, result, (; warmup, filtering, initializing, settling, measuring, copying, verifying, spinning), event_time, clocks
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

# The kernels phase 3 prepares for a candidate configuration: per operator (OPERATOR_CHOICE)
# and, for sliced kernels, per copy scheme (COPIES_CHOICE), the configuration with that
# operator and scheme (`row`), and the placements of α to time it with: on A's fragments and,
# where that applies (β = 0, no split-K), on the accumulators. Neither placement is faster
# everywhere (p8, 3 December 2026: the accumulators made TC28, TC30 and TC20 6-8 points faster on
# the RTX 2080 Ti, TC12 2-4 points slower on both GPUs), so phase 3 keeps the faster per
# configuration (ALPHA). Used by benchmark_problem and by compile_phase3_ahead, which must
# compile exactly the kernels benchmark_problem prepares.
#
# With GK_TILE_LOOPS=tunable, also per form of the tile loops (10 December 2026): the
# configuration's own (its LOOPS, or the sweep's, TILE_LOOPS_SWEEP) and the other one, and
# phase 3 keeps the faster (LOOPS). After the retune with counted loops (p50), a few TCs'
# configurations were faster rolled: TC7 on the RTX 4070 (+3.3% counted), TC19's BLOCK_K 32
# kernels on the RTX 2080 Ti (+28%).
phase3_loops(config) = TILE_LOOPS === :tunable ?
    (loops_of(config), loops_of(config) == "counted" ? "rolled" : "counted") : (effective_loops(config),)
# With GK_SHARED_PADDING=tunable, also per shared layout of A and B (11 December 2026): the
# configuration's own (its SHARED, or the sweep's) and the others of GK_SHARED_PADDING_TUNE, and
# phase 3 keeps the fastest (SHARED).
phase3_shared(config) = SHARED_PADDING_MODE === :tunable ?
    unique([shared_of(config); SHARED_PADDING_TUNE]) : [effective_shared(config)]
# With GK_DIRECT_POINTERS=tunable, also with and without direct pointers (12 December 2026), for
# the configurations with lean32 indexing (the default layouts have none): the configuration's
# own (its DIRECT, or the sweep's) and the other, and phase 3 keeps the faster (DIRECT).
function phase3_direct(config)
    own = effective_direct(config)
    DIRECT_POINTERS_MODE === :tunable || return [own]
    indexing = hasproperty(config, :INDEXING) ? config.INDEXING : "default"
    indexing == "lean32" || return [own]
    return [own, own == "on" ? "off" : "on"]
end
# With GK_MAXREGS_TUNE, also with each of its register limits (12 December 2026), for the
# kernels GK_MAXREGS_KERNELS names (all by default): the configuration's own (its MAXREGS, or
# none: "") and those limits that let more of its thread
# blocks share an SM than 255 registers would, as registers alone decide (64K per SM; of the
# limits that allow as many blocks, the largest). benchmark_problem drops a limited variant
# whose kernel without the limit uses no more registers; phase 3 keeps the fastest (MAXREGS).
function phase3_maxregs(config)
    own = maxregs_of(config)
    own_str = own === nothing ? "" : string(own)
    isempty(MAXREGS_TUNE) && return [own_str]
    isempty(MAXREGS_KERNELS) || any(k -> startswith(config.kernel_str, k), MAXREGS_KERNELS) || return [own_str]
    threads = 32 * config.WARPS_M * config.WARPS_N
    # (registers are allocated 8 at a time; the thread count alone limits them to 64K/threads)
    blocks(r) = 65536 ÷ (cld(min(r, 65536 ÷ threads ÷ 8 * 8), 8) * 8 * threads)
    caps = filter(r -> blocks(r) > max(blocks(255), own === nothing ? 0 : blocks(own)), MAXREGS_TUNE)
    # (of limits that allow as many blocks, the largest)
    caps = [maximum(filter(r -> blocks(r) == b, caps)) for b in unique(blocks.(caps))]
    return unique([own_str; string.(caps)])
end

# With GK_PHASE3_PIPELINED=1 (default 0), a candidate with a single-stage kernel is also timed as
# the register-staged pipelined kernel at the same tiles and options (kind "pipelined" in
# phase3_variants), which overlaps a block's loads with its computation: the sweep could not try
# that with split-K before the pipelined kernels had it (#290). On the RTX 6000 Ada (16 December
# 2026), phase 3 on the 3 best configurations of an earlier sweep then chose the pipelined kernel
# for TC14 (5.1% faster) and TC30 (3.6%), and kept the configurations of TC12, 13, 19 and 46.
# Partial K tiles become partial edge tiles where K is a multiple of BLOCK_K: their masks cost a
# SEL per loaded element and, in TC14's pipelined kernel, 102-120 registers instead of 78.
const PHASE3_PIPELINED = get(ENV, "GK_PHASE3_PIPELINED", "0") == "1"
phase3_kinds(config) =
    PHASE3_PIPELINED && startswith(String(config.kernel_str), "singlestage") ? ("", "pipelined") : ("",)
function pipelined_config(problem, config)
    c = as_namedtuple(config)
    K = prod(problem.extents[m] for m in intersect(problem.modes[2], problem.modes[3]); init = 1)
    edge = hasproperty(c, :EDGE) ? c.EDGE : "pad"
    edge == "partialk" && K % c.BLOCK_K == 0 && (edge = "partial")
    return merge(c, (; kernel_str = replace(String(c.kernel_str), "singlestage" => "pipelined"), EDGE = edge))
end

# ALGO_TTGT on Hopper (21 December 2026; GemmKernels.Hopper, Configs.HopperTTGT): on a GPU where
# GemmKernels.Hopper.available(), phase 3 also times the contraction by TTGT, the operands
# permuted for the Hopper GEMM kernel (wgmma, TMA), which writes D in place, with each of
# GK_TTGT_CONFIGS (tile and stages, see hopper_ttgt_kernel; default the three fastest of the
# prototype), next to the sweep's candidates; each checked once against cuTENSOR's result first.
# On the H100 NVL (p180), the default 128 x 256 with 3 stages ran TCCG TC20-30 at 90-104% of
# cuTENSOR's own choice, which is TTGT with cuBLAS's kernels there, and 3-4 times as fast as
# the sweep's GETT kernels. GK_TTGT: auto (the default; on such GPUs), on, or off. Contractions
# ALGO_TTGT cannot do (not FP16, β ≠ 0, element-wise operations) are left to the sweep's.
const TTGT_MODE = let v = get(ENV, "GK_TTGT", "auto")
    v in ("auto", "on", "off") || error("GK_TTGT must be auto, on or off, not $v")
    v
end
const TTGT_CONFIGS = [let f = split(strip(c), ':')
                          (kernel_str = String(f[1]), BLOCK_M = parse(Int, f[2]), BLOCK_N = parse(Int, f[3]))
                      end for c in split(get(ENV, "GK_TTGT_CONFIGS",
                          "hopper_ttgt_keep_s3:128:256,hopper_ttgt_keep_s4:128:192,hopper_ttgt_keep_s5_epiwg:128:128," *
                          "hopper_ttgt_auto_s3:128:256,hopper_ttgt_auto_s4:128:192"), ',')]
ttgt_enabled() = TTGT_MODE == "on" || (TTGT_MODE == "auto" && GemmKernels.Hopper.available())
# Split-K for contractions whose output has fewer tiles than the GPU has SMs (TCCG TC13, 14, 19 and
# the like; on the H100 NVL, p186: 128 x 128 tiles with 5 stages and an epilogue warpgroup in 8
# parts ran a 320 x 320 x 92352 GEMM at 87% of cuBLAS, against 15% without): each of GK_TTGT_SPLITK's
# configurations (default 128 x 192 and 128 x 128, 4 stages, layout :auto) with each number of
# parts of GK_TTGT_SPLITK_PARTS (default 2, 4, 8, 16 and `fill`: as many parts as fit the tiles
# into one wave of the SMs) for which the parts' tiles are at most twice the SMs; none for outputs
# of as many tiles as SMs or more. On the H100 (p206, 22 December 2026), the fastest GEMMs of
# TC13 and TC14 were 128 x 192 tiles in 21 parts (126 blocks; 76 and 68 us against 82 and 71 with
# the best power of 2). GK_TTGT_SPLITK=none: no split-K variants.
const TTGT_SPLITK = let v = strip(get(ENV, "GK_TTGT_SPLITK", "hopper_ttgt_auto_s4:128:192,hopper_ttgt_auto_s4:128:128"))
    v == "none" ? nothing : [let f = split(strip(c), ':')
        (kernel_str = String(f[1]), BLOCK_M = parse(Int, f[2]), BLOCK_N = parse(Int, f[3]))
    end for c in split(v, ',')]
end
const TTGT_SPLITK_PARTS = [strip(x) == "fill" ? 0 : parse(Int, x) for x in split(get(ENV, "GK_TTGT_SPLITK_PARTS", "2,4,8,16,fill"), ',')]
function ttgt_configs(problem)
    configs = [merge(c, (; SPLIT_K = 1)) for c in TTGT_CONFIGS]
    TTGT_SPLITK === nothing && return configs
    modes_d, modes_a, modes_b = problem.modes
    M = prod(problem.extents[m] for m in modes_d if m in modes_a; init = 1)
    N = prod(problem.extents[m] for m in modes_d if m in modes_b; init = 1)
    sms = CUDA.attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    for c in TTGT_SPLITK
        # (the GEMM's rows are D's stride-1 side, M or N: either way the same number of tiles of a
        # square tile, and nearly so of another)
        tiles = min(cld(M, c.BLOCK_M) * cld(N, c.BLOCK_N), cld(N, c.BLOCK_M) * cld(M, c.BLOCK_N))
        tiles < sms || continue
        for k in unique(k == 0 ? sms ÷ tiles : k for k in TTGT_SPLITK_PARTS)
            k > 1 && k * tiles <= 2 * sms || continue
            push!(configs, (kernel_str = "$(c.kernel_str)_k$k", BLOCK_M = c.BLOCK_M, BLOCK_N = c.BLOCK_N, SPLIT_K = k))
        end
    end
    return configs
end
# a TTGT configuration as a row like the sweep's (`template`, one of the problem's candidates):
# its tile, K-tiles of 64, a consumer warpgroup (4 warps) per 64 rows, wgmma's shape
ttgt_row(template, c) = merge(as_namedtuple(template),
    (; kernel_str = c.kernel_str, BLOCK_M = c.BLOCK_M, BLOCK_N = c.BLOCK_N, BLOCK_K = 64,
       WARPS_M = c.BLOCK_M ÷ 16, WARPS_N = 1, OP_M = 64, OP_N = c.BLOCK_N, OP_K = 16, OPERATOR = "wgmma",
       SPLIT_K = get(c, :SPLIT_K, 1), INDEXING = "default", EDGE = "pad", PERMUTE = "none", ALPHA = "accumulators",
       COPIES = "", MAXREGS = "", LOOPS = effective_loops(template), SHARED = effective_shared(template),
       DIRECT = effective_direct(template)))

function phase3_variants(problem, config)
    out = []
    # (a TTGT configuration is timed as it is: see TTGT_MODE)
    is_hopper_ttgt(config.kernel_str) && return out
    params = create_params(config)
    placements = ALPHA_CHOICE && iszero(problem.beta) && (params.SPLIT_K == 1 || ALPHA_SPLITK) ?
                 ("fragments", "accumulators") : (string(ALPHA_PLACEMENT),)
    sliced = Kernel.slice_count(params.kernel) > 1
    for kind in phase3_kinds(config), op in OPERATOR_CHOICE, loops in phase3_loops(config),
        shared in phase3_shared(config), direct in phase3_direct(config), maxregs in phase3_maxregs(config)
        opconfig = with_operator(config, op)
        opconfig === nothing && continue
        kind == "pipelined" && (opconfig = pipelined_config(problem, opconfig))
        opconfig = merge(as_namedtuple(opconfig), (; LOOPS = loops, SHARED = shared, DIRECT = direct, MAXREGS = maxregs))
        for copies in (sliced ? COPIES_CHOICE : [Kernel.SLICE_COPIES[]])
            row = merge(opconfig, (; COPIES = string(copies)))
            push!(out, (; kind, op, loops, shared, direct, maxregs, opconfig, copies, row, placements, sliced))
        end
    end
    return out
end

# Phase 3 compiles its kernels ahead (9 December 2026): benchmark_problem prepares every variant
# of every candidate (operators, copy schemes, placements of α) one after the other in one
# process, so with an empty kernel cache phase 3 was mostly compiling: rebenchmark.jl with 10
# candidates per TC took about 50 minutes on the RTX 4070, nearly all of it compiling. Before
# phase 3, the main process now has GK_PHASE3_COMPILE_WORKERS (default: as many as the sweep's
# compilation workers, at most 8; 0: none) compile all of them in parallel, on fake data and
# without a CUDA context as the sweep's compilation workers do, into each problem's kernel cache
# folder, where benchmark_problem then finds them. Kernels that fail to compile there are simply
# compiled (or rejected) by benchmark_problem, as before.
const PHASE3_COMPILE_WORKERS = parse(Int, get(ENV, "GK_PHASE3_COMPILE_WORKERS", string(min(8, MAX_COMPILE_WORKERS))))

# on a compilation worker: compile one variant (see phase3_variants) into `kernel_cache`
function compile_phase3_variant(problem, row, alpha, kernel_cache)
    try
        set_kernel_cache(kernel_cache)
        status = prepare_problem(problem, true)
        status == "success" || return status
        data = prepared_state[].data
        prepare(problem, data...; create_params(row)..., ALPHA = alpha)
        return "success"
    catch err
        return err isa GemmKernels.ConfigError ? "config_error" : "error: " * first(sprint(showerror, err), 200)
    finally
        GemmKernels.Tensors.OVERRIDE_do_override = false
    end
end

function compile_phase3_ahead(all_configs; kernel_cache_run = nothing)
    PHASE3_COMPILE_WORKERS > 0 || return
    configs = all_configs[all_configs[!, "status"] .== "success", :]
    jobs = Channel{Any}(Inf)
    njobs = 0
    for problem in generate_problems()
        sel = select_configs(configs, problem)
        sel === nothing && continue
        cache = kernel_cache_dir(kernel_cache_run, problem)
        for i in benchmark_candidates(sel), v in phase3_variants(problem, sel[i, :]), alpha in v.placements
            put!(jobs, (problem, v.row, alpha, cache))
            njobs += 1
        end
    end
    close(jobs)
    njobs == 0 && return
    counts = Dict{String, Int}()
    last_report = Ref(time())
    t = @elapsed begin
        workers = addworkers(min(PHASE3_COMPILE_WORKERS, njobs); tag = "phase3-compiler")
        # a worker that has grown beyond its share of the tuner's memory (each keeps what it
        # compiled) is replaced (11 December 2026: with all of phase 3's options, 820 variants
        # each, 8 workers grew to 6.3 GiB each and the watchdog stopped the run on a 64 GB hydor)
        max_rss = 0.75 * (MEMORY_LIMIT - own_memory()) / length(workers)
        recycled = Ref(0)
        try
            @sync for (k, w0) in enumerate(workers)
                @async for (problem, row, alpha, cache) in jobs
                    w = workers[k]
                    pid = worker_ospid(w)
                    if pid !== nothing && proc_rss(pid) > max_rss
                        new = try only(addworkers(1; tag = "phase3-compiler")) catch; nothing end
                        if new !== nothing
                            try rmprocs(w; waitfor = 30) catch end
                            workers[k] = w = new
                            recycled[] += 1
                        end
                    end
                    status = try
                        remotecall_fetch(compile_phase3_variant, w, problem, row, alpha, cache)
                    catch err
                        # a worker that dies (e.g. ptxas crashing) is dropped; benchmark_problem
                        # compiles what is left
                        @warn "Phase 3 compilation worker $w failed: $(first(sprint(showerror, err), 200))"
                        counts["worker lost"] = get(counts, "worker lost", 0) + 1
                        break
                    end
                    key = startswith(status, "error") ? "error" : status
                    counts[key] = get(counts, key, 0) + 1
                    # (progress every 5 minutes: with all of phase 3's options, thousands of
                    # variants, longer than a watchdog waits for output)
                    if time() - last_report[] > 300
                        last_report[] = time()
                        println("Phase 3: compiled $(sum(values(counts))) of $njobs kernel variants ahead"); flush(stdout)
                    end
                end
            end
        finally
            try rmprocs(workers; waitfor = 30) catch end
        end
    end
    println("Phase 3: compiled $njobs kernel variants ahead on $(min(PHASE3_COMPILE_WORKERS, njobs)) workers in $(prettytime(t)): $(counts)",
            recycled[] > 0 ? ", $(recycled[]) workers replaced for memory" : "")
    return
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
    variants = []   # (; kind, config, run, times, clocks)

    # Override baseline in plot.
    TARGET_PERF_FILE = get(ENV, "GK_TARGET_PERFS", "")
    @assert (TARGET_PERF_FILE === "") || isfile(TARGET_PERF_FILE)
    baseline_times = Float64[]
    baseline_clocks = Float64[]     # the SM clock after every run (see sm_clock)
    if TARGET_PERF_FILE !== ""
        println("! Using reference times from old run instead of cuTENSOR times as baseline.")
        best_configs_reference = open(TARGET_PERF_FILE) do io
            deserialize(io)
        end

        best_configs_reference_times = minimum.(best_configs_reference.gemmkernels_times)

        push!(baseline_times, best_configs_reference_times[problem_idx])
    else
        gett_args = prepare_baseline(problem, data...; algo = :gett)
        push!(variants, (; kind = :gett, config = nothing, times = baseline_times, clocks = baseline_clocks,
                           run = () -> execute_baseline(problem, data...; gett_args...),
                           init = () -> initialize_data(problem, data...)))
    end
    baseline_own_times = Float64[]
    baseline_own_clocks = Float64[]
    try
        own_args = prepare_baseline(problem, data...; algo = :default)
        execute_baseline(problem, data...; own_args...)
        push!(variants, (; kind = :own, config = nothing, times = baseline_own_times, clocks = baseline_own_clocks,
                           run = () -> execute_baseline(problem, data...; own_args...),
                           init = () -> initialize_data(problem, data...)))
    catch err
        @error "cuTENSOR with its own choice of algorithm failed on $problem: $(sprint(showerror, err))"
        append!(baseline_own_times, fill(Inf, BENCHMARK_SAMPLES))
        append!(baseline_own_clocks, fill(NaN, BENCHMARK_SAMPLES))
    end
    for config in eachrow(select_configs(candidate_configs, problem))
        schemes_timed = Dict{String, Set{Symbol}}()
        for (; kind, op, loops, shared, direct, maxregs, opconfig, copies, row, placements, sliced) in phase3_variants(problem, config)
            schemes_timed_op = get!(Set{Symbol}, schemes_timed, "$kind/$op/$loops/$shared/$direct/$maxregs")
            params = create_params(row)
            for alpha in placements
                args = try
                    prepare(problem, data...; params..., ALPHA = alpha)
                catch err
                    # an operator other than the tuned one, or the pipelined kernel, may not fit
                    # (e.g. shared memory, or a K tile too short for two stages)
                    ((op != "wmma" || !isempty(kind)) && err isa GemmKernels.ConfigError) || rethrow()
                    break
                end
                if sliced
                    # the scheme the kernel uses (Kernel.slice_scheme falls back to :block where
                    # a scheme doesn't fit the configuration): time each once
                    conf = args.plan.algorithmPlan.gemmConf
                    used = typeof(Kernel.slice_scheme(conf, Val(Kernel.slice_count(params.kernel)), Val(copies))).parameters[1]
                    alpha == first(placements) && (used in schemes_timed_op ? break : push!(schemes_timed_op, used))
                end
                push!(variants, (; kind = :ours, config = opconfig, alpha, copies = string(copies), times = Float64[], clocks = Float64[],
                                   run = () -> execute(problem, data...; args...), plan = args.plan,
                                   init = () -> initialize_data(problem, data...; params...),
                                   # the same variant without a register limit (see phase3_maxregs)
                                   maxregs = isempty(maxregs) ? nothing : parse(Int, maxregs),
                                   twin = (objectid(config), op, loops, shared, direct, string(copies), alpha)))
            end
        end
    end

    # ALGO_TTGT on Hopper (see TTGT_MODE): each configuration checked once against cuTENSOR's
    # result (on the unpadded tensors both work on)
    cands = select_configs(candidate_configs, problem)
    # (a TTGT configuration uses only its own fields of the row; a problem for which the sweep
    # measured no candidate, e.g. TC12 in a 3-minute sweep on the H100 (p181), takes another
    # problem's row as its template, with this problem's name and extents)
    template = cands !== nothing && nrow(cands) > 0 ? first(eachrow(cands)) :
               nrow(candidate_configs) > 0 ?
                   merge(as_namedtuple(first(eachrow(candidate_configs))), (; name = problem.name, extents = problem.extents)) :
                   nothing
    if ttgt_enabled() && template !== nothing
        reference = nothing
        # (cuTENSOR with its own choice, else with GETT: the variants measured above)
        refv = something(findfirst(v -> v.kind == :own, variants), findfirst(v -> v.kind == :gett, variants), 0)
        for c in ttgt_configs(problem)
            row = ttgt_row(template, c)
            params = create_params(row)
            args = try
                prepare(problem, data...; params...)
            catch err
                err isa ArgumentError || err isa GemmKernels.ConfigError || rethrow()
                println("Phase 3: $(problem.name): no TTGT ($(c.kernel_str)): ", first(sprint(showerror, err), 200))
                break   # (the contraction, not the configuration)
            end
            if reference === nothing && refv > 0
                initialize_data(problem, data...)
                variants[refv].run()
                reference = Float32.(Array(Configs.padded_view(data[4], Tuple(problem.extents[problem.modes[1]]))))
            end
            if reference !== nothing
                initialize_data(problem, data...)
                out = Float32.(Array(execute(problem, data...; args...)))
                err = maximum(abs.(out .- reference)) / max(maximum(abs.(reference)), eps(Float32))
                if !(err < 1f-2)
                    println("Phase 3: $(problem.name): TTGT $(c.kernel_str) $(c.BLOCK_M)x$(c.BLOCK_N) WRONG (relative error $err): not timed")
                    continue
                end
            end
            push!(variants, (; kind = :ours, config = row, alpha = "accumulators", copies = "", times = Float64[], clocks = Float64[],
                               run = () -> execute(problem, data...; args...), plan = args.plan,
                               init = () -> initialize_data(problem, data...),
                               maxregs = nothing, twin = (:ttgt, c.kernel_str, c.BLOCK_M, c.BLOCK_N)))
        end
    end

    # warm-up: compile everything before the profiled runs. One of our variants that turns out not
    # to fit only now (a register limit can make ptxas spill more to local memory than
    # GemmKernels.LOCAL_MEMORY_LIMIT) is left out; it does not stop the run
    filter!(variants) do v
        try
            v.run()
            synchronize()
            note_clock(sm_clock())
            return true
        catch err
            v.kind == :ours && err isa GemmKernels.ConfigError || rethrow()
            println("Phase 3: $(problem.name): a variant left out (register limit $(something(v.maxregs, "none"))): ", first(sprint(showerror, err), 200))
            return false
        end
    end
    synchronize()

    # a variant with a register limit whose kernel uses as many registers as without it is the same
    # kernel (GK_MAXREGS_TUNE, see phase3_maxregs): not timed. It can also use more: ptxas's own
    # choice for a TC2 kernel on the A100 was 94, and with at most 128 it took 128 and was 12% faster
    if !isempty(MAXREGS_TUNE)
        kernel_registers = v -> try CUDA.registers(v.plan.matmulPlan.linked) catch; nothing end
        unlimited = Dict(v.twin => kernel_registers(v) for v in variants if v.kind == :ours && v.maxregs === nothing)
        filter!(variants) do v
            v.kind == :ours && v.maxregs !== nothing || return true
            r = get(unlimited, v.twin, nothing)
            r === nothing || kernel_registers(v) != r
        end
    end

    # GK_PHASE3_DROP (11 December 2026; default 2, 0 for none): after the first round, our
    # variants that took more than that many times as long as the fastest of ours are not timed
    # again (they are logged, with their one time). With all of phase 3's options, some register
    # limits made kernels 30 times slower (RTX 2080 Ti), and the pauses after them half an hour.
    dropped = []
    flush_l2()   # (compiles its kernel before the first CUDA.@profile below)
    PHASE3_WRITEBACK > 0 && l2_read_pass()   # (likewise, for GK_PHASE3_WRITEBACK)
    for r in 1:BENCHMARK_SAMPLES
        for j in 0:length(variants)-1
            v = variants[mod1(r + j, length(variants))]
            # pause, longer after long runs, and wait out any throttling
            pause = benchmark_pause(v.times)
            pause > 0 && sleep(pause)
            t, c = at_normal_clock(; who = objectid(v), again = () -> sleep(0.05)) do
                fill_phase3_data(v)
                wait_if_throttling()
                flush_l2()
                prof = CUDA.@profile concurrent=false v.run()
                device_time(prof), sm_clock()
            end
            push!(v.times, t)
            push!(v.clocks, c)
            next!(p)
        end
        if r == 1 && PHASE3_DROP > 0 && BENCHMARK_SAMPLES > 1
            fastest = minimum((first(v.times) for v in variants if v.kind == :ours); init = Inf)
            slow = [v.kind == :ours && first(v.times) > PHASE3_DROP * fastest for v in variants]
            append!(dropped, variants[slow])
            keepat!(variants, .!slow)
            # (the progress bar counts their runs as done)
            for _ in 1:(count(slow) * (BENCHMARK_SAMPLES - 1))
                next!(p)
            end
        end
    end
    isempty(dropped) || println("Phase 3: $(length(dropped)) variants more than $(PHASE3_DROP) times as slow as the fastest timed once")

    # GK_PHASE3_CONFIRM=N (11 December 2026; default 0, none): the fastest of our variants, the
    # fastest without any of the options (SHARED default, DIRECT off, no register limit) and,
    # with GK_PHASE3_CONFIRM_PROFILE=auto or a file, the fastest a machine profile allows, timed
    # again, N rounds interleaved: what the options gain without picking the fastest of many
    # noisy times (each a minimum of a few). Into GK_PHASE3_CONFIRM_LOG (a CSV), one row each.
    if PHASE3_CONFIRM > 0
        ours = [v for v in variants if v.kind == :ours && !isempty(v.times)]
        fastest_of = vs -> isempty(vs) ? nothing : vs[argmin([minimum(v.times) for v in vs])]
        is_plain = v -> effective_shared(v.config) == "default" && effective_direct(v.config) == "off" &&
                      maxregs_of(v.config) === nothing
        picks = Any[("all", fastest_of(ours)), ("plain", fastest_of(filter(is_plain, ours)))]
        isempty(PHASE3_CONFIRM_PROFILE) ||
            push!(picks, ("profile", fastest_of(filter(v -> profile_allows(PHASE3_CONFIRM_PROFILE, v.config), ours))))
        distinct = []
        for (_, v) in picks
            v === nothing || any(x -> x === v, distinct) || push!(distinct, v)
        end
        fresh = [Float64[] for _ in distinct]
        for r in 1:PHASE3_CONFIRM, j in 0:length(distinct)-1
            k = mod1(r + j, length(distinct))
            pause = benchmark_pause(fresh[k])
            pause > 0 && sleep(pause)
            t, _ = at_normal_clock(; who = objectid(distinct[k]), again = () -> sleep(0.05)) do
                fill_phase3_data(distinct[k])
                wait_if_throttling()
                flush_l2()
                prof = CUDA.@profile concurrent=false distinct[k].run()
                device_time(prof), sm_clock()
            end
            push!(fresh[k], t)
        end
        if !isempty(PHASE3_CONFIRM_LOG)
            open(PHASE3_CONFIRM_LOG, "a") do io
                filesize(PHASE3_CONFIRM_LOG) == 0 &&
                    println(io, "problem_idx,name,pick,variant,kernel,BLOCK_M,BLOCK_N,BLOCK_K,WARPS_M,WARPS_N,SHARED,DIRECT,MAXREGS,ALPHA,COPIES,",
                                "phase3_min_us,confirm_min_us,confirm_median_us,samples")
                for (pick, v) in picks
                    v === nothing && continue
                    k = findfirst(x -> x === v, distinct)
                    c = v.config
                    us = t -> round(1e6 * t; digits = 2)
                    println(io, join((problem_idx, problem.name, pick, k, c.kernel_str, c.BLOCK_M, c.BLOCK_N, c.BLOCK_K,
                                      c.WARPS_M, c.WARPS_N, effective_shared(c), effective_direct(c),
                                      something(maxregs_of(c), ""), v.alpha, v.copies, us(minimum(v.times)),
                                      us(minimum(fresh[k])), us(median(fresh[k])), length(fresh[k])), ","))
                end
            end
        end
    end

    # GK_PHASE3_LOG=<file.csv>: every variant phase 3 timed, with its best time (10 December
    # 2026: with GK_TILE_LOOPS=tunable, both forms of the tile loops of every candidate)
    if !isempty(PHASE3_LOG)
        open(PHASE3_LOG, "a") do io
            filesize(PHASE3_LOG) == 0 &&
                println(io, "problem_idx,name,kind,kernel,BLOCK_M,BLOCK_N,BLOCK_K,WARPS_M,WARPS_N,SPLIT_K,OPERATOR,LOOPS,SHARED,DIRECT,MAXREGS,ALPHA,COPIES,min_us")
            for v in [variants; dropped]
                t = round(1e6 * minimum(v.times; init = Inf); digits = 2)
                if v.kind == :ours
                    c = v.config
                    println(io, join((problem_idx, problem.name, "ours", c.kernel_str, c.BLOCK_M, c.BLOCK_N, c.BLOCK_K, c.WARPS_M, c.WARPS_N,
                                      get(c, :SPLIT_K, 1), operator_of(c), c.LOOPS, get(c, :SHARED, ""), get(c, :DIRECT, ""),
                                      get(c, :MAXREGS, ""), v.alpha, v.copies, t), ","))
                else
                    println(io, join((problem_idx, problem.name, "cutensor-$(v.kind)", fill("", 14)..., t), ","))
                end
            end
        end
    end

    # the best of our candidates
    best_config = nothing
    for v in variants
        v.kind == :ours || continue
        config, times, clocks = v.config, v.times, v.clocks
        if best_config === nothing || minimum(times) < minimum(best_config.gemmkernels_times)
            padded_extents = Configs.pad_extents(problem.extents, problem.modes, (M = config.BLOCK_M, N = config.BLOCK_N, K = config.BLOCK_K))

            unpadded_MNK = get_MNK(problem.extents, problem.modes)
            padded_MNK = get_MNK(padded_extents, problem.modes)

            best_config = (; gemmkernels_times = times,
                             gemmkernels_clocks = clocks,
                             padded_extents = collect(padded_extents),
                             unpadded_MNK = unpadded_MNK,
                             padded_MNK = padded_MNK,
                             as_namedtuple(config)...,
                             ALPHA = v.alpha,
                             COPIES = v.copies,
                             OPERATOR = operator_of(config),
                             LOOPS = effective_loops(config),
                             SHARED = effective_shared(config),
                             DIRECT = effective_direct(config),
                             MAXREGS = (r = maxregs_of(config); r === nothing ? "" : string(r)))
        end
    end

    # GK_PHASE3_WRITEBACK (see there)
    if PHASE3_WRITEBACK > 0
        ours = [v for v in variants if v.kind == :ours && !isempty(v.times)]
        picks = Any[]
        isempty(ours) || push!(picks, ("ours", ours[argmin([minimum(v.times) for v in ours])]))
        for v in variants
            v.kind in (:gett, :own) && push!(picks, ("cutensor-$(v.kind)", v))
        end
        clean_l2 = () -> (l2_read_pass(); synchronize())
        alone = Float64[]
        clean_times = [Float64[] for _ in picks]
        wb_times = [Float64[] for _ in picks]
        for r in 1:PHASE3_WRITEBACK
            clean_l2()
            push!(alone, device_time(CUDA.@profile concurrent=false l2_read_pass()))
            for j in 0:length(picks)-1
                k = mod1(r + j, length(picks))
                v = picks[k][2]
                push!(clean_times[k], first(at_normal_clock(; who = objectid(v), again = () -> sleep(0.05)) do
                    fill_phase3_data(v); wait_if_throttling(); clean_l2()
                    device_time(CUDA.@profile concurrent=false v.run()), sm_clock()
                end))
                push!(wb_times[k], first(at_normal_clock(; who = (objectid(v), "wb"), again = () -> sleep(0.05)) do
                    fill_phase3_data(v); wait_if_throttling(); clean_l2()
                    device_time(CUDA.@profile concurrent=false begin
                        v.run()
                        l2_read_pass()
                    end), sm_clock()
                end))
            end
        end
        read_pass = median(alone)
        us = t -> round(1e6 * t; digits = 2)
        if !isempty(PHASE3_WRITEBACK_LOG)
            open(PHASE3_WRITEBACK_LOG, "a") do io
                filesize(PHASE3_WRITEBACK_LOG) == 0 &&
                    println(io, "problem_idx,name,kind,clean_min_us,clean_median_us,writeback_min_us,writeback_median_us,read_pass_us,samples")
                for (k, (kind, _)) in enumerate(picks)
                    wb = wb_times[k] .- read_pass
                    println(io, join((problem_idx, problem.name, kind, us(minimum(clean_times[k])), us(median(clean_times[k])),
                                      us(minimum(wb)), us(median(wb)), us(read_pass), length(wb)), ","))
                end
            end
        end
        println("Phase 3: $(problem.name): with the output's write-back (GK_PHASE3_WRITEBACK, median): ",
                join(["$kind $(us(median(clean_times[k]))) -> $(us(median(wb_times[k] .- read_pass))) us" for (k, (kind, _)) in enumerate(picks)], ", "))
    end

    CLOCK_TOLERANCE > 0 && println("Phase 3: $(problem.name): normal SM clock $(normal_clock()) MHz; so far $(CLOCK_REPEATS[]) runs repeated for another clock, $(CLOCK_GIVEN_UP[]) without getting it")
    return baseline_times, baseline_own_times, best_config, baseline_clocks, baseline_own_clocks
end

function benchmark_configs(all_configs; kernel_cache_run=nothing)
    # we only care about successful configurations
    all_configs = all_configs[all_configs[!, "status"] .== "success", :]
    select!(all_configs, Not(:status))

    problems = generate_problems()

    # gather the best configurations for each problem
    candidate_configs = similar(all_configs, 0)
    for problem in problems
        configs = select_configs(all_configs, problem)
        configs ===  nothing && continue
        append!(candidate_configs, configs[benchmark_candidates(configs), :])
    end

    # get rid of the old time measurements (and the clocks they ran at)
    old = intersect(["time", "sm_clock"], names(all_configs))
    select!(all_configs, Not(old))
    select!(candidate_configs, Not(old))

    # benchmark
    nbenchmarks = size(candidate_configs, 1) + 2 * size(problems, 1)
    p = Progress(nbenchmarks * BENCHMARK_SAMPLES; desc="Benchmarking:", showspeed=true, output=PROGRESS_OUTPUT)
    best_configs = similar(all_configs, 0)

    best_configs.gemmkernels_times = Vector{Float64}[]
    best_configs.gemmkernels_clocks = Vector{Float64}[]   # SM clock after every run (see sm_clock)
    best_configs.baseline_times = Vector{Float64}[]       # cuTENSOR, GETT forced
    best_configs.baseline_own_times = Vector{Float64}[]   # cuTENSOR, its own choice of algorithm
    best_configs.baseline_clocks = Vector{Float64}[]
    best_configs.baseline_own_clocks = Vector{Float64}[]
    best_configs.padded_extents = Vector{Int}[]
    hasproperty(best_configs, :ALPHA) || (best_configs.ALPHA = String[])
    hasproperty(best_configs, :COPIES) || (best_configs.COPIES = String[])
    hasproperty(best_configs, :OPERATOR) || (best_configs.OPERATOR = String[])
    hasproperty(best_configs, :LOOPS) || (best_configs.LOOPS = String[])
    hasproperty(best_configs, :SHARED) || (best_configs.SHARED = String[])
    hasproperty(best_configs, :DIRECT) || (best_configs.DIRECT = String[])
    hasproperty(best_configs, :MAXREGS) || (best_configs.MAXREGS = String[])
    best_configs.padded_MNK = Vector{Int}[]
    best_configs.unpadded_MNK = Vector{Int}[]

    for (problem_idx, problem) in enumerate(problems)
        select_configs(candidate_configs, problem) === nothing && continue
        # where phase 2 kept the compiled kernels of these candidates (see KERNEL_CACHE_CLEANUP)
        set_kernel_cache(kernel_cache_dir(kernel_cache_run, problem))

        data = allocate_data(problem)
        # the permutation kernel's fastest variant per operand, as the measurement worker
        # chose it in phase 2 (this process has not chosen; see choose_permutations!)
        choose_permutations!(problem, data)

        baseline_times, baseline_own_times, best_config, baseline_clocks, baseline_own_clocks =
            benchmark_problem(problem, problem_idx, data, candidate_configs, p)

        if best_config !== nothing
            best_config = (; baseline_times, baseline_own_times, baseline_clocks, baseline_own_clocks,
                             best_config...)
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
    println("The workers' JULIA_LLVM_ARGS: ", repr(worker_llvm_args()), " (GK_UNROLL_THRESHOLD)")
    FLUSH_L2 && println("GK_FLUSH_L2=$(FLUSH_L2_MODE): the L2 is flushed before every timed execution",
                        FLUSH_L2_MODE == "clean" ? ", read-only (left with no modified lines)" : ", written (left full of modified lines)")
    isempty(CUTENSOR_FASTEST_FILE) ||
        println("GK_CUTENSOR_FASTEST=$(CUTENSOR_FASTEST_FILE): cuTENSOR's fastest plans for $(length(CUTENSOR_FASTEST)) problems, shown in the progress (not timed here)")
    PHASE3_WRITEBACK > 0 && println("GK_PHASE3_WRITEBACK=$(PHASE3_WRITEBACK): phase 3 also times its best, cuTENSOR's GETT and its own choice with their output's write-back, into $(PHASE3_WRITEBACK_LOG)")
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
    cpu_memory_available = min(memory_available(), MEMORY_LIMIT - own_memory())
    println("Memory: $(Base.format_bytes(memory_available())) available of $(Base.format_bytes(Sys.total_memory())); " *
            "the tuner's processes use at most $(Base.format_bytes(MEMORY_LIMIT)) (GK_MEMORY_LIMIT), and leave " *
            "$(Base.format_bytes(MEMORY_RESERVE)) to others (GK_MEMORY_RESERVE)")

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
    # (leftovers of runs that crashed or were killed, see remove_leftover_runs)
    let freed = remove_leftover_runs(get_scratch!(GemmKernels, "reference_results")) +
                (KERNEL_CACHE_CLEANUP ? remove_leftover_runs(get_scratch!(GemmKernels, "matmul_cache")) : 0)
        freed > 0 && println("Deleted $(Base.format_bytes(freed)) of reference results and kernel caches left by earlier runs")
    end
    # this run's reference results, deleted when the run ends
    reference_result_dir = joinpath(get_scratch!(GemmKernels, "reference_results"), run_folder_name())
    mkpath(reference_result_dir)
    atexit(() -> rm(reference_result_dir; recursive=true, force=true))
    reference_results = Dict()
    # this run's kernel cache (see KERNEL_CACHE_CLEANUP), deleted when the run ends
    kernel_cache_run = KERNEL_CACHE_CLEANUP ?
        joinpath(get_scratch!(GemmKernels, "matmul_cache"), run_folder_name()) : nothing
    kernel_cache_run === nothing || atexit(() -> rm(kernel_cache_run; recursive=true, force=true))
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
                    flush_l2()
                    wait_if_throttling()

                    # measure, with a pause before every run so that the GPU stays cool, as in
                    # phase 3 and during the sweep
                    measurements = []
                    clocks = Float64[]     # the SM clock after every measurement (see sm_clock)
                    while need_more_measurements(measurements)
                        pause = benchmark_pause(measurements)
                        pause > 0 && sleep(pause)
                        cur_time, c = at_normal_clock(; who = (problem.name, algo), again = () -> sleep(0.05)) do
                            wait_if_throttling()
                            flush_l2()
                            prof = CUDA.@profile concurrent=false execute_baseline(problem, data...; args...)
                            device_time(prof), sm_clock()
                        end
                        push!(measurements, cur_time)
                        push!(clocks, c)
                    end

                    prof = CUDA.@profile concurrent=false execute_baseline(problem, data...; args...)
                    measurements, unique(prof.device.name), clocks
                end
                gett_times, gett_kernels, gett_clocks = measure_baseline(:gett)
                own_times, own_kernels, own_clocks = try
                    measure_baseline(:default)
                catch err
                    @error "cuTENSOR with its own choice of algorithm failed on $problem: $(sprint(showerror, err))"
                    [Inf], String[], [NaN]
                end

                # free this problem's tensors, and cuTENSOR's plans and workspaces (unreachable
                # now that measure_baseline has returned), before the next problem
                for arr in data
                    CUDA.unsafe_free!(arr)
                end
                GC.gc(true)
                CUDA.reclaim()

                minimum(gett_times), minimum(own_times),
                Dict("times" => gett_times, "kernels" => gett_kernels, "clocks" => gett_clocks,
                     "own_times" => own_times, "own_kernels" => own_kernels, "own_clocks" => own_clocks)
            end
            @assert isfile(path)
            reference_results[problem] = path
            bd = baseline_data["$problem"]
            @info "cuTENSOR on $problem: $(prettytime(baseline_performances[problem])) with GETT forced " *
                  "(at $(clock_of_best(bd["times"], bd["clocks"])) MHz), " *
                  "$(prettytime(baseline_own_performances[problem])) with its own choice " *
                  "(at $(clock_of_best(bd["own_times"], bd["own_clocks"])) MHz; " *
                  "$(join(bd["own_kernels"], ", ")))"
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
    ## A sweep either restarts or resumes (GK_SWEEP), when there are results already:
    ##  - restart: from scratch, as if nothing had been swept: the earlier results (and the
    ##    tc-times CSV and best-configs.bin that came from them) are moved aside, never deleted,
    ##    and every problem gets its whole time limit;
    ##  - resume: on the results already there. The time a problem already had (its latest
    ##    found_after) counts against the time limit given now: with the same limit, an
    ##    interrupted sweep continues (finished problems are skipped); with a larger one, every
    ##    problem gets the difference on top. GK_RESUME_FROM=<configs.arrow> first copies an
    ##    earlier sweep's results into the new file (GK_CONFIGS), which must not exist yet: an
    ##    extended sweep next to the original.
    ## Without results there is nothing to resume, and a sweep simply starts. With results but
    ## without GK_SWEEP, the tuner stops (before 5 December 2026, it resumed, and every problem
    ## got its whole time limit again). GK_PLOT_ONLY=1 resumes.
    ## Results of earlier runs can be stale when GemmKernels changes: e.g. a configuration that
    ## failed because of a since-fixed bug would never be tried again. The code version (the
    ## module build id changes whenever GemmKernels or a dependency is recompiled) is
    ## remembered, and resuming on results of another version needs GK_KEEP_CONFIGS=1 too.
    code_version = string(Base.module_build_id(GemmKernels))
    version_path = "$(config_path).version"
    tc_times_path = replace(config_path, r"\.arrow$" => "") * "-tc-times.csv"
    sweep_mode = lowercase(strip(get(ENV, "GK_SWEEP", "")))
    get(ENV, "GK_PLOT_ONLY", "0") == "1" && isempty(sweep_mode) && (sweep_mode = "resume")
    sweep_mode in ("", "restart", "resume") || error("GK_SWEEP must be restart or resume, not $sweep_mode")
    resume_from = strip(get(ENV, "GK_RESUME_FROM", ""))
    if !isempty(resume_from)
        sweep_mode == "resume" || error("GK_RESUME_FROM needs GK_SWEEP=resume")
        isfile(resume_from) || error("GK_RESUME_FROM: $resume_from not found")
        isfile(config_path) && error("GK_RESUME_FROM copies $resume_from into $config_path, which exists already: " *
                                     "choose another GK_CONFIGS")
        stored = isfile("$(resume_from).version") ? readchomp("$(resume_from).version") : "unknown"
        stored == code_version || get(ENV, "GK_KEEP_CONFIGS", "0") == "1" ||
            error("$resume_from was produced by another version of GemmKernels ($stored, now $code_version): " *
                  "set GK_KEEP_CONFIGS=1 to resume on it anyway")
        cp(resume_from, config_path)
        isfile("$(resume_from).version") ? cp("$(resume_from).version", version_path; force = true) :
                                           rm(version_path; force = true)
        println("Resuming on a copy of $resume_from")
    end
    if isfile(config_path)
        if sweep_mode == "restart"
            stamp = Dates.format(now(), "yyyymmddHHMMSS")
            for f in (config_path, version_path, tc_times_path, joinpath(@__DIR__, "best-configs.bin"))
                isfile(f) || continue
                mv(f, "$f.before-restart-$stamp")
                println("Restarting from scratch: moved $f to $f.before-restart-$stamp")
            end
        elseif sweep_mode == "resume"
            stored = isfile(version_path) ? readchomp(version_path) : "unknown"
            stored == code_version || get(ENV, "GK_KEEP_CONFIGS", "0") == "1" ||
                error("$config_path was produced by another version of GemmKernels ($stored, now $code_version): " *
                      "set GK_KEEP_CONFIGS=1 to resume on it anyway, or GK_SWEEP=restart")
            println("Resuming on $config_path: every problem gets what is left of its time limit")
        else
            error("$config_path holds the results of an earlier sweep: set GK_SWEEP=restart to start from scratch " *
                  "(it is moved aside), or GK_SWEEP=resume to build on it (each problem gets what is left of its time limit)")
        end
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
            # configurations from before the PERMUTE dimension: add it, after EDGE
            if !("PERMUTE" in names(all_configs)) && "EDGE" in names(all_configs)
                insertcols!(all_configs, findfirst(==("EDGE"), names(all_configs)) + 1,
                            :PERMUTE => fill("none", nrow(all_configs)))
            end

            @info "Loaded $(size(all_configs, 1)) configurations in $(prettytime(read_time))."
        catch err
            @error "Error while loading configurations from disk: $(sprint(Base.showerror, err)))"
            mv(config_path, "$(config_path).broken-$(Dates.format(now(), "yyyymmddHHMM"))")
        end

        # configurations from before tune.jl recorded the SM clock (see sm_clock): unknown
        "sm_clock" in names(all_configs) || (all_configs.sm_clock = fill(NaN, nrow(all_configs)))
        # configurations from before tune.jl recorded where they came from (see source): unknown
        "source" in names(all_configs) || (all_configs.source = fill("unknown", nrow(all_configs)))

        # Reorder the status, time, found_after, sm_clock and source columns.
        select!(all_configs, Not(["found_after", "status", "time", "sm_clock", "source"]),
                "status", "time", "found_after", "sm_clock", "source")

        # Convert found_after data.
        all_configs[!, :found_after] = Float64.(all_configs[!, :found_after])
        all_configs[!, :sm_clock] = Float64.(all_configs[!, :sm_clock])
    else
        all_configs.status = String[]
        all_configs.time = Float64[]
        all_configs.found_after = Float64[]
        # the SM clock (MHz) right after the configuration's fastest measurement (see sm_clock)
        all_configs.sm_clock = Float64[]
        # where the configuration came from (since 6 December 2026): model (the model's order),
        # random, refine (refinement around a new best), warm (GK_WARM_START) or seed
        # (GK_SEED_CONFIGS); unknown for older results
        all_configs.source = String[]
    end
    # Where a row of the results comes from, for the log of invalid entries: loaded from disk
    # (loaded_rows, set once the loaded table is cleaned up), added by an earlier problem of this
    # run, or by the current problem (from problem_first_row on; warm start rows come first)
    loaded_rows = Ref(0)
    problem_first_row = Ref(typemax(Int))
    row_origin(i) = i <= loaded_rows[] ? "loaded from disk" :
                    i < problem_first_row[] ? "added by an earlier problem of this run" :
                    "added by this problem, its row $(i - problem_first_row[] + 1)"
    # the garbage collector's work so far (to tell whether a collection, and which kind, came
    # between a clean check and one that finds invalid entries)
    function table_context()
        g = Base.gc_num()
        "$(nrow(all_configs) - problem_first_row[] + 1 > 0 ? nrow(all_configs) - problem_first_row[] + 1 : 0) rows added by this problem; " *
        "GC: $(g.pause) collections, $(g.full_sweep) full, $(round(Int, Base.gc_live_bytes() / 2^20)) MiB live"
    end

    # GK_CHECK_TABLE=1 (a diagnostic, off by default): the results table is checked for invalid
    # entries (see invalid_entries) at more moments than the checkpoints, to find when entries
    # turn invalid (on ripper, on 6 December 2026, between the end of the cost model's ranking
    # and the first checkpoint 30 s later): before and after the cost model's ranking, and while
    # rows are added and results come in, at most every GK_CHECK_TABLE_EVERY seconds (default 5)
    # during the first GK_CHECK_TABLE_WINDOW seconds of each problem (default 180). The checks only
    # read the table (the checkpoints repair it) and log to <configs>.invalid.log: a line per
    # check, with the invalid entries the check found that the previous one had not. Their time
    # is not counted on the problem's clock (see check_excluded).
    check_last = Ref(-Inf)
    check_start = Ref(-Inf)
    check_known = Set{Tuple{String, Int, UInt}}()
    function check_table(where; force = false)
        CHECK_TABLE || return 0.0
        t = time()
        force || (t - check_start[] <= CHECK_TABLE_WINDOW && t - check_last[] >= CHECK_TABLE_EVERY) || return 0.0
        bad = invalid_entries(all_configs)
        d = time() - t
        check_last[] = time()
        new = filter(b -> !((b[1], b[2], b[3]) in check_known), bad)
        open("$(config_path).invalid.log", "a") do io
            println(io, "$(Dates.now()) check $where: $(length(bad)) invalid entries ($(length(new)) new) in " *
                        "$(nrow(all_configs)) rows, in $(round(d; digits = 2)) s ($(table_context()))")
            for (name, i, ptr, why) in new
                println(io, "   row $i ($(row_origin(i))), column $name: $why ($(repr(ptr)))")
                push!(check_known, (name, i, ptr))
            end
        end
        return time() - t
    end

    function checkpoint()
        temp_path = "$(config_path).$(getpid())"
        # write a copy: Arrow.write yields to other tasks, and the sweep's tasks add rows and
        # change statuses meanwhile, which left the column lengths in the file's metadata out
        # of step with the data written (unreadable string and list columns)
        # The copy in one go, in this task: the job submitter and the result processing (tasks of
        # this thread) change the table, and must not run during the copy. DataFrames' copy, for
        # 100,000 rows or more and with more than one thread, copies the columns in tasks on other
        # threads and waits for them, letting this thread's other tasks run meanwhile: rows were
        # added during the copy, and the copy got columns of unequal lengths (ripper, 7 December
        # 2026), or, when a column grew (and moved) while another thread copied it, entries
        # pointing to freed memory. Those were the "invalid entries", and the crashes (in the
        # garbage collector and in Arrow.write) and hangs that came with them, on ripper only
        # (larger tables, more rows added per second); never in the table itself (GK_CHECK_TABLE).
        snapshot = DataFrame([copy(c) for c in eachcol(all_configs)], names(all_configs); copycols = false)
        # entries that would crash Arrow.write (see invalid_entries): replaced, in the copy and
        # in the table (the same rows: nothing yields in between), before anything is logged
        bad = invalid_entries(snapshot)
        if !isempty(bad)
            valid_cols = Dict(i => setdiff(names(snapshot), [b[1] for b in bad if b[2] == i]) for (_, i, _, _) in bad)
            for (name, i, _, _) in bad
                T = eltype(snapshot[!, name])
                placeholder = String <: T ? "invalid" : Vector{Int} <: T ? Int[] : Missing <: T ? missing : nothing
                if placeholder !== nothing
                    snapshot[i, name] = placeholder
                    all_configs[i, name] = placeholder
                end
            end
            for i in unique(b[2] for b in bad)
                snapshot[i, :status] = "invalid_entry"
                all_configs[i, :status] = "invalid_entry"
            end
            open("$(config_path).invalid.log", "a") do io
                println(io, "$(Dates.now()) checkpoint: $(length(bad)) invalid entries in $(nrow(snapshot)) rows ($(table_context()))")
                # first what is wrong where, without touching anything else (on ripper, on
                # 6 December 2026, logging the rest of the rows hung twice)
                for (name, i, ptr, why) in bad
                    println(io, "   row $i ($(row_origin(i))), column $name: $why ($(repr(ptr)))")
                end
                flush(io)
                # then the rest of the rows: only the columns the check covers and passed (plain
                # vectors), every value briefly, one at a time
                checked = Set(c for c in names(snapshot) if snapshot[!, c] isa Vector)
                brief(x) = x isa AbstractVector && length(x) > 32 ? "<$(length(x)) elements>" :
                           x isa AbstractString && ncodeunits(x) > 200 ? "<$(ncodeunits(x)) bytes>" : repr(x)
                for i in unique(b[2] for b in bad)
                    print(io, "   row $i:")
                    for c in valid_cols[i]
                        (c == "status" || !(c in checked)) && continue
                        print(io, " $c=", brief(snapshot[i, c]))
                        flush(io)
                    end
                    println(io)
                end
            end
            @error "Checkpoint: $(length(bad)) invalid entries in the results (memory corruption?), in column(s) " *
                   "$(join(unique(first.(bad)), ", ")); replaced, see $(config_path).invalid.log"
        end
        if save_table(snapshot, temp_path)
            mv(temp_path, config_path; force=true)
        else
            rm(temp_path; force = true)
            @error "Checkpoint: the results could not be saved; they stay in memory, and the next checkpoint tries again"
        end
    end

    # Rows with the placeholders of invalid entries are no configurations (see placeholder_row)
    invalid_rows = [placeholder_row(r) for r in eachrow(all_configs)]
    if any(invalid_rows)
        @warn "Deleting $(count(invalid_rows)) rows with the placeholders of invalid entries (see invalid_entries)"
        deleteat!(all_configs, invalid_rows)
    end

    # Give configurations that ran into an unknown error another chance
    # (note that we don't retry them within a run)
    @info "Deleting configurations that ran into an unknown error..."
    deleteat!(all_configs, in.(all_configs.status,
                               Ref([["unknown_error_during_prepare", "unknown_error_during_measure", "pending", "promising"];
                                    RETRY_STATUSSES])))
    loaded_rows[] = nrow(all_configs)

    # Warm start (GK_WARM_START: earlier results files of the same GPU, separated by commas):
    # every problem starts with the best configurations those found for it (the best
    # GK_WARM_START_TOP, default 5, of each file, plus each file's best per operator), measured
    # again, on the problem's clock, before the rest of the search (whose refinement then builds
    # on them). Only configurations within the current search space (its kernels and operator
    # shapes) are taken; rows of older tuners with other columns are left out.
    warm_tables = DataFrame[]
    for path in filter(!isempty, strip.(split(get(ENV, "GK_WARM_START", ""), ',')))
        isfile(path) || error("GK_WARM_START: $path not found")
        t = DataFrame(Arrow.Table(path))
        push!(warm_tables, t)
        println("Warm start: $(nrow(t)) configurations in $path")
    end
    warm_top = parse(Int, get(ENV, "GK_WARM_START_TOP", "5"))
    warm_value(x) = x isa AbstractVector && !(x isa AbstractString) ? collect(x) : x
    warm_time(x) = x isa AbstractVector ? minimum(x; init = Inf) : Float64(x)
    function warm_configs(problem, cols)
        picked = NamedTuple[]
        for t in warm_tables
            all(c -> String(c) in names(t), cols) || continue
            rows = t[(t.name .== problem.name) .& (t.status .== "success"), :]
            nrow(rows) == 0 && continue
            order = sortperm(warm_time.(rows.time))
            chosen = order[1:min(warm_top, end)]
            operators = Set{String}()
            for i in order
                op = (rows.OP_M[i], rows.OP_N[i]) == (16, 8) ? "mma$(rows.OP_K[i])" : "wmma"
                op in operators && continue
                push!(operators, op)
                i in chosen || push!(chosen, i)
            end
            for i in chosen
                (rows.OP_M[i], rows.OP_N[i], rows.OP_K[i]) in OP_SHAPES && rows.kernel_str[i] in KERNEL_STRINGS || continue
                push!(picked, NamedTuple{Tuple(cols)}(Tuple(warm_value(rows[i, c]) for c in cols)))
            end
        end
        return picked
    end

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
    max_shmem = attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)

    # The model-guided search order needs the GPU's properties, which it can only query now.
    if STRATEGY == "model"
        g = model_gpu()
        println("The cost model's GPU: $(g.sms) SMs; per SM and cycle $(g.tensor_macs) multiply-adds, $(g.shared_bytes) bytes " *
                "from shared memory, $(g.global_bytes) from the L2$(MODEL_THROUGHPUTS === nothing ? " (an Ada SM's)" :
                 isempty(get(ENV, "GK_MODEL_THROUGHPUTS", "")) ? " (the factors' file)" : " (GK_MODEL_THROUGHPUTS)"); " *
                "per-kernel factors $(something(ModelOrder.MODEL_FACTORS.file, "of revision 2 (the RTX 6000 Ada's)"))")
    end

    # Ranking by cycles (GK_RANK=cycles): times are normalized to the GPU's maximum SM clock,
    # cuTENSOR's target time included (the fastest of its measurements, each at its own clock;
    # with GK_TARGET_PERFS, whose times come without clocks, as given)
    ref_clock = NaN
    if RANK == "cycles"
        ref_clock = Float64(NVML.max_clock_info(nvml_dev).sm)
        @info "Ranking configurations by cycles: times normalized to the maximum SM clock of $(ref_clock) MHz"
        println("Ranking configurations by cycles: times normalized to the maximum SM clock of $(ref_clock) MHz")
    end
    ranked_targets = Dict()
    # likewise cuTENSOR with its own choice of algorithm (its heuristics): reported next to the
    # target, which stays cuTENSOR with GETT forced (NaN where it was not measured)
    ranked_own_targets = Dict()
    for problem in problems
        bd = get(baseline_data, "$problem", nothing)
        ranked_targets[problem] =
            if RANK == "cycles" && TARGET_PERF_FILE === "" && bd !== nothing && haskey(bd, "clocks")
                minimum(normalize_time.(bd["times"], bd["clocks"], ref_clock))
            else
                baseline_performances[problem]
            end
        ranked_own_targets[problem] =
            if RANK == "cycles" && TARGET_PERF_FILE === "" && bd !== nothing && haskey(bd, "own_clocks")
                minimum(normalize_time.(bd["own_times"], bd["own_clocks"], ref_clock))
            else
                get(baseline_own_performances, problem, NaN)
            end
    end
    # "12.3% of forced GETT, 45.6% of cuTENSOR heuristics, 10.2% of cuTENSOR's fastest plan": a
    # best time against both targets, and against cuTENSOR's fastest plan where GK_CUTENSOR_FASTEST
    # gives it
    percentages(best, gett, own, fastest = NaN) =
        "$(round(100 * gett / best; digits=2))% of forced GETT" *
        (isfinite(own) ? ", $(round(100 * own / best; digits=2))% of cuTENSOR heuristics" : "") *
        (isfinite(fastest) ? ", $(round(100 * fastest / best; digits=2))% of cuTENSOR's fastest plan" : "")
    # a configuration's time as it is ranked
    ranked_time(config) = normalize_time(config.time, config.sm_clock, ref_clock)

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
    # the measurement worker serves all problems, and keeps the code Julia compiled for every
    # configuration it measured (each one has types of its own): it is replaced
    # between problems (not during one: a second process on the GPU could disturb the
    # measurements) once its memory (resident set) grew beyond GK_MEASUREMENT_WORKER_MAX_RSS
    # MiB (default: its heap target plus 1000, at least 5000). Never
    # replaced before (5 December 2026): on hydor, after 30 TCs of p26, it was at 20 GB.
    # the most the measurement worker grew during a problem so far (after limit_heap)
    measurement_growth_seen = Ref(0)
    measurement_worker_max_rss = parse(Int, get(ENV, "GK_MEASUREMENT_WORKER_MAX_RSS",
        string(max(5000, measurement_cpu_mem_target ÷ 2^20 + 1000)))) * 2^20

    # Time accounting: every problem gets the same sweeping time, whether it comes first or not
    # (on the problem's clock since 5 December 2026: see TC_MAX_EXTENSION), and a resumed
    # problem only the rest of it.
    # Its clock starts once its workers are ready and its data is prepared: starting and warming
    # up workers (only needed for the first problem, or to replace workers), allocating the data
    # and loading the reference, and checkpointing do not count. Before, the first problem paid
    # for starting the measurement worker (16.7 s) and for the first measurement's compilation
    # of the tuner's own code (about 25 s), and every problem for starting its compilation
    # workers: with 2 minutes per problem on the RTX 2080 Ti (1 December), the first
    # measurement came 55 s into a problem on median, and TC1 got no result at all. The cost
    # model's ranking of the configurations does count (it is part of the model's search
    # order; compare-orders.jl used to add it). The excluded times are logged, and written per
    # problem to <configs>-tc-times.csv, with the time to the first measurement and the time
    # it took to stop.

    # The compilation workers serve all problems (GK_KEEP_COMPILE_WORKERS=1, the default), as
    # the measurement worker does: before, every problem started its own, which took over a
    # minute per problem with 64 workers (rapper). A worker whose memory (resident set) grew
    # beyond GK_COMPILE_WORKER_MAX_RSS MiB (default: 2500, the memory budgeted per compilation
    # worker) is replaced between problems. GK_KEEP_COMPILE_WORKERS=0 starts new ones for every
    # problem, as before (but before the problem's clock starts).
    keep_compile_workers = get(ENV, "GK_KEEP_COMPILE_WORKERS", "1") == "1"
    # (a compilation worker grows with every configuration it compiles: Julia keeps the code it
    # compiled for the configuration's types. Workers are also replaced during a problem, once
    # above this size: the new one starts and warms up while the old one goes on compiling, as
    # long as memory allows (at most one in eight workers at a time), else the old one stops
    # first. Default 2000 since 5 December 2026, 2500 before, and only between problems.)
    compile_worker_max_rss = parse(Int, get(ENV, "GK_COMPILE_WORKER_MAX_RSS", "2000")) * 2^20
    compile_worker_cpu_mem_target = 1500*2^20  # reasonable size of the heap
    compile_worker_cpu_mem_limit = 2500*2^20   # compilation headroom
    compile_pool = Int[]

    # Stopping a problem at its time limit: no new configuration is started (before, the
    # workers went on with the up to 100 configurations queued for compilation and the up to
    # 2 per compilation worker queued for measurement, and every compilation in progress could
    # take up to COMPILE_TIME_LIMIT), and the configurations in progress get GK_STOP_GRACE
    # seconds (default 10) to finish. Workers still busy after that are stopped, and replaced
    # before the next problem's clock starts. Configurations not measured keep the status
    # "pending" (queued or compiling) or "promising" (compiled, waiting for the measurement
    # worker), and are tried again in a later run, as before.
    stop_grace = parse(Float64, get(ENV, "GK_STOP_GRACE", "10"))

    # Configurations to warm up new workers with, outside the problems' clocks: moderately
    # sized ones, the first few of a fixed random order that pass the pre-check; the first one
    # that compiles is used.
    function warmup_candidates(problem; n = 10)
        iter = @isdefined(random_config_iterator) ? random_config_iterator(problem) : config_iterator(problem)
        fetch(@async begin
            # the task's own random number generator, so that this changes no other order
            Random.seed!(0)
            candidates = []
            for config in iter
                hasproperty(config, :SPLIT_K) && config.SPLIT_K != 1 && continue
                (config.BLOCK_M in (64, 128) && config.BLOCK_N in (64, 128) &&
                 config.BLOCK_K in (32, 64) && config.WARPS_M * config.WARPS_N >= 4) || continue
                precheck_config(config; max_shmem) === nothing || continue
                push!(candidates, config)
                length(candidates) == n && break
            end
            candidates
        end)
    end

    # Warm up a new worker: compile (and on the measurement worker, measure and verify) one
    # configuration, so that compiling the tuner's own code happens before the problem's clock
    # starts. Returns the configuration used, or nothing if none of the candidates compiled (or,
    # on the measurement worker, was measured in full). The measurement worker measures with
    # the sweep's limit (3 times cuTENSOR's time), and tries the next candidate if a candidate
    # is too slow for it: without a limit, a candidate that took 17.9 s per run on TC22 kept the
    # RTX 2080 Ti busy for 2.5 minutes (2 December).
    function warm_up(worker, problem, candidates; measure)
        for config in candidates
            _, status = @something(
                remotecall_until(prepare_config, worker, problem, config, !measure,
                                 kernel_cache_dir(kernel_cache_run, problem); timeout=COMPILE_TIME_LIMIT),
                error("Time-out preparing a configuration to warm up worker $worker"))
            status == "success" || continue
            if measure
                _, (status,) = @something(
                    remotecall_until(measure_config, worker, problem, config, 3 * baseline_performances[problem],
                                     FILTER, false, reference_results[problem]; timeout=COMPILE_TIME_LIMIT),
                    error("Time-out measuring a configuration to warm up worker $worker"))
                status == "success" || continue
            end
            return config
        end
        return nothing
    end

    for (problem_idx, problem) in enumerate(problems)
        println("\nProcessing $problem [$problem_idx/$(length(problems))]...")
        configs = select_configs(all_configs, problem)

        # Determine time we already spent on this problem on previous runs.
        time_spent_for_problem = maximum(configs.found_after; init=0)
        println(" - already spent $time_spent_for_problem seconds on this problem in previous runs")
        # (before 5 December 2026, a resumed problem got its whole time limit again). The last
        # result comes a little before the limit (the configurations still being compiled then
        # are stopped): within a minute (or a tenth) of the limit, it counts as reached.
        if time_spent_for_problem >= time_limits[problem] - min(60, 0.1 * time_limits[problem])
            println("   its time limit ($(prettytime(time_limits[problem]))) was reached then")
            continue
        end

        num_compilation_workers_started = 0
        num_measurement_workers_started = 0

        # See if there's anything we need to do
        best_time = minimum(ranked_time, eachrow(filter(:status => ==("success"), configs, view=true)); init=Inf)
        # for the events filter (GK_FILTER=events): the event time of the best configuration
        # measured in this run, and that configuration's (profiler) time
        best_event_time = Ref(Inf)
        best_event_config_time = Ref(Inf)
        # (with GK_RANK=cycles, target and best times are normalized to the maximum clock)
        target_time = ranked_targets[problem]
        own_target_time = ranked_own_targets[problem]
        println(" - target time: $(prettytime(baseline_performances[problem])) (cuTENSOR with GETT forced; " *
                "with its own choice of algorithm: $(prettytime(baseline_own_performances[problem])))" *
                (RANK == "cycles" ? "; ranked by cycles: $(prettytime(target_time)) at $(ref_clock) MHz" : "") *
                (EXHAUSTIVE ? "" : "; stops when faster than $(prettytime(stop_target(target_time, own_target_time))) (GK_TARGET=$TARGET)"))
        if best_time != Inf
            println(" - best time so far: $(prettytime(best_time)) ($(percentages(best_time, target_time, own_target_time, cutensor_fastest(problem))))")
            if !EXHAUSTIVE && best_time < stop_target(target_time, own_target_time)
                println("   fast enough already (GK_TARGET=$TARGET)")
                continue
            end
        end

        initial_count = size(configs, 1)
        total_count = length(config_iterator(problem))
        println(" - have processed $(round(100*initial_count/total_count; digits=2))% ($initial_count/$total_count) of configurations already")

        njobs = total_count - initial_count
        if (njobs > 0) && (parse(Int, get(ENV, "GK_PLOT_ONLY", "0")) == 0)
            # everything up to the start of the problem's clock is excluded from its time
            prep_t0 = time()
            # this problem's kernel cache (see KERNEL_CACHE_CLEANUP), and the cache files of the
            # configurations measured successfully (row => file)
            kernel_cache_tc = kernel_cache_dir(kernel_cache_run, problem)
            kernel_cache_files = Dict{Int,String}()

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

            # the configurations to warm up new workers with (only computed if needed)
            warmup_configs = nothing
            get_warmup_configs() = (warmup_configs === nothing && (warmup_configs = warmup_candidates(problem)); warmup_configs)
            warm_config = nothing

            # start (or keep) the measurement worker, and warm it up, before the compilation
            # workers start competing for the CPU; replace it when it grew too much
            startup_time = 0.0
            measurement_worker_rss = NaN
            if measurement_worker[] !== nothing && measurement_worker[] in workers()
                m_rss = try
                    r = remotecall_until(worker_rss, measurement_worker[]; timeout=30)
                    r === nothing ? typemax(Int) : r[2]
                catch
                    typemax(Int)
                end
                measurement_worker_rss = m_rss / 2^20
                if m_rss > measurement_worker_max_rss
                    println(" - memory of the measurement worker: $(Base.format_bytes(m_rss)), above " *
                            "$(Base.format_bytes(measurement_worker_max_rss)): replacing it")
                    remove_worker(measurement_worker[])
                    measurement_worker[] = nothing
                end
            end
            if measurement_worker[] === nothing || !(measurement_worker[] in workers())
                ms_startup = @elapsed try
                    add_measurement_worker(1)
                    warm_config = warm_up(measurement_worker[], problem, get_warmup_configs(); measure = true)
                    warm_config === nothing && @warn "No configuration to warm up the measurement worker with compiled"
                catch err
                    @error "Failed to start or warm up the measurement worker: $(sprint(Base.showerror, err))"
                    measurement_worker[] === nothing || remove_worker(measurement_worker[])
                    measurement_worker[] = nothing
                end
                startup_time += ms_startup
                println(" - started and warmed up the measurement worker in $(prettytime(ms_startup))")
            else
                println(" - reusing the measurement worker")
            end
            # the problem's data and reference, on the measurement worker
            if measurement_worker[] !== nothing
                prep_status = try
                    prep_r = remotecall_until(prepare_problem, measurement_worker[], problem, false,
                                              reference_results[problem]; timeout=COMPILE_TIME_LIMIT)
                    prep_r === nothing ? "time-out" : prep_r[2]
                catch err
                    sprint(Base.showerror, err)
                end
                if prep_status == "oom"
                    # as before, every configuration will be recorded as "oom"
                    @warn "Not enough GPU memory for $problem on the measurement worker"
                elseif prep_status != "success"
                    @error "Failed to prepare $problem on the measurement worker: $prep_status"
                    remove_worker(measurement_worker[])
                    measurement_worker[] = nothing
                end
            end
            # the measurement worker's heap capped at what this problem needs (see limit_heap):
            # its expected size during the problem, for the compilation workers' memory below
            measurement_peak = nothing
            measurement_start_rss = nothing
            measurement_peak_rss = Ref(0)
            if measurement_worker[] !== nothing && MEASUREMENT_HEAP_PER_PROBLEM
                heap_margin = max(2^30, sizeof(problem))
                try
                    r = remotecall_until(limit_heap, measurement_worker[], heap_margin; timeout=120)
                    if r !== nothing
                        m_live, m_rss = r[2]
                        measurement_start_rss = m_rss
                        # how much it grew during the problems before (with this bound), if more
                        measurement_peak = m_rss + max(heap_margin, round(Int, 1.25 * measurement_growth_seen[]))
                        println(" - measurement worker: $(Base.format_bytes(m_rss)), of which $(Base.format_bytes(m_live)) " *
                                "alive; bounded at $(Base.format_bytes(m_rss + heap_margin)), expected to reach " *
                                "$(Base.format_bytes(measurement_peak))")
                    end
                catch err
                    @warn "Could not cap the measurement worker's heap: $(sprint(Base.showerror, err))"
                end
            end
            # the cost model's permutation times (PERMUTE): measured on the GPU, before the
            # problem's clock starts (see ModelOrder.MEASURED_PERMUTE)
            if STRATEGY == "model" && measurement_worker[] !== nothing && permute_values(problem) != ["none"] &&
               !haskey(ModelOrder.MEASURED_PERMUTE, problem.name)
                measured = try
                    r = remotecall_until(measure_permutations, measurement_worker[], problem; timeout=120)
                    r === nothing ? nothing : r[2]
                catch err
                    @warn "Could not measure the permutations of $problem: $(sprint(Base.showerror, err))"
                    nothing
                end
                if measured !== nothing && !isempty(measured)
                    ModelOrder.MEASURED_PERMUTE[problem.name] = measured
                    println(" - permutations into GEMM order: " *
                            join(["$op $(round(us; digits = 1)) μs" for (op, (us, _, _)) in sort(collect(measured))], ", "))
                end
            end
            # a measurement worker that failed to start is started by the measurement task,
            # within the problem's time
            initial_measurement_worker = measurement_worker[]

            # Spawn compilation workers
            compile_workers, add_compile_worker = let
                cpu_mem_target = compile_worker_cpu_mem_target
                cpu_mem_limit = compile_worker_cpu_mem_limit

                # (the memory is accounted for below, as it is at the start of the problem: until
                # 5 December 2026 here, from the memory at the start of the tuner, at 2500 MiB per
                # worker, less 10% and 5000 MiB, which left 6 of hydor's 8 workers within half
                # of its memory, while 6 used 14.9 GB, all of the tuner included)
                max_workers_cpu_threads = MAX_COMPILE_WORKERS
                max_workers_njobs = njobs+1

                max_workers = max(1, min(max_workers_cpu_threads, max_workers_njobs))

                println(" - max # of compilation workers: $max_workers")
                println("   limit determined by #CPU threads (GK_COMPILE_WORKERS): $max_workers_cpu_threads")
                println("   limit determined by #jobs: $max_workers_njobs")

                max_workers, (X) -> begin
                    num_compilation_workers_started += X
                    addworkers(X; cpu_mem_target, tag="compilation")
                end
            end

            trim_own_memory()

            # the compilation workers kept from previous problems: replace those whose memory
            # grew too much, start the missing ones, and warm up the new ones
            filter!(w -> w in workers(), compile_pool)
            pool_before = copy(compile_pool)
            rss = asyncmap(compile_pool) do w
                rss_r = try remotecall_until(worker_rss, w; timeout=30) catch; nothing end
                rss_r === nothing ? typemax(Int) : rss_r[2]
            end
            too_big = [w for (w, m) in zip(compile_pool, rss) if m > compile_worker_max_rss]
            num_compile_workers_replaced = length(too_big)
            if !isempty(compile_pool)
                println(" - memory of the $(length(compile_pool)) compilation workers kept: " *
                        "median $(Base.format_bytes(round(Int, median(rss)))), max $(Base.format_bytes(maximum(rss))); " *
                        "replacing $(length(too_big)) above $(Base.format_bytes(compile_worker_max_rss))")
            end
            foreach(remove_worker, too_big)
            setdiff!(compile_pool, too_big)
            # the memory as it is now (what others use, and what the workers kept use, may have
            # grown since the start): the workers kept count as theirs, each worker as much as
            # the largest kept one (at least a tenth above the size at which it is replaced),
            # room is left for the replacements started during the problem, MEMORY_RESERVE stays
            # free, and all of the tuner's processes together stay within MEMORY_LIMIT
            kept_rss = Int[m for (w, m) in zip(pool_before, rss) if w in compile_pool]
            per_worker = max(round(Int, 1.1 * compile_worker_max_rss), maximum(kept_rss; init = 0))
            max_spares = max(1, compile_workers ÷ 8)
            # (and the measurement worker grows during the problem: up to its expected size when its
            # memory is bounded per problem, and it was seen to grow during an earlier problem;
            # else, for the first problem, up to the size at which it is replaced)
            m_pid = measurement_worker[] === nothing ? nothing : worker_ospid(measurement_worker[])
            m_expected = measurement_growth_seen[] > 0 ? measurement_peak : nothing
            measurement_growth = m_pid === nothing ? 0 :
                max(0, something(m_expected, measurement_worker_max_rss) - proc_rss(m_pid))
            memory_budget = min(memory_available() - MEMORY_RESERVE, MEMORY_LIMIT - own_memory() - measurement_growth) +
                            sum(kept_rss; init = 0) - max_spares * compile_worker_cpu_mem_target
            max_workers_memory_now = max(1, floor(Int, memory_budget / per_worker))
            if max_workers_memory_now < compile_workers
                println(" - memory now: $(Base.format_bytes(max(0, memory_budget))) for compilation workers of " *
                        "$(Base.format_bytes(per_worker)): $max_workers_memory_now instead of $compile_workers")
                compile_workers = max_workers_memory_now
            end
            max_spares = max(1, compile_workers ÷ 8)
            # the number of compilation workers the problem's clock is relative to
            nominal_compile_workers = min(MAX_COMPILE_WORKERS, njobs + 1)
            compile_workers < nominal_compile_workers &&
                println(" - $compile_workers of $nominal_compile_workers compilation workers: the problem's clock runs " *
                        "at $(round(100 * compile_workers / nominal_compile_workers; digits = 1))% of the time")
            if length(compile_pool) > compile_workers
                kept = [w for w in pool_before if w in compile_pool]   # in kept_rss's order
                excess = kept[sortperm(kept_rss; rev = true)[1:length(kept) - compile_workers]]
                foreach(remove_worker, excess)
                setdiff!(compile_pool, excess)
            end
            compile_rss_median = isempty(rss) ? NaN : median(rss) / 2^20
            new_compile_workers = Int[]
            if length(compile_pool) < compile_workers
                cw_startup = @elapsed try
                    append!(new_compile_workers, add_compile_worker(compile_workers - length(compile_pool)))
                catch err
                    @error "Failed to add compilation workers: $(sprint(Base.showerror, err))"
                end
                startup_time += cw_startup
                append!(compile_pool, new_compile_workers)
                println(" - started $(length(new_compile_workers)) compilation workers in $(prettytime(cw_startup))")
            end
            # the problem's (fake) data on the compilation workers this problem uses; warm up the new ones
            warm_compile = @elapsed failed = asyncmap(first(compile_pool, compile_workers)) do w
                try
                    _, w_status = @something(
                        remotecall_until(prepare_problem, w, problem, true; timeout=COMPILE_TIME_LIMIT),
                        error("time-out"))
                    w_status == "success" || error(w_status)
                    if w in new_compile_workers
                        warm_up(w, problem, warm_config === nothing ? get_warmup_configs() : [warm_config];
                                measure = false) === nothing &&
                            @warn "No configuration to warm up compilation worker $w with compiled"
                    end
                    false
                catch err
                    @error "Failed to prepare compilation worker $w: $(sprint(Base.showerror, err))"
                    true
                end
            end
            for (w, f) in zip(first(compile_pool, compile_workers), failed)
                f || continue
                remove_worker(w)
                # its task starts a new one, within the problem's time
                filter!(!=(w), compile_pool)
            end
            isempty(new_compile_workers) || println(" - warmed up the new compilation workers in $(prettytime(warm_compile))")
            startup_time += isempty(new_compile_workers) ? 0.0 : warm_compile
            num_compilation_workers_started_before = num_compilation_workers_started
            num_measurement_workers_started_before = num_measurement_workers_started

            # Functionality to quickly detect already seen configurations, by hashing
            # all columns except the status/time/found_after/sm_clock ones added by the tuning script.
            problem_cols = Symbol.(filter(!in(["status", "time", "found_after", "sm_clock", "source"]), names(all_configs)))
            hash_config(config) = hash(((getproperty(config, col) for col in problem_cols)...,))
            seen_configs = Set(hash_config.(eachrow(configs)))
            # the warm start's configurations (see warm_tables), those not seen before
            warm = filter(c -> !(hash_config(c) in seen_configs), unique(hash_config, warm_configs(problem, problem_cols)))
            warm_hashes = Set(hash_config.(warm))
            isempty(warm) || println(" - warm start: $(length(warm)) configurations of earlier results first")

            # determine time limits and intervals
            println(" - time limit: $(prettytime(time_limits[problem]))")
            checkpoint_duration = @elapsed checkpoint()
            checkpoint_interval = max(300, 20 * checkpoint_duration)
            println(" - checkpointing every $(prettytime(checkpoint_interval))")

            # Start the problem's clock (see the time accounting above)
            sweep_start = time()
            # GK_PATIENCE: when the best last improved by the required factor, and that best
            last_gain = Ref(sweep_start)
            gain_reference = Ref(Inf)
            extended = Ref(false)
            sweep_start_date = now()
            excluded_time = sweep_start - prep_t0
            println(" - starting the clock after $(prettytime(excluded_time)) of preparations, " *
                    "of which $(prettytime(startup_time)) starting and warming up workers")
            first_new_row = nrow(all_configs) + 1
            problem_first_row[] = first_new_row
            # the time of GK_CHECK_TABLE's checks (see check_table), not counted on the clock
            check_start[] = sweep_start
            check_excluded = Ref(0.0)
            check_excluded[] += check_table("at the problem's start, before the cost model's ranking"; force = true)

            # the cost model's order: computed now, within the problem's time
            t_model = 0.0
            if STRATEGY == "model"
                candidates, t_model = model_order(problem)
                println(" - cost model: ranked $(length(candidates)) configurations in $(round(t_model; digits = 1)) s, within the problem's time")
                # (the ranking's temporaries back to the system before the workers need the memory)
                trim_own_memory()
                check_excluded[] += check_table("after the cost model's ranking ($(round(t_model; digits = 1)) s)"; force = true)
            end

            # Process jobs!
            # (the measurement worker verifies results itself; the reference is only loaded
            # here if it returns a result to verify)
            reference_result = nothing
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

            # for stopping (see GK_STOP_GRACE): whether the problem's time is up, and the workers
            # busy with a configuration (worker => since when)
            stopping = Ref(false)
            busy = Dict{Int, Float64}()
            stop_t0 = Ref(NaN)
            num_stopped_busy = Ref(0)
            # memory running short during the problem (see MEMORY_RESERVE): the main loop asks
            # this many compilation tasks to stop, with their workers, between configurations
            memory_shrink = Ref(0)
            active_compile_tasks = Ref(0)
            compile_workers_stopped_for_memory = Ref(0)
            # each compilation task's worker (nothing while it has none, or is starting one),
            # for the problem's clock (see TC_MAX_EXTENSION), which counts compilation work
            slot_worker = Any[s <= length(compile_pool) ? compile_pool[s] : nothing for s in 1:compile_workers]
            tc_clock = Ref(Float64(time_spent_for_problem))
            tc_clock_t = Ref(sweep_start + check_excluded[])
            tc_clock_rate = Ref(1.0)
            run_delays = Dict{Int,Float64}()
            function advance_tc_clock()
                t = time()
                dt = t - tc_clock_t[]
                dt < 1 && return
                tc_clock_t[] = t
                working = 0.0
                for w in slot_worker
                    w === nothing && continue
                    if TC_CPU_CONTENTION
                        # less the time it waited for a CPU
                        pid = worker_ospid(w)
                        delay = pid === nothing ? 0.0 : proc_run_delay(pid)
                        previous = get(run_delays, w, delay)
                        run_delays[w] = delay
                        working += clamp(1 - (delay - previous) / dt, 0, 1)
                    else
                        working += 1
                    end
                end
                tc_clock_rate[] = min(working, nominal_compile_workers) / nominal_compile_workers
                tc_clock[] += dt * tc_clock_rate[]
            end
            # the problem's clock now, as configurations' found_after (seconds of the problem's
            # clock since 5 December 2026: the same as the time, with all compilation workers)
            clock_now() = tc_clock[] + (time() - tc_clock_t[]) * tc_clock_rate[]
            time_up() = tc_clock[] > time_limits[problem] ||
                        time_spent_for_problem + time() - sweep_start - check_excluded[] > TC_MAX_EXTENSION * time_limits[problem]
            # a check of GK_CHECK_TABLE (see check_table), off the problem's clock
            function check_off_clock(where)
                d = check_table(where)
                d > 0 && (tc_clock_t[] += d; check_excluded[] += d)
                return
            end
            # compilation workers replaced during the problem (see compile_worker_max_rss): next
            # to the old one, or after stopping it (no memory for both)
            spares_running = Ref(0)
            worker_jobs = Dict{Int,Int}()   # configurations per worker in this problem
            compile_workers_recycled = Ref(0)
            compile_workers_recycled_in_place = Ref(0)
            # the time to the first measured configuration (success or slow), from the clock's start
            first_measured = Ref(NaN)
            # each compilation task's worker when it ends (kept for the next problem)
            final_compile_workers = Any[nothing for _ in 1:compile_workers]
            results = Channel(Inf)
            # (with register limits in the sweep, a short queue: a limited version is tried soon)
            initial_jobs = Channel(REGISTER_LIMITS ? 2 * compile_workers : 100)
            kernel_facts = Dict{Int, Any}()     # row => last_kernel(), see limit_registers!
            promising_jobs = Channel(2 * compile_workers)
            @sync begin
                # Job queue
                job_submitter = errormonitor(@async begin
                    # the task's own random number generator draws the random order
                    SEED === nothing || Random.seed!(SEED)
                    @isdefined(CONFIG_SOURCE) && (CONFIG_SOURCE[] = "random")
                    for config in Iterators.flatten((warm, config_iterator(problem)))
                        try
                            # only process new configurations
                            h = hash_config(config)
                            # where it came from (see the source column; nothing yields in between)
                            source = h in warm_hashes ? "warm" : @isdefined(CONFIG_SOURCE) ? CONFIG_SOURCE[] : "random"
                            if !in(h, seen_configs)
                                # once only: refinement (GK_REFINE) queues configurations the
                                # model's order yields too (234 of 7,209 rows were repeats in
                                # p10's sweep on the RTX 2080 Ti)
                                push!(seen_configs, h)
                                push!(all_configs, (config..., "pending", Inf, -Inf, NaN, source))
                                i = size(all_configs, 1)
                                CHECK_TABLE && check_off_clock("after adding row $i ($(row_origin(i)), $source)")
                                # reject what is certain to fail here, without a worker
                                prechecked = precheck_config(config; max_shmem)
                                if prechecked === nothing
                                    put!(initial_jobs, i)
                                else
                                    all_configs[i, :status] = prechecked
                                    all_configs[i, :found_after] = clock_now()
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

                for slot in 1:compile_workers
                    errormonitor(@async begin
                        # a worker kept from the previous problems, if there is one
                        worker = slot <= length(compile_pool) ? compile_pool[slot] : nothing
                        # its replacement, starting and warming up (see compile_worker_max_rss)
                        spare = nothing
                        function start_spare!()
                            spares_running[] += 1
                            spare = @async try
                                w = add_compile_worker(1)[1]
                                try
                                    _, w_status = @something(
                                        remotecall_until(prepare_problem, w, problem, true; timeout=COMPILE_TIME_LIMIT),
                                        error("time-out"))
                                    w_status == "success" || error(w_status)
                                    warm_up(w, problem, warm_config === nothing ? get_warmup_configs() : [warm_config];
                                            measure = false)
                                    w
                                catch
                                    remove_worker(w)
                                    rethrow()
                                end
                            catch err
                                @warn "Failed to start a replacement for compilation worker $worker: $(sprint(Base.showerror, err))"
                                nothing
                            end
                        end
                        # a replacement that is ready takes over
                        function take_spare!()
                            (spare === nothing || !istaskdone(spare)) && return
                            new = fetch(spare)
                            spare = nothing
                            spares_running[] -= 1
                            new === nothing && return
                            worker === nothing || remove_worker(worker)
                            worker = new
                            slot_worker[slot] = worker
                            compile_workers_recycled[] += 1
                        end
                        # a replacement no longer wanted: removed (once started)
                        function drop_spare!()
                            spare === nothing && return
                            t = spare
                            spare = nothing
                            errormonitor(@async begin
                                new = fetch(t)
                                spares_running[] -= 1
                                new === nothing || remove_worker(new)
                            end)
                        end
                        active_compile_tasks[] += 1
                        while isopen(initial_jobs)
                            if memory_shrink[] > 0 && active_compile_tasks[] > 1
                                memory_shrink[] -= 1
                                compile_workers_stopped_for_memory[] += 1
                                drop_spare!()
                                worker === nothing || remove_worker(worker)
                                worker = nothing
                                slot_worker[slot] = nothing
                                break
                            end
                            # replace the worker once it has grown too much: next to it (one in
                            # eight tasks at a time, while memory allows), else after stopping it
                            take_spare!()
                            if worker !== nothing && spare === nothing && !stopping[]
                                pid = worker_ospid(worker)
                                # (after GK_RECYCLE_MIN_JOBS configurations, default 20: never
                                # over and over again)
                                if pid !== nothing && get(worker_jobs, worker, 0) >= RECYCLE_MIN_JOBS &&
                                   proc_rss(pid) > compile_worker_max_rss
                                    if min(memory_available() - MEMORY_RESERVE, MEMORY_LIMIT - own_memory()) >
                                       2 * compile_worker_cpu_mem_target
                                        spares_running[] < max_spares && start_spare!()
                                        # (else its turn comes later; it goes on meanwhile)
                                    else
                                        remove_worker(worker)
                                        worker = nothing
                                        slot_worker[slot] = nothing
                                        compile_workers_recycled_in_place[] += 1
                                    end
                                end
                            end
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
                            # a closed channel still hands out the configurations queued in it:
                            # once the problem's time is up, leave them (status "pending")
                            stopping[] && break
                            config = all_configs[i, :]

                            # ensure we still have a worker
                            while worker === nothing
                                try
                                    startup = @elapsed begin
                                        worker = add_compile_worker(1)[1]
                                    end
                                    slot_worker[slot] = worker
                                    worker_elapsed += note_time(compilation_times_worker, :startup, startup)
                                catch err
                                    # give up for this problem
                                    @error "Failed to add compilation worker: $(sprint(Base.showerror, err))"
                                    break
                                end
                            end
                            # (no worker for this slot: it stops for this problem, and the configuration
                            # stays pending, instead of going to no worker and counting as crashed)
                            if worker === nothing
                                config.status = "pending"
                                break
                            end

                            wait_t1 = time(); note_time(compilation_times_master, :wait_for_worker_startup, wait_t1 - wait_t0); wait_t0 = wait_t1
                            # (starting a worker takes a while: the problem's time may be up now)
                            stopping[] && break

                            worker === nothing || (worker_jobs[worker] = get(worker_jobs, worker, 0) + 1)
                            status = try
                                # prepare
                                worker === nothing || (busy[worker] = time())
                                r = try
                                    remotecall_until(prepare_config, worker, problem, NamedTuple(config), true,
                                                     kernel_cache_tc; timeout=COMPILE_TIME_LIMIT)
                                finally
                                    worker === nothing || delete!(busy, worker)
                                end
                                preparing, status = @something(r, error("Time-out preparing configuration"))
                                worker_elapsed += note_time(compilation_times_worker, :preparing, preparing)
                                wait_t1 = time(); note_time(compilation_times_master, :wait_for_worker_preparing, wait_t1 - wait_t0); wait_t0 = wait_t1

                                if status != "success"
                                    config.status = status
                                    continue
                                end

                                config.status = "promising"
                            catch err
                                if stopping[]
                                    # stopped at the end of the problem's time (see GK_STOP_GRACE)
                                    config.status = "pending"
                                    @info "Stopped worker $worker, still compiling $(repr_row(config)) at the end of the problem's time"
                                else
                                    config.status = "crashed_during_compile"
                                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                                    @error "Unexpected exception on worker $worker\n$log"
                                end
                                remove_worker(worker)
                                worker = nothing
                                slot_worker[slot] = nothing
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
                                elseif config.status != "pending"
                                    wait_t0 = time()
                                    config.found_after = clock_now()
                                    push!(results, (worker, i))
                                    wait_t1 = time(); note_time(compilation_times_master, :wait_for_push_results, wait_t1 - wait_t0); wait_t0 = wait_t1
                                end

                                master_elapsed = time() - master_t0
                                compilation_time_master += master_elapsed
                                note_time(compilation_time_master_per_status, Symbol(config.status), master_elapsed)
                                compilation_time_worker += worker_elapsed
                            end
                        end
                        # a replacement that is ready by now is kept instead
                        take_spare!()
                        drop_spare!()
                        # kept for the next problem
                        final_compile_workers[slot] = worker
                        slot_worker[slot] = nothing
                        active_compile_tasks[] -= 1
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
                            # leave the configurations still queued once the problem's time is up
                            # (status "promising")
                            stopping[] && break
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
                            # (starting a worker takes a while: the problem's time may be up now)
                            stopping[] && break

                            busy_worker = worker
                            busy_worker === nothing || (busy[busy_worker] = time())
                            try
                                # prepare
                                preparing, status = @something(
                                    remotecall_until(prepare_config, worker, problem, NamedTuple(config), false,
                                                     kernel_cache_tc),
                                    error("Time-out preparing configuration")
                                )
                                worker_elapsed += note_time(measurement_times_worker, :preparing, preparing)
                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_worker_preparing, wait_t1 - wait_t0); wait_t0 = wait_t1

                                if status != "success"
                                    config.status = status
                                    continue
                                end
                                kernel_cache_tc === nothing ||
                                    (kernel_cache_files[i] = remotecall_fetch(kernel_cache_path, worker))

                                # measure
                                max_time = 3 * target_time
                                # with the events filter, compare event times with event times: the
                                # event time of the best configuration so far (event times include
                                # launch overheads the profiler does not: up to 1.85x the profiler's
                                # time for kernels under 50 us in the 28 November sweep, but within
                                # 1.3x of each other for configurations within 10% of the best)
                                FILTER == "events" && (max_time = min(max_time, FILTER_FACTOR * best_event_time[]))
                                measuring, (status, measurements, result, times, event_time, clocks) = @something(
                                    remotecall_until(measure_config_bounded, worker, problem, NamedTuple(config), max_time, FILTER, VERIFY == "all",
                                                     reference_results[problem], ref_clock),
                                    error("Time-out measuring configuration")
                                )
                                worker_elapsed += measuring
                                if REGISTER_LIMITS && status in ("success", "slow")
                                    try
                                        kernel_facts[i] = remotecall_fetch(last_kernel, worker)
                                    catch err
                                        err isa InterruptException && rethrow()
                                    end
                                end
                                ## measure_config returns subtimes
                                for (k,v) in pairs(times)
                                    note_time(measurement_times_worker, k, v)
                                end
                                config.time = minimum(measurements; init=Inf)
                                config.sm_clock = clock_of_best(measurements, clocks)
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
                                    reference_result === nothing && (reference_result = deserialize(reference_results[problem]))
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
                                if status == "success" && event_time !== nothing && ranked_time(config) < best_event_config_time[]
                                    best_event_config_time[] = ranked_time(config)
                                    best_event_time[] = event_time
                                end
                            catch err
                                if stopping[]
                                    # stopped at the end of the problem's time (see GK_STOP_GRACE)
                                    config.status = "promising"
                                    @info "Stopped worker $worker, still measuring $(repr_row(config)) at the end of the problem's time"
                                else
                                    config.status = "crashed_during_measure"
                                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                                    @error "Unexpected exception on worker $worker\n$log"
                                end
                                remove_worker(worker)
                                worker = nothing
                                wait_t1 = time(); note_time(measurement_times_master, :wait_for_removing_crashed_worker, wait_t1 - wait_t0); wait_t0 = wait_t1
                            finally
                                busy_worker === nothing || delete!(busy, busy_worker)
                                if config.status != "promising"
                                    config.found_after = clock_now()
                                    push!(results, (worker, i))
                                    config.status in ("success", "slow") && isnan(first_measured[]) &&
                                        (first_measured[] = time() - sweep_start)
                                end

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
                    t_memory = 0.0
                    ## for reporting purposes
                    nfinished = 0
                    new_configs = similar(all_configs, 0)

                    function process_results()
                        while isready(results)
                            worker, i = take!(results)
                            config = all_configs[i, :]
                            # found_after is recorded where the outcome is decided: results that
                            # are decided but not yet processed when the sweep stops (a checkpoint
                            # saves them) then still carry the time they were found, not -Inf
                            isfinite(config.found_after) ||
                                (config.found_after = clock_now())
                            push!(new_configs, config)
                            nfinished += 1

                            # (a row repaired since its job started: no configuration, see placeholder_row)
                            placeholder_row(config) && (config.status = "invalid_entry")

                            # Update configuration
                            if config.status == "success"
                                # a new best: try its neighbours next (GK_REFINE, see refine!)
                                if ranked_time(config) < best_time && @isdefined(refine!)
                                    n = refine!(problem, config)
                                    n > 0 && @info "New best for $(problem.name): $n neighbours queued"
                                end
                                best_time = min(best_time, ranked_time(config))
                                if PATIENCE !== nothing && best_time <= PATIENCE.factor * gain_reference[]
                                    last_gain[] = time()
                                    gain_reference[] = best_time
                                end
                            end
                            # a kernel with a few registers too many for another block on the SM (see
                            # limit_registers!): the same one with a limit next
                            facts = pop!(kernel_facts, i, nothing)
                            if facts !== nothing && config.status in ("success", "slow")
                                try
                                    limit = limit_registers!(problem, config, facts..., config.time, best_time)
                                    limit === nothing ||
                                        @info "$(facts[1]) registers for $(repr_row(config)): queued with at most $limit"
                                catch err
                                    @warn "limit_registers! failed" exception = err maxlog = 5
                                end
                            end
                            @info "Result from worker $worker for $(repr_row(config)): $(config.status) -- $(prettytime(config.time)) (found after $(config.found_after) seconds of sweeping)"
                        end
                    end

                    while true
                        # process results
                        if isready(results)
                            process_results()
                            CHECK_TABLE && check_off_clock("after processing results")

                            # save results every minute
                            if time() - t_checkpoint > checkpoint_interval
                                checkpoint()
                                t_checkpoint = time()
                            end
                        end

                        # leave MEMORY_RESERVE to the machine's other users, and use at most MEMORY_LIMIT
                        if time() - t_memory > 10
                            t_memory = time()
                            avail = memory_available()
                            own = own_memory()
                            m_pid_now = measurement_worker[] === nothing ? nothing : worker_ospid(measurement_worker[])
                            m_pid_now === nothing ||
                                (measurement_peak_rss[] = max(measurement_peak_rss[], proc_rss(m_pid_now)))
                            excess = max(MEMORY_RESERVE - avail, own - MEMORY_LIMIT)
                            if excess > 0 && memory_shrink[] == 0 && active_compile_tasks[] > 1
                                n = min(active_compile_tasks[] - 1, cld(excess, compile_worker_max_rss))
                                memory_shrink[] = n
                                @warn "Memory: $(Base.format_bytes(avail)) available (GK_MEMORY_RESERVE: $(Base.format_bytes(MEMORY_RESERVE))), $(Base.format_bytes(own)) used by the tuner (GK_MEMORY_LIMIT: $(Base.format_bytes(MEMORY_LIMIT))): stopping $n of the $(active_compile_tasks[]) compilation workers"
                            end
                        end
                        advance_tc_clock()

                        # update the progress bar
                        function showvalues()
                            vals = []

                            current_count = initial_count + nfinished

                            push!(vals, ("problem", "$(problem) [$problem_idx/$(length(problems))]"))
                            push!(vals, ("sweep for problem started at", Dates.format(sweep_start_date, "yyyy-mm-dd HH:MM:SS")))
                            push!(vals, ("sweep has been running for", "$((now() - sweep_start_date) / Second(1)) s" *
                                         (time_spent_for_problem > 0 ? " on top of $(round(time_spent_for_problem; digits = 1)) s in earlier runs" : "")))
                            push!(vals, ("problem's clock", "$(round(tc_clock[]; digits = 1)) of $(time_limits[problem]) s, " *
                                         "with $(count(!isnothing, slot_worker)) of $nominal_compile_workers compilation workers"))
                            push!(vals, ("current coverage", "$current_count / $total_count ($(round(100 * current_count / total_count; sigdigits=4))%)"))
                            total_workers = compile_workers + measurement_workers
                            push!(vals, ("workers", "$(length(workers())) / $(total_workers)"))

                            push!(vals, ("", ""))

                            # configuration times
                            push!(vals, ("target forced GETT time", prettytime(target_time)))
                            isfinite(own_target_time) &&
                                push!(vals, ("target cuTENSOR heuristics time", prettytime(own_target_time)))
                            isfinite(cutensor_fastest(problem)) &&
                                push!(vals, ("cuTENSOR's fastest plan time", prettytime(cutensor_fastest(problem))))
                            if !isinf(best_time)
                                push!(vals, ("best time", "$(prettytime(best_time)) ($(percentages(best_time, target_time, own_target_time, cutensor_fastest(problem))))"))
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
                            # (the configurations still queued are processed, as before)
                            close(initial_jobs, EOFError())
                            close(promising_jobs, EOFError())
                            break
                        end
                        stop_reason = if !EXHAUSTIVE && best_time < stop_target(target_time, own_target_time)
                            finish!(p)
                            "found a configuration that beats the baseline (GK_TARGET=$TARGET)"
                        elseif time_up() &&
                               (PATIENCE === nothing || time() - last_gain[] > PATIENCE.window ||
                                time() - sweep_start > PATIENCE.max)
                            # (not ProgressMeter's default "Aborted before all tasks were
                            # completed" in red: stopping at the time limit is the normal end)
                            cancel(p, "Time limit reached after $nfinished of $njobs configurations", :normal)
                            extended[] ? "stopped improving (GK_PATIENCE) after the time limit" : "reached time limit"
                        else
                            nothing
                        end
                        if stop_reason !== nothing
                            # Stop (see GK_STOP_GRACE): start no new configuration, give those in
                            # progress some time to finish, then stop the workers still busy
                            stop_t0[] = time()
                            stopping[] = true
                            close(initial_jobs, EOFError())
                            close(promising_jobs, EOFError())
                            println(" - $stop_reason after $(prettytime(stop_t0[] - sweep_start)) " *
                                    "($(prettytime(tc_clock[] - time_spent_for_problem)) on the problem's clock); " *
                                    "$(length(busy)) workers still busy")
                            while !isempty(busy) && time() - stop_t0[] < stop_grace
                                sleep(0.1)
                            end
                            stopped = collect(keys(busy))
                            num_stopped_busy[] = length(stopped)
                            isempty(stopped) ||
                                println(" - stopping $(length(stopped)) workers still busy after $(prettytime(stop_grace))")
                            # (their tasks remove them, and leave their configurations unmeasured)
                            foreach(kill_worker, stopped)
                            # the results that came in meanwhile
                            t = time()
                            while !isempty(busy) && time() - t < 10
                                sleep(0.1)
                            end
                            process_results()
                            break
                        end

                        # still improving past the time limit (GK_PATIENCE): note it once
                        if !extended[] && time_up()
                            extended[] = true
                            println(" - still improving at the time limit: continuing (GK_PATIENCE)")
                        end
                        # check the time limit again in 5 s, or right when it is reached
                        sleep(clamp(time_limits[problem] - tc_clock[], 1, 5))
                    end

                    # Print a summary
                    new_count = size(new_configs, 1)
                    perf_percentage = round(100 * target_time / best_time; digits=2)
                    own_note = isfinite(own_target_time) ?
                        "; $(prettytime(own_target_time)) for cuTENSOR heuristics ($(round(100 * own_target_time / best_time; digits=2))%)" : ""
                    isfinite(cutensor_fastest(problem)) && (own_note *=
                        "; $(prettytime(cutensor_fastest(problem))) for cuTENSOR's fastest plan ($(round(100 * cutensor_fastest(problem) / best_time; digits=2))%)")
                    println(" - final result: $(prettytime(best_time)) / $(prettytime(target_time)) ($perf_percentage%)$own_note, after processing $(round(100*(new_count)/total_count; digits=2))% ($(new_count)/$(total_count)) additional configurations")
                end)
            end

            # (less GK_CHECK_TABLE's checks)
            swept = (isnan(stop_t0[]) ? time() : stop_t0[]) - sweep_start - check_excluded[]
            CHECK_TABLE && println(" - GK_CHECK_TABLE: $(prettytime(check_excluded[])) of checks, not counted")
            stop_latency = isnan(stop_t0[]) ? NaN : time() - stop_t0[]
            isnan(stop_latency) || println(" - stopped $(prettytime(stop_latency)) after the time limit")
            new_rows = view(all_configs, first_new_row:nrow(all_configs), :status)
            num_not_measured = count(in(("pending", "promising")), new_rows)
            println(" - $num_not_measured configurations queued or in progress were not measured")

            # the kernel cache: keep the kernels of this problem's candidates for phase 3 (among
            # the configurations measured in this run), delete the rest (see KERNEL_CACHE_CLEANUP)
            if kernel_cache_tc !== nothing && isdir(kernel_cache_tc)
                measured = [i for i in keys(kernel_cache_files) if all_configs[i, :status] == "success"]
                keep = Set{String}()
                if !isempty(measured)
                    rows = all_configs[measured, :]
                    # (phase 3 chooses among all of the problem's configurations, also those of
                    # earlier runs, and recompiles any whose kernel is not kept)
                    for j in benchmark_candidates(rows)
                        push!(keep, kernel_cache_files[measured[j]])
                    end
                end
                removed, freed = 0, 0
                for f in readdir(kernel_cache_tc; join=true)
                    f in keep && continue
                    freed += filesize(f)
                    rm(f; force=true)
                    removed += 1
                end
                println(" - kernel cache: deleted $removed kernels ($(Base.format_bytes(freed))), " *
                        "kept $(length(keep)) for the final benchmarks")
            end

            checkpoint()

            # the compilation workers for the next problem: those this problem's tasks ended with,
            # and those it did not use
            compile_pool = filter(w -> w in workers(),
                                  vcat([w for w in final_compile_workers if w !== nothing],
                                       compile_pool[min(compile_workers, length(compile_pool))+1:end]))
            if !keep_compile_workers && !isempty(compile_pool)
                try
                    rmprocs(compile_pool; waitfor=30)
                catch err
                    @error "Failed to stop the compilation workers: $(sprint(Base.showerror, err))"
                end
                empty!(compile_pool)
            end

            # whether the best configuration came from the warm start
            problem_rows = all_configs[(all_configs.name .== problem.name) .& (all_configs.status .== "success"), :]
            warm_best = nrow(problem_rows) > 0 && !isempty(warm_hashes) &&
                        hash_config(problem_rows[argmin(warm_time.(problem_rows.time)), :]) in warm_hashes

            # how much the measurement worker grew during the problem (see limit_heap)
            measurement_growth_mib = NaN
            if measurement_start_rss !== nothing && measurement_peak_rss[] > 0
                growth = max(0, measurement_peak_rss[] - measurement_start_rss)
                measurement_growth_seen[] = max(measurement_growth_seen[], growth)
                measurement_growth_mib = growth / 2^20
            end

            # the time accounting (see above), one line per problem
            tc_times_header = join(["problem_idx", "name", "time_limit", "excluded",
                    "excluded_worker_startup", "model_ranking", "first_measured_after", "swept",
                    "stop_latency", "workers_stopped", "not_measured", "compile_workers",
                    "compile_workers_started_before", "compile_workers_started_during",
                    "compile_workers_replaced_for_memory", "compile_workers_rss_median_mib",
                    "measurement_workers_started_before", "measurement_workers_started_during",
                    "compile_workers_stopped_for_memory", "measurement_worker_rss_mib",
                    "main_rss_mib", "nominal_compile_workers", "tc_clock", "compile_workers_recycled",
                    "compile_workers_recycled_in_place", "own_memory_mib", "measurement_growth_mib",
                    "warm_start_configs", "warm_start_best"], ",")
            # (resuming on the CSV of an older tuner, with other columns: that one is moved aside)
            if isfile(tc_times_path) && readline(tc_times_path) != tc_times_header
                mv(tc_times_path, "$(tc_times_path).other-columns"; force = true)
            end
            new_file = !isfile(tc_times_path)
            open(tc_times_path, "a") do io
                new_file && println(io, tc_times_header)
                rd(x) = round(x; digits = 2)
                println(io, join(Any[problem_idx, problem.name, rd(time_limits[problem]), rd(excluded_time),
                    rd(startup_time), rd(t_model), rd(first_measured[]), rd(swept), rd(stop_latency),
                    num_stopped_busy[], num_not_measured, compile_workers,
                    num_compilation_workers_started_before,
                    num_compilation_workers_started - num_compilation_workers_started_before,
                    num_compile_workers_replaced, rd(compile_rss_median),
                    num_measurement_workers_started_before,
                    num_measurement_workers_started - num_measurement_workers_started_before,
                    compile_workers_stopped_for_memory[], rd(measurement_worker_rss),
                    rd(worker_rss() / 2^20), nominal_compile_workers, rd(tc_clock[] - time_spent_for_problem),
                    compile_workers_recycled[], compile_workers_recycled_in_place[], rd(own_memory() / 2^20),
                    rd(measurement_growth_mib), length(warm), Int(warm_best)], ","))
            end
            println(" - excluded from the problem's time: $(prettytime(excluded_time)); first measurement " *
                    "after $(prettytime(first_measured[])) of its time (see $(basename(tc_times_path)))")
        end

        # Remove any other workers (the measurement worker and the compilation workers serve the
        # next problem too)
        if workers() != [myid()]
            for worker in workers()
                (worker == measurement_worker[] || worker in compile_pool || worker == saver[]) && continue
                try
                    rmprocs(worker; waitfor=30)
                catch err
                    log = sprint(Base.showerror, err) * sprint(Base.show_backtrace, catch_backtrace())
                    @error "Failed to stop worker $worker\n$log"
                end
            end
        end
    end

    # the measurement and compilation workers outlived their problems: remove them now
    stop_saver()
    leftover = filter(w -> w in workers(), vcat(compile_pool,
                      measurement_worker[] === nothing ? Int[] : [measurement_worker[]]))
    if !isempty(leftover)
        try
            rmprocs(leftover; waitfor=30)
        catch err
            @error "Failed to stop the workers: $(sprint(Base.showerror, err))"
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
        compile_phase3_ahead(all_configs; kernel_cache_run)
        best_configs = let
            worker = addworkers(1; tag="best-configs-benchmarker")[1]
            try
                remotecall_fetch(worker) do
                    benchmark_configs(all_configs; kernel_cache_run)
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
