# Sustained throughput under the GPU's power limit, against cuTENSOR (tuning/p35-sustained.sh runs
# it on a GPU machine).
#
# The tuner measures peak speed: locked clocks, a pause before every run, runs only while the GPU
# does not throttle (wait_if_throttling), and the minimum of several runs. Under a long load the
# GPU heats up and reaches its power limit, and its clock drops as far as the kernel's power draw
# demands; a kernel that is faster at a fixed clock but draws more power can then be slower. This
# test runs each TC's best configuration of a sweep, and cuTENSOR with its own choice of
# algorithm, back to back with the clocks as the GPU sets them (NVIDIA's fixed-power method, see
# the CUTLASS GEMM measurement guidelines): a warm-up until the power draw settles, then
# GK_SU_SECONDS of batches of calls, each batch timed with CUDA events and followed by a sample
# of the SM clock, power, temperature and throttle reasons (NVML). Between the two, the GPU cools
# down to near the temperature it started at; which goes first alternates per TC. The inputs are
# random in [-1, 1] (power depends on the data; GK_SU_FILL=unit keeps the tuner's [0, 1)).
#
# usage, from the tuning folder, the GPU to itself, clocks NOT locked:
#     GK_SCRIPT=sustained-test.jl GK_SU_SWEEP=<sweep folder> GK_SU_OUT=<folder> bash tune.sh -u
# GK_SU_SWEEP: a sweep's folder with best-configs.bin; GK_SU_TCS: TCCG numbers (default all);
# GK_SU_SECONDS: measured seconds per implementation and TC (default 30); GK_SU_WARMUP: at most
# that many seconds of warm-up (default 30; at least 5); GK_SU_COOL: at most that many seconds of
# cool-down (default 90); GK_SU_BATCH: seconds per timed batch (default 0.05).
# Writes sustained-samples.csv (every batch), sustained.csv (per TC and implementation) and
# sustained-summary.txt in GK_SU_OUT.

using Serialization, DataFrames, Printf, Statistics

ENV["GK_PROBLEMS"] = ""
src = read(joinpath(@__DIR__, "tune.jl"), String)
call = "if !isinteractive() && myid() == 1\n    main()\nend"
occursin(call, src) || error("tune.jl no longer ends with its usual call of main(): update sustained-test.jl")
include_string(Main, replace(src, call => ""), joinpath(@__DIR__, "tune.jl"))
using .Configs: padded_view, pad_extents, padding_multiples
const cuTENSOR = Configs.cuTENSOR

const SU_OUT = get(ENV, "GK_SU_OUT", pwd())
mkpath(SU_OUT)
const SU_SWEEP = get(ENV, "GK_SU_SWEEP", "")
const SU_SECONDS = parse(Float64, get(ENV, "GK_SU_SECONDS", "30"))
const SU_WARMUP = max(5.0, parse(Float64, get(ENV, "GK_SU_WARMUP", "30")))
const SU_COOL = parse(Float64, get(ENV, "GK_SU_COOL", "90"))
const SU_BATCH = parse(Float64, get(ENV, "GK_SU_BATCH", "0.05"))
const SU_UNIT_FILL = get(ENV, "GK_SU_FILL", "") == "unit"
const SU_TCS = (s = strip(get(ENV, "GK_SU_TCS", "all")); s == "all" ? collect(1:48) : [parse(Int, x) for x in split(s, ',')])

GemmKernels.KERNEL_CACHE_DIR[] = mktempdir()
const PROBLEMS = generate_problems()
const DEV = NVML.Device(parent_uuid(device()))
const SUMMARY = open(joinpath(SU_OUT, "sustained-summary.txt"), "a")
say(msg) = (println(msg); println(SUMMARY, msg); flush(SUMMARY); flush(stdout))

# one NVML sample: SM clock (MHz), power (W), temperature (°C), and whether the GPU throttles for
# power or heat
function sample()
    clock = Float64(get(NVML.clock_info(DEV), :sm, NaN))
    power = Float64(NVML.power_usage(DEV))
    temp = Float64(NVML.temperature(DEV))
    cer = NVML.clock_event_reasons(DEV)
    (; clock, power, temp, power_cap = cer.sw_power_cap || cer.hw_power_brake, thermal = cer.sw_thermal || cer.hw_thermal || cer.hw_slow)
end

# inputs: random in [-1, 1] over the logical elements of an operand (`x`: its view)
fill_inputs!(x) = SU_UNIT_FILL || (x .= 2 .* x .- 1)

# batches of `run` back to back: warm-up until the power draw settles, then SU_SECONDS of batches,
# each timed (CUDA events) and sampled; returns the samples
function sustain(run, label, tc, rows)
    run(); CUDA.synchronize()
    t1 = CUDA.@elapsed run()
    n = max(1, round(Int, SU_BATCH / max(t1, 1e-7)))
    # warm-up: until the power of 1-second windows changes by less than 2% three times in a row
    t0 = time(); last_power = NaN; steady = 0
    while time() - t0 < SU_WARMUP
        powers = Float64[]
        tw = time()
        while time() - tw < 1.0
            CUDA.@elapsed (for _ in 1:n; run(); end)
            push!(powers, sample().power)
        end
        p = mean(powers)
        steady = abs(p - last_power) < 0.02 * p ? steady + 1 : 0
        last_power = p
        time() - t0 >= 5 && steady >= 3 && break
    end
    warmup = time() - t0
    # measure
    samples = NamedTuple[]
    t0 = time()
    while time() - t0 < SU_SECONDS
        t = CUDA.@elapsed (for _ in 1:n; run(); end)
        s = sample()
        push!(samples, (; t_call = t / n, s...))
        push!(rows, (tc, label, time() - t0, t / n * 1e6, s.clock, s.power, s.temp, s.power_cap, s.thermal))
    end
    return samples, warmup, n
end

# down to near the temperature the GPU had before (at most SU_COOL seconds)
function cool_down(target)
    t0 = time()
    while time() - t0 < SU_COOL && sample().temp > target + 3
        sleep(2)
    end
end

function setup_ours(problem, data, config)
    params = create_params(config)
    initialize_data(problem, data...; params...)
    padded = pad_extents(problem.extents, problem.modes,
                         padding_multiples(params.BLOCK_M, params.BLOCK_N, params.BLOCK_K, params.EDGE))
    for (x, i) in ((data[1], 2), (data[2], 3))
        v = padded_view(x, padded[problem.modes[i]])
        fill_inputs!(view(v, map(n -> 1:n, problem.extents[problem.modes[i]])...))
    end
    args = prepare(problem, data...; params...)
    return () -> execute(problem, data...; args...)
end

function setup_cutensor(problem, data)
    a = padded_view(data[1], problem.extents[problem.modes[2]])
    b = padded_view(data[2], problem.extents[problem.modes[3]])
    c = padded_view(data[3], problem.extents[problem.modes[1]])
    d = padded_view(data[4], problem.extents[problem.modes[1]])
    initialize_data(problem, a, b, c, d)
    fill_inputs!(a); fill_inputs!(b)
    id = cuTENSOR.CUTENSOR_OP_IDENTITY
    plan = cuTENSOR.plan_contraction(a, problem.modes[2], id, b, problem.modes[3], id, d, problem.modes[1], id, id;
                                     algo = cuTENSOR.CUTENSOR_ALGO_DEFAULT, compute_type = problem.accumulate_type)
    return () -> cuTENSOR.contract!(plan, problem.alpha, a, b, problem.beta, d)
end

function main_sustained()
    best = deserialize(joinpath(SU_SWEEP, "best-configs.bin"))
    sample_rows = DataFrame(tc = Int[], impl = String[], t_s = Float64[], call_us = Float64[], sm_mhz = Float64[],
                            power_w = Float64[], temp_c = Float64[], power_cap = Bool[], thermal = Bool[])
    rows = DataFrame(tc = Int[], impl = String[], peak_us = Union{Float64,Missing}[], median_us = Float64[],
                     p90_us = Float64[], sm_mhz = Float64[], power_w = Float64[], temp_c = Float64[],
                     power_capped = Float64[], thermal = Float64[], energy_mj = Float64[], warmup_s = Float64[])
    say("== $(Dates.now()) sustained throughput on $(name(device())), sweep $SU_SWEEP, $(SU_SECONDS) s per implementation, " *
        "inputs in $(SU_UNIT_FILL ? "[0, 1)" : "[-1, 1]")")
    ratios_peak, ratios_sustained, ratios_energy = Float64[], Float64[], Float64[]
    for (k, i) in enumerate(SU_TCS)
        problem = PROBLEMS[i]
        rowsel = select_configs(best, problem)
        nrow(rowsel) == 0 && (say("   TC$i: no best configuration in the sweep"); continue)
        config = first(eachrow(rowsel))
        data = allocate_data(problem)
        start_temp = sample().temp
        result = Dict{String, Any}()
        for impl in (isodd(k) ? ("ours", "cuTENSOR") : ("cuTENSOR", "ours"))
            try
                run = impl == "ours" ? setup_ours(problem, data, config) : setup_cutensor(problem, data)
                samples, warmup, n = sustain(run, impl, i, sample_rows)
                ts = [s.t_call for s in samples]
                power = mean(s.power for s in samples)
                peak = impl == "ours" ? minimum(config.gemmkernels_times) : minimum(config.baseline_own_times)
                r = (; peak_us = 1e6 * peak, median_us = 1e6 * median(ts), p90_us = 1e6 * quantile(ts, 0.9),
                       sm_mhz = mean(s.clock for s in samples), power_w = power, temp_c = mean(s.temp for s in samples),
                       power_capped = mean(s.power_cap for s in samples), thermal = mean(s.thermal for s in samples),
                       energy_mj = 1e3 * power * median(ts), warmup_s = warmup)
                result[impl] = r
                push!(rows, (i, impl, r...))
                say(@sprintf("   TC%-2d %-8s peak %8.1f us | sustained median %8.1f us (p90 %8.1f), %5.0f MHz, %5.1f W, %4.1f °C, power-capped %3.0f%%, %.3f mJ per contraction (warm-up %.0f s, %d calls a batch)",
                             i, impl, r.peak_us, r.median_us, r.p90_us, r.sm_mhz, r.power_w, r.temp_c, 100 * r.power_capped, r.energy_mj, warmup, n))
            catch err
                say("   TC$i $impl: failed: $(first(split(sprint(showerror, err), '\n')))")
            end
            cool_down(start_temp)
        end
        if haskey(result, "ours") && haskey(result, "cuTENSOR")
            o, c = result["ours"], result["cuTENSOR"]
            push!(ratios_peak, c.peak_us / o.peak_us)
            push!(ratios_sustained, c.median_us / o.median_us)
            push!(ratios_energy, c.energy_mj / o.energy_mj)
            say(@sprintf("   TC%-2d ours at %.1f%% of cuTENSOR's speed at peak, %.1f%% sustained; %.1f%% of its energy per contraction",
                         i, 100 * c.peak_us / o.peak_us, 100 * c.median_us / o.median_us, 100 * o.energy_mj / c.energy_mj))
        end
        foreach(CUDA.unsafe_free!, data)
        CUDA.reclaim()
        CSV_write(joinpath(SU_OUT, "sustained.csv"), rows)
        CSV_write(joinpath(SU_OUT, "sustained-samples.csv"), sample_rows)
    end
    gm(x) = isempty(x) ? NaN : 100 * exp(mean(log.(x)))
    say(@sprintf("== ours against cuTENSOR (geometric means over %d TCs): %.1f%% of its speed at peak (the sweep), %.1f%% sustained; %.1f%% of its energy per contraction",
                 length(ratios_peak), gm(ratios_peak), gm(ratios_sustained), 100 / gm(ratios_energy) * 100))
end

function CSV_write(path, df)
    open(path, "w") do io
        println(io, join(names(df), ','))
        for row in eachrow(df)
            println(io, join([ismissing(v) ? "" : string(v) for v in row], ','))
        end
    end
end

main_sustained()
say("== $(Dates.now()) done")
close(SUMMARY)
