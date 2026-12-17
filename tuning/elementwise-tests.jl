# Tests of the kernels' flexibility with element-wise operations, and with another semiring,
# against cuTENSOR (tuning/p34-elementwise.sh runs them on a GPU machine):
#
#   A. Fusion: every TCCG contraction with the best configuration of a sweep, without an
#      operation, with ReLU and with Leaky ReLU on A, B and D. Our kernels apply them as they go;
#      cuTENSOR either fuses them into its contraction (where it can; tried, and recorded when it
#      refuses) or runs them as separate element-wise kernels before and after it (ReLU with its
#      own element-wise operations). Also a lower bound for any implementation with separate
#      passes: cuTENSOR's plain contraction plus a copy of the operands the operations apply to.
#   B. A cost ladder: operations of increasing cost (ReLU, Leaky ReLU, ReLU6, SiLU, GELU) on A
#      only (applied every time a warp loads a fragment) or on D only (once per output element),
#      on a few contractions.
#   C. Does the best configuration stay the best with an operation? The best GK_EW_TOP
#      configurations of the sweep (by their time in it), timed without and with operations.
#   E. The ladder of the paper's experiment "Element-wise operations at scale": scale, ReLU, Leaky ReLU,
#      GELU, SiLU and exp(-|x|) on A only and on D only, on 8 contractions of different shapes; ours with
#      the sweep's best configuration and its GK_EW_TOP_E (50) fastest others re-timed with each
#      operation (tuned without and with it), cuTENSOR with separate passes and the lower bound.
#      Not among the default tests (several hours); resumes per TC.
#   F. For E's contractions and operations, cuTENSOR at its strongest: its fastest algorithm, scale
#      folded into alpha, ReLU, Leaky ReLU and SiLU as single cuTENSOR element-wise operations,
#      GELU and exp(-|x|) as broadcasts. Minutes; not among the default tests (it changes
#      cuTENSOR.jl's is_unary for the rest of the process: run it on its own).
#   D. Another semiring: the (+, max) contraction, D = max over k of A + B, with our kernels on
#      CUDA cores (GemmKernels.Operator.TropicalFPUOp, a few block shapes), against a straightforward CUDA.jl
#      implementation (the operands permuted into matrices, a kernel with a thread per output
#      element, and the result permuted back). cuTENSOR has no such contraction.
#
# Every result is checked: against cuTENSOR applying the operations as separate kernels
# (A, B, C), or against the CUDA.jl implementation (D).
#
# usage, from the tuning folder, with the GPU to itself (tune.sh locks the clocks):
#     GK_SCRIPT=elementwise-tests.jl GK_EW_SWEEP=<sweep folder> GK_EW_OUT=<folder> bash tune.sh -s
# GK_EW_SWEEP: a sweep's folder, with best-configs.bin (A, B, C) and configs.arrow (C).
# GK_EW_TESTS: which tests (default A,B,C,D); GK_EW_TCS_A (default all), GK_EW_TCS_B and
# GK_EW_TCS_C (default 1,9,12,20,31), GK_EW_TCS_D (default 1,9,12,13,31): TCCG numbers;
# GK_EW_TOP: configurations per TC in C (default 10); GK_EW_OPS_C: the operations in C
# (default none,silu@A,gelu@D); GK_EW_SAMPLES: timed runs per measurement (default 15);
# GK_FLUSH_L2 (as tune.jl: 0, dirty or clean): the L2 flushed before every timed run;
# E: GK_EW_TCS_E (default 1,5,7,9,12,14,20,31), GK_EW_OPS_E (default scale,relu,leaky_relu,gelu,
# silu,expneg), GK_EW_TOP_E (default 50), GK_EW_CANDIDATES (a sweep's folder with configs.arrow,
# default GK_EW_SWEEP), GK_EW_COMPILE_WORKERS (processes compiling E's kernels in parallel; default
# half the CPU threads less one, at most 8; 0: none).
# Writes elementwise-<test>.csv per test and a summary (elementwise-summary.txt) in GK_EW_OUT.

using Serialization, DataFrames, Printf, Statistics
import Arrow

# all 48 contractions, whatever GK_PROBLEMS says (the tests select their own)
ENV["GK_PROBLEMS"] = ""

# load tune.jl's functions without starting a sweep (as rebenchmark.jl does)
src = read(joinpath(@__DIR__, "tune.jl"), String)
call = "if !isinteractive() && myid() == 1\n    main()\nend"
occursin(call, src) || error("tune.jl no longer ends with its usual call of main(): update elementwise-tests.jl")
include_string(Main, replace(src, call => ""), joinpath(@__DIR__, "tune.jl"))

# configs.jl's helpers (module Configs; prepare, verify and the like are exported, these are not)
using .Configs: elementwise_functions, ew_relu, padded_view, pad_extents, padding_multiples
const cuTENSOR = Configs.cuTENSOR

const EW_OUT = get(ENV, "GK_EW_OUT", pwd())
mkpath(EW_OUT)
const EW_SWEEP = get(ENV, "GK_EW_SWEEP", "")
const EW_TESTS = split(get(ENV, "GK_EW_TESTS", "A,B,C,D"), ',')
const EW_SAMPLES = parse(Int, get(ENV, "GK_EW_SAMPLES", "15"))
tc_list(var, default) = (s = strip(get(ENV, var, default)); s == "all" ? collect(1:48) : [parse(Int, x) for x in split(s, ',')])

# a kernel cache of this run's own, deleted when Julia exits (every operation is another kernel)
GemmKernels.KERNEL_CACHE_DIR[] = mktempdir()

const PROBLEMS = generate_problems()
const SUMMARY = open(joinpath(EW_OUT, "elementwise-summary.txt"), "a")
say(msg) = (println(msg); println(SUMMARY, msg); flush(SUMMARY); flush(stdout))
us(t) = t === nothing ? "-" : @sprintf("%.1f", 1e6 * t)
pct(t, base) = (t === nothing || base === nothing) ? "-" : @sprintf("%+.1f%%", 100 * (t / base - 1))
geopct(ratios) = isempty(ratios) ? "-" : @sprintf("%+.1f%%", 100 * (exp(mean(log.(ratios))) - 1))

# the shortest time of the kernels f runs (CUDA.@profile, as the tuner), after a warm-up run;
# with GK_FLUSH_L2 (as tune.jl: dirty or clean), the L2 is flushed before every timed run, untimed
function timeit(f)
    flush_l2()
    f()
    CUDA.synchronize()
    times = Float64[]
    for _ in 1:EW_SAMPLES
        wait_if_throttling()
        flush_l2()
        prof = CUDA.@profile concurrent=false f()
        push!(times, device_time(prof))
    end
    return minimum(times)
end

operand_extents(problem, i) = problem.extents[problem.modes[i]]
views(problem, data) = (padded_view(data[1], operand_extents(problem, 2)), padded_view(data[2], operand_extents(problem, 3)),
                        padded_view(data[3], operand_extents(problem, 1)), padded_view(data[4], operand_extents(problem, 1)))

# Inputs in [-1, 1] rather than initialize_data's [0, 1): on positive inputs ReLU and Leaky ReLU
# change nothing, so neither the check nor the work they do would show whether they were applied
# (p34's first run, 8 December 2026). `a` and `b`: the logical elements of A and B.
center!(x) = (x .= 2 .* x .- 1)
# the result against the expected one, over the whole tensor (with inputs of both signs, single
# elements near zero differ by more than a relative tolerance between summation orders)
close_enough(ref, result) = isapprox(Float32.(ref), Float32.(result); rtol = 1e-2)
# initialize_data with a configuration's padding, then the logical elements of A and B centered
function initialize_padded!(problem, data, params)
    initialize_data(problem, data...; params...)
    padded = pad_extents(problem.extents, problem.modes,
                         padding_multiples(params.BLOCK_M, params.BLOCK_N, params.BLOCK_K, params.EDGE))
    for (x, i) in ((data[1], 2), (data[2], 3))
        v = padded_view(x, padded[problem.modes[i]])
        center!(view(v, map(n -> 1:n, operand_extents(problem, i))...))
    end
end

# the expected result: cuTENSOR (GETT), with the operations as separate element-wise kernels
function reference(problem, data, spec)
    op_a, op_b, _, op_d = elementwise_functions(spec)
    a, b, c, d = views(problem, data)
    initialize_data(problem, a, b, c, d)
    center!(a); center!(b)
    op_a === identity || (a .= op_a.(a))
    op_b === identity || (b .= op_b.(b))
    copy!(d, c)
    plan = cuTENSOR.plan_contraction(a, problem.modes[2], cuTENSOR.CUTENSOR_OP_IDENTITY,
                                     b, problem.modes[3], cuTENSOR.CUTENSOR_OP_IDENTITY,
                                     d, problem.modes[1], cuTENSOR.CUTENSOR_OP_IDENTITY, cuTENSOR.CUTENSOR_OP_IDENTITY;
                                     algo = cuTENSOR.CUTENSOR_ALGO_GETT, compute_type = problem.accumulate_type)
    cuTENSOR.contract!(plan, problem.alpha, a, b, problem.beta, d)
    op_d === identity || (d .= op_d.(d))
    return Array(d)
end

# our kernel with a configuration and operations: (time, correct) or (nothing, error message)
function time_ours(problem, data, config, spec, ref)
    try
        params = create_params(config)
        initialize_padded!(problem, data, params)
        args = prepare(problem, data...; params..., elementwise_op = spec)
        run = () -> execute(problem, data...; args...)
        run()
        ok = close_enough(ref, Array(args.data_d))
        return timeit(run), ok
    catch err
        return nothing, first(split(sprint(showerror, err), '\n'))
    end
end

# cuTENSOR (its own choice of algorithm): fused, the operations inside the contraction (only
# ReLU is a cuTENSOR operator; refused operations are recorded), or not, as separate
# element-wise kernels before and after it, into other buffers (so that the inputs stay).
# Returns (time, correct, copy time): the copy time is that of copying the operands that the
# operations apply to (A, B and/or D) once, as fast as the GPU copies; the plain contraction's
# time plus this is a lower bound for any implementation with separate passes.
function time_cutensor(problem, data, spec, ref; fused::Bool)
    op_a, op_b, _, op_d = elementwise_functions(spec)
    a, b, c, d = views(problem, data)
    initialize_data(problem, a, b, c, d)
    center!(a); center!(b)
    copy!(d, c)
    id = cuTENSOR.CUTENSOR_OP_IDENTITY
    try
        if fused
            # (cuTENSOR's contractions have no operator on the output D: cuTENSOR.jl's opOut is
            # not passed on to cutensorCreateContraction, so it would be silently ignored)
            op_d === identity || error("cuTENSOR's contractions have no operator on D")
            cut_op = f -> f === identity ? id : f === ew_relu ? cuTENSOR.CUTENSOR_OP_RELU :
                          error("cuTENSOR has no operator for $f")
            plan = cuTENSOR.plan_contraction(a, problem.modes[2], cut_op(op_a), b, problem.modes[3], cut_op(op_b),
                                             d, problem.modes[1], id, id;
                                             algo = cuTENSOR.CUTENSOR_ALGO_DEFAULT, compute_type = problem.accumulate_type)
            run_fused = () -> cuTENSOR.contract!(plan, problem.alpha, a, b, problem.beta, d)
            run_fused()
            ok = close_enough(ref, Array(d))
            return timeit(run_fused), ok, nothing
        else
            # An operation that is one of cuTENSOR's unary operators (ReLU) is applied by cuTENSOR,
            # with an element-wise permutation (CUTENSOR_OP_RELU, the identity permutation; out of
            # place, as cuTENSOR requires): it runs as fast as a copy of the data (97-100% on an
            # RTX 2080 Ti and an RTX 4070, p142), a broadcast at 74-85%. Other operations are
            # broadcasts over the operands' memory as flat, contiguous vectors (over the reshaped
            # views they run several times slower: p34, 8 December 2026), A and B into copies,
            # D in place. The copies have the operands' layout.
            flat = (x, v) -> view(x, 1:length(v))
            buf_a = op_a === identity ? nothing : similar(data[1])
            buf_b = op_b === identity ? nothing : similar(data[2])
            buf_d = op_d === identity ? nothing : similar(data[4])
            a2 = buf_a === nothing ? a : padded_view(buf_a, operand_extents(problem, 2))
            b2 = buf_b === nothing ? b : padded_view(buf_b, operand_extents(problem, 3))
            d2 = buf_d === nothing ? d : padded_view(buf_d, operand_extents(problem, 1))
            af, bf, df = flat(data[1], a), flat(data[2], b), flat(data[4], d)
            a2f = buf_a === nothing ? af : flat(buf_a, a)
            b2f = buf_b === nothing ? bf : flat(buf_b, b)
            d2f = buf_d === nothing ? df : flat(buf_d, d)
            relu_plan(x, y, modes) = cuTENSOR.plan_permutation(x, modes, cuTENSOR.CUTENSOR_OP_RELU, y, modes)
            pass_a = op_a === identity ? () -> nothing :
                     op_a === ew_relu ? (plan_a = relu_plan(a, a2, problem.modes[2]); () -> cuTENSOR.permute!(plan_a, 1, a, a2)) :
                     () -> (a2f .= op_a.(af))
            pass_b = op_b === identity ? () -> nothing :
                     op_b === ew_relu ? (plan_b = relu_plan(b, b2, problem.modes[3]); () -> cuTENSOR.permute!(plan_b, 1, b, b2)) :
                     () -> (b2f .= op_b.(bf))
            # D: cuTENSOR's permutation into the copy, which then holds the result; a broadcast in place
            result = op_d === ew_relu ? d2 : d
            pass_d = op_d === identity ? () -> nothing :
                     op_d === ew_relu ? (plan_d = relu_plan(d, d2, problem.modes[1]); () -> cuTENSOR.permute!(plan_d, 1, d, d2)) :
                     () -> (df .= op_d.(df))
            plan = cuTENSOR.plan_contraction(a2, problem.modes[2], id, b2, problem.modes[3], id,
                                             d, problem.modes[1], id, id;
                                             algo = cuTENSOR.CUTENSOR_ALGO_DEFAULT, compute_type = problem.accumulate_type)
            run_unfused = () -> begin
                pass_a()
                pass_b()
                cuTENSOR.contract!(plan, problem.alpha, a2, b2, problem.beta, d)
                pass_d()
            end
            run_unfused()
            ok = close_enough(ref, Array(result))
            t = timeit(run_unfused)
            # the lower bound's copies (into the same buffers, whose content no longer matters)
            copies = () -> begin
                buf_a === nothing || copyto!(a2f, af)
                buf_b === nothing || copyto!(b2f, bf)
                buf_d === nothing || copyto!(d2f, df)
            end
            t_copy = spec == "none" ? 0.0 : timeit(copies)
            foreach(x -> x === nothing || CUDA.unsafe_free!(x), (buf_a, buf_b, buf_d))
            return t, ok, t_copy
        end
    catch err
        return nothing, first(split(sprint(showerror, err), '\n')), nothing
    end
end

function load_best_configs()
    path = joinpath(EW_SWEEP, "best-configs.bin")
    isfile(path) || error("$path not found: GK_EW_SWEEP must be a sweep's folder")
    return deserialize(path)
end
best_config(best, problem) = (rows = select_configs(best, problem); nrow(rows) == 0 ? nothing : first(eachrow(rows)))
free_data(data) = foreach(CUDA.unsafe_free!, data)

# A and B: time our kernel and cuTENSOR for a list of operations, per TC
function operations_test(name, tcs, specs; fused_cutensor::Bool)
    best = load_best_configs()
    rows = DataFrame(tc = Int[], spec = String[], ours_us = Union{Float64,Missing}[], ours_ok = String[],
                     cut_unfused_us = Union{Float64,Missing}[], cut_unfused_ok = String[],
                     cut_fused_us = Union{Float64,Missing}[], cut_fused_ok = String[],
                     cut_bound_us = Union{Float64,Missing}[])
    tomissing(t) = t === nothing ? missing : 1e6 * t
    for i in tcs
        problem = PROBLEMS[i]
        config = best_config(best, problem)
        config === nothing && (say("   TC$i: no best configuration in the sweep"); continue)
        data = allocate_data(problem)
        base_ours = base_cut = nothing
        for spec in specs
            ref = reference(problem, data, spec)
            t_ours, ok_ours = time_ours(problem, data, config, spec, ref)
            t_cut, ok_cut, t_copy = time_cutensor(problem, data, spec, ref; fused = false)
            t_fused, ok_fused = fused_cutensor && spec != "none" ? time_cutensor(problem, data, spec, ref; fused = true) :
                                                                  (nothing, "not tried")
            spec == "none" && (base_ours = t_ours; base_cut = t_cut)
            # the lower bound for cuTENSOR with separate passes: its plain contraction and a copy
            t_bound = (base_cut === nothing || t_copy === nothing) ? nothing : base_cut + t_copy
            push!(rows, (i, spec, tomissing(t_ours), string(ok_ours), tomissing(t_cut), string(ok_cut),
                         tomissing(t_fused), string(ok_fused), tomissing(t_bound)))
            say(@sprintf("   TC%-2d %-16s ours %9s us %8s (%s) | cuTENSOR separate %9s us %8s (%s)%s%s", i, spec,
                         us(t_ours), pct(t_ours, base_ours), ok_ours, us(t_cut), pct(t_cut, base_cut), ok_cut,
                         spec != "none" ? " | bound $(us(t_bound)) us $(pct(t_bound, base_cut))" : "",
                         fused_cutensor && spec != "none" ? " | fused $(us(t_fused)) us $(pct(t_fused, base_cut)) ($ok_fused)" : ""))
        end
        free_data(data)
        CUDA.reclaim()
    end
    CSV_write(joinpath(EW_OUT, "elementwise-$name.csv"), rows)
    # geometric means of the overhead of each operation, over the TCs where all of it worked
    for spec in specs
        spec == "none" && continue
        r_ours, r_cut, r_fused, r_bound = Float64[], Float64[], Float64[], Float64[]
        for i in unique(rows.tc)
            base = rows[(rows.tc .== i) .& (rows.spec .== "none"), :]
            this = rows[(rows.tc .== i) .& (rows.spec .== spec), :]
            (nrow(base) == 1 && nrow(this) == 1) || continue
            b, t = base[1, :], this[1, :]
            !ismissing(b.ours_us) && !ismissing(t.ours_us) && t.ours_ok == "true" && push!(r_ours, t.ours_us / b.ours_us)
            !ismissing(b.cut_unfused_us) && !ismissing(t.cut_unfused_us) && t.cut_unfused_ok == "true" &&
                push!(r_cut, t.cut_unfused_us / b.cut_unfused_us)
            !ismissing(b.cut_unfused_us) && !ismissing(t.cut_fused_us) && t.cut_fused_ok == "true" &&
                push!(r_fused, t.cut_fused_us / b.cut_unfused_us)
            !ismissing(b.cut_unfused_us) && !ismissing(t.cut_bound_us) && push!(r_bound, t.cut_bound_us / b.cut_unfused_us)
        end
        say("   $name, $spec: ours $(geopct(r_ours)) ($(length(r_ours)) TCs), cuTENSOR with separate kernels " *
            "$(geopct(r_cut)) ($(length(r_cut))), lower bound for separate passes $(geopct(r_bound)) ($(length(r_bound)))" *
            (fused_cutensor ? ", cuTENSOR fused $(geopct(r_fused)) ($(length(r_fused)))" : ""))
    end
    return rows
end

# a DataFrame as CSV, without a CSV package
function CSV_write(path, df)
    open(path, "w") do io
        println(io, join(names(df), ','))
        for row in eachrow(df)
            println(io, join([ismissing(v) ? "" : (v isa AbstractString && occursin(r"[,\"]", v) ? "\"" * replace(v, "\"" => "'") * "\"" : string(v))
                              for v in row], ','))
        end
    end
end

# C: the best configurations of the sweep, timed without and with operations
function ranking_test(tcs, specs, top)
    path = joinpath(EW_SWEEP, "configs.arrow")
    isfile(path) || error("$path not found: GK_EW_SWEEP must be a sweep's folder")
    configs = copy(DataFrame(Arrow.Table(path)))
    for col in names(configs)
        eltype(configs[!, col]) <: SubArray && (configs[!, col] = map(Vector, configs[!, col]))
    end
    configs = configs[configs.status .== "success", :]
    configs.t = [v isa AbstractVector ? (isempty(v) ? Inf : minimum(v)) : Float64(v) for v in configs.time]
    rows = DataFrame(tc = Int[], rank = Int[], config = String[], spec = String[], us = Union{Float64,Missing}[], ok = String[])
    for i in tcs
        problem = PROBLEMS[i]
        candidates = sort(select_configs(configs, problem), :t)
        nrow(candidates) == 0 && (say("   TC$i: no configurations in the sweep"); continue)
        candidates = candidates[1:min(top, nrow(candidates)), :]
        data = allocate_data(problem)
        times = Dict{String, Vector{Union{Float64,Nothing}}}()
        for spec in specs
            ref = reference(problem, data, spec)
            times[spec] = Union{Float64,Nothing}[]
            for (rank, config) in enumerate(eachrow(candidates))
                t, ok = time_ours(problem, data, config, spec, ref)
                push!(times[spec], ok == true ? t : nothing)
                push!(rows, (i, rank, repr_row(config), spec, t === nothing ? missing : 1e6 * t, string(ok)))
            end
        end
        free_data(data)
        CUDA.reclaim()
        # per operation: which configuration is the best with it, and what the best without it loses
        base = times["none"]
        best_none = findmin(x -> x === nothing ? Inf : x, base)[2]
        say("   TC$i: best without an operation: rank $best_none of the sweep ($(us(base[best_none])) us)")
        for spec in specs
            spec == "none" && continue
            ts = times[spec]
            best_spec = findmin(x -> x === nothing ? Inf : x, ts)[2]
            valid = [k for k in eachindex(ts) if ts[k] !== nothing && base[k] !== nothing]
            # Spearman's rank correlation of the times without and with the operation
            rk = v -> invperm(sortperm(v))
            ρ = length(valid) > 2 ? cor(Float64.(rk([base[k] for k in valid])), Float64.(rk([ts[k] for k in valid]))) : NaN
            say(@sprintf("      %-10s best: rank %d (%s us); the best without the operation takes %s us with it (%s); rank correlation %.2f",
                         spec, best_spec, us(ts[best_spec]), us(ts[best_none]), pct(ts[best_none], ts[best_spec]), ρ))
        end
    end
    CSV_write(joinpath(EW_OUT, "elementwise-C.csv"), rows)
    return rows
end

# E: the ladder of operations of the paper's experiment "Element-wise operations at scale": per TC,
# operations of increasing cost on A only and on D only, for our kernels with the candidates of a
# sweep re-timed with each operation ("tuned with the operation": the best candidate with it;
# "tuned without": the best candidate without any operation, timed with it), and for cuTENSOR with
# separate passes (and the lower bound for any separate passes). The candidates: the sweep's best
# configuration (best-configs.bin in GK_EW_SWEEP) and the GK_EW_TOP_E (default 50) fastest
# configurations of a configs.arrow (in GK_EW_CANDIDATES, default GK_EW_SWEEP). Every result is
# checked. Rows go to elementwise-E.csv (ours) and elementwise-E-cutensor.csv as they come; a TC
# that is complete (elementwise-E-done.txt) is not run again, so an interrupted run can resume.
function load_candidates(problem, best, configs, top)
    rows = Any[]
    seen = Set{String}()
    b = best_config(best, problem)
    b === nothing || (push!(rows, b); push!(seen, repr_row(b)))
    candidates = sort(select_configs(configs, problem), :t)
    for config in eachrow(candidates)
        length(rows) > top && break
        r = repr_row(config)
        r in seen && continue
        push!(rows, config); push!(seen, r)
    end
    return rows
end

function append_csv(path, header, row)
    isfile(path) || open(io -> println(io, header), path, "w")
    open(io -> println(io, join(row, ',')), path, "a")
end

# Compiling E's kernels in parallel (17 December 2026): compiling a configuration with an
# operation takes seconds on the CPU, timing it milliseconds on the GPU. So before a TC is timed,
# GK_EW_COMPILE_WORKERS worker processes (default: half the CPU threads less one, at most 8)
# compile all its kernels into this run's kernel cache, from which the timing then loads them.
# The workers load tune.jl (as the tuner's own workers do) and have the GPU too (to compile for
# its architecture, with the TC's operands allocated); 0 compiles in this process as before.
const EW_WORKER_CODE = quote
    const EW_WORKER_PROBLEMS = generate_problems()
    const EW_WORKER_DATA = Ref{Any}(nothing)
    # compile (prepare) a configuration with an operation; true, or the error's first line
    function ew_compile(i, config, spec)
        try
            d = EW_WORKER_DATA[]
            if d === nothing || d[1] != i
                d === nothing || foreach(CUDA.unsafe_free!, d[2])
                EW_WORKER_DATA[] = nothing
                GC.gc(); CUDA.reclaim()
                EW_WORKER_DATA[] = d = (i, allocate_data(EW_WORKER_PROBLEMS[i]))
            end
            params = create_params(config)
            prepare(EW_WORKER_PROBLEMS[i], d[2]...; params..., elementwise_op = spec)
            return true
        catch err
            return first(split(sprint(showerror, err), '\n'))
        end
    end
end
const EW_COMPILE_WORKERS = parse(Int, get(ENV, "GK_EW_COMPILE_WORKERS", string(clamp(Sys.CPU_THREADS ÷ 2 - 1, 0, 8))))
# Every worker allocates the TC's operands on the GPU, next to its CUDA context, and this process
# needs room for its own operands, cuTENSOR's copies and the L2 flush: as many workers as fit
# (on hydor's 11 GB, TC7's operands did not fit 5 times, 17 December 2026). They are started for
# one TC and stopped once its kernels are compiled, which frees all their memory again.
function compile_workers_that_fit(data)
    EW_COMPILE_WORKERS <= 0 && return 0
    bytes = sum(sizeof, data)
    room = CUDA.available_memory() - 2 * bytes - (1 << 30)
    return clamp(floor(Int, room / (bytes + 700 * (1 << 20))), 0, EW_COMPILE_WORKERS)
end
function start_compile_workers(n)
    n <= 0 && return Int[]
    cache = GemmKernels.KERNEL_CACHE_DIR[]
    procs = addprocs(n; exeflags = ["--project=$(Base.active_project())"],
                     env = ["JULIA_NUM_THREADS" => "1", "OPENBLAS_NUM_THREADS" => "1", "GK_PROBLEMS" => ""])
    tune = joinpath(@__DIR__, "tune.jl")
    remotecall_eval(Main, procs, :(include($tune)))
    remotecall_eval(Main, procs, :(GemmKernels.KERNEL_CACHE_DIR[] = $cache))
    remotecall_eval(Main, procs, EW_WORKER_CODE)
    return procs
end
# all of a TC's kernels, compiled by the workers: (number, failures, seconds)
function compile_on_workers(workers, i, cands, specs)
    isempty(workers) && return (0, 0, 0.0)
    configs = [NamedTuple(c) for c in cands]
    jobs = [(k, spec) for spec in specs for k in eachindex(configs)]
    t0 = time()
    results = pmap(WorkerPool(workers), jobs) do (k, spec)
        Main.ew_compile(i, configs[k], spec)
    end
    return (length(jobs), count(r -> r !== true, results), time() - t0)
end

function ladder_test(tcs, specs, top)
    best = load_best_configs()
    cand_dir = get(ENV, "GK_EW_CANDIDATES", EW_SWEEP)
    path = joinpath(cand_dir, "configs.arrow")
    isfile(path) || error("$path not found: GK_EW_CANDIDATES must be a sweep's folder")
    configs = copy(DataFrame(Arrow.Table(path)))
    for col in names(configs)
        eltype(configs[!, col]) <: SubArray && (configs[!, col] = map(Vector, configs[!, col]))
    end
    configs = configs[configs.status .== "success", :]
    configs.t = [v isa AbstractVector ? (isempty(v) ? Inf : minimum(v)) : Float64(v) for v in configs.time]
    ours_csv = joinpath(EW_OUT, "elementwise-E.csv")
    cut_csv = joinpath(EW_OUT, "elementwise-E-cutensor.csv")
    done_file = joinpath(EW_OUT, "elementwise-E-done.txt")
    done = isfile(done_file) ? Set(parse.(Int, filter(!isempty, strip.(readlines(done_file))))) : Set{Int}()
    num(t) = t === nothing ? "" : @sprintf("%.2f", 1e6 * t)
    for i in tcs
        i in done && (say("   TC$i: done earlier"); continue)
        problem = PROBLEMS[i]
        cands = load_candidates(problem, best, configs, top)
        isempty(cands) && (say("   TC$i: no candidates"); continue)
        say("   TC$i: $(length(cands)) candidates (the sweep's best first), $(length(specs)) operations")
        data = allocate_data(problem)
        workers = start_compile_workers(compile_workers_that_fit(data))
        njobs, nfail, secs = compile_on_workers(workers, i, cands, specs)
        isempty(workers) || rmprocs(workers)
        njobs > 0 && say(@sprintf("   TC%d: %d kernels compiled by %d worker processes in %.0f s (%d failed to compile)",
                                  i, njobs, length(workers), secs, nfail))
        isempty(workers) && EW_COMPILE_WORKERS > 0 && say("   TC$i: compiling in this process (no room for compile workers on the GPU)")
        for spec in specs
            ref = reference(problem, data, spec)
            t_cut, ok_cut, t_copy = time_cutensor(problem, data, spec, ref; fused = false)
            append_csv(cut_csv, "tc,spec,cut_us,cut_ok,copy_us", (i, spec, num(t_cut), replace(string(ok_cut), ',' => ';'), num(t_copy)))
            for (k, config) in enumerate(cands)
                t, ok = time_ours(problem, data, config, spec, ref)
                append_csv(ours_csv, "tc,cand,spec,us,ok,config",
                           (i, k, spec, num(t), replace(string(ok), ',' => ';'), "\"" * replace(repr_row(config), '"' => "'") * "\""))
            end
            GC.gc(); CUDA.reclaim()
        end
        free_data(data)
        CUDA.reclaim()
        open(io -> println(io, i), done_file, "a")
        say("   TC$i: done")
    end
end

# the summary of E from its CSV files: per TC and operation, and geometric means per operation
function ladder_summary(specs)
    ours = Dict{Tuple{Int,String},Vector{Float64}}()   # (tc, spec) => time per candidate (NaN: failed)
    for line in readlines(joinpath(EW_OUT, "elementwise-E.csv"))[2:end]
        f = split(line, ',')
        tc, k, spec, t, ok = parse(Int, f[1]), parse(Int, f[2]), String(f[3]), f[4], f[5]
        v = get!(ours, (tc, spec), Float64[])
        while length(v) < k
            push!(v, NaN)
        end
        v[k] = (ok == "true" && !isempty(t)) ? parse(Float64, t) : NaN
    end
    cut = Dict{Tuple{Int,String},Tuple{Float64,Float64}}()
    for line in readlines(joinpath(EW_OUT, "elementwise-E-cutensor.csv"))[2:end]
        f = split(line, ',')
        cut[(parse(Int, f[1]), String(f[2]))] = (f[4] == "true" && !isempty(f[3]) ? parse(Float64, f[3]) : NaN,
                                         isempty(f[5]) ? NaN : parse(Float64, f[5]))
    end
    tcs = sort(unique(first.(collect(keys(ours)))))
    gm(v) = (w = filter(isfinite, v); isempty(w) ? "-" : @sprintf("%.2f", exp(mean(log.(w)))))
    say("== E summary: times relative to our best configuration without an operation (tuned without),")
    say("   'with': the best candidate with the operation (tuned with); regret: tuned without / tuned with;")
    say("   rho: Spearman's rank correlation of the candidates' times without and with the operation;")
    say("   cuTENSOR: separate passes and the lower bound, relative to its plain contraction; ours/cuTENSOR: speed ratio with the operation")
    agg = Dict{String,Vector{Vector{Float64}}}()
    for spec in specs
        spec == "none" && continue
        cols = [Float64[] for _ in 1:6]
        for i in tcs
            haskey(ours, (i, "none")) && haskey(ours, (i, spec)) || continue
            base, ts = ours[(i, "none")], ours[(i, spec)]
            n = min(length(base), length(ts))
            base, ts = base[1:n], ts[1:n]
            any(isfinite, base) && any(isfinite, ts) || continue
            b0 = argmin(map(x -> isfinite(x) ? x : Inf, base))
            tw = findmin(map(x -> isfinite(x) ? x : Inf, ts))[1]
            fixed = ts[b0]
            valid = [k for k in 1:n if isfinite(base[k]) && isfinite(ts[k])]
            rk = v -> invperm(sortperm(v))
            ρ = length(valid) > 2 ? cor(Float64.(rk(base[valid])), Float64.(rk(ts[valid]))) : NaN
            c_none = get(cut, (i, "none"), (NaN, NaN))[1]
            c_spec, c_copy = get(cut, (i, spec), (NaN, NaN))
            row = [fixed / base[b0], tw / base[b0], fixed / tw, c_spec / c_none, (c_none + c_copy) / c_none, c_spec / tw]
            foreach(j -> push!(cols[j], row[j]), 1:6)
            say(@sprintf("   TC%-2d %-14s tuned without %6.2fx  with %6.2fx  regret %5.2fx  rho %5.2f | cuTENSOR %5.2fx  bound %5.2fx | ours/cuTENSOR %5.2fx",
                         i, spec, row[1], row[2], row[3], ρ, row[4], row[5], row[6]))
        end
        agg[spec] = cols
    end
    say("   geometric means over the TCs:")
    for spec in specs
        spec == "none" && continue
        c = agg[spec]
        say(@sprintf("   %-14s tuned without %sx  with %sx  regret %sx | cuTENSOR %sx  bound %sx | ours/cuTENSOR %sx (%d TCs)",
                     spec, gm(c[1]), gm(c[2]), gm(c[3]), gm(c[4]), gm(c[5]), gm(c[6]), length(c[1])))
    end
end

# F: cuTENSOR at its strongest for E's ladder (no kernels of ours, so it takes minutes): per TC,
# its plain contraction with each of its algorithms (its own choice, GETT, TGETT, TTGT, and its
# own choice after more search), and, with the fastest of them, each operation done the cheapest
# way cuTENSOR offers: scale folded into the contraction's alpha (free); ReLU an element-wise
# permutation; Leaky ReLU an element-wise binary operation max(x, 0.01 x); SiLU an element-wise
# binary operation x * sigmoid(x) (cuTENSOR.jl's is_unary does not know CUTENSOR_OP_SIGMOID, so
# it is told otherwise: from then on, in this process, for every test that follows); GELU and exp(-|x|), which cuTENSOR cannot compute in
# one operation, broadcasts. All out of place (cuTENSOR does not allow its output to overlap its
# inputs); every result checked, and a cuTENSOR way that fails or is wrong falls back to a
# broadcast (recorded). Rows to elementwise-F.csv.
const F_ALGOS = [("default", :CUTENSOR_ALGO_DEFAULT), ("gett", :CUTENSOR_ALGO_GETT), ("tgett", :CUTENSOR_ALGO_TGETT),
                 ("ttgt", :CUTENSOR_ALGO_TTGT), ("default_patient", :CUTENSOR_ALGO_DEFAULT_PATIENT)]
f_binary_execute!() = isdefined(cuTENSOR, :elementwise_binary_execute!) ? cuTENSOR.elementwise_binary_execute! :
                                                                         cuTENSOR.elementwise_binary!

# the pass of an operation on x (an operand's view) into y (a view of a copy of the same layout):
# (function that runs it, how)
function f_pass(op, x, y, xf, yf, modes, cheap::Bool)
    T = eltype(x)
    if cheap && op === ew_relu
        p = cuTENSOR.plan_permutation(x, modes, cuTENSOR.CUTENSOR_OP_RELU, y, modes)
        return () -> cuTENSOR.permute!(p, 1, x, y), "cuTENSOR permutation (RELU)"
    elseif cheap && op === Configs.ew_leaky_relu
        p = cuTENSOR.plan_elementwise_binary(x, modes, cuTENSOR.CUTENSOR_OP_IDENTITY, x, modes, cuTENSOR.CUTENSOR_OP_IDENTITY,
                                             y, modes, cuTENSOR.CUTENSOR_OP_MAX)
        run = f_binary_execute!()
        return () -> run(p, 1, x, T(0.01), x, y), "cuTENSOR binary max(x, 0.01 x)"
    elseif cheap && op === Configs.ew_silu
        p = cuTENSOR.plan_elementwise_binary(x, modes, cuTENSOR.CUTENSOR_OP_IDENTITY, x, modes, cuTENSOR.CUTENSOR_OP_SIGMOID,
                                             y, modes, cuTENSOR.CUTENSOR_OP_MUL)
        run = f_binary_execute!()
        return () -> run(p, 1, x, 1, x, y), "cuTENSOR binary x * sigmoid(x)"
    else
        return () -> (yf .= op.(xf)), "broadcast"
    end
end

# cuTENSOR with an operation on A and/or D (spec as E's), with the given algorithm; cheap = false
# makes every pass a broadcast. Returns (time, correct, how).
function f_time(problem, data, spec, ref, algo; cheap::Bool = true)
    op_a, op_b, _, op_d = elementwise_functions(spec)
    op_b === identity || return nothing, "B: not in F", ""
    a, b, c, d = views(problem, data)
    initialize_data(problem, a, b, c, d)
    center!(a); center!(b)
    copy!(d, c)
    id = cuTENSOR.CUTENSOR_OP_IDENTITY
    bufs = Any[]
    try
        flat = (x, v) -> view(x, 1:length(v))
        alpha = problem.alpha
        how = String[]
        # scale: into alpha, for free (on A or D alike, with beta = 0)
        scale_a = cheap && op_a === Configs.ew_scale
        scale_d = cheap && op_d === Configs.ew_scale
        (scale_a || scale_d) && problem.beta != 0 && (scale_d = false)
        scale_a && (alpha *= 0.5; push!(how, "A: into alpha"))
        scale_d && (alpha *= 0.5; push!(how, "D: into alpha"))
        pass_a, a2 = () -> nothing, a
        if op_a !== identity && !scale_a
            buf = similar(data[1]); push!(bufs, buf)
            a2 = padded_view(buf, operand_extents(problem, 2))
            pass_a, h = f_pass(op_a, a, a2, flat(data[1], a), flat(buf, a), problem.modes[2], cheap)
            push!(how, "A: " * h)
        end
        pass_d, result = () -> nothing, d
        if op_d !== identity && !scale_d
            buf = similar(data[4]); push!(bufs, buf)
            d2 = padded_view(buf, operand_extents(problem, 1))
            pass_d, h = f_pass(op_d, d, d2, flat(data[4], d), flat(buf, d), problem.modes[1], cheap)
            result = d2
            push!(how, "D: " * h)
        end
        plan = cuTENSOR.plan_contraction(a2, problem.modes[2], id, b, problem.modes[3], id, d, problem.modes[1], id, id;
                                         algo = getfield(cuTENSOR, algo), compute_type = problem.accumulate_type)
        run = () -> begin
            pass_a()
            cuTENSOR.contract!(plan, alpha, a2, b, problem.beta, d)
            pass_d()
        end
        run()
        ok = close_enough(ref, Array(result))
        t = timeit(run)
        return t, ok, join(how, "; ")
    catch err
        return nothing, first(split(sprint(showerror, err), '\n')), ""
    finally
        foreach(CUDA.unsafe_free!, bufs)
    end
end

function cutensor_strongest_test(tcs, specs)
    path = joinpath(EW_OUT, "elementwise-F.csv")
    num(t) = t === nothing ? "" : @sprintf("%.2f", 1e6 * t)
    clean(s) = replace(string(s), ',' => ';')
    for i in tcs
        problem = PROBLEMS[i]
        data = allocate_data(problem)
        ref0 = reference(problem, data, "none")
        best, best_t = nothing, Inf
        for (name, algo) in F_ALGOS
            t, ok, _ = f_time(problem, data, "none", ref0, algo)
            append_csv(path, "tc,spec,algo,us,ok,how", (i, "none", name, num(t), clean(ok), ""))
            t !== nothing && ok === true && t < best_t && ((best, best_t) = ((name, algo), t))
        end
        best === nothing && (say("   TC$i: no cuTENSOR algorithm worked"); free_data(data); continue)
        say(@sprintf("   TC%-2d plain contraction: fastest algorithm %s, %.1f us", i, best[1], 1e6 * best_t))
        for spec in specs
            spec == "none" && continue
            ref = reference(problem, data, spec)
            t, ok, how = f_time(problem, data, spec, ref, best[2])
            if t === nothing || ok !== true
                why = clean(ok)
                t, ok, how = f_time(problem, data, spec, ref, best[2]; cheap = false)
                how = "broadcast (fallback: $why)"
            end
            append_csv(path, "tc,spec,algo,us,ok,how", (i, spec, best[1], num(t), clean(ok), clean(how)))
            say(@sprintf("   TC%-2d %-14s %9s us  %5.2fx  (%s)  %s", i, spec, num(t), t === nothing ? NaN : t / best_t, ok, how))
        end
        free_data(data)
        CUDA.reclaim()
    end
end

# D: the (+, max) contraction

# D[m, n] = max over k of A[m, k] + B[k, n], a thread per output element
function tropical_naive!(D, A, B)
    m = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    n = (blockIdx().y - Int32(1)) * blockDim().y + threadIdx().y
    if m <= size(D, 1) && n <= size(D, 2)
        acc = -Inf32
        for k in 1:size(A, 2)
            @inbounds acc = max(acc, A[m, k] + B[k, n])
        end
        @inbounds D[m, n] = acc
    end
    return
end

function tropical_test(tcs)
    shapes = [(M = 64, N = 64, K = 32), (M = 128, N = 64, K = 32), (M = 64, N = 128, K = 32), (M = 128, N = 128, K = 16),
              (M = 128, N = 128, K = 32)]
    rows = DataFrame(tc = Int[], impl = String[], us = Union{Float64,Missing}[], ok = String[])
    for i in tcs
        problem = PROBLEMS[i]
        modes_d, modes_a, modes_b = problem.modes
        ext = problem.extents
        mm = [m for m in modes_d if m in modes_a]
        nm = [m for m in modes_d if m in modes_b]
        km = [m for m in modes_a if m in modes_b]
        M, N, K = prod(ext[mm]; init = 1), prod(ext[nm]; init = 1), prod(ext[km]; init = 1)
        a0 = CUDA.rand(Float32, ext[modes_a]...)
        b0 = CUDA.rand(Float32, ext[modes_b]...)

        # the CUDA.jl implementation: permute into matrices, multiply, permute back
        perm_a = [findfirst(==(m), modes_a) for m in vcat(mm, km)]
        perm_b = [findfirst(==(m), modes_b) for m in vcat(km, nm)]
        perm_d = [findfirst(==(m), vcat(mm, nm)) for m in modes_d]
        a_mk = CuArray{Float32}(undef, ext[vcat(mm, km)]...)
        b_kn = CuArray{Float32}(undef, ext[vcat(km, nm)]...)
        d_mn = CuArray{Float32}(undef, ext[vcat(mm, nm)]...)
        d_ref = CuArray{Float32}(undef, ext[modes_d]...)
        naive = () -> begin
            permutedims!(a_mk, a0, perm_a)
            permutedims!(b_kn, b0, perm_b)
            @cuda threads = (32, 8) blocks = (cld(M, 32), cld(N, 8)) tropical_naive!(reshape(d_mn, M, N), reshape(a_mk, M, K), reshape(b_kn, K, N))
            permutedims!(d_ref, d_mn, perm_d)
        end
        naive()
        expected = Array(d_ref)
        t_naive = timeit(naive)
        push!(rows, (i, "CUDA.jl, a thread per output", 1e6 * t_naive, "true"))
        say(@sprintf("   TC%-2d (M %d, N %d, K %d): CUDA.jl, a thread per output element: %s us", i, M, N, K, us(t_naive)))
        for a in (a_mk, b_kn, d_mn) CUDA.unsafe_free!(a) end

        # ours: the operands padded to the block shape (with -Inf, which a maximum ignores), C = -Inf
        best = nothing
        for shape in shapes
            label = "ours, $(shape.M)x$(shape.N)x$(shape.K) block"
            t, ok = try
                padded = pad_extents(ext, problem.modes, padding_multiples(shape.M, shape.N, shape.K, "pad"))
                a = CUDA.fill(-Inf32, padded[modes_a]...)
                b = CUDA.fill(-Inf32, padded[modes_b]...)
                c = CUDA.fill(-Inf32, padded[modes_d]...)
                d = CUDA.zeros(Float32, padded[modes_d]...)
                view(a, map(n -> 1:n, ext[modes_a])...) .= a0
                view(b, map(n -> 1:n, ext[modes_b])...) .= b0
                plan = GemmKernels.Tensors.ContractionPlan(1, a, GemmKernels.Tensors.TensorDescriptor(a), modes_a, b, GemmKernels.Tensors.TensorDescriptor(b), modes_b,
                                               1, c, GemmKernels.Tensors.TensorDescriptor(c), modes_d, d, GemmKernels.Tensors.TensorDescriptor(d), modes_d;
                                               operator = GemmKernels.Operator.TropicalFPUOp, computeType = Float32, accumulateType = Float32,
                                               blockShape = shape)
                run = () -> GemmKernels.Tensors.contraction!(plan, 1, a, b, 1, c, d)
                run()
                result = Array(view(d, map(n -> 1:n, ext[modes_d])...))
                ok = isapprox(result, expected; rtol = 1e-6)
                tt = timeit(run)
                foreach(CUDA.unsafe_free!, (a, b, c, d))
                tt, ok
            catch err
                nothing, first(split(sprint(showerror, err), '\n'))
            end
            push!(rows, (i, label, t === nothing ? missing : 1e6 * t, string(ok)))
            say(@sprintf("      %-28s %s us (%s)%s", label, us(t), ok, t === nothing ? "" : @sprintf(", %.1fx the CUDA.jl version's speed", t_naive / t)))
            ok == true && (best === nothing || t < best) && (best = t)
        end
        best === nothing || say(@sprintf("      best of ours: %.1fx the CUDA.jl version's speed", t_naive / best))
        foreach(CUDA.unsafe_free!, (a0, b0, d_ref))
        CUDA.reclaim()
    end
    CSV_write(joinpath(EW_OUT, "elementwise-D.csv"), rows)
    return rows
end

say("== $(Dates.now()) element-wise tests $(join(EW_TESTS, ',')) on $(name(device())), sweep $(EW_SWEEP), $(EW_SAMPLES) timed runs each, GK_FLUSH_L2=$(FLUSH_L2_MODE)")
if "A" in EW_TESTS
    say("== A. fusion: no operation, ReLU and Leaky ReLU on A, B and D (cuTENSOR: separate kernels, and fused where it can)")
    operations_test("A", tc_list("GK_EW_TCS_A", "all"), ["none", "relu@ABD", "leaky_relu@ABD"]; fused_cutensor = true)
end
if "B" in EW_TESTS
    say("== B. cost ladder: operations on A only and on D only (cuTENSOR: separate kernels, and fused where it can)")
    specs = ["none"; ["$op@$where" for op in ("relu", "leaky_relu", "relu6", "silu", "gelu") for where in ("A", "D")]]
    operations_test("B", tc_list("GK_EW_TCS_B", "1,9,12,20,31"), specs; fused_cutensor = true)
end
if "C" in EW_TESTS
    specs = split(get(ENV, "GK_EW_OPS_C", "none,silu@A,gelu@D"), ',')
    "none" in specs || pushfirst!(specs, "none")
    top = parse(Int, get(ENV, "GK_EW_TOP", "10"))
    say("== C. the sweep's $top best configurations per TC, with $(join(specs, ", "))")
    ranking_test(tc_list("GK_EW_TCS_C", "1,9,12,20,31"), specs, top)
end
if "E" in EW_TESTS
    ops = split(get(ENV, "GK_EW_OPS_E", "scale,relu,leaky_relu,gelu,silu,expneg"), ',')
    specs = ["none"; ["$op@$where" for op in ops for where in ("A", "D")]]
    top = parse(Int, get(ENV, "GK_EW_TOP_E", "50"))
    say("== E. the ladder of operations on A only and on D only, our candidates re-timed with each (the sweep's best and $top more)")
    ladder_test(tc_list("GK_EW_TCS_E", "1,5,7,9,12,14,20,31"), specs, top)
    ladder_summary(specs)
end
if "F" in EW_TESTS
    ops = split(get(ENV, "GK_EW_OPS_E", "scale,relu,leaky_relu,gelu,silu,expneg"), ',')
    specs = ["none"; ["$op@$where" for op in ops for where in ("A", "D")]]
    say("== F. cuTENSOR at its strongest for E's ladder: its fastest algorithm, and each operation the cheapest way it offers")
    @eval cuTENSOR is_unary(op::cutensorOperator_t) = true
    Base.invokelatest(cutensor_strongest_test, tc_list("GK_EW_TCS_E", "1,5,7,9,12,14,20,31"), specs)
end
if "D" in EW_TESTS
    say("== D. the (+, max) contraction: ours (CUDA cores) against a CUDA.jl implementation")
    tropical_test(tc_list("GK_EW_TCS_D", "1,9,12,13,31"))
end
say("== $(Dates.now()) done")
close(SUMMARY)
