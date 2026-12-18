# Times every layout (column-major choice of A, B and D, and order of the modes in M, N and K)
# of a few good structures (block shape, warps, operator, kernel, split-K, indexing, edge,
# swizzle) of the given TCs, to see how the layout changes the time and what a cost model
# should know about it. The structures are each TC's fastest distinct ones in a sweep. Every
# result is verified once; a crashing configuration restarts the worker.
#
# usage (from the repository root, on the GPU machine, with nothing else on the GPU):
#   julia +1.11 --project=tuning tuning/layout-study.jl <sweep configs.arrow> [TCs] [out.csv]
#   GK_STUDY_STRUCTURES: structures per TC (default 3); GK_STUDY_MAX_LAYOUTS: at most this many
#   layouts per structure, a deterministic sample if there are more (default 64)

using Distributed, Random

const SWEEP = ARGS[1]
const TCS = parse.(Int, split(get(ARGS, 2, "9,10,11,19,27,28"), ','))
const OUT = get(ARGS, 3, "layout-study.csv")
const NSTRUCT = parse(Int, get(ENV, "GK_STUDY_STRUCTURES", "3"))
const MAXLAY = parse(Int, get(ENV, "GK_STUDY_MAX_LAYOUTS", "64"))
const SAMPLES = 10
const DIR = @__DIR__

const WORKER_CODE = quote
    device_time(prof) = (events = DataFrame(prof.device); sum(events.stop .- events.start))
    const STATE = Ref{Any}(nothing)
    const VARIANT = Ref{Any}(nothing)

    function setup_problem(problem)
        data = allocate_data(problem)
        initialize_data(problem, data...)
        reference = Array(calculate_reference(problem, data...))
        synchronize()
        STATE[] = (; problem, data, reference)
        return
    end

    # compile and verify: (:ok, valid), (:rejected, reason) or (:error, message)
    function prepare_variant(config)
        (; problem, data, reference) = STATE[]
        VARIANT[] = nothing
        params = create_params(config)
        args = try
            prepare(problem, data...; params...)
        catch err
            err isa GemmKernels.ConfigError && return (:rejected, sprint(showerror, err))
            return (:error, first(sprint(showerror, err), 300))
        finally
            GemmKernels.Tensors.OVERRIDE_do_override = false
        end
        initialize_data(problem, data...; params...)
        valid = verify(problem, reference, adapt(Array, execute(problem, data...; args...)))
        synchronize()
        VARIANT[] = args
        return (:ok, valid)
    end

    # the first run's time, to skip measuring very slow configurations in full
    function first_time()
        (; problem, data) = STATE[]
        return device_time(CUDA.@profile concurrent=false execute(problem, data...; VARIANT[]...))
    end

    function measure_variant(samples)
        (; problem, data) = STATE[]
        args = VARIANT[]
        return minimum(1:samples) do _
            device_time(CUDA.@profile concurrent=false execute(problem, data...; args...))
        end
    end

    function release_problem()
        STATE[] === nothing && return
        foreach(CUDA.unsafe_free!, STATE[].data)
        STATE[] = nothing; VARIANT[] = nothing
        GC.gc(true); CUDA.reclaim()
        return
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

const STRUCT_FIELDS = (:BLOCK_M, :BLOCK_N, :BLOCK_K, :WARPS_M, :WARPS_N, :OP_M, :OP_N, :OP_K,
                       :kernel_str, :SPLIT_K, :INDEXING, :EDGE, :cta_swizzle_str)

function layouts(problem, row)
    p = ModelOrder.Problem(problem.name, collect(problem.extents))
    gpu = ModelOrder.ada_6000
    out = []
    for a in (false, true), b in (false, true), d in (false, true),
        pM in ModelOrder.permutations_of(p.Mmodes), pN in ModelOrder.permutations_of(p.Nmodes),
        pK in ModelOrder.permutations_of(p.Kmodes)
        c = merge(row, (; is_A_col_major = a, is_B_col_major = b, is_D_col_major = d,
                          PERM_M = pM, PERM_N = pN, PERM_K = pK))
        precheck_config(c; max_shmem = gpu.smem_per_block) === nothing || continue
        # (layouts whose copies would cross a mode boundary are rejected by GemmKernels, cheaply;
        # the model's own validity rules are not applied, as they can be too strict)
        push!(out, c)
    end
    if length(out) > MAXLAY
        out = shuffle(MersenneTwister(1), out)[1:MAXLAY]
    end
    out
end

function main()
    w = start_worker()
    sweep = DataFrame(Arrow.Table(read(SWEEP)))
    delete!(ENV, "GK_PROBLEMS")
    problems = generate_problems()
    rows = []
    for tc in TCS
        problem = problems[tc]
        sel = filter(r -> r.name == problem.name && r.status == "success" && isfinite(r.time), sweep)
        sort!(sel, :time)
        seen = Set(); structs = []
        for r in eachrow(sel)
            k = Tuple(getproperty(r, f) for f in STRUCT_FIELDS)
            k in seen && continue
            push!(seen, k); push!(structs, (NamedTuple(r), r.time))
            length(structs) == NSTRUCT && break
        end
        remotecall_fetch(setup_problem, w, problem)
        for (si, (row, t_sweep)) in enumerate(structs)
            ls = layouts(problem, row)
            println("== TC$tc structure $si ($(round(t_sweep * 1e6; digits = 1)) μs in the sweep): $(repr_row(row)); $(length(ls)) layouts")
            flush(stdout)
            for c in ls
                rec = (; tc, structure = si, sweep_us = round(t_sweep * 1e6; digits = 1),
                         A_col = c.is_A_col_major, B_col = c.is_B_col_major, D_col = c.is_D_col_major,
                         PERM_M = join(c.PERM_M, ' '), PERM_N = join(c.PERM_N, ' '), PERM_K = join(c.PERM_K, ' '),
                         time_us = NaN, valid = false, outcome = "", config = repr_row(c))
                try
                    status, info = remotecall_fetch(prepare_variant, w, c)
                    if status == :ok
                        t1 = remotecall_fetch(first_time, w)
                        t = t1 > 20 * t_sweep ? t1 : remotecall_fetch(measure_variant, w, SAMPLES)
                        rec = merge(rec, (; time_us = round(t * 1e6; digits = 2), valid = info,
                                            outcome = t1 > 20 * t_sweep ? "slow (first run only)" : (info ? "ok" : "invalid result")))
                    else
                        rec = merge(rec, (; outcome = "$status: $(first(replace(info, r"\s+" => " "), 150))"))
                    end
                catch err
                    rec = merge(rec, (; outcome = "crashed: $(first(replace(sprint(showerror, err), r"\s+" => " "), 150))"))
                    try rmprocs(w; waitfor = 30) catch end
                    w = start_worker()
                    remotecall_fetch(setup_problem, w, problem)
                end
                println("   A$(Int(c.is_A_col_major))B$(Int(c.is_B_col_major))D$(Int(c.is_D_col_major)) $(c.PERM_M)×$(c.PERM_N)×$(c.PERM_K): ",
                        isnan(rec.time_us) ? rec.outcome : "$(rec.time_us) μs$(rec.valid ? "" : " INVALID")")
                flush(stdout)
                push!(rows, rec)
            end
        end
        remotecall_fetch(release_problem, w)
        # write what we have after every TC
        df = DataFrame(rows)
        csvfield(x) = x isa AbstractString ? "\"" * replace(x, "\"" => "\"\"") * "\"" : string(x)
        open(OUT, "w") do io
            println(io, join(names(df), ","))
            foreach(r -> println(io, join(csvfield.(collect(r)), ",")), eachrow(df))
        end
    end
    println("\nwritten to $OUT")
end

main()
