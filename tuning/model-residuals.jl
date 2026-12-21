# How far off the cost model is per TC and kernel (21 December 2026): for the configurations a
# sweep timed, log(measured / estimated time) with the model's factors and throughputs as the
# tuner would use them (GK_MODEL_FACTORS, GK_MODEL_THROUGHPUTS, or this GPU's defaults; see
# wmma-contraction.jl). Per TC and kernel, the median of that relative to the TC's singlestage
# configurations: 1.00 where the model has the kernel's time against singlestage's right in that
# TC, above 1 where the kernel runs slower than the model thinks. A per-kernel factor can only
# rank well if these are about the same in all TCs; a kernel that is off in one group of TCs
# points at a property of those TCs the model lacks. Also, per TC, the winner (the fastest
# configuration timed, any source) the same way, and its estimate over the best estimate of the
# configurations the TC timed.
#
# Which configurations: by default those the sweep chose by the model's estimate or at random
# (GK_RESID_SOURCES=model,random; `all` for every source), that ran (GK_RESID_STATUS=success).
# The held-out TCs (1-7, 15-18, 31-48) are shown apart: what they show must not choose the
# model's parameters (MODEL-ORDER.md), only point at what to look for in the design TCs.
#
#     julia --project=tuning tuning/model-residuals.jl configs.arrow
#
# A few minutes. Runs nothing on the GPU (it reads the GPU's properties).

using CUDA, GemmKernels, DataFrames, Printf, Statistics
import Arrow

include(joinpath(@__DIR__, "wmma-contraction.jl"))

const SWEEP = ARGS[1]
const SOURCES = split(get(ENV, "GK_RESID_SOURCES", "model,random"), ',')
const STATUSES = split(get(ENV, "GK_RESID_STATUS", "success"), ',')
const DESIGN = DESIGN_TCS      # (GK_DESIGN_TCS; see wmma-contraction.jl)
const MIN_N = 5          # configurations of a kernel in a TC to show its median

gpu = model_gpu()
println("the GPU: $(CUDA.name(device())), $(gpu.sms) SMs; throughputs $(gpu.tensor_macs), $(gpu.shared_bytes), $(gpu.global_bytes)")
println("per-kernel factors: ", something(ModelOrder.MODEL_FACTORS.file, "revision 2's (the RTX 6000 Ada's)"), " (",
        join(("$k $(round(v; digits = 3))" for (k, v) in sort(collect(ModelOrder.MODEL_FACTORS.kernel))), ", "),
        "; partial $(round(ModelOrder.MODEL_FACTORS.partial; digits = 3)))")
delete!(ENV, "GK_PROBLEMS")
suite = generate_problems()
tc_of = Dict(p.name => i for (i, p) in enumerate(suite))
problems = Dict(p.name => p for p in suite)

# (several samples, e.g. a sample of the design TCs added later: configs.arrow files separated by commas)
df = vcat((DataFrame(Arrow.Table(String(f))) for f in split(SWEEP, ','))...; cols = :union)
df = df[in.(df.status, Ref(STATUSES)) .& .!ismissing.(df.time), :]
df = df[isfinite.(df.time) .& (df.time .> 0), :]
hassrc = hasproperty(df, :source)
println("$(nrow(df)) configurations timed ($(join(STATUSES, ", "))) in $(length(unique(df.name))) TCs of $SWEEP; ",
        "sources ", SOURCES == ["all"] ? "all" : join(SOURCES, ","),
        hassrc ? "" : " (the sweep has no source column: all)")

const KERNELS = ["singlestage", "pipelined", "pipelined_ng", "pipelined_async_2", "pipelined_async_3", "pipelined_async_4",
                 "pipelined_async_db_2", "pipelined_async_db_3", "pipelined_async_db_4"]
const SHORT = ["ss", "pl", "ng", "a2", "a3", "a4", "db2", "db3", "db4"]

rel = Dict{Tuple{Int,String},Float64}()      # (TC, kernel) => median residual relative to singlestage's
cnt = Dict{Tuple{Int,String},Int}()
@printf("\n%-5s %6s  %s  %-9s %7s %6s  %s\n", "TC", "modes", join((@sprintf("%-10s", s) for s in SHORT), ""),
        "winner", "rel", "est", "winner's kernel")
for name in sort(unique(df.name), by = n -> get(tc_of, n, 0))
    tc = get(tc_of, name, 0)
    tc == 0 && continue
    rows = df[df.name .== name, :]
    p = ModelOrder.Problem(name, collect(problems[name].extents))
    ests = [ModelOrder.score(r; gpu, problem = p) for r in eachrow(rows)]
    ok = isfinite.(ests) .& (ests .> 0)
    y = log.(rows.time ./ ests)
    k = [String(ModelOrder.base_kernel(s)) for s in rows.kernel_str]
    src = hassrc ? string.(rows.source) : fill("unknown", nrow(rows))
    sel = ok .& (SOURCES == ["all"] || !hassrc ? trues(nrow(rows)) : in(SOURCES).(src))
    ss = sel .& (k .== "singlestage")
    base = count(ss) >= MIN_N ? median(y[ss]) : (count(sel) >= MIN_N ? median(y[sel]) : NaN)
    cells = String[]
    for kk in KERNELS
        m = sel .& (k .== kk)
        n = count(m)
        if n >= MIN_N && isfinite(base)
            rel[(tc, kk)] = median(y[m]) - base; cnt[(tc, kk)] = n
            push!(cells, @sprintf("%-10s", @sprintf("%.2f(%d)", exp(rel[(tc, kk)]), n)))
        else
            push!(cells, @sprintf("%-10s", n == 0 ? "-" : "($n)"))
        end
    end
    w = argmin(ifelse.(ok, rows.time, Inf))
    best_est = minimum(ests[ok])
    modes = length(problems[name].extents)
    @printf("TC%-3d %6d  %s  %-9s %7s %6.2f  %s %dx%dx%d\n", tc, modes, join(cells, ""),
            hassrc ? string(rows.source[w]) : "", isfinite(base) ? @sprintf("%.2f", exp(y[w] - base)) : "-",
            ests[w] / best_est, rows.kernel_str[w], rows.BLOCK_M[w], rows.BLOCK_N[w], rows.BLOCK_K[w])
end
println("(per kernel: the median of measured/estimated relative to the TC's singlestage configurations, ",
        "and how many; winner: its source, the same ratio, and its estimate over the best estimate among the TC's)")

groups = [("design TCs", DESIGN), ("held out: 1-7, 15-18", setdiff([1:7; 15:18], DESIGN)), ("held out: 31-48", setdiff(31:48, DESIGN))]
println("\nper group of TCs: the median over its TCs (TCs with at least $MIN_N configurations of the kernel)")
@printf("%-26s %s\n", "", join((@sprintf("%-11s", s) for s in SHORT), ""))
for (label, tcs) in groups
    cells = String[]
    for kk in KERNELS
        v = [rel[(t, kk)] for t in tcs if haskey(rel, (t, kk))]
        push!(cells, @sprintf("%-11s", isempty(v) ? "-" : @sprintf("%.2f(%d)", exp(median(v)), length(v))))
    end
    @printf("%-26s %s\n", label, join(cells, ""))
end
