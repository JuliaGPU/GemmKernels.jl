# The cost model's per-kernel factors (and the partial edge tiles' factor) for this GPU, from a
# sweep on it (20 December 2026): revision 2 fitted them on the RTX 6000 Ada (MODEL-ORDER.md),
# where pipelined kernels took about twice singlestage's time, but on an A100 and an H100 the
# pipelined kernels with asynchronous copies win most TCs while the model puts them 1.5-3 times
# behind its best. For every configuration the sweep timed in the design TCs (8-14, 19-30, as
# revision 3; GK_DESIGN_TCS overrides): the model's estimate without these factors (this GPU's
# properties, GK_MODEL_THROUGHPUTS if set), and log(measured / estimated) = TC + kernel + edge,
# fitted robustly (median polish). The factors, relative to singlestage's, go to a file for
# GK_MODEL_FACTORS, with the throughputs the estimates used (a `throughputs =` line: factors
# fitted with one set of throughputs do not fit another).
#
# Which configurations: only those the sweep chose without having timed anything like them, by
# the model's estimate or at random (GK_CALIB_SOURCES, default model,random; the source column),
# and no cut on the measured time (GK_CALIB_WITHIN, default none). Both select on the outcome
# otherwise: refinement and seeding take the neighbours and the winners of configurations that
# ran fast, and a cut at 3 times the fastest keeps only the fast ones of a kernel; for the
# kernels whose configurations vary most (the asynchronous ones), that leaves their best and
# makes them look as fast as singlestage (A100: 0.95-1.14, H100: 1.02-1.20, against 1.79-2.37),
# and the order then puts thousands of their untimed configurations ahead of the winners. A
# choice by the estimate is a cut on the predictor, which leaves the fit unbiased. The script
# also prints the fit on all sources within 3 times the fastest (the first version) and per
# source, and how widely each kernel's configurations scatter around the fit.
#
#     GK_MODEL_THROUGHPUTS=1023,126,15.6 julia --project=tuning tuning/calibrate-factors.jl configs.arrow[,more.arrow] factors.txt
#
# A few minutes.

using CUDA, GemmKernels, DataFrames, Printf, Statistics
import Arrow

# (the factors are revision 3's, which revision 4 uses too: see MODEL-ORDER.md)
haskey(ENV, "GK_MODEL_REVISION") || (ENV["GK_MODEL_REVISION"] = "3")
include(joinpath(@__DIR__, "wmma-contraction.jl"))

const SWEEP = ARGS[1]
const OUT = ARGS[2]
const DESIGN = DESIGN_TCS      # (GK_DESIGN_TCS; see wmma-contraction.jl)
const WITHIN = parse(Float64, get(ENV, "GK_CALIB_WITHIN", "Inf"))
const SOURCES = split(get(ENV, "GK_CALIB_SOURCES", "model,random"), ',')
# Which outcomes (GK_CALIB_STATUS, default success): with "success,slow" also the configurations
# the sweep found slow, with the time it stopped at (its event or profiler time): for a sample in
# random order (GK_STRATEGY=random), whose configurations are mostly slow, leaving them out would
# select on the outcome again.
const STATUSES = split(get(ENV, "GK_CALIB_STATUS", "success"), ',')

# (the factors are fitted as factors of the whole estimate, as revision 3 applies them; revision 4
# applies a kernel's factor to its main loop only)
ModelOrder.REVISION <= 3 || error("calibrate-factors.jl fits revision 3's factors: GK_MODEL_REVISION=3")
gpu = model_gpu()
println("the GPU: $(CUDA.name(device())), $(gpu.sms) SMs; throughputs $(gpu.tensor_macs), $(gpu.shared_bytes), $(gpu.global_bytes)")
delete!(ENV, "GK_PROBLEMS")
suite = generate_problems()
tc_of = Dict(p.name => i for (i, p) in enumerate(suite))
problems = Dict(p.name => p for p in suite)

# (several samples, e.g. a sample of the design TCs added later: configs.arrow files separated by commas)
df = vcat((DataFrame(Arrow.Table(String(f))) for f in split(SWEEP, ','))...; cols = :union)
df = df[in.(df.status, Ref(STATUSES)) .& .!ismissing.(df.time), :]
df = df[isfinite.(df.time) .& (df.time .> 0), :]
println("$(nrow(df)) configurations timed ($(join(STATUSES, ", "))) in $(length(unique(df.name))) TCs of $SWEEP")

tcs = String[]; ks = String[]; es = String[]; ys = Float64[]; srcs = String[]; rel = Float64[]
for name in unique(df.name)
    get(tc_of, name, 0) in DESIGN || continue
    rows = df[df.name .== name, :]
    fastest = minimum(rows.time)
    p = ModelOrder.Problem(name, collect(problems[name].extents))
    for r in eachrow(rows)
        e = ModelOrder.score(r; gpu, problem = p)
        isfinite(e) && e > 0 || continue
        edge = hasproperty(r, :EDGE) ? r.EDGE : "pad"
        k = String(ModelOrder.base_kernel(r.kernel_str))
        # (the estimate without the factors being fitted)
        base = e / (ModelOrder.kernel_factor(r.kernel_str) * ModelOrder.partial_factor(edge))
        push!(tcs, name); push!(ks, k); push!(es, edge == "pad" ? "pad" : "partial"); push!(ys, log(r.time / base))
        push!(srcs, hasproperty(r, :source) ? String(r.source) : "unknown"); push!(rel, r.time / fastest)
    end
end
println("$(length(ys)) of them in the design TCs; by source: ",
        join(("$s $(count(==(s), srcs))" for s in sort(unique(srcs))), ", "))

# median polish over the selected configurations: y = a[tc] + b[kernel] + c[edge], b["singlestage"] = 0, c["pad"] = 0
function polish(sel)
    t, k, e, y = tcs[sel], ks[sel], es[sel], ys[sel]
    a = Dict(x => median(y[t .== x]) for x in unique(t))
    b = Dict(x => 0.0 for x in unique(k))
    c = Dict("pad" => 0.0, "partial" => 0.0)
    res() = [y[i] - a[t[i]] - b[k[i]] - c[e[i]] for i in eachindex(y)]
    for it in 1:30
        r = res()
        for x in keys(b); b[x] += median(r[k .== x]); end
        shift = get(b, "singlestage", 0.0)
        for x in keys(b); b[x] -= shift; end
        for x in keys(a); a[x] += shift; end
        r = res()
        any(e .== "partial") && (c["partial"] += median(r[e .== "partial"]))
        r = res()
        for x in keys(a); a[x] += median(r[t .== x]); end
    end
    return (; b, c, r = res(), k, e)
end
fmt(f, x, n) = haskey(f.b, x) && n >= 20 ? @sprintf("%.3f", exp(f.b[x])) : "-"

sel = (in(SOURCES).(srcs)) .& (rel .<= WITHIN)
any(sel) || error("no configurations of sources $(join(SOURCES, ',')) (the sweep's source column)")
println("fitted on: sources $(join(SOURCES, ',')), within $(WITHIN) times the TC's fastest: $(count(sel)) configurations")
fit = polish(sel)
r = fit.r
@printf("residuals: median absolute %.3f (log), the middle 80%% within %.2f-%.2f times the fit\n",
        median(abs.(r)), exp(quantile(r, 0.1)), exp(quantile(r, 0.9)))

# for comparison: the first version's selection (all sources, within 3 times), and each source alone
others = [("all, within 3x", rel .<= 3)]
for s in sort(unique(srcs)); count(==(s), srcs) >= 100 && push!(others, (s, srcs .== s)); end
ofits = [(l, polish(m), m) for (l, m) in others]
println()
println("kernel                  configurations   revision 2   this GPU   scatter (10-50-90%)    " *
        join((@sprintf("%-16s", l) for (l, _, _) in ofits), ""))
lines = String[]
for k in sort(collect(keys(ModelOrder.KERNEL_FACTOR_REV2)))
    n = count(==(k), fit.k)
    old = ModelOrder.KERNEL_FACTOR_REV2[k]
    new = haskey(fit.b, k) && n >= 20 ? exp(fit.b[k]) : nothing
    rk = r[fit.k .== k]
    sc = length(rk) >= 20 ? @sprintf("%.2f-%.2f-%.2f", exp.(quantile(rk, [0.1, 0.5, 0.9]))...) : "-"
    @printf("%-23s %14d %12.3f %10s    %-21s ", k, n, old, new === nothing ? "(too few)" : @sprintf("%.3f", new), sc)
    println(join((@sprintf("%-16s", fmt(f, k, count(==(k), ks[m]))) for (_, f, m) in ofits), ""))
    new === nothing || push!(lines, @sprintf("%s = %.4f", k, new))
end
np = count(==("partial"), fit.e)
@printf("%-23s %14d %12.3f %10s\n", "partial edge", np, ModelOrder.PARTIAL_FACTOR_REV2, np >= 20 ? @sprintf("%.3f", exp(fit.c["partial"])) : "(too few)")
np >= 20 && push!(lines, @sprintf("partial = %.4f", exp(fit.c["partial"])))
# (with the throughputs the estimates used: the factors are only right with them)
write(OUT, "# GK_MODEL_FACTORS for $(CUDA.name(device())), from $SWEEP (tuning/calibrate-factors.jl, design TCs $(join(DESIGN, ' ')), sources $(join(SOURCES, ',')), statuses $(join(STATUSES, ',')), within $WITHIN)\n" *
      @sprintf("throughputs = %g,%g,%g\n", gpu.tensor_macs, gpu.shared_bytes, gpu.global_bytes) *
      join(lines, '\n') * '\n')
println("written: $OUT")
