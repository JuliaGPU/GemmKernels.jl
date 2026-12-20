# The cost model's per-kernel factors (and the partial edge tiles' factor) for this GPU, from a
# sweep on it (20 December 2026): revision 2 fitted them on the RTX 6000 Ada (MODEL-ORDER.md),
# where pipelined kernels took about twice singlestage's time, but on an A100 and an H100 the
# pipelined kernels with asynchronous copies win most TCs while the model puts them 1.5-3 times
# behind its best. For every configuration the sweep timed, of the design TCs (8-14, 19-30, as
# revision 3; GK_CALIB_TCS overrides) and within GK_CALIB_WITHIN (default 3) times its TC's
# fastest: the model's estimate without these factors (this GPU's properties, GK_MODEL_THROUGHPUTS
# if set), and log(measured / estimated) = TC + kernel + edge, fitted robustly (median polish).
# The factors, relative to singlestage's, go to a file for GK_MODEL_FACTORS.
#
#     GK_MODEL_THROUGHPUTS=1023,126,15.6 julia --project=tuning tuning/calibrate-factors.jl configs.arrow factors.txt
#
# A few minutes.

using CUDA, GemmKernels, DataFrames, Printf, Statistics
import Arrow

include(joinpath(@__DIR__, "wmma-contraction.jl"))

const SWEEP = ARGS[1]
const OUT = ARGS[2]
const DESIGN = parse.(Int, split(get(ENV, "GK_CALIB_TCS", "8,9,10,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30"), ','))
const WITHIN = parse(Float64, get(ENV, "GK_CALIB_WITHIN", "3"))

gpu = model_gpu()
println("the GPU: $(CUDA.name(device())), $(gpu.sms) SMs; throughputs $(gpu.tensor_macs), $(gpu.shared_bytes), $(gpu.global_bytes)")
delete!(ENV, "GK_PROBLEMS")
suite = generate_problems()
tc_of = Dict(p.name => i for (i, p) in enumerate(suite))
problems = Dict(p.name => p for p in suite)

df = DataFrame(Arrow.Table(SWEEP))
df = df[(df.status .== "success") .& .!ismissing.(df.time), :]
println("$(nrow(df)) configurations timed in $(length(unique(df.name))) TCs of $SWEEP")

tcs = String[]; ks = String[]; es = String[]; ys = Float64[]
for name in unique(df.name)
    get(tc_of, name, 0) in DESIGN || continue
    rows = df[df.name .== name, :]
    fastest = minimum(rows.time)
    p = ModelOrder.Problem(name, collect(problems[name].extents))
    for r in eachrow(rows)
        r.time <= WITHIN * fastest || continue
        e = ModelOrder.score(r; gpu, problem = p)
        isfinite(e) && e > 0 || continue
        edge = hasproperty(r, :EDGE) ? r.EDGE : "pad"
        k = String(ModelOrder.base_kernel(r.kernel_str))
        # (the estimate without the factors being fitted)
        base = e / (ModelOrder.kernel_factor(r.kernel_str) * ModelOrder.partial_factor(edge))
        push!(tcs, name); push!(ks, k); push!(es, edge == "pad" ? "pad" : "partial"); push!(ys, log(r.time / base))
    end
end
println("$(length(ys)) of them in the design TCs within $(WITHIN) times their TC's fastest")

# median polish: y = a[tc] + b[kernel] + c[edge], b["singlestage"] = 0, c["pad"] = 0
a = Dict(t => median(ys[tcs .== t]) for t in unique(tcs))
b = Dict(k => 0.0 for k in unique(ks))
c = Dict("pad" => 0.0, "partial" => 0.0)
res() = [ys[i] - a[tcs[i]] - b[ks[i]] - c[es[i]] for i in eachindex(ys)]
for it in 1:30
    r = res()
    for k in keys(b); b[k] += median(r[ks .== k]); end
    shift = get(b, "singlestage", 0.0)
    for k in keys(b); b[k] -= shift; end
    for t in keys(a); a[t] += shift; end
    r = res()
    any(es .== "partial") && (c["partial"] += median(r[es .== "partial"]))
    r = res()
    for t in keys(a); a[t] += median(r[tcs .== t]); end
end
r = res()
@printf("residuals: median absolute %.3f (log), the middle 80%% within %.2f-%.2f times the fit\n",
        median(abs.(r)), exp(quantile(r, 0.1)), exp(quantile(r, 0.9)))

println("kernel                     configurations   revision 2   this GPU")
lines = String[]
for k in sort(collect(keys(ModelOrder.KERNEL_FACTOR_REV2)))
    n = count(==(k), ks)
    old = ModelOrder.KERNEL_FACTOR_REV2[k]
    new = haskey(b, k) && n >= 20 ? exp(b[k]) : nothing
    @printf("%-26s %14d %12.3f %10s\n", k, n, old, new === nothing ? "(too few)" : @sprintf("%.3f", new))
    new === nothing || push!(lines, @sprintf("%s = %.4f", k, new))
end
np = count(==("partial"), es)
@printf("%-26s %14d %12.3f %10s\n", "partial edge", np, ModelOrder.PARTIAL_FACTOR_REV2, np >= 20 ? @sprintf("%.3f", exp(c["partial"])) : "(too few)")
np >= 20 && push!(lines, @sprintf("partial = %.4f", exp(c["partial"])))
write(OUT, "# GK_MODEL_FACTORS for $(CUDA.name(device())), from $SWEEP (tuning/calibrate-factors.jl, design TCs $(join(DESIGN, ' ')), within $WITHIN)\n" *
      join(lines, '\n') * '\n')
println("written: $OUT")
