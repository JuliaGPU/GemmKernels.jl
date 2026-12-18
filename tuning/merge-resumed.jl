# Merges a sweep with its resumption, keeping MINUTES (default 8) per TC: the configurations of
# the original sweep, plus those the resumption added to the TCs the original sweep had not
# finished, found within the time limit (found_after, which a resumption counts on from the
# original). Before 5 December 2026 a resumed TC got its whole time limit again: p28 swept the
# TCs p26 (hydor, ripper) and p21 (rapper) had finished for another 8 minutes each.
#     julia --project=tuning tuning/merge-resumed.jl ORIGINAL.arrow RESUMED.arrow MERGED.arrow [MINUTES]
# A TC counts as finished when the original's last result came within a minute (or a tenth)
# of the time limit (as tune.jl does). The original's pending configurations stay out.
using Arrow, DataFrames

original_path, resumed_path, merged_path = ARGS[1:3]
limit = 60 * parse(Float64, get(ARGS, 4, "8"))

function load(path)
    df = copy(DataFrame(Arrow.Table(path)))
    for col in names(df)
        eltype(df[!, col]) <: SubArray && (df[!, col] = map(Vector, df[!, col]))
    end
    df
end
original = load(original_path)
resumed = load(resumed_path)
names(original) == names(resumed) ||
    error("the two sweeps have different columns:\n $(names(original))\n $(names(resumed))")

# the configurations as tune.jl tells them apart: every column but the results
problem_cols = Symbol.(filter(!in(["status", "time", "found_after", "sm_clock", "source"]), names(original)))
key(row) = hash(((getproperty(row, col) for col in problem_cols)...,))

filter!(r -> !(r.status in ("pending", "promising")), original)
spent = Dict{String,Float64}()
for r in eachrow(original)
    spent[r.name] = max(get(spent, r.name, 0.0), r.found_after)
end
finished(name) = get(spent, name, 0.0) >= limit - min(60, 0.1 * limit)

seen = Set(key.(eachrow(original)))
added = filter(r -> !finished(r.name) && r.found_after <= limit &&
                    !(r.status in ("pending", "promising")) && !(key(r) in seen), resumed)
dropped = count(r -> !(key(r) in seen) && !(r.status in ("pending", "promising")), eachrow(resumed)) - nrow(added)
merged = vcat(original, added)

println("original: $(nrow(original)) configurations, $(count(finished, keys(spent))) of $(length(spent)) TCs finished")
println("resumed:  $(nrow(resumed)) configurations; added $(nrow(added)), left out $dropped " *
        "(finished TCs, or past $(round(Int, limit)) s)")
for name in sort(unique(merged.name); by = n -> something(tryparse(Int, n), typemax(Int)))
    o = count(==(name), original.name)
    a = count(==(name), added.name)
    last = maximum(merged.found_after[merged.name .== name]; init = 0.0)
    (a > 0 || !finished(name)) && println("   $name: $o + $a configurations, the last found after $(round(last; digits = 1)) s")
end
Arrow.write(merged_path, merged)
println("wrote $merged_path: $(nrow(merged)) configurations")
