# P1 experiment: would permuting an operand before the GEMM (a TTGT-like path) pay off?
# cuTENSOR's own choice of algorithm beats our GETT kernels on TC14 and TC20-30 with TTGT
# (permute, GEMM). This makes variants of TCCG contractions in which A, B or both are stored with
# their modes grouped as for a GEMM, so that the tuner can tune our kernels on them as on any
# contraction (GK_SUITE), and times the permutations each variant needs.
#
#   julia --project=tuning tuning/permute-trial.jl suite 14,20,28 > permute-trial.json
#       The variants of the given TCCG contractions, as a suite for GK_SUITE: A permuted to
#       (M modes, K modes), B to (K modes, N modes), or both; M and N in C's order, K in A's.
#       A variant whose operand already has that order is left out. Each entry also has
#       "source" (the TCCG number), "permuted" ("A", "B" or "AB") and the operands' modes.
#   julia --project=tuning tuning/permute-trial.jl times permute-trial.json [permute-times.csv]
#       Times each variant's permutations on the GPU (Float16), the minimum of 20 runs with CUDA
#       events: permutedims! (CUDA.jl's generic kernel), copyto! of the same tensor (a lower
#       bound: one read and one write), and GemmKernels.Tensors.permute_tensor! (ALGO_TGETT's).

using JSON

const SUITE_PATH = joinpath(@__DIR__, "..", "test", "benchmark-suite.json")

parse_modes(name) = [parse.(Int, split(m, '.')) for m in split(name, '-')]
letters(modes) = join(Char('a' + m - 1) for m in modes)
spell(c, a, b) = (join(join.([c, a, b], '.'), '-'), join(letters.([c, a, b]), '-'))

function variants(tc::Int)
    el = JSON.parsefile(SUITE_PATH)[tc]
    c, a, b = parse_modes(el["parseableName"])
    isempty(intersect(a, b, c)) || error("TC$tc has batch modes, which this experiment doesn't handle")
    M = filter(in(a), c)
    N = filter(in(b), c)
    K = filter(in(b), a)
    a2, b2 = vcat(M, K), vcat(K, N)
    out = []
    for (which, aa, bb) in (("A", a2, b), ("B", a, b2), ("AB", a2, b2))
        ('A' in which && aa == a) && continue
        ('B' in which && bb == b) && continue
        parseable, name = spell(c, aa, bb)
        push!(out, Dict("name" => name, "parseableName" => parseable, "extents" => el["extents"],
                        "source" => tc, "source_name" => el["name"], "permuted" => which,
                        "A" => a, "A_to" => aa, "B" => b, "B_to" => bb))
    end
    out
end

function suite(tcs)
    all_variants = []
    for v in reduce(vcat, variants.(tcs))
        # the tuner tells problems apart by name: a variant that another TC already gave
        # (TC20 and TC28 with both operands permuted are the same GEMM) is tuned once
        same = findfirst(w -> w["parseableName"] == v["parseableName"], all_variants)
        if same !== nothing
            println(stderr, "   TC$(v["source"]) -> $(v["name"]) ($(v["permuted"])) is variant $same")
            continue
        end
        push!(all_variants, v)
        println(stderr, "$(length(all_variants)): TC$(v["source"]) $(v["source_name"]) -> $(v["name"]) (permuted: $(v["permuted"]))")
    end
    JSON.print(stdout, all_variants, 2)
end

# CUDA only for timing (CUDA.@elapsed must be defined before the function below is read)
const MODE = get(ARGS, 1, "")
if MODE == "times"
    using CUDA, GemmKernels
end

MODE == "times" && @eval function times(path, out)
    function best_time(f; runs = 20)
        for _ in 1:3; f(); end
        CUDA.synchronize()
        minimum(CUDA.@elapsed(f()) for _ in 1:runs)
    end
    io = open(out, "w")
    println(io, "variant,source,name,permuted,operand,elements,permutedims_us,copy_us,permute_tensor_us,permute_best_us,best_variant")
    for (i, v) in enumerate(JSON.parsefile(path))
        ext = v["extents"]
        for op in ("A", "B")
            occursin(op, v["permuted"]) || continue
            from, to = Int.(v[op]), Int.(v[op * "_to"])
            src = CUDA.rand(Float16, Tuple(ext[from]))
            dst = CuArray{Float16}(undef, Tuple(ext[to]))
            perm = Tuple(indexin(to, from))
            t_perm = best_time(() -> permutedims!(dst, src, perm))
            flat = CuArray{Float16}(undef, length(src))
            t_copy = best_time(() -> copyto!(flat, vec(src)))
            @assert Array(dst) == permutedims(Array(src), perm)
            # GemmKernels' own permutation kernel (ALGO_TGETT), where this version has it
            t_ours = if isdefined(GemmKernels.Tensors, :permute_tensor!)
                fill!(dst, 0)
                t = best_time(() -> GemmKernels.Tensors.permute_tensor!(dst, src, perm))
                @assert Array(dst) == permutedims(Array(src), perm)
                t
            else
                NaN
            end
            # the fastest variant of the permutation kernel (where this version has variants;
            # permute_tensor_us above is the default variant's)
            t_best, best = if isdefined(GemmKernels.Tensors, :choose_permute_variant!)
                # keyed by size too since PERMUTE_CHOOSE (4 December 2026)
                key = isdefined(GemmKernels.Tensors, :PERMUTE_CHOOSE) ? (Float16, Tuple(Int.(perm)), size(src)) :
                                                                         (Float16, perm)
                delete!(GemmKernels.Tensors.PERMUTE_VARIANT, key)
                t_default = best_time(() -> GemmKernels.Tensors.permute_tensor!(dst, src, perm))
                GemmKernels.Tensors.choose_permute_variant!(dst, src, perm)
                bv = GemmKernels.Tensors.PERMUTE_VARIANT[key]
                fill!(dst, 0)
                t = best_time(() -> GemmKernels.Tensors.permute_tensor!(dst, src, perm))
                @assert Array(dst) == permutedims(Array(src), perm)
                delete!(GemmKernels.Tensors.PERMUTE_VARIANT, key)
                t_ours = t_default
                t, "$(bv.qmerge ? "merged" : "unmerged") $(bv.shape)$(bv.pairs ? " pairs" : "")"
            else
                NaN, ""
            end
            line = join(Any[i, v["source"], v["name"], v["permuted"], op, length(src),
                            round(1e6 * t_perm; digits = 1), round(1e6 * t_copy; digits = 1),
                            round(1e6 * t_ours; digits = 1), round(1e6 * t_best; digits = 1), best], ",")
            println(io, line); println(line)
            CUDA.unsafe_free!.((src, dst, flat))
        end
    end
    close(io)
end

if length(ARGS) >= 2 && MODE == "suite"
    suite(parse.(Int, split(ARGS[2], ',')))
elseif length(ARGS) >= 2 && MODE == "times"
    times(ARGS[2], get(ARGS, 3, "permute-times.csv"))
else
    println(stderr, "usage: permute-trial.jl suite <TCCG numbers> > suite.json | times suite.json [out.csv]")
    exit(1)
end
