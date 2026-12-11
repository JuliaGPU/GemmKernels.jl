# A suite (GK_SUITE) for try-variants.jl's set bk and profile-best.jl: the 48 TCCG contractions,
# then contractions that all take TC20's best configuration (its "source"), each with one
# contiguity of A and B (11 December 2026). In p50, with the same kernel structure, TC20 (A
# contiguous along M, B along N) took 4696 μs on the RTX 4070, the TCs with B contiguous along K
# (TC21, 23, 25-27) 5000-5080 μs, and those with A contiguous along K (TC28-30, B permuted)
# 5370-5490 μs; on the RTX 2080 Ti a plain GEMM with B contiguous along K was 6.5% slower than
# one with B along N, on the RTX 4070 it was not. These entries separate the kernel's part (the
# plain GEMMs, whose K-tiles never cross a mode boundary) from the GETT layouts' part (TC20-30's
# modes of 72):
#   49-52  plain GEMMs of 5184^3 (M = N = K = 72^2): A along M or K, times B along N or K;
#   53     TC22's contraction (B along N, D strided like TC27's) with TC20's structure;
#   54     TC27's contraction (B along K) with TC20's structure;
#   55     TC29's contraction unpermuted (A along K, B along N) with TC20's structure.
#
#   julia --project=tuning tuning/layout-suite.jl > layout-suite.json

using JSON

const SUITE = JSON.parsefile(joinpath(@__DIR__, "..", "test", "benchmark-suite.json"))

letters(parseable) = join([join(Char('a' + parse(Int, m) - 1) for m in split(t, '.')) for t in split(parseable, '-')], '-')
entry(parseable, extents, label, layout) =
    Dict("name" => letters(parseable), "parseableName" => parseable, "extents" => extents, "source" => 20,
         "label" => label, "layout" => merge(Dict("PERMUTE" => "none"), layout))
gemm(parseable, label, acol, bcol) =
    entry(parseable, [72^2, 72^2, 72^2], label,
          Dict("PERM_M" => [1], "PERM_N" => [2], "PERM_K" => [3], "is_A_col_major" => acol, "is_B_col_major" => bcol))
gett(tc, label, perm_m, perm_n, perm_k, acol, bcol) =
    entry(SUITE[tc]["parseableName"], SUITE[tc]["extents"], label,
          Dict("PERM_M" => perm_m, "PERM_N" => perm_n, "PERM_K" => perm_k, "is_A_col_major" => acol, "is_B_col_major" => bcol))

out = Any[SUITE...,
          gemm("1.2-1.3-2.3", "GEMM, A along M, B along N (like TC20)", true, false),
          gemm("1.2-1.3-3.2", "GEMM, A along M, B along K (like TC27)", true, true),
          gemm("1.2-3.1-2.3", "GEMM, A along K, B along N (like TC29)", false, false),
          gemm("1.2-3.1-3.2", "GEMM, A along K, B along K (like TC28)", false, true),
          gett(22, "TC22 (B along N) with TC20's structure", [1, 3], [2, 4], [5, 6], true, false),
          gett(27, "TC27 (B along K) with TC20's structure", [1, 3], [2, 4], [6, 5], true, true),
          gett(29, "TC29 unpermuted (A along K) with TC20's structure", [1, 3], [2, 4], [5, 6], false, false)]
JSON.print(stdout, out, 1)
println()
