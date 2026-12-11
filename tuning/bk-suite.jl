# A suite for try-variants.jl's set bk (GK_SUITE): the 48 TCCG contractions, then plain GEMMs of
# the size of TC20-30 (M = N = K = 72^2), with the contiguity of TC20 (A along M, B along N) and
# of TC27 (A along M, B along K). In TC20-30 the K-tiles cross the boundaries of the K modes of
# 72 (and the M and N tiles those of their modes); in these GEMMs they never do. Each takes the
# configurations of its source TCCG contraction, with its own modes' layout.
#
#   julia --project=tuning tuning/bk-suite.jl > bk-suite.json

using JSON

const SUITE = JSON.parsefile(joinpath(@__DIR__, "..", "test", "benchmark-suite.json"))

gemm(parseable, source, label) =
    Dict("name" => join([join(Char('a' + parse(Int, m) - 1) for m in split(t, '.')) for t in split(parseable, '-')], '-'),
         "parseableName" => parseable, "extents" => [72^2, 72^2, 72^2], "source" => source, "label" => label,
         "layout" => Dict("PERM_M" => [1], "PERM_N" => [2], "PERM_K" => [3]))

out = Any[SUITE...,
          gemm("1.2-1.3-2.3", 20, "GEMM like TC20 (A along M, B along N)"),
          gemm("1.2-1.3-3.2", 27, "GEMM like TC27 (A along M, B along K)")]
JSON.print(stdout, out, 1)
println()
