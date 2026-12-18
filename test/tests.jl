using Distributed, XUnit, Dates
using CUDA, GemmKernels
CUDA.allowscalar(false)

if myid() == 1
    using InteractiveUtils
    @info "Julia details:\n" * sprint(io->InteractiveUtils.versioninfo(io))
    @info "CUDA details:\n" * sprint(io->CUDA.versioninfo(io))
end

t0 = now()
try
    @testset runner=DistributedTestRunner() "GemmKernels.jl" begin
        include("tiling.jl")
        include("cta-swizzle.jl")
        include("block-shape.jl")
        include("matmul.jl")
        include("blas.jl")
        include("async-copy.jl")
        include("gett-layout.jl")
        include("gett-modes.jl")
        include("examples.jl")
        include("contraction.jl")
        include("contraction-configs.jl")
        include("split-k.jl")
        include("tuning-overrides.jl")
        include("baseline.jl")
        include("kernel-cache.jl")
        include("rowmajor-d.jl")
        include("pipelined-ng-stages.jl")
        include("gett-indexing.jl")
        include("gett-edge.jl")
        include("sliced.jl")
        include("permute.jl")
        include("mma.jl")
        include("direct.jl")
    end
finally
    if myid() == 1
        t1 = now()
        elapsed = canonicalize(Dates.CompoundPeriod(t1-t0))
        println("Testing finished in $elapsed")
    end
end

