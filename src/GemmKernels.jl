module GemmKernels

using CUDA
using LinearAlgebra

# GemmKernels compiles and links its kernels itself, with some of CUDA.jl's internals. CUDA.jl 6
# split CUDA.jl into CUDACore and other packages, and `CUDA` re-exports only their public names:
# the internals are in CUDACore there (CUDA_INTERNALS), and some of their interfaces changed
# (CUDA6). CUDA.jl 5 has them in `CUDA` itself.
const CUDA_INTERNALS = isdefined(CUDA, :CUDACore) ? getfield(CUDA, :CUDACore) : CUDA
const CUDA6 = CUDA_INTERNALS !== CUDA

# device primitives: tensor-core programming (alongside CUDA.WMMA) and asynchronous copies
include("mma.jl")
include("async-copy.jl")
include("hopper.jl")

# utilities
include("tiling.jl")
include("array.jl")
include("utils.jl")

# framework
include("layout.jl")
include("operator.jl")
include("cta-swizzle.jl")
include("config.jl")
include("epilogue.jl")
include("kernel.jl")
include("transform.jl")

# instantiations
include("matmul.jl")

include("tensors/Tensors.jl")

# The L2 prefetch size a global layout suggests for the asynchronous copies of a block's tile of
# `block_size` (Layout.prefetch_size), as a compile-time constant for the kernels. Defined after
# the layouts, the GETT layouts included: a generator only sees the methods defined before it.
@generated layout_prefetch(::Type{L}, ::Val{block_size}) where {L, block_size} =
    :(Val($(Layout.prefetch_size(L, block_size))))

end
