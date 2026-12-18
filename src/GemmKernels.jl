module GemmKernels

using CUDA
using LinearAlgebra

# device primitives: tensor-core programming (alongside CUDA.WMMA) and asynchronous copies
include("mma.jl")
include("async-copy.jl")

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

end
