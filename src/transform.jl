export Transform
module Transform

using CUDA

# ---------------------
# Elementwise transform
# ---------------------

export Elementwise

"""
    Elementwise{F}

A simple transformation that applies a function elementwise.

# Example
```julia
double_elements = Elementwise(x -> x * 2)
```
"""
struct Elementwise{F}
    func::F
end

@inline Elementwise() = Elementwise(identity)

@inline (transf::Elementwise)(x, tile) = transf.func.(x)

# The function on every element, inlined: with an expensive function (GELU, SiLU, exp), a
# per-element function left as a call takes its argument through local memory and makes the
# kernel save registers around every call (see MMA's broadcasting).

# when dealing with tuples of VecElements, transform the contained values
@inline (transf::Elementwise)(x::NTuple{N, <:VecElement}, tile) where {N} =
    ntuple(@inline(i -> VecElement(@inline transf.func(x[i].value))), Val(N))

# CUDA.WMMA's fragments: element by element here, rather than through CUDA.WMMA's broadcasting
@inline function (transf::Elementwise)(x::CUDA.WMMA.Fragment{M, N, K, FS, T, L, U}, tile) where {M, N, K, FS, T, L, U}
    y = ntuple(@inline(i -> @inline transf.func(x.x[i])), Val(FS))
    return typeof(x)(y)   # (as CUDA.WMMA's broadcasting: the fragment's own type)
end

end
