module GETTLayout

using CUDA
using GemmKernels.Layout
using GemmKernels.Tiling
using LLVMLoopInfo: @loopinfo

@inline function sloada(::Type{Layout.Vec{NUMEL, T}}, workspace, offset::Int,
                        strideOverExtent::Int) where {NUMEL, T}
    return ntuple(Val(NUMEL)) do i
        @inbounds VecElement{T}(workspace[offset + (i - 1) * strideOverExtent])
    end
end

@inline function sstorea!(::Type{Layout.Vec{NUMEL, T}}, workspace, val, offset::Int,
                          strideOverExtent::Int) where {NUMEL, T}
    for i in 1 : NUMEL
        @inbounds workspace[offset + (i - 1) * strideOverExtent] = val[i].value
    end
end

abstract type GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2,
                                 isLoadOrStoreStrided, strideOverExtent
                                } <: Layout.UnsafeAlignedColMajor{T} end

abstract type GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2,
                                 isLoadOrStoreStrided, strideOverExtent
                                } <: Layout.UnsafeAlignedRowMajor{T} end

Base.@propagate_inbounds @inline function Layout.load(
        ::Union{
            Type{GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2,
                                    isLoadOrStoreStrided, strideOverExtent}},
            Type{GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2,
                                    isLoadOrStoreStrided, strideOverExtent}}
        }, workspace, tile::Tile{size}
    ) where {T, divT1, modT1, strides1, divT2, modT2, strides2,
             isLoadOrStoreStrided, strideOverExtent, size}

    # Each thread loads/stores exactly the elements of its tile. Note that this can be fewer
    # than 16 bytes (when a block has few elements per thread), so we must not assume a
    # fixed 128-bit vector width: that would access memory outside of the tile at an
    # address that is not 16-byte aligned.
    NUMEL = size[1] * size[2]

    G1 = tile.base[1] + tile.offset[1]
    G2 = tile.base[2] + tile.offset[2]

    offset = 1

    @loopinfo unroll for i in eachindex(divT1)
        stride_offset = (G1 ÷ divT1[i]) % modT1[i]
        offset += stride_offset * strides1[i]
    end

    @loopinfo unroll for i in eachindex(divT2)
        stride_offset = (G2 ÷ divT2[i]) % modT2[i]
        offset += stride_offset * strides2[i]
    end

    if (isLoadOrStoreStrided == false)
        return Layout.vloada(Layout.Vec{NUMEL, T}, pointer(workspace), offset)
    else
        return GETTLayout.sloada(Layout.Vec{NUMEL, T}, workspace, offset, strideOverExtent)
    end
end

Base.@propagate_inbounds @inline function Layout.store!(
        ::Union{
            Type{GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2,
                                    isLoadOrStoreStrided, strideOverExtent}},
            Type{GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2,
                                    isLoadOrStoreStrided, strideOverExtent}}
        }, workspace, value, tile::Tile{size}
    ) where {T, divT1, modT1, strides1, divT2, modT2, strides2,
             isLoadOrStoreStrided, strideOverExtent, size}

    # Each thread loads/stores exactly the elements of its tile. Note that this can be fewer
    # than 16 bytes (when a block has few elements per thread), so we must not assume a
    # fixed 128-bit vector width: that would access memory outside of the tile at an
    # address that is not 16-byte aligned.
    NUMEL = size[1] * size[2]

    G1 = tile.base[1] + tile.offset[1]
    G2 = tile.base[2] + tile.offset[2]

    offset = 1

    @loopinfo unroll for i in eachindex(divT1)
        stride_offset = (G1 ÷ divT1[i]) % modT1[i]
        offset += stride_offset * strides1[i]
    end

    @loopinfo unroll for i in eachindex(divT2)
        stride_offset = (G2 ÷ divT2[i]) % modT2[i]
        offset += stride_offset * strides2[i]
    end

    if (isLoadOrStoreStrided == false)
        return Layout.vstorea!(Layout.Vec{NUMEL, T}, pointer(workspace), value, offset)
    else
        GETTLayout.sstorea!(Layout.Vec{NUMEL, T}, workspace, value, offset, strideOverExtent)
    end
end


# Asynchronous copies (see Layout.copy_async!): only non-strided GETT layouts store the
# elements of a thread's tile contiguously.
Layout.contiguous_tiles(
        ::Union{
            Type{GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}},
            Type{GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}}
        }
    ) where {T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent} =
    isLoadOrStoreStrided == false

Base.@propagate_inbounds @inline function Layout.tile_pointer(
        ::Union{
            Type{GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}},
            Type{GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}}
        },
        workspace, tile::Tile
    ) where {T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}

    G1 = tile.base[1] + tile.offset[1]
    G2 = tile.base[2] + tile.offset[2]

    offset = 1

    @loopinfo unroll for i in eachindex(divT1)
        stride_offset = (G1 ÷ divT1[i]) % modT1[i]
        offset += stride_offset * strides1[i]
    end

    @loopinfo unroll for i in eachindex(divT2)
        stride_offset = (G2 ÷ divT2[i]) % modT2[i]
        offset += stride_offset * strides2[i]
    end

    return pointer(workspace) + (offset - 1) * sizeof(T)
end

# TODO: Write test. One example given below.
# precomputeGETTLayoutConstants([16, 512, 32], ([1, 3], [2]))
# result: ((1, 3), (2,), (1, 16), (1,), (16, 512, 32), (1, 8192), (16,))

# The vectorised (and strided) copies of the GETT layouts compute the address of a thread's
# copy tile from its first element, and assume that its other elements follow in memory,
# one after another (or at a fixed stride). That only holds as long as the tile stays within
# one tensor mode, or within a run of modes that are consecutive in memory: a copy that
# crosses from one mode into the next, non-adjacent one silently reads or writes the wrong
# elements. Copy tiles start at multiples of their size, so no copy crosses such a boundary
# if and only if the extent of that run of modes is a multiple of the copy's size.
#
# Returns `nothing` if the copies of a layout with these constants, with copy tiles of
# `tile_size` (a NamedTuple, in the layout's dimension order), stay within the runs of modes,
# and otherwise the dimension, the number of elements of a copy, and the extent of the run.
function copy_tile_crossing(modT1, strides1, modT2, strides2, tile_size)
    for (d, modT, strides) in ((1, modT1, strides1), (2, modT2, strides2))
        n = Tuple(tile_size)[d]
        n == 1 && continue
        run = 1
        for j in eachindex(modT)
            run *= modT[j]
            (j < length(modT) && strides[j + 1] == strides[j] * modT[j]) || break
        end
        run % n == 0 || return (d, n, run)
    end
    return nothing
end

copy_tile_crossing(L, tile_size) = nothing
copy_tile_crossing(::Type{<:GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2}},
                   tile_size) where {T, divT1, modT1, strides1, divT2, modT2, strides2} =
    copy_tile_crossing(modT1, strides1, modT2, strides2, tile_size)
copy_tile_crossing(::Type{<:GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2}},
                   tile_size) where {T, divT1, modT1, strides1, divT2, modT2, strides2} =
    copy_tile_crossing(modT1, strides1, modT2, strides2, tile_size)

# The L2 prefetch size of a block's asynchronous copies (Layout.prefetch_size; 20 December 2026):
# 128 bytes when a block's tile of `block_size` reads runs of at least 128 contiguous bytes, from
# the tile's first element: the modes of both dimensions in the order of their strides, as long as
# each continues the run (its stride is the run so far) and the tile spans every value of it but
# the last one counted (a mode of `extent` values with divisor `div` in a dimension of which the
# tile spans `n` indices: min(extent, n / div) values). TCCG TC2's A, its K mode contiguous and
# BLOCK_K = 64: 128 bytes; its B, whose contiguous N mode (24) the tile spans whole, continued by
# the K mode: one run over the tile. TC9's tiles, BLOCK_K = 16 along its contiguous K mode: 32
# bytes (ptxas prefetches the former by itself, not the latter, where a forced prefetch cost 4-7%).
function contiguous_run(divT1, modT1, strides1, divT2, modT2, strides2, block_size)
    modes = [(strides1[i], divT1[i], modT1[i], block_size[1]) for i in eachindex(modT1)]
    append!(modes, [(strides2[i], divT2[i], modT2[i], block_size[2]) for i in eachindex(modT2)])
    sort!(modes; by = first)
    run = 1
    for (stride, div, extent, n) in modes
        stride == run || break
        spanned = div >= n ? 1 : min(extent, n ÷ div)
        run *= spanned
        spanned == extent || break
    end
    return run
end
prefetch_for(T, run) = sizeof(T) * run >= 128 ? 128 : 0
Layout.prefetch_size(::Type{<:GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2}},
                     block_size) where {T, divT1, modT1, strides1, divT2, modT2, strides2} =
    prefetch_for(T, contiguous_run(divT1, modT1, strides1, divT2, modT2, strides2, block_size))
Layout.prefetch_size(::Type{<:GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2}},
                     block_size) where {T, divT1, modT1, strides1, divT2, modT2, strides2} =
    prefetch_for(T, contiguous_run(divT1, modT1, strides1, divT2, modT2, strides2, block_size))

# Mode fusion (opt-in, FUSE_MODES[]; 4 December 2026). A tensor's offset is the sum over the
# modes of a GEMM dimension of `(G ÷ div) % extent * stride`. Two modes that are consecutive in
# the GEMM dimension's order and also adjacent, in that order, in this tensor (the second's
# stride is the first's stride times its extent) contribute
#     (G ÷ d) % e1 * s + (G ÷ (d e1)) % e2 * s e1  ==  (G ÷ d) % (e1 e2) * s,
# so they can be handled as one mode: the same offsets with one division, one modulo and one
# multiplication fewer per fused mode, in every address the layout computes. Each tensor is
# fused on its own (A's M modes need not be adjacent in D for A's to fuse). Example: TCCG TC9
# (abcd-ea-ebcd), whose N modes b, c, d are adjacent and in order in both B and D: three modes
# of 72 become one of 373,248. On the RTX 2080 Ti, its best kernel spent about 60% of its
# instructions on integer address arithmetic (IMAD, ISETP, IADD3, LEA) and 8% on HMMA (p14).
# FUSE_MODES[] is the default of the layouts' `fuse` (and setUpGETTKernel's, ContractionPlan's fuseModes).
const FUSE_MODES = Ref(false)

# the runs of consecutive entries of `dims` (tensor mode positions, in GEMM order) that are
# also adjacent and in order in the tensor: (first position, number of modes) per run
function fused_runs(dims)
    runs = Tuple{Int, Int}[]
    for d in dims
        if !isempty(runs) && d == runs[end][1] + runs[end][2]
            runs[end] = (runs[end][1], runs[end][2] + 1)
        else
            push!(runs, (d, 1))
        end
    end
    return runs
end

export precomputeGETTLayoutConstants
function precomputeGETTLayoutConstants(
    extent::Vector{Int},
    dimensions::Tuple{Vector{Int}, Vector{Int}},
    isLoadOrStoreStrided::Bool,
    strideOver::Union{Vector{Int}, Nothing} = nothing;
    fuse::Bool = FUSE_MODES[],
)
    fuse && return precomputeFusedGETTLayoutConstants(extent, dimensions, isLoadOrStoreStrided, strideOver)
    # 1. Convert the tensor strides from Tuple{Vector{Int}, Vector{int}}  to two separate
    # Tuple{Int, Int, ...}.

    # → For the A matrix this will contain the tensor strides corresponding to the M stride.
    # e.g. for D[A, B, C] = A[B, D, A] * B[D, C] this will be (1, 3), since B and A belong
    # to the M stride.
    dimensionsT1 = Tuple(x for x in dimensions[1])
    # → analogous, T2_stride will be equal to (2,) for the above example, since D belongs to
    # the K stride.
    dimensionsT2 = Tuple(x for x in dimensions[2])


    # 2. Precompute the divisors used to calculate the tensor stride offsets.
    # → T1_stride_offset = (M ÷ divT1[i]) % T1_mod[i]
    divT1 = Vector{Int}(undef, length(dimensionsT1))
    div = 1
    for (idx, stride_idx) in enumerate(dimensionsT1)
        divT1[idx] = div
        div *= extent[stride_idx]
    end
    divT1 = Tuple(x for x in divT1)

    # 2b. Do the same for T2_stride.
    divT2 = Vector{Int}(undef, length(dimensionsT2))
    div = 1
    for (idx, stride_idx) in enumerate(dimensionsT2)
        divT2[idx] = div
        div *= extent[stride_idx]
    end
    divT2 = Tuple(x for x in divT2)


    # 3. Precompute the moduli used to calculate the tensor stride offsets.
    # These are simply the extents of the tensor. Again, converted to Tuple{Int, Int, ...}.
    modT1 = Tuple(extent[dimensionsT1[i]] for i in eachindex(dimensionsT1))
    modT2 = Tuple(extent[dimensionsT2[i]] for i in eachindex(dimensionsT2))


    # 4. Precompute the multiplicative terms used to calculate the GEMM stride offsets.
    # → offset += T1_stride_offset * strides1[i]
    strides1 = Vector{Int}(undef, length(dimensionsT1))
    for (idx, stride_idx) in enumerate(dimensionsT1)
        strides1[idx] = 1
        for j = 1 : (stride_idx - 1)
            strides1[idx] *= extent[j]
        end
    end
    strides1 = Tuple(x for x in strides1)

    # 4b. Do the same for strides2.
    strides2 = Vector{Int}(undef, length(dimensionsT2))
    for (idx, stride_idx) in enumerate(dimensionsT2)
        strides2[idx] = 1
        for j = 1 : (stride_idx - 1)
            strides2[idx] *= extent[j]
        end
    end
    strides2 = Tuple(x for x in strides2)

    # 5. Convert the Bool to an Int.
    isLoadOrStoreStrided = Int(isLoadOrStoreStrided)

    # 5.b If the load or store is strided, then precompute the size of the dimensions to
    # stride over.
    strideOverExtent = 1
    if (isnothing(strideOver) == false && isLoadOrStoreStrided == true)
        for stride_idx in strideOver
            strideOverExtent *= extent[stride_idx]
        end
    end

    return (
        divT1, divT2,
        modT1, modT2,
        strides1, strides2,
        isLoadOrStoreStrided, strideOverExtent,
    )
end

# as precomputeGETTLayoutConstants, with the modes of each run (see fused_runs) as one mode
function precomputeFusedGETTLayoutConstants(extent, dimensions, isLoadOrStoreStrided, strideOver)
    stride_of(pos) = prod(extent[1:pos-1]; init = 1)
    function constants(dims)
        divs, mods, strides = Int[], Int[], Int[]
        div = 1
        for (first, n) in fused_runs(dims)
            e = prod(extent[first:first+n-1])
            push!(divs, div); push!(mods, e); push!(strides, stride_of(first))
            div *= e
        end
        return Tuple(divs), Tuple(mods), Tuple(strides)
    end
    divT1, modT1, strides1 = constants(dimensions[1])
    divT2, modT2, strides2 = constants(dimensions[2])
    strided = Int(isLoadOrStoreStrided)
    strideOverExtent = 1
    if !isnothing(strideOver) && isLoadOrStoreStrided
        for stride_idx in strideOver
            strideOverExtent *= extent[stride_idx]
        end
    end
    return (divT1, divT2, modT1, modT2, strides1, strides2, strided, strideOverExtent)
end

# Leaner address arithmetic (opt-in, see `createGETTLayout`'s `indexing`). The layouts above
# compute every element offset as a sum over the tensor modes of
# `(G ÷ divisor) % extent * stride`, in signed 64-bit arithmetic. The GPU has no 64-bit
# multiply, so each division or modulo by a constant takes several instructions, and in
# kernels like TCCG TC22 they make up most of the main loop. These layouts compute the same
# offsets in unsigned 32-bit arithmetic (for tensors with fewer than 2^31 elements) and without
# the modulo of the last mode of each dimension, which is redundant: G is smaller than the
# product of the extents, so the last quotient is smaller than its extent. The original layouts
# stay the default, as the generated code is sensitive to such changes: on an RTX 6000 Ada,
# these made 8 of 9 TCCG contractions 2-27% faster but one 7% slower, so the tuner chooses.
# (Unsigned 64-bit arithmetic was tried too: it was erratic, up to 25x slower.)
# `direct`: whether loads, stores and tile pointers use lean_pointer (Layout.direct_pointers).
abstract type GETTLayoutLeanColMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                                     isLoadOrStoreStrided, strideOverExtent, direct
                                    } <: Layout.UnsafeAlignedColMajor{T} end

abstract type GETTLayoutLeanRowMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                                     isLoadOrStoreStrided, strideOverExtent, direct
                                    } <: Layout.UnsafeAlignedRowMajor{T} end

const GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                     isLoadOrStoreStrided, strideOverExtent} = Union{
    Type{<:GETTLayoutLeanColMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                                  isLoadOrStoreStrided, strideOverExtent}},
    Type{<:GETTLayoutLeanRowMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                                  isLoadOrStoreStrided, strideOverExtent}}}

lean_direct(::Type{<:GETTLayoutLeanColMajor{T, IT, d1, m1, s1, d2, m2, s2, st, soe, direct}}) where
    {T, IT, d1, m1, s1, d2, m2, s2, st, soe, direct} = direct
lean_direct(::Type{<:GETTLayoutLeanRowMajor{T, IT, d1, m1, s1, d2, m2, s2, st, soe, direct}}) where
    {T, IT, d1, m1, s1, d2, m2, s2, st, soe, direct} = direct

# The 1-based element offset of logical position (G1, G2), as straight-line code in IT (with
# `base` zero: the 0-based offset, in IT).
# Always inlined: Julia's inliner left it a call, in 92 of the 479 fastest kernels on an RTX 4070,
# among them the best of TC7, 31, 33, 35, 36, 38-40, 43, 44 and 46. (Not with a default for
# `base`: the generated method then loses its inline flag, whether @inline stands in front or
# Expr(:meta, :inline) in the body; hence the method for base 1 below.)
@generated function lean_offset(::Type{IT}, G1, G2, ::Val{divT1}, ::Val{modT1}, ::Val{strides1},
                                ::Val{divT2}, ::Val{modT2}, ::Val{strides2}, ::Val{base}) where
                                {IT, divT1, modT1, strides1, divT2, modT2, strides2, base}
    ex = quote
        $(Expr(:meta, :inline))
        g1 = G1 % $IT
        g2 = G2 % $IT
        offset = $(IT(base))
    end
    for (g, divT, modT, strides) in ((:g1, divT1, modT1, strides1), (:g2, divT2, modT2, strides2))
        n = length(divT)
        for i in 1:n
            q = divT[i] == 1 ? g : :(div($g, $(IT(divT[i]))))
            t = i == n ? q : :(rem($q, $(IT(modT[i]))))
            term = strides[i] == 1 ? t : :($t * $(IT(strides[i])))
            push!(ex.args, :(offset += $term))
        end
    end
    push!(ex.args, base == 1 ? :(return Int(offset)) : :(return offset))
    return ex
end
@inline lean_offset(::Type{IT}, G1, G2, d1::Val, m1::Val, s1::Val, d2::Val, m2::Val, s2::Val) where {IT} =
    lean_offset(IT, G1, G2, d1, m1, s1, d2, m2, s2, Val(1))

@inline lean_offset(::GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2},
                    tile) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2} =
    lean_offset(IT, tile.index[1], tile.index[2],
                Val(divT1), Val(modT1), Val(strides1), Val(divT2), Val(modT2), Val(strides2))

# The address of logical position (G1, G2) (Layout.direct_pointers): the workspace's plus, per
# dimension, its offset in bytes, added to the 64-bit address on its own. A dimension with one
# mode adds G times the stride, in Int: LLVM then turns the address of each K-step into an
# increment of the previous one. A dimension with several modes adds its offset as lean_offset
# computes it, in IT (non-negative), widened once and times the element size. Offline, for
# sm_89 (TCCG TC20's best configuration on an RTX 4070 and TC20-30's layouts with it), the main
# loops became 13-24% shorter; adding the whole offset in IT at once instead left a plain GEMM's
# K-steps widened each time (its main loop 8-17% longer), and adding each mode's term to the
# 64-bit address on its own made the TCs' loops 6-12% longer than this, with more spills.
@generated function lean_pointer(::Type{IT}, ::Type{T}, ptr, G1, G2, ::Val{divT1}, ::Val{modT1}, ::Val{strides1},
                                 ::Val{divT2}, ::Val{modT2}, ::Val{strides2}) where
                                 {IT, T, divT1, modT1, strides1, divT2, modT2, strides2}
    ex = quote
        $(Expr(:meta, :inline))
        p = ptr
    end
    for (G, divT, modT, strides) in ((:G1, divT1, modT1, strides1), (:G2, divT2, modT2, strides2))
        n = length(divT)
        if n == 1 && divT[1] == 1
            push!(ex.args, :(p += $G * $(strides[1] * sizeof(T))))
            continue
        end
        g, o = gensym(:g), gensym(:o)
        push!(ex.args, :($g = $G % $IT))
        push!(ex.args, :($o = zero($IT)))
        for i in 1:n
            q = divT[i] == 1 ? g : :(div($g, $(IT(divT[i]))))
            t = i == n ? q : :(rem($q, $(IT(modT[i]))))
            term = strides[i] == 1 ? t : :($t * $(IT(strides[i])))
            push!(ex.args, :($o += $term))
        end
        push!(ex.args, :(p += Int($o) * $(sizeof(T))))
    end
    push!(ex.args, :(return p))
    return ex
end

@inline lean_pointer(::GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2},
                     workspace, tile) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2} =
    lean_pointer(IT, T, pointer(workspace), tile.index[1], tile.index[2],
                 Val(divT1), Val(modT1), Val(strides1), Val(divT2), Val(modT2), Val(strides2))

Base.@propagate_inbounds @inline function Layout.load(
        L::GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                          isLoadOrStoreStrided, strideOverExtent},
        workspace, tile::Tile{size}
    ) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
             isLoadOrStoreStrided, strideOverExtent, size}
    NUMEL = size[1] * size[2]
    if isLoadOrStoreStrided == false && lean_direct(L)
        return Layout.vloada(Layout.Vec{NUMEL, T}, lean_pointer(L, workspace, tile))
    end
    offset = lean_offset(L, tile)
    if (isLoadOrStoreStrided == false)
        return Layout.vloada(Layout.Vec{NUMEL, T}, pointer(workspace), offset)
    else
        return GETTLayout.sloada(Layout.Vec{NUMEL, T}, workspace, offset, strideOverExtent)
    end
end

Base.@propagate_inbounds @inline function Layout.store!(
        L::GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                          isLoadOrStoreStrided, strideOverExtent},
        workspace, value, tile::Tile{size}
    ) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
             isLoadOrStoreStrided, strideOverExtent, size}
    NUMEL = size[1] * size[2]
    if isLoadOrStoreStrided == false && lean_direct(L)
        return Layout.vstorea!(Layout.Vec{NUMEL, T}, lean_pointer(L, workspace, tile), value)
    end
    offset = lean_offset(L, tile)
    if (isLoadOrStoreStrided == false)
        return Layout.vstorea!(Layout.Vec{NUMEL, T}, pointer(workspace), value, offset)
    else
        GETTLayout.sstorea!(Layout.Vec{NUMEL, T}, workspace, value, offset, strideOverExtent)
    end
end

Layout.contiguous_tiles(
        ::GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                         isLoadOrStoreStrided, strideOverExtent}
    ) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
             isLoadOrStoreStrided, strideOverExtent} =
    isLoadOrStoreStrided == false

Base.@propagate_inbounds @inline Layout.tile_pointer(
        L::GETTLayoutLean{T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                          isLoadOrStoreStrided, strideOverExtent},
        workspace, tile::Tile
    ) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2,
             isLoadOrStoreStrided, strideOverExtent} =
    lean_direct(L) ? lean_pointer(L, workspace, tile) :
                               pointer(workspace) + (lean_offset(L, tile) - 1) * sizeof(T)

# Partial edge tiles (opt-in, see `createGETTLayout`'s `bounds`). The layouts above require
# the GEMM dimensions to be multiples of the block shape, so the tensors are padded: whole
# modes, which for a 128-wide tile over two modes of 72 means padding one to 80, i.e. 11% more
# work per dimension. GETTLayoutMasked instead lets the last row and column of thread blocks
# extend past the edge: it wraps a GETT layout, and skips the stores of the tiles of each
# thread whose logical coordinate lies beyond `bound1` (first dimension) or `bound2` (second
# dimension). A bound of 0 means that dimension is not masked. A thread's tile never straddles
# a bound: `setUpGETTKernel` requires the bounds to be multiples of the tile sizes of the
# copies.
#
# Loads beyond a bound need no zeros: a row of A beyond M (a column of B beyond N) only
# contributes to rows (columns) of D beyond M (N), which are never stored. So instead of
# masking them, such loads read the last tile within the bound again ("clamped"). Unlike
# masked loads, that needs no branch and no zero values, and keeps the generated code close to
# that of the padded layouts. With masked loads, LLVM restructured the main loops of the
# pipelined kernels, and pipelined_ng spilled registers (TCCG TC13, TC19 and TC24 became
# 16-34% slower than with padding); with clamped loads, TC19 and TC24 are 4% and 16% faster
# than with padding.
abstract type GETTLayoutMasked{T, L, bound1, bound2} <: Layout.LayoutBase{T} end

@inline function in_bounds(::Type{GETTLayoutMasked{T, L, bound1, bound2}}, tile) where {T, L, bound1, bound2}
    (bound1 == 0 || tile.index[1] < bound1) &&
        (bound2 == 0 || tile.index[2] < bound2)
end

# the tile, moved back to the last tile within the bounds if it lies beyond them
@inline function clamp_tile(::Type{GETTLayoutMasked{T, L, bound1, bound2}},
                            tile::Tile{size, names, TT}) where {T, L, bound1, bound2, size, names, TT}
    G1 = tile.index[1]
    G2 = tile.index[2]
    C1 = bound1 == 0 ? G1 : min(G1, oftype(G1, bound1 - size[1]))
    C2 = bound2 == 0 ? G2 : min(G2, oftype(G2, bound2 - size[2]))
    return Tile{size, names, TT}(NamedTuple{names}((C1 - tile.offset[1], C2 - tile.offset[2])), tile.offset)
end

Base.@propagate_inbounds @inline Layout.load(
        M::Type{GETTLayoutMasked{T, L, bound1, bound2}}, workspace, tile::Tile
    ) where {T, L, bound1, bound2} =
    Layout.load(L, workspace, clamp_tile(M, tile))

Base.@propagate_inbounds @inline function Layout.store!(
        M::Type{GETTLayoutMasked{T, L, bound1, bound2}}, workspace, value, tile::Tile
    ) where {T, L, bound1, bound2}
    if in_bounds(M, tile)
        Layout.store!(L, workspace, value, tile)
    end
    return
end

# A single element (Layout.store_element!, as the direct kernels store D from the registers):
# a predicated store (Layout.vstore_if!) instead of a branch around it. With store!, LLVM sinks
# each element's address computation into the branch of its check, where it can't share it with
# the thread's other elements: in the direct kernel for TCCG TC9 (M = 72, partial edge tiles),
# 28 instructions per element of D, 1184 in the kernel instead of 512 with padding (sm_75).
#
# The address is that of tile_pointer, without the modulo of the last mode of each dimension (as
# the lean layouts compute it): within the bounds it is redundant, and beyond them nothing is
# stored. Then a thread's elements in a row (column) differ by constants along the dimension's
# first mode (TC9's direct kernel with default indexing: 656 instead of 768 instructions, sm_75;
# its 32 stores still each take an address register, 140 registers in all where the kernel
# through shared memory has 106; with lean indexing 114).
Base.@propagate_inbounds @inline function Layout.store_element!(
        M::Type{GETTLayoutMasked{T, L, bound1, bound2}}, workspace, value, tile::Tile
    ) where {T, L, bound1, bound2}
    Layout.vstore_if!(element_pointer(L, workspace, tile), value, in_bounds(M, tile))
    return
end

@inline Base.@propagate_inbounds element_pointer(L, workspace, tile) = Layout.tile_pointer(L, workspace, tile)

Base.@propagate_inbounds @inline function element_pointer(
        ::Union{
            Type{GETTLayoutColMajor{T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}},
            Type{GETTLayoutRowMajor{T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}}
        },
        workspace, tile::Tile
    ) where {T, divT1, modT1, strides1, divT2, modT2, strides2, isLoadOrStoreStrided, strideOverExtent}

    G1 = tile.base[1] + tile.offset[1]
    G2 = tile.base[2] + tile.offset[2]

    offset = 1

    @loopinfo unroll for i in eachindex(divT1)
        q = G1 ÷ divT1[i]
        offset += (i == length(divT1) ? q : q % modT1[i]) * strides1[i]
    end

    @loopinfo unroll for i in eachindex(divT2)
        q = G2 ÷ divT2[i]
        offset += (i == length(divT2) ? q : q % modT2[i]) * strides2[i]
    end

    return pointer(workspace) + (offset - 1) * sizeof(T)
end

# the register fragments of the kernels that copy through registers
@inline Layout.fragtype(::Type{GETTLayoutMasked{T, L, bound1, bound2}}, tile_size::NamedTuple) where {T, L, bound1, bound2} =
    Layout.fragtype(L, tile_size)

# asynchronous copies: beyond the bounds, from the clamped tile (a valid address) but reading
# nothing (cp.async's source size 0, zeros in shared memory; 16 December 2026): those rows of A or
# columns of B only make up D's elements beyond the bounds, which are not stored. Copying the
# clamped tile itself, as the loads do, read TCCG TC14's B 1.3 times over in cuBLAS's 64 x 128
# tiles (N = 296 in 3 tiles of 128; p127: 20.7 million L2 sectors read, cuBLAS 17.6 million).
Layout.contiguous_tiles(::Type{GETTLayoutMasked{T, L, bound1, bound2}}) where {T, L, bound1, bound2} =
    Layout.contiguous_tiles(L)

Base.@propagate_inbounds @inline function Layout.copy_async!(
        M::Type{GETTLayoutMasked{T, L, bound1, bound2}}, shared_layout,
        shared_workspace, global_workspace, shared_tile::Tile, global_tile::Tile,
        prefetch::Val = Val(0)
    ) where {T, L, bound1, bound2}
    copy_async_masked!(L, shared_layout, shared_workspace, global_workspace, shared_tile,
                       clamp_tile(M, global_tile), in_bounds(M, global_tile), prefetch)
end
# (the wrapped GETT layouts copy through Layout.copy_async!'s generic method, so with
# Layout.copy_async_if!; a layout with a copy_async! of its own would need a method here)
@inline Base.@propagate_inbounds copy_async_masked!(L, shared_layout, shared_workspace, global_workspace,
                                                    shared_tile, global_tile, inside, prefetch::Val = Val(0)) =
    Layout.copy_async_if!(L, shared_layout, shared_workspace, global_workspace, shared_tile, global_tile, inside, prefetch)

# copies across mode boundaries (see copy_tile_crossing): the lean layouts have the same
# constants, and the masked ones copy like the layouts they wrap
copy_tile_crossing(::Type{<:GETTLayoutLeanColMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2}},
                   tile_size) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2} =
    copy_tile_crossing(modT1, strides1, modT2, strides2, tile_size)
copy_tile_crossing(::Type{<:GETTLayoutLeanRowMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2}},
                   tile_size) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2} =
    copy_tile_crossing(modT1, strides1, modT2, strides2, tile_size)
copy_tile_crossing(::Type{GETTLayoutMasked{T, L, bound1, bound2}}, tile_size) where {T, L, bound1, bound2} =
    copy_tile_crossing(L, tile_size)
Layout.prefetch_size(::Type{<:GETTLayoutLeanColMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2}},
                     block_size) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2} =
    prefetch_for(T, contiguous_run(divT1, modT1, strides1, divT2, modT2, strides2, block_size))
Layout.prefetch_size(::Type{<:GETTLayoutLeanRowMajor{T, IT, divT1, modT1, strides1, divT2, modT2, strides2}},
                     block_size) where {T, IT, divT1, modT1, strides1, divT2, modT2, strides2} =
    prefetch_for(T, contiguous_run(divT1, modT1, strides1, divT2, modT2, strides2, block_size))
Layout.prefetch_size(::Type{GETTLayoutMasked{T, L, bound1, bound2}}, block_size) where {T, L, bound1, bound2} =
    Layout.prefetch_size(L, block_size)

# Partial K tiles (opt-in, see `createGETTLayout`'s `kmask`; the configs' EDGE = "partialk"):
# K need not be a multiple of BLOCK_K either, so the tensors are not padded along K at all. Unlike
# the rows of A beyond M, the elements of A and B beyond K do contribute to every element of D,
# so they must be zeros: GETTLayoutKMasked wraps a GETT layout (masked along M or N or not) and,
# for the tiles of a thread whose coordinate along dimension `kdim` (1 or 2) lies at or beyond
# `kbound`, loads zeros, read from the last tile within the bound (so that no address lies
# beyond the tensor) and replaced, without a branch; an asynchronous copy of such a tile stores
# zeros to shared memory instead. As with the M and N bounds, a thread's tile never straddles
# the bound (`setUpGETTKernel` requires K to be a multiple of the copies' tiles along K). TCCG
# TC9 (K = 72, padded to 80 for BLOCK_K = 16) is memory-bound: its padded B is 11% larger than
# the tensor (3 December 2026).
abstract type GETTLayoutKMasked{T, L, kdim, kbound} <: Layout.LayoutBase{T} end

@inline function in_k(::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, tile) where {T, L, kdim, kbound}
    tile.index[kdim] < kbound
end

@inline function clamp_k(::Type{GETTLayoutKMasked{T, L, kdim, kbound}},
                         tile::Tile{size, names, TT}) where {T, L, kdim, kbound, size, names, TT}
    G = tile.index[kdim]
    C = min(G, oftype(G, kbound - size[kdim]))
    base = ntuple(d -> d == kdim ? C - tile.offset[d] : tile.base[d], Val(2))
    return Tile{size, names, TT}(NamedTuple{names}(base), tile.offset)
end

# zeros of the type a load returns
@inline zero_like(x::NTuple{N, VecElement{E}}) where {N, E} = ntuple(_ -> VecElement(zero(E)), Val(N))
@inline zero_like(x) = zero(x)

Base.@propagate_inbounds @inline function Layout.load(
        M::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, workspace, tile::Tile
    ) where {T, L, kdim, kbound}
    inside = in_k(M, tile)
    x = Layout.load(L, workspace, inside ? tile : clamp_k(M, tile))
    return ifelse(inside, x, zero_like(x))
end

Base.@propagate_inbounds @inline function Layout.store!(
        M::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, workspace, value, tile::Tile
    ) where {T, L, kdim, kbound}
    in_k(M, tile) && Layout.store!(L, workspace, value, tile)
    return
end

@inline Layout.fragtype(::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, tile_size::NamedTuple) where {T, L, kdim, kbound} =
    Layout.fragtype(L, tile_size)

Layout.contiguous_tiles(::Type{GETTLayoutKMasked{T, L, kdim, kbound}}) where {T, L, kdim, kbound} =
    Layout.contiguous_tiles(L)

# beyond K: zeros stored to shared memory instead of an asynchronous copy (the buffer is read
# only after the barrier that follows the copies' wait, as the copies' results are)
Base.@propagate_inbounds @inline function Layout.copy_async!(
        M::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, shared_layout,
        shared_workspace, global_workspace, shared_tile::Tile{size}, global_tile::Tile,
        prefetch::Val = Val(0)
    ) where {T, L, kdim, kbound, size}
    if in_k(M, global_tile)
        Layout.copy_async!(L, shared_layout, shared_workspace, global_workspace, shared_tile, global_tile, prefetch)
    else
        Layout.store!(shared_layout, shared_workspace,
                      ntuple(_ -> VecElement(zero(T)), Val(size[1] * size[2])), shared_tile)
    end
    return
end

copy_tile_crossing(::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, tile_size) where {T, L, kdim, kbound} =
    copy_tile_crossing(L, tile_size)
Layout.prefetch_size(::Type{GETTLayoutKMasked{T, L, kdim, kbound}}, block_size) where {T, L, kdim, kbound} =
    Layout.prefetch_size(L, block_size)

# The address arithmetic of the GETT layouts (see GETTLayoutLean):
#   :default   the original layouts
#   :lean32    unsigned 32-bit, without the redundant modulos (tensors < 2^31 elements)
const GETT_INDEXING = (:default, :lean32)

function createGETTLayout(
    DT::DataType,
    extent::Vector{Int},
    dimensions::Tuple{Vector{Int}, Vector{Int}},
    isColMajor::Bool,
    isLoadOrStoreStrided::Bool,
    strideOver::Union{Vector{Int}, Nothing} = nothing;
    indexing::Symbol = :default,
    bounds::Tuple{Int, Int} = (0, 0),
    kmask::Tuple{Int, Int} = (0, 0),     # (dimension of K, 1 or 2; K), or (0, 0): see GETTLayoutKMasked
    fuse::Bool = FUSE_MODES[],           # fuse consecutive modes (see fused_runs)
    direct::Bool = Layout.direct_pointers(),  # lean layouts: direct pointers (see lean_pointer)
)
    (
        divT1, divT2,
        modT1, modT2,
        strides1, strides2,
        isLoadOrStoreStrided, strideOverExtent
    ) = precomputeGETTLayoutConstants(extent, dimensions, isLoadOrStoreStrided, strideOver; fuse)

    L = if indexing == :default
        if (isColMajor == true)
            GETTLayoutColMajor{DT, divT1, modT1, strides1, divT2, modT2, strides2,
                               isLoadOrStoreStrided, strideOverExtent}
        else
            GETTLayoutRowMajor{DT, divT1, modT1, strides1, divT2, modT2, strides2,
                               isLoadOrStoreStrided, strideOverExtent}
        end
    else
        indexing in GETT_INDEXING ||
            throw(ArgumentError("indexing must be one of $(GETT_INDEXING), but is :$indexing"))
        IT = UInt32
        if (isColMajor == true)
            GETTLayoutLeanColMajor{DT, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                                   isLoadOrStoreStrided, strideOverExtent, direct}
        else
            GETTLayoutLeanRowMajor{DT, IT, divT1, modT1, strides1, divT2, modT2, strides2,
                                   isLoadOrStoreStrided, strideOverExtent, direct}
        end
    end

    # partial edge tiles: mask the dimensions with a non-zero bound
    L = bounds == (0, 0) ? L : GETTLayoutMasked{DT, L, bounds[1], bounds[2]}
    # partial K tiles: zeros beyond K
    return kmask == (0, 0) ? L : GETTLayoutKMasked{DT, L, kmask[1], kmask[2]}
end

end
