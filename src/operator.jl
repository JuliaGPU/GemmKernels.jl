export Operator
module Operator

using CUDA
using GemmKernels
using GemmKernels.Tiling
using GemmKernels: LocalArray, @immutable, MMA
using LLVMLoopInfo: @loopinfo

# -------------------------------------
# Default definition for padded layouts
# -------------------------------------

for f in (:fragtype_a, :fragtype_b, :fragtype_accum, :load_a, :load_b, :load_c, :store_d, :has_b_pair, :load_b_pair)
    @eval @inline $f(op, ::Type{Layout.Padded{L, P}}, args...) where {L, P} = $f(op, L, args...)
end

# Two adjacent B fragments (along N) with one load where the operator can (16 December 2026):
# has_b_pair(op, layout) says whether load_b_pair(op, layout, workspace, tile) loads the fragment
# at `tile` and the next one along N together (MMAOp 16 × 8 × 16: one ldmatrix .x4).
@inline has_b_pair(op, layout) = false


# -----------------------------------
# Default definition for zero layouts
# -----------------------------------

for f in (:fragtype_a, :fragtype_b, :fragtype_accum)
    @eval @inline $f(op, ::Type{Layout.Zero{T}}, args...) where {T} = $f(op, Layout.UnsafeAlignedColMajor{T}, args...)
end


# ---
# FPU
# ---

# CT is the compute type used to perform scalar operations in.
# AT is the accumulator type used to accumulate partial results.
# mb, nb, kb are the base operator shapes (kb must be equal to 1 for now).
# M, N, K must be multiples of mb, nb, and kb respectively.
abstract type GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT} end

@inline shape(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}) where {M, N, K, mb, nb, kb, CT, AT} = (M = M, N = N, K = K)
@inline base_shape(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}) where {M, N, K, mb, nb, kb, CT, AT} = (M = M, N = N, K = K, mb = mb, nb = nb, kb = kb)

for (layout_type, convert_index_func) in [
                                        (Layout.ColMajor, identity),
                                        (Layout.UnsafeAlignedColMajor, identity),
                                        (Layout.RowMajor, x -> reverse(Tuple(x))),
                                        (Layout.UnsafeAlignedRowMajor, x -> reverse(Tuple(x))),
                                       ]
    @eval begin
        @inline function fragtype_a(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}) where {M, N, K, mb, nb, kb, CT, AT, DT}
            return NTuple{M * K ÷ mb, CT}
        end
        @inline function fragtype_b(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}) where {M, N, K, mb, nb, kb, CT, AT, DT}
            return NTuple{K * N ÷ nb, CT}
        end

        @inline function fragtype_accum(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}) where {M, N, K, mb, nb, kb, CT, AT, DT}
            return NTuple{M * N ÷ 32, AT}
        end

        @inline function load_a(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}, workspace, tile::Tile) where {M, N, K, mb, nb, kb, CT, AT, DT}
            laneId = (threadIdx().x - 1) % 32 + 1

            op_y = (laneId - 1) % mb + 1
            y, x = (tile.base.M + tile.offset.M + op_y, tile.base.K + tile.offset.K + 1)

            frag = LocalArray{Tuple{M ÷ mb, K}, CT}(undef)
            @loopinfo unroll for m = 1 : M ÷ mb
                @loopinfo unroll for k = 1 : K
                    y_layout, x_layout = $convert_index_func((y + mb * (m - 1), x + (k - 1)))
                    @inbounds @immutable frag[m,k] = workspace[y_layout, x_layout]
                end
            end

            return NTuple{M * K ÷ mb, CT}(frag)
        end

        @inline function load_b(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}, workspace, tile::Tile) where {M, N, K, mb, nb, kb, CT, AT, DT}
            laneId = (threadIdx().x - 1) % 32 + 1

            op_x = (laneId - 1) ÷ mb + 1
            y, x = (tile.base.K + tile.offset.K + 1, tile.base.N + tile.offset.N + op_x)

            frag = LocalArray{Tuple{K, N ÷ nb}, CT}(undef)
            @loopinfo unroll for n = 1 : N ÷ nb
                @loopinfo unroll for k = 1 : K
                    y_layout, x_layout = $convert_index_func((y + (k - 1), x + nb * (n - 1)))
                    @inbounds @immutable frag[k,n] = workspace[y_layout, x_layout]
                end
            end

            return NTuple{K * N ÷ nb, CT}(frag)
        end

        @inline function load_c(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}, workspace, tile::Tile) where {M, N, K, mb, nb, kb, CT, AT, DT}
            laneId = (threadIdx().x - 1) % 32 + 1

            op_y = (laneId - 1) % mb + 1
            op_x = (laneId - 1) ÷ mb + 1

            y, x = (tile.base.M + tile.offset.M + op_y, tile.base.N + tile.offset.N + op_x)


            frag = LocalArray{Tuple{M ÷ mb, N ÷ nb}, AT}(undef)
            @loopinfo unroll for m = 1 : M ÷ mb
                @loopinfo unroll for n = 1 : N ÷ nb
                    @inbounds @immutable frag[m,n] = workspace[y + mb * (m - 1), x + nb * (n - 1)]
                end
            end

            return NTuple{M * N ÷ 32, AT}(frag)
        end

        @inline function store_d(::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, ::Type{$layout_type{DT}}, workspace, frag, tile::Tile) where {M, N, K, mb, nb, kb, CT, AT, DT}
            laneId = (threadIdx().x - 1) % 32 + 1

            op_y = (laneId - 1) % mb + 1
            op_x = (laneId - 1) ÷ mb + 1

            y, x = (tile.base.M + tile.offset.M + op_y, tile.base.N + tile.offset.N + op_x)

            frag = LocalArray{Tuple{M ÷ mb, N ÷ nb}, AT}(frag)
            @loopinfo unroll for m = 1 : M ÷ mb
                @loopinfo unroll for n = 1 : N ÷ nb
                    @inbounds workspace[y + mb * (m - 1), x + nb * (n - 1)] = frag[m,n]
                end
            end
        end
    end
end

abstract type FPUOp{M, N, K, mb, nb, kb, CT, AT} <: GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT} end
@inline function operator_fma(::Type{FPUOp{M, N, K, mb, nb, kb, CT, AT}}, a::CT, b::CT, c::AT) where {M, N, K, mb, nb, kb, CT, AT}
    return fma(a, b, c)
end

abstract type TropicalFPUOp{M, N, K, mb, nb, kb, CT, AT} <: GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT} end
@inline function operator_fma(::Type{TropicalFPUOp{M, N, K, mb, nb, kb, CT, AT}}, a::CT, b::CT, c::AT) where {M, N, K, mb, nb, kb, CT, AT}
    return max(a + b, c)
end

# Split-K (Epilogue.SplitK) computes the product in parts along K. How two partial results are
# combined, and what the parts other than the first start from instead of C: a sum and zero for the
# tensor-core operators and FPUOp, a maximum and the smallest value for the (+, max) one. Another
# operator of the CUDA cores (a GeneralFPUOp of the user's) has to define both.
@inline combine_parts(::Type, x, y) = x + y
@inline neutral_element(::Type, ::Type{T}) where {T} = zero(T)
@inline combine_parts(::Type{<:TropicalFPUOp}, x, y) = max(x, y)
@inline neutral_element(::Type{<:TropicalFPUOp}, ::Type{T}) where {T} = typemin(T)
supports_split_k(::Type) = true
supports_split_k(::Type{<:GeneralFPUOp}) = false
supports_split_k(::Type{<:Union{FPUOp, TropicalFPUOp}}) = true

@inline function mma(operator_type::Type{<:GeneralFPUOp{M, N, K, mb, nb, kb, CT, AT}}, a_frag, b_frag, c_frag) where {M, N, K, mb, nb, kb, CT, AT}
    a_frag = LocalArray{Tuple{M ÷ mb, K}, CT}(a_frag)
    b_frag = LocalArray{Tuple{K, N ÷ nb}, CT}(b_frag)
    c_frag = LocalArray{Tuple{M ÷ mb, N ÷ nb}, AT}(c_frag)

    @loopinfo unroll for m = 1 : M ÷ mb
        @loopinfo unroll for n = 1 : N ÷ nb
            @loopinfo unroll for k = 1 : K
                @inbounds @immutable c_frag[m,n] = operator_fma(operator_type, a_frag[m, k], b_frag[k, n], c_frag[m, n])
            end
        end
    end

    return NTuple{M * N ÷ 32, AT}(c_frag)
end

# ----
# WMMA
# ----

# WMMAOp's register types cannot be configured, and CT/AT should be identical to their
# respective shared memory layouts eltypes. this is because WMMA intrinsics are used
# to load/store shared memory, so we cannot perform any conversions on the fly.
# note that there still can be a conversion between global and shared memory.
struct WMMAOp{M, N, K, CT, AT} end

@inline shape(::Type{WMMAOp{M, N, K, CT, AT}}) where {M, N, K, CT, AT} = (M = M, N = N, K = K)

for (M, N, K) in [
        (16, 16, 16),
        (8, 32, 16),
        (32, 8, 16)
    ],
    (layout_type, wmma_layout_type) in [
        (Layout.ColMajor, WMMA.ColMajor),
        (Layout.UnsafeAlignedColMajor, WMMA.ColMajor),
        (Layout.RowMajor, WMMA.RowMajor),
        (Layout.UnsafeAlignedRowMajor, WMMA.RowMajor),
    ]
    @eval begin
        # TODO: Have accessors in CUDA.jl to get the fragment sizes?
        # FP16 (16, 16, 16), (8, 32, 16), and (32, 8, 16)
        @inline fragtype_a(::Type{WMMAOp{$M, $N, $K, CT, AT}}, ::Type{$layout_type{CT}}) where {CT, AT} = WMMA.Fragment{$M, $N, $K, 16, CT, $wmma_layout_type, WMMA.MatrixA}
        @inline fragtype_b(::Type{WMMAOp{$M, $N, $K, CT, AT}}, ::Type{$layout_type{CT}}) where {CT, AT} = WMMA.Fragment{$M, $N, $K, 16, CT, $wmma_layout_type, WMMA.MatrixB}
        @inline fragtype_accum(::Type{WMMAOp{$M, $N, $K, CT, AT}}, ::Type{$layout_type{AT}}) where {CT, AT} = WMMA.Fragment{$M, $N, $K, 8, AT, WMMA.Unspecified, WMMA.Accumulator}
    end
end

# convert_index_func: function used to transpose the index in case of a row-major layout
for (layout_type, wmma_layout_type, convert_index_func) in [
                                        (Layout.ColMajor, WMMA.ColMajor, identity),
                                        (Layout.UnsafeAlignedColMajor, WMMA.ColMajor, identity),
                                        (Layout.RowMajor, WMMA.RowMajor, x -> reverse(Tuple(x))),
                                        (Layout.UnsafeAlignedRowMajor, WMMA.RowMajor, x -> reverse(Tuple(x))),
                                       ]
    @eval begin
        @inline function load_a(::Type{WMMAOp{M, N, K, CT, AT}}, ::Type{$layout_type{CT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}

            linear_base = linearise($convert_index_func(tile.base), size(workspace))
            linear_offset = linearise($convert_index_func(tile.offset), size(workspace))

            ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof(CT)
            return WMMA.load_a(ptr, size(workspace, 1), $wmma_layout_type, conf)
        end

        @inline function load_b(::Type{WMMAOp{M, N, K, CT, AT}}, ::Type{$layout_type{CT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}

            linear_base = linearise($convert_index_func(tile.base), size(workspace))
            linear_offset = linearise($convert_index_func(tile.offset), size(workspace))

            ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof(CT)
            return WMMA.load_b(ptr, size(workspace, 1), $wmma_layout_type, conf)
        end

        @inline function load_c(::Type{WMMAOp{M, N, K, CT, AT}}, ::Type{$layout_type{AT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}

            linear_base = linearise($convert_index_func(tile.base), size(workspace))
            linear_offset = linearise($convert_index_func(tile.offset), size(workspace))

            ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof(AT)
            return WMMA.load_c(ptr, size(workspace, 1), $wmma_layout_type, conf)
        end

        @inline function store_d(::Type{WMMAOp{M, N, K, CT, AT}}, ::Type{$layout_type{AT}}, workspace, frag, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}

            linear_base = linearise($convert_index_func(tile.base), size(workspace))
            linear_offset = linearise($convert_index_func(tile.offset), size(workspace))

            ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof(AT)
            WMMA.store_d(ptr, frag, size(workspace, 1), $wmma_layout_type, conf)
        end
    end
end

@inline function load_c(::Type{WMMAOp{M, N, K, CT, AT}}, ::Type{Layout.Zero{AT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}
    return WMMA.fill_c(zero(AT), conf)
end

function mma(::Type{WMMAOp{M, N, K, CT, AT}}, a_frag, b_frag, c_frag) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}
    return WMMA.mma(a_frag, b_frag, c_frag, conf)
end

# ---
# MMA
# ---

# The tensor cores through mma.sync instead of WMMA (see the MMA module): a 16 x 8 x 16
# operator. As for WMMAOp, CT and AT must be the element types of the shared memory layouts (the
# fragments are loaded and stored directly).
struct MMAOp{M, N, K, CT, AT} end

@inline shape(::Type{MMAOp{M, N, K, CT, AT}}) where {M, N, K, CT, AT} = (M = M, N = N, K = K)

for layout_type in (Layout.ColMajor, Layout.UnsafeAlignedColMajor, Layout.RowMajor, Layout.UnsafeAlignedRowMajor)
    @eval begin
        # A and B: a pair of halves per 8 × 8 matrix (16 × 8 × 16: A 4, B 2; 16 × 8 × 8: A 2, B 1)
        @inline fragtype_a(::Type{MMAOp{16, 8, K, CT, AT}}, ::Type{$layout_type{CT}}) where {K, CT, AT} = MMA.Fragment{MMA.MatrixA, NTuple{2, VecElement{CT}}, K ÷ 4}
        @inline fragtype_b(::Type{MMAOp{16, 8, K, CT, AT}}, ::Type{$layout_type{CT}}) where {K, CT, AT} = MMA.Fragment{MMA.MatrixB, NTuple{2, VecElement{CT}}, K ÷ 8}
        @inline fragtype_accum(::Type{MMAOp{16, 8, K, CT, AT}}, ::Type{$layout_type{AT}}) where {K, CT, AT} = MMA.Fragment{MMA.Accumulator, AT, 4}
    end
end

# convert_index_func: as for WMMAOp; align: the alignment (bytes) of the layout's columns (rows,
# if row-major), which the UnsafeAligned layouts guarantee to be 16 bytes, for C and D (MMA.load_c
# and store_d then access pairs of elements with one instruction)
for (layout_type, mma_layout_type, convert_index_func, align) in [
                                        (Layout.ColMajor, MMA.ColMajor, identity, 0),
                                        (Layout.UnsafeAlignedColMajor, MMA.ColMajor, identity, 16),
                                        (Layout.RowMajor, MMA.RowMajor, x -> reverse(Tuple(x)), 0),
                                        (Layout.UnsafeAlignedRowMajor, MMA.RowMajor, x -> reverse(Tuple(x)), 16),
                                       ]
    for (f, T) in ((:load_a, :CT), (:load_b, :CT), (:load_c, :AT))
        @eval @inline function $f(::Type{MMAOp{M, N, K, CT, AT}}, ::Type{$layout_type{$T}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            linear_base = linearise($convert_index_func(tile.base), size(workspace))
            linear_offset = linearise($convert_index_func(tile.offset), size(workspace))
            ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof($T)
            return $(f === :load_c ?
                :(MMA.load_c(ptr, size(workspace, 1), $mma_layout_type, MMA.Config{M, N, K, AT}, Val(max($align, sizeof(AT))))) :
                :(MMA.$f(ptr, size(workspace, 1), $mma_layout_type, MMA.Config{M, N, K, AT})))
        end
    end
    @eval @inline function store_d(::Type{MMAOp{M, N, K, CT, AT}}, ::Type{$layout_type{AT}}, workspace, frag, tile::Tile) where {M, N, K, CT, AT}
        linear_base = linearise($convert_index_func(tile.base), size(workspace))
        linear_offset = linearise($convert_index_func(tile.offset), size(workspace))
        ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof(AT)
        MMA.store_d(ptr, frag, size(workspace, 1), $mma_layout_type, MMA.Config{M, N, K, AT}, Val(max($align, sizeof(AT))))
    end
end

# A and B in swizzled shared tiles (Layout.Swizzled, 11 December 2026): each lane's ldmatrix
# address through MMA.SwizzledAddr, from the fragment's (0-based) coordinates in its workspace
for (layout_type, mma_layout_type, convert_index_func) in [
                                        (Layout.UnsafeAlignedColMajor, MMA.ColMajor, identity),
                                        (Layout.UnsafeAlignedRowMajor, MMA.RowMajor, x -> reverse(Tuple(x))),
                                       ]
    @eval begin
        @inline fragtype_a(::Type{MMAOp{16, 8, K, CT, AT}}, ::Type{Layout.Swizzled{$layout_type{CT}}}) where {K, CT, AT} = MMA.Fragment{MMA.MatrixA, NTuple{2, VecElement{CT}}, K ÷ 4}
        @inline fragtype_b(::Type{MMAOp{16, 8, K, CT, AT}}, ::Type{Layout.Swizzled{$layout_type{CT}}}) where {K, CT, AT} = MMA.Fragment{MMA.MatrixB, NTuple{2, VecElement{CT}}, K ÷ 8}
    end
    for f in (:load_a, :load_b)
        @eval @inline function $f(::Type{MMAOp{M, N, K, CT, AT}}, ::Type{Layout.Swizzled{$layout_type{CT}}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            # (contiguous, strided) coordinates of the fragment; its strided offset is a multiple of 8
            b = $convert_index_func(tile.base)
            o = $convert_index_func(tile.offset)
            ld = size(workspace, 1)
            addr = MMA.SwizzledAddr{CT}(pointer(workspace, (b[2] + o[2]) * ld + 1), (b[1] + o[1]) % UInt32, ld)
            return MMA.$f(addr, ld, $mma_layout_type, MMA.Config{M, N, K, AT})
        end
    end
end

# load_b_pair for MMAOp 16 × 8 × 16 (see has_b_pair): as load_b, with MMA.load_b_pair
for (layout_type, mma_layout_type, convert_index_func) in [
                                        (Layout.ColMajor, MMA.ColMajor, identity),
                                        (Layout.UnsafeAlignedColMajor, MMA.ColMajor, identity),
                                        (Layout.RowMajor, MMA.RowMajor, x -> reverse(Tuple(x))),
                                        (Layout.UnsafeAlignedRowMajor, MMA.RowMajor, x -> reverse(Tuple(x))),
                                       ]
    @eval begin
        @inline has_b_pair(::Type{MMAOp{16, 8, 16, CT, AT}}, ::Type{$layout_type{CT}}) where {CT, AT} = true
        @inline function load_b_pair(::Type{MMAOp{16, 8, 16, CT, AT}}, ::Type{$layout_type{CT}}, workspace, tile::Tile) where {CT, AT}
            linear_base = linearise($convert_index_func(tile.base), size(workspace))
            linear_offset = linearise($convert_index_func(tile.offset), size(workspace))
            ptr = pointer(workspace, linear_base) + (linear_offset - 1) * sizeof(CT)
            return MMA.load_b_pair(ptr, size(workspace, 1), $mma_layout_type, MMA.Config{16, 8, 16, AT})
        end
    end
end
for (layout_type, mma_layout_type, convert_index_func) in [
                                        (Layout.UnsafeAlignedColMajor, MMA.ColMajor, identity),
                                        (Layout.UnsafeAlignedRowMajor, MMA.RowMajor, x -> reverse(Tuple(x))),
                                       ]
    @eval begin
        @inline has_b_pair(::Type{MMAOp{16, 8, 16, CT, AT}}, ::Type{Layout.Swizzled{$layout_type{CT}}}) where {CT, AT} = true
        @inline function load_b_pair(::Type{MMAOp{16, 8, 16, CT, AT}}, ::Type{Layout.Swizzled{$layout_type{CT}}}, workspace, tile::Tile) where {CT, AT}
            b = $convert_index_func(tile.base)
            o = $convert_index_func(tile.offset)
            ld = size(workspace, 1)
            addr = MMA.SwizzledAddr{CT}(pointer(workspace, (b[2] + o[2]) * ld + 1), (b[1] + o[1]) % UInt32, ld)
            return MMA.load_b_pair(addr, ld, $mma_layout_type, MMA.Config{16, 8, 16, AT})
        end
    end
end

# The padding (in elements) that the operator's accesses to C and D in shared memory want: none
# for WMMA (the kernels' default, unpadded). MMAOp's threads each access (g, 2t), (g, 2t + 1),
# (g + 8, 2t) and (g + 8, 2t + 1) (g = lane ÷ 4, t = lane % 4). Row-major, as two 8-byte accesses
# (a half-warp per access), unpadded rows g to g + 3 of a half-warp fall on the same 8 banks when
# the leading dimension is a multiple of 32 four-byte banks (4-way conflicts; p20: twice WMMA's
# store conflicts): 32 bytes of padding put them 8 banks apart (p22, RTX 4070: TC32, 35, 36 and 38
# from 17-30% slower than WMMA to within 1% or 3-4% faster). Column-major: no padding. 16 bytes
# would avoid its conflicts too, but a larger D tile in shared memory can cost a block per SM, and
# did (p22: TC15 and TC19 21% and 27% slower than without), so it would have to be a choice.
shared_cd_padding(op, col_major::Bool) = 0
shared_cd_padding(::Type{MMAOp{M, N, K, CT, AT}}, col_major::Bool) where {M, N, K, CT, AT} =
    col_major ? 0 : 32 ÷ sizeof(AT)

@inline load_c(::Type{MMAOp{M, N, K, CT, AT}}, ::Type{Layout.Zero{AT}}, workspace, tile::Tile) where {M, N, K, CT, AT} =
    MMA.fill_c(zero(AT), MMA.Config{M, N, K, AT})

@inline mma(::Type{MMAOp{M, N, K, CT, AT}}, a_frag, b_frag, c_frag) where {M, N, K, CT, AT} =
    MMA.mma(a_frag, b_frag, c_frag, MMA.Config{M, N, K, AT})

# C and D straight between the registers and global memory (Kernel.matmul_direct), element by
# element: each of a thread's accumulator elements is a 1 × 1 tile of the global layout, at
# the thread's position in the operator tile (MMA.accumulator_position, which depends on the
# lane: in the tile's base) plus the element's constant offset (MMA.accumulator_offsets: in the
# tile's offset). Layout.load and Layout.store_element! of the global layout then do the
# addressing, so any global layout works: the plain and aligned ones (for ColMajor and RowMajor,
# bounds checks per element), GETT (the masked variants for partial edge tiles: clamped loads,
# predicated stores), Zero.
#
# `tile`: the operator tile, relative to the block (as the kernels pass it to load_c and
# store_d); `block`: the block's offset in C and D, (M = block_i, N = block_j); `transform`: the
# element-wise transform between global and shared memory that the shared-memory path applies
# to C after loading (transf_gl2sh_c) and to D before storing (transf_sh2gl_d), called with a
# 1-element tuple of VecElements and the element's tile, relative to the block, as there.
"""
    Operator.has_direct_cd(op) -> Bool

Whether the operator can load C from and store D to global memory directly
([`load_c_direct`](@ref), [`store_d_direct`](@ref)), as `Kernel.matmul_direct` requires.
"""
has_direct_cd(op) = false
has_direct_cd(::Type{<:MMAOp}) = true

@inline function element_tile(::Type{MMAOp{M, N, K, CT, AT}}, tile::Tile{size, names, T}, v) where {M, N, K, CT, AT, size, names, T}
    config = MMA.Config{M, N, K, AT}
    row, col = MMA.accumulator_position(config)
    drow, dcol = @inbounds MMA.accumulator_offsets(config)[v]
    return Tile{(M = 1, N = 1), names, T}(map(+, tile.base, NamedTuple{names}((row, col))),
                                          map(+, tile.offset, NamedTuple{names}((drow, dcol))))
end

@inline function load_c_element(op::Type{MMAOp{M, N, K, CT, AT}}, layout, workspace, tile, block, transform, v) where {M, N, K, CT, AT}
    el = element_tile(op, tile, v)
    y = @inbounds Layout.load(layout, workspace, translate_base(el, block))
    return @inbounds convert(AT, transform(y, el)[1].value)
end

@inline function load_c_direct(op::Type{MMAOp{M, N, K, CT, AT}}, layout, workspace, tile::Tile, block, transform) where {M, N, K, CT, AT}
    x = (load_c_element(op, layout, workspace, tile, block, transform, 1),
         load_c_element(op, layout, workspace, tile, block, transform, 2),
         load_c_element(op, layout, workspace, tile, block, transform, 3),
         load_c_element(op, layout, workspace, tile, block, transform, 4))
    return MMA.Fragment{MMA.Accumulator, AT, 4}(x)
end

@inline function store_d_direct(op::Type{MMAOp{M, N, K, CT, AT}}, layout, workspace, frag, tile::Tile, block, transform) where {M, N, K, CT, AT}
    @loopinfo unroll for v = 1 : 4
        el = element_tile(op, tile, v)
        y = transform((VecElement(@inbounds MMA.get_index(frag, v)),), el)
        @inbounds Layout.store_element!(layout, workspace, y, translate_base(el, block))
    end
    return
end

# -----------
# WMMAComplex
# -----------

struct WMMAComplexOp{M, N, K, CT, AT} end

@inline shape(::Type{WMMAComplexOp{M, N, K, CT, AT}}) where {M, N, K, CT, AT} = (M = M, N = N, K = K)

# convert_index_func: function used to transpose the index in case of a row-major layout
for (layout_type, base_layout, wmma_layout_type, convert_index_func) in [
                                        (Layout.SplitColMajor, Layout.UnsafeAlignedColMajor, WMMA.ColMajor, identity),
                                        (Layout.SplitRowMajor, Layout.UnsafeAlignedRowMajor, WMMA.RowMajor, x -> reverse(Tuple(x))),
                                       ]
    @eval begin
        @inline fragtype_a(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{CT}}) where {M, N, K, CT, AT} = NTuple{2, fragtype_a(WMMAOp{M, N, K, CT, AT}, $base_layout{CT})}
        @inline fragtype_b(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{CT}}) where {M, N, K, CT, AT} = NTuple{2, fragtype_b(WMMAOp{M, N, K, CT, AT}, $base_layout{CT})}
        @inline fragtype_accum(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{AT}}) where {M, N, K, CT, AT} = NTuple{2, fragtype_accum(WMMAOp{M, N, K, CT, AT}, $base_layout{AT})}

        @inline function load_a(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{CT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}
            ind = linearise($convert_index_func(tile.index), (size(workspace)[1], size(workspace)[2]))

            return (WMMA.load_a(pointer(workspace, ind), size(workspace)[1], $wmma_layout_type, conf),
                    WMMA.load_a(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), size(workspace)[1], $wmma_layout_type, conf))
        end

        @inline function load_b(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{CT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}
            ind = linearise($convert_index_func(tile.index), (size(workspace)[1], size(workspace)[2]))

            return (WMMA.load_b(pointer(workspace, ind), size(workspace)[1], $wmma_layout_type, conf),
                    WMMA.load_b(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), size(workspace)[1], $wmma_layout_type, conf))
        end

        @inline function load_c(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{AT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}
            ind = linearise($convert_index_func(tile.index), (size(workspace)[1], size(workspace)[2]))

            return (WMMA.load_c(pointer(workspace, ind), size(workspace)[1], $wmma_layout_type, conf),
                    WMMA.load_c(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), size(workspace)[1], $wmma_layout_type, conf))
        end

        @inline function store_d(::Type{WMMAComplexOp{M, N, K, CT, AT}}, ::Type{$layout_type{AT}}, workspace, frag, tile::Tile) where {M, N, K, CT, AT}
            conf = WMMA.Config{M, N, K, AT}
            ind = linearise($convert_index_func(tile.index), (size(workspace)[1], size(workspace)[2]))

            WMMA.store_d(pointer(workspace, ind), frag[1], size(workspace)[1], $wmma_layout_type, conf)
            WMMA.store_d(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), frag[2], size(workspace)[1], $wmma_layout_type, conf)
        end
    end
end

using LLVM

@inline function mma(::Type{WMMAComplexOp{M, N, K, CT, AT}}, a_frag, b_frag, c_frag) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}

    c_re = c_frag[1]
    c_im = c_frag[2]

    c_re = WMMA.mma(a_frag[1],  b_frag[1], c_re, conf)
    c_re = WMMA.mma(.-(a_frag[2]), b_frag[2], c_re, conf)

    c_im = WMMA.mma(a_frag[1], b_frag[2], c_im, conf)
    c_im = WMMA.mma(a_frag[2], b_frag[1], c_im, conf)

    return (c_re, c_im)
end

# --------
# WMMADual
# --------

struct WMMADualOp{M, N, K, CT, AT} end

@inline shape(::Type{WMMADualOp{M, N, K, CT, AT}}) where {M, N, K, CT, AT} = (M = M, N = N, K = K)

@inline fragtype_a(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{CT}}) where {M, N, K, CT, AT} = NTuple{2, fragtype_a(WMMAOp{M, N, K, CT, AT}, Layout.UnsafeAlignedColMajor{CT})}
@inline fragtype_b(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{CT}}) where {M, N, K, CT, AT} = NTuple{2, fragtype_b(WMMAOp{M, N, K, CT, AT}, Layout.UnsafeAlignedColMajor{CT})}
@inline fragtype_accum(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{AT}}) where {M, N, K, CT, AT} = NTuple{2, fragtype_accum(WMMAOp{M, N, K, CT, AT}, Layout.UnsafeAlignedColMajor{AT})}

@inline function load_a(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{CT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}
    ind = linearise(tile.index, (size(workspace)[1], size(workspace)[2]))

    return (WMMA.load_a(pointer(workspace, ind), size(workspace)[1], WMMA.ColMajor, conf),
            WMMA.load_a(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), size(workspace)[1], WMMA.ColMajor, conf))
end

@inline function load_b(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{CT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}
    ind = linearise(tile.index, (size(workspace)[1], size(workspace)[2]))

    return (WMMA.load_b(pointer(workspace, ind), size(workspace)[1], WMMA.ColMajor, conf),
            WMMA.load_b(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), size(workspace)[1], WMMA.ColMajor, conf))
end

@inline function load_c(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{AT}}, workspace, tile::Tile) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}
    ind = linearise(tile.index, (size(workspace)[1], size(workspace)[2]))

    return (WMMA.load_c(pointer(workspace, ind), size(workspace)[1], WMMA.ColMajor, conf),
            WMMA.load_c(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), size(workspace)[1], WMMA.ColMajor, conf))
end

@inline function store_d(::Type{WMMADualOp{M, N, K, CT, AT}}, ::Type{Layout.SplitColMajor{AT}}, workspace, frag, tile::Tile) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}
    ind = linearise(tile.index, (size(workspace)[1], size(workspace)[2]))

    WMMA.store_d(pointer(workspace, ind), frag[1], size(workspace)[1], WMMA.ColMajor, conf)
    WMMA.store_d(pointer(workspace, ind + size(workspace)[1] * size(workspace)[2]), frag[2], size(workspace)[1], WMMA.ColMajor, conf)
end

@inline function mma(::Type{WMMADualOp{M, N, K, CT, AT}}, a_frag, b_frag, c_frag) where {M, N, K, CT, AT}
    conf = WMMA.Config{M, N, K, AT}

    c_re = c_frag[1]
    c_du = c_frag[2]

    c_re = WMMA.mma(a_frag[1],  b_frag[1], c_re, conf)

    c_du = WMMA.mma(a_frag[1], b_frag[2], c_du, conf)
    c_du = WMMA.mma(a_frag[2], b_frag[1], c_du, conf)

    return (c_re, c_du)
end

end
