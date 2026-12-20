export Layout
module Layout

using CUDA
using LLVMLoopInfo: @loopinfo
using GemmKernels.Tiling
using GemmKernels: LocalArray, @immutable, AsyncCopy, MMA
using Base.Cartesian: @ntuple

# ---------------------
# Customise computation
# ---------------------

@inline threadblock_condition(layout_a, layout_b, block_i, block_j, block_k, block_tile) = true

# ----------------------
# Explicit vectorisation
# ----------------------

struct Vec{N, T} end

@noinline function throw_alignmenterror(ptr)
    @cuprintln "ERROR: AlignmentError: Pointer $ptr is not properly aligned for vectorized load/store"
    error()
end

@inline function checkalignment(ptr, alignment)
    checkalignment(Bool, ptr, alignment) || throw_alignmenterror(ptr)
    nothing
end

@inline function checkalignment(::Type{Bool}, ptr, alignment)
    Int(ptr) % alignment == 0
end

Base.@propagate_inbounds @inline @generated function vloada(::Type{Vec{N, T}}, ptr::Core.LLVMPtr{T, AS}, i::Integer = 1) where {N, T, AS}
    alignment = sizeof(T) * N

    return quote
        $(Expr(:meta, :inline))
        vec_ptr = Base.bitcast(Core.LLVMPtr{NTuple{N, VecElement{T}}, AS}, ptr)
        @boundscheck checkalignment(vec_ptr, $alignment)
        return unsafe_load(vec_ptr, (i-1) ÷ N + 1, Val($alignment))
    end
end

Base.@propagate_inbounds @inline @generated function vstorea!(::Type{Vec{N, T}}, ptr::Core.LLVMPtr{T, AS},
                                     x::NTuple{M,<:Any}, i::Integer = 1) where {N, T, AS, M}
    alignment = sizeof(T) * N

    ex = quote
        $(Expr(:meta, :inline))
    end

    # we may be storing more values than we can using a single vectorized operation
    # (e.g., when types mismatch, storing 8 Float16s in a Float32 shared memory layout)
    for offset = 0:N:M-1
        append!(ex.args, (quote
            y = @ntuple $N j -> VecElement{T}(x[j+$offset].value)
            vec_ptr = Base.bitcast(Core.LLVMPtr{NTuple{N, VecElement{T}}, AS}, ptr)
            @boundscheck checkalignment(vec_ptr, $alignment)
            unsafe_store!(vec_ptr, y, $offset ÷ N + (i - 1) ÷ N + 1, Val($alignment))
        end).args)
    end

    return ex
end

# Direct pointers for the GETT layouts' vector accesses (11 December 2026). vloada and
# vstorea! take a 1-based element index i and load vector (i - 1) ÷ N + 1 in signed Int
# arithmetic; where LLVM cannot prove i >= 1 (as for the lean GETT layouts' offsets, computed in
# UInt32), that division takes a sign correction and the address 64-bit arithmetic (in TCCG
# TC27's best kernel on an RTX 4070, IADD3 with carry, IMAD.X, LEA.HI and SHF.L.U64.HI for one of
# its two global loads per K-step). With direct pointers, the lean GETT layouts pass the
# address itself (their 0-based offset in UInt32, times the element size) instead. A parameter of
# those layouts (createGETTLayout's `direct`, ContractionPlan's `directPointers`, so per plan and
# part of the kernel cache's key through the layout types); direct_pointers() is its default,
# set with set_direct_pointers! (12 December 2026: was a global switch of the device code).
const DIRECT_POINTERS = Ref(false)
direct_pointers() = DIRECT_POINTERS[]
set_direct_pointers!(on::Bool) = (DIRECT_POINTERS[] = on)

# -----------
# Layout base
# -----------

abstract type LayoutBase{T} end

@inline eltype(::Type{<:LayoutBase{T}}) where {T} = T
@inline physical_size(::Type{<:LayoutBase{T}}, logical_size::NamedTuple) where {T} = Tuple(logical_size)

# ----
# Zero
# ----

abstract type Zero{T} <: LayoutBase{T} end

@inline function load(::Type{<:Zero{T}}, workspace, tile::Tile{size}) where {T, size}
    N = size[1] * size[2]
    return ntuple(i -> VecElement{T}(zero(T)), Val(N))
end

@inline store!(::Type{<:Zero{T}}, workspace, value, tile::Tile) where {T} = return

# --------------
# Padded layouts
# --------------

abstract type Padded{L, P} end

@inline function pad_logical_coord(::Type{<:Padded{L, P}}, crd::NamedTuple) where {L, P}
    t = Tuple(crd)
    return typeof(crd)((Base.first(t) + P, Base.tail(t)...))
end

@inline eltype(::Type{<:Padded{L, P}}) where {L, P} = eltype(L)
@inline physical_size(::Type{<:Padded{L, P}}, logical_size::NamedTuple) where {L, P} = physical_size(L, pad_logical_coord(Padded{L, P}, logical_size))
@inline Base.@propagate_inbounds load(::Type{<:Padded{L, P}}, workspace, tile::Tile, logical_size::NamedTuple) where {L, P} = load(L, workspace, tile)
# (also without the logical size, as the epilogues and the copies of C call load: a padded C or D)
@inline Base.@propagate_inbounds load(::Type{<:Padded{L, P}}, workspace, tile::Tile) where {L, P} = load(L, workspace, tile)
@inline Base.@propagate_inbounds store!(::Type{<:Padded{L, P}}, workspace, value, tile::Tile) where {L, P} = store!(L, workspace, value, tile::Tile)


# --------
# ColMajor
# --------

abstract type ColMajor{T} <: LayoutBase{T} end

@inline physical_size(::Type{<:Padded{ColMajor{T}, P}}, logical_size::NamedTuple) where {T, P} = (logical_size[1] + P, logical_size[2])

@inline fragtype(::Type{<:ColMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], T}

@inline Base.@propagate_inbounds function load(::Type{<:ColMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    x = ntuple(i -> VecElement(zero(T)), tile.size[1] * tile.size[2])

    @loopinfo unroll for j = 1 : tile.size[2]
        @loopinfo unroll for i = 1 : tile.size[1]
            t = translate_offset(tile, (i - 1, j - 1))
            if checkbounds(Bool, workspace, t.index[1] + 1, t.index[2] + 1)
                @inbounds val = workspace[t.index[1] + 1, t.index[2] + 1]
                @inbounds @immutable x[(i - 1) * tile.size[2] + j] = VecElement(val)
            end
        end
    end
    return x
end

@inline Base.@propagate_inbounds function store!(::Type{<:ColMajor{T}}, workspace, values, tile::Tile{size}) where {T, size}
    @loopinfo unroll for j = 1 : tile.size[2]
        @loopinfo unroll for i = 1 : tile.size[1]
            t = translate_offset(tile, (i - 1, j - 1))
            @inbounds val = values[(i - 1) * tile.size[2] + j]
            if checkbounds(Bool, workspace, t.index[1] + 1, t.index[2] + 1)
                @inbounds workspace[t.index[1] + 1, t.index[2] + 1] = val.value
            end
        end
    end

    return
end

# --------
# RowMajor
# --------

abstract type RowMajor{T} <: LayoutBase{T} end

@inline physical_size(::Type{<:Padded{RowMajor{T}, P}}, logical_size::NamedTuple) where {T, P} = (logical_size[1], logical_size[2] + P)

@inline fragtype(::Type{<:RowMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], T}

@inline Base.@propagate_inbounds function load(::Type{<:RowMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    x = ntuple(i -> VecElement(zero(T)), tile.size[1] * tile.size[2])

    @loopinfo unroll for i = 1 : tile.size[1]
        @loopinfo unroll for j = 1 : tile.size[2]
            t = translate_offset(tile, (i - 1, j - 1))
            if checkbounds(Bool, workspace, t.index[2] + 1, t.index[1] + 1)
                @inbounds val = workspace[t.index[2] + 1, t.index[1] + 1]
                @inbounds @immutable x[(i - 1) * tile.size[2] + j] = VecElement(val)
            end
        end
    end

    return x
end

@inline Base.@propagate_inbounds function store!(::Type{<:RowMajor{T}}, workspace, values, tile::Tile{size}) where {T, size}
    @loopinfo unroll for i = 1 : tile.size[1]
        @loopinfo unroll for j = 1 : tile.size[2]
            t = translate_offset(tile, (i - 1, j - 1))
            @inbounds val = values[(i - 1) * tile.size[2] + j]
            if checkbounds(Bool, workspace, t.index[2] + 1, t.index[1] + 1)
                @inbounds workspace[t.index[2] + 1, t.index[1] + 1] = val
            end
        end
    end

    return
end

# ---------------------
# UnsafeAlignedColMajor
# ---------------------

# assumes that memory is aligned, and that tiles exactly cover the workspace

abstract type UnsafeAlignedColMajor{T} <: LayoutBase{T} end

@inline physical_size(::Type{<:Padded{UnsafeAlignedColMajor{T}, P}}, logical_size::NamedTuple) where {T, P} = (logical_size[1] + P, logical_size[2])

@inline fragtype(::Type{<:UnsafeAlignedColMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], VecElement{T}}

@inline Base.@propagate_inbounds function load(::Type{<:UnsafeAlignedColMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    N = size[1] * size[2]

    linear_base = linearise(tile.base, Base.size(workspace))
    linear_offset = linearise(tile.offset, Base.size(workspace))
    linear_idx = linear_base + linear_offset - 1

    @boundscheck checkbounds(workspace, linear_idx:(linear_idx+N-1))
    return vloada(Vec{N, T}, pointer(workspace, linear_idx))
end

@inline Base.@propagate_inbounds function store!(::Type{<:UnsafeAlignedColMajor{T}}, workspace, values, tile::Tile{size}) where {T, size}
    N = size[1] * size[2]

    linear_base = linearise(tile.base, Base.size(workspace))
    linear_offset = linearise(tile.offset, Base.size(workspace))
    linear_idx = linear_base + linear_offset - 1

    @boundscheck checkbounds(workspace, linear_idx:(linear_idx+length(values)-1))
    vstorea!(Vec{N, T}, pointer(workspace, linear_idx), values)
    return
end

# --------
# Diagonal
# --------

abstract type Diagonal{T} <: LayoutBase{T} end

@inline Base.@propagate_inbounds function load(::Type{<:Diagonal{T}}, workspace, tile::Tile{size}) where {T, size}
    N = size[1] * size[2]

    # The row index is given by t.index[1] + (k - 1), the column index is given by t.index[2] (0-based).
    # Only load on the diagonal, i.e. if row and column are equal.
    # Note that t.index[2] is 0-based, so we need to add 1 before loading from workspace.
    return ntuple(k -> VecElement{Float16}(tile.index[1] + k - 1 == tile.index[2] ? workspace[tile.index[2] + 1] : 0), Val(8))
end

@inline threadblock_condition(layout_a::Type{<:Diagonal{T}}, layout_b, block_i, block_j, block_k, block_tile) where {T} = abs(block_i - block_k) <= block_tile.size.K

# ---------------------
# UnsafeAlignedRowMajor
# ---------------------

# assumes that memory is aligned, and that tiles exactly cover the workspace

abstract type UnsafeAlignedRowMajor{T} <: LayoutBase{T} end

# load, store! and tile_pointer address the workspace with reversed (N, M) coordinates, so
# its first physical dimension is N. Without this method, the LayoutBase fallback returns
# (M, N), and a row-major shared array with M > N is addressed past its end (and rows
# overlap when M < N).
@inline physical_size(::Type{<:UnsafeAlignedRowMajor{T}}, logical_size::NamedTuple) where {T} = (logical_size[2], logical_size[1])

@inline physical_size(::Type{<:Padded{UnsafeAlignedRowMajor{T}, P}}, logical_size::NamedTuple) where {T, P} = (logical_size[2] + P, logical_size[1])

@inline fragtype(::Type{<:UnsafeAlignedRowMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], VecElement{T}}

@inline Base.@propagate_inbounds function load(::Type{<:UnsafeAlignedRowMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    N = size[1] * size[2]

    linear_base = linearise(reverse(Tuple(tile.base)), Base.size(workspace))
    linear_offset = linearise(reverse(Tuple(tile.offset)), Base.size(workspace))
    linear_idx = linear_base + linear_offset - 1

    @boundscheck checkbounds(workspace, linear_idx:(linear_idx+N-1))
    return vloada(Vec{N, T}, pointer(workspace, linear_idx))
end

@inline Base.@propagate_inbounds function store!(::Type{<:UnsafeAlignedRowMajor{T}}, workspace, values, tile::Tile{size}) where {T, size}
    N = size[1] * size[2]

    linear_base = linearise(reverse(Tuple(tile.base)), Base.size(workspace))
    linear_offset = linearise(reverse(Tuple(tile.offset)), Base.size(workspace))

    linear_idx = linear_base + linear_offset - 1
    @boundscheck checkbounds(workspace, linear_idx:(linear_idx+length(values)-1))
    vstorea!(Vec{N, T}, pointer(workspace, linear_idx), values)
end

# -------------------
# InterleavedColMajor
# -------------------

abstract type InterleavedColMajor{T} <: LayoutBase{T} end

@inline fragtype(::Type{<:InterleavedColMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], Complex{T}}

@inline Base.@propagate_inbounds function load(::Type{<:InterleavedColMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    x = ntuple(i -> zero(Complex{T}), tile.size[1] * tile.size[2])

    @loopinfo unroll for j = 1 : tile.size[2]
        @loopinfo unroll for i = 1 : tile.size[1]
            t = translate_offset(tile, (i - 1, j - 1))
            val = workspace[t.index[1] + 1, t.index[2] + 1]
            @immutable x[(i - 1) * tile.size[2] + j] = val
        end
    end

    return x
end

@inline Base.@propagate_inbounds function store!(::Type{<:InterleavedColMajor{T}}, workspace, value, tile::Tile{size}) where {T, size}
    @loopinfo unroll for j = 1 : tile.size[2]
        @loopinfo unroll for i = 1 : tile.size[1]
            t = translate_offset(tile, (i - 1, j - 1))
            val = value[(i - 1) * tile.size[2] + j]
            workspace[t.index[1] + 1, t.index[2] + 1] = val
        end
    end
end

# -------------------
# InterleavedRowMajor
# -------------------

abstract type InterleavedRowMajor{T} <: LayoutBase{T} end

@inline fragtype(::Type{<:InterleavedRowMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], Complex{T}}

@inline Base.@propagate_inbounds function load(::Type{<:InterleavedRowMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    x = ntuple(i -> zero(Complex{T}), tile.size[1] * tile.size[2])

    @loopinfo unroll for i = 1 : tile.size[1]
        @loopinfo unroll for j = 1 : tile.size[2]
            t = translate_offset(tile, (i - 1, j - 1))
            val = workspace[t.index[2] + 1, t.index[1] + 1]
            @immutable x[(i - 1) * tile.size[2] + j] = val
        end
    end

    return x
end

@inline Base.@propagate_inbounds function store!(::Type{<:InterleavedRowMajor{T}}, workspace, value, tile::Tile{size}) where {T, size}
    @loopinfo unroll for i = 1 : tile.size[1]
        @loopinfo unroll for j = 1 : tile.size[2]
            t = translate_offset(tile, (i - 1, j - 1))
            val = value[(i - 1) * tile.size[2] + j]
            workspace[t.index[2] + 1, t.index[1] + 1] = val
        end
    end
end

# -------------
# SplitColMajor
# -------------

abstract type SplitColMajor{T} <: LayoutBase{T} end

@inline function physical_size(::Type{<:SplitColMajor{T}}, logical_size::NamedTuple) where {T}
    t = Tuple(logical_size)
    return (t..., 2)
end

@inline fragtype(::Type{<:SplitColMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], Complex{T}}

@inline Base.@propagate_inbounds function load(::Type{<:SplitColMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    x = ntuple(i -> zero(Complex{T}), tile.size[1] * tile.size[2])

    @loopinfo unroll for j = 1 : tile.size[2]
        @loopinfo unroll for i = 1 : tile.size[1]
            t = translate_offset(tile, (i - 1, j - 1))
            val = workspace[t.index[1] + 1, t.index[2] + 1, 1] + im *
                  workspace[t.index[1] + 1, t.index[2] + 1, 2]
            @immutable x[(i - 1) * tile.size[2] + j] = val
        end
    end

    return x
end

@inline Base.@propagate_inbounds function store!(::Type{<:SplitColMajor{T}}, workspace, value, tile::Tile{size}) where {T, size}
    @loopinfo unroll for j = 1 : tile.size[2]
        @loopinfo unroll for i = 1 : tile.size[1]
            t = translate_offset(tile, (i - 1, j - 1))
            val = value[(i - 1) * tile.size[2] + j]
            workspace[t.index[1] + 1, t.index[2] + 1, 1] = val.re
            workspace[t.index[1] + 1, t.index[2] + 1, 2] = val.im
        end
    end
end

# -------------
# SplitRowMajor
# -------------

abstract type SplitRowMajor{T} <: LayoutBase{T} end

@inline function physical_size(::Type{<:Padded{SplitRowMajor{T}, P}}, logical_size::NamedTuple) where {T, P}
    return (logical_size[2] + P, logical_size[1], 2)
end

@inline fragtype(::Type{<:SplitRowMajor{T}}, tile_size::NamedTuple) where {T} = NTuple{tile_size[1] * tile_size[2], Complex{T}}

@inline Base.@propagate_inbounds function load(::Type{<:SplitRowMajor{T}}, workspace, tile::Tile{size}) where {T, size}
    x = ntuple(i -> zero(Complex{T}), tile.size[1] * tile.size[2])

    @loopinfo unroll for i = 1 : tile.size[1]
        @loopinfo unroll for j = 1 : tile.size[2]
            t = translate_offset(tile, (i - 1, j - 1))
            val = workspace[t.index[2] + 1, t.index[1] + 1, 1] + im *
                  workspace[t.index[2] + 1, t.index[1] + 1, 2]
            @immutable x[(i - 1) * tile.size[2] + j] = val
        end
    end

    return x
end

@inline Base.@propagate_inbounds function store!(::Type{<:SplitRowMajor{T}}, workspace, value, tile::Tile{size}) where {T, size}
    @loopinfo unroll for i = 1 : tile.size[1]
        @loopinfo unroll for j = 1 : tile.size[2]
            t = translate_offset(tile, (i - 1, j - 1))
            val = value[(i - 1) * tile.size[2] + j]
            workspace[t.index[2] + 1, t.index[1] + 1, 1] = val.re
            workspace[t.index[2] + 1, t.index[1] + 1, 2] = val.im
        end
    end
end

# ----------------------------------------
# Asynchronous global-to-shared memory copy
# ----------------------------------------

# vstore_if!(ptr, value, pred): store one element (a 1-tuple of VecElements) to global memory if
# `pred`, as a predicated store (PTX `@p st.global`) rather than a branch around a store. LLVM
# sinks the computation of a store's address into the branch around it, where it cannot share
# it with other stores (or fold their constant differences into the instructions' offsets),
# and every branch costs ptxas a convergence region (BSSY/BSYNC). (For Layout.store_element!.)
@inline @generated function vstore_if!(ptr::Core.LLVMPtr{T, AS}, value::Tuple{VecElement}, pred::Bool) where {T, AS}
    bits = 8 * sizeof(T)
    if AS != CUDA.AS.Global || !(bits in (16, 32, 64))
        return :(pred && vstorea!(Vec{1, T}, ptr, value); nothing)
    end
    UT = Symbol(:UInt, bits)
    constraint = bits == 16 ? "h" : bits == 32 ? "r" : "l"
    ir = """
        define void @entry(i64 %p, i$bits %v, i32 %c) #0 {
          call void asm sideeffect "{\\0A\\09.reg .pred %p;\\0A\\09setp.ne.b32 %p, \$2, 0;\\0A\\09@%p st.global.b$bits [\$0], \$1;\\0A\\09}", "l,$constraint,r"(i64 %p, i$bits %v, i32 %c)
          ret void
        }
        attributes #0 = { alwaysinline }
        """
    return quote
        Base.llvmcall(($ir, "entry"), Cvoid, Tuple{UInt64, $UT, UInt32},
                      Int(ptr) % UInt64, reinterpret($UT, convert(T, value[1].value)), UInt32(pred))
        nothing
    end
end

# store_element!(L, workspace, value, tile): store! of a single element (a 1 × 1 tile, `value` a
# 1-tuple of VecElements), as the direct kernels store D from the registers (see
# Kernel.matmul_direct and Operator.store_d_direct). The same as store! here; layouts that
# store conditionally (the GETT layouts with partial edge tiles) compute the address before
# the condition, so that a thread's elements share the parts of it they have in common.
@inline Base.@propagate_inbounds store_element!(L, workspace, value, tile::Tile) = store!(L, workspace, value, tile)

# On sm_80+, the kernels can copy A and B from global to shared memory asynchronously (the
# AsyncCopy module wraps cp.async). A layout supports asynchronous copies if each thread's tile is
# a contiguous, suitably aligned piece of memory: such layouts implement
# `contiguous_tiles(L) = true` and `tile_pointer(L, workspace, tile)`, which returns a pointer to
# the first element of the tile, using the same address computation as their `load`/`store!`.

contiguous_tiles(::Type) = false
contiguous_tiles(::Type{<:Padded{L, P}}) where {L, P} = contiguous_tiles(L)
contiguous_tiles(::Type{<:UnsafeAlignedColMajor}) = true
contiguous_tiles(::Type{<:UnsafeAlignedRowMajor}) = true

@inline Base.@propagate_inbounds tile_pointer(::Type{<:Padded{L, P}}, workspace, tile::Tile) where {L, P} =
    tile_pointer(L, workspace, tile)

@inline Base.@propagate_inbounds function tile_pointer(::Type{<:UnsafeAlignedColMajor{T}}, workspace, tile::Tile) where {T}
    linear_base = linearise(tile.base, Base.size(workspace))
    linear_offset = linearise(tile.offset, Base.size(workspace))
    return pointer(workspace, linear_base + linear_offset - 1)
end

@inline Base.@propagate_inbounds function tile_pointer(::Type{<:UnsafeAlignedRowMajor{T}}, workspace, tile::Tile) where {T}
    linear_base = linearise(reverse(Tuple(tile.base)), Base.size(workspace))
    linear_offset = linearise(reverse(Tuple(tile.offset)), Base.size(workspace))
    return pointer(workspace, linear_base + linear_offset - 1)
end

"""
    can_copy_async(global_layout, shared_layout, thread_tile_size)

Whether a tile of `thread_tile_size` elements can be copied from `global_layout` to
`shared_layout` using `copy_async!`. Evaluated on the host when planning a kernel.
"""
function can_copy_async(global_layout, shared_layout, thread_tile_size)
    eltype(global_layout) == eltype(shared_layout) || return false
    contiguous_tiles(global_layout) && contiguous_tiles(shared_layout) || return false
    return sizeof(eltype(global_layout)) * prod(Tuple(thread_tile_size)) in (4, 8, 16)
end

"""
    contiguous_run_bytes(global_layout, block_size)

The bytes a block's tile of `block_size` (a tuple, in the layout's dimension order) reads
contiguously from `global_layout`, from its first element; 0 where the layout does not know
(layouts that know their strides implement it: the GETT layouts). Evaluated at compile time.
"""
contiguous_run_bytes(L, block_size) = 0
contiguous_run_bytes(::Type{<:Padded{L, P}}, block_size) where {L, P} = contiguous_run_bytes(L, block_size)

"""
    prefetch_size(global_layout, block_size)

The L2 prefetch size (0 or 128 bytes) the asynchronous copies of a block's tile should ask for, as
`AsyncCopy.prefetch_size() == :auto` uses it: 128 where the tile reads runs of at least
`PREFETCH_MIN_RUN` (64) contiguous bytes, so that the rest of a prefetched line is read by the
block's next tiles along K or by its neighbours, none for shorter runs. ptxas makes the same
choice by itself where it can see the addresses (20 December 2026, p158): TCCG TC2's runs of 64
and 128 bytes prefetched, TC9's of 32 bytes not (and a forced prefetch cost it 4-7%).
"""
const PREFETCH_MIN_RUN = 64
prefetch_size(L, block_size) = contiguous_run_bytes(L, block_size) >= PREFETCH_MIN_RUN ? 128 : 0

"""
    copy_async!(global_layout, shared_layout, shared_workspace, global_workspace,
                shared_tile, global_tile[, Val(prefetch)])

Asynchronously copy `global_tile` of `global_workspace` to `shared_tile` of
`shared_workspace`. Requires `can_copy_async(...)` to hold, and a later
`AsyncCopy.wait`/`AsyncCopy.wait_all` and a barrier before the data is read. `prefetch`: the L2
prefetch size the layout suggests (see `prefetch_size`).
"""
@inline Base.@propagate_inbounds function copy_async!(global_layout, shared_layout,
                                                      shared_workspace, global_workspace,
                                                      shared_tile::Tile{size}, global_tile::Tile,
                                                      prefetch::Val = Val(0)) where {size}
    T = eltype(global_layout)
    Bytes = sizeof(T) * size[1] * size[2]
    dst = tile_pointer(shared_layout, shared_workspace, shared_tile)
    src = tile_pointer(global_layout, global_workspace, global_tile)
    AsyncCopy.copy!(dst, src, Val(Bytes), prefetch)
end

"""
    copy_async_if!(global_layout, shared_layout, shared_workspace, global_workspace,
                   shared_tile, global_tile, inside::Bool)

As `copy_async!`, but where `inside` is false read nothing and store zeros (cp.async's source size
0; `global_tile` must still be a valid tile).
"""
@inline Base.@propagate_inbounds function copy_async_if!(global_layout, shared_layout,
                                                         shared_workspace, global_workspace,
                                                         shared_tile::Tile{size}, global_tile::Tile, inside::Bool,
                                                         prefetch::Val = Val(0)) where {size}
    T = eltype(global_layout)
    Bytes = sizeof(T) * size[1] * size[2]
    dst = tile_pointer(shared_layout, shared_workspace, shared_tile)
    src = tile_pointer(global_layout, global_workspace, global_tile)
    AsyncCopy.copy_zfill!(dst, src, Val(Bytes), ifelse(inside, Int32(Bytes), Int32(0)), prefetch)
end


# ----------------
# Swizzled layouts
# ----------------

# Swizzled{L}: the shared tiles of A and B unpadded, with the 16-byte chunks of each 128-byte line
# permuted (11 December 2026). L is UnsafeAlignedColMajor or UnsafeAlignedRowMajor; a column (row,
# if row-major) of the tile is R chunks of 16 bytes (R a power of two). Chunk c of column j moves
# to chunk c ⊻ g(j) of the same column, g(j) < min(R, 8), so that
#   - the 8 lanes of an ldmatrix, which address chunk c of 8 consecutive columns, and
#   - 8 threads that store 8 consecutive chunks (a 128-byte line) with 16-byte stores
# fall on 8 different groups of 4 banks: g(j) = j & 7 for R >= 8, and (j >> log2(8 ÷ R)) & (R - 1)
# for R < 8 (the line of a chunk, as 8 ÷ R columns share one). Padding cannot do both for short
# columns: with BLOCK_K = 16 halves along K, the 48-byte rows of the default padding make a
# column's two 16-byte stores conflict with those 3 columns further (2-way; on the RTX 2080 Ti in
# p52, 20 million store conflicts instead of 2.6 million in TCCG TC27's layout, TC20's 48.7% of the
# tensor pipe down to 47%), the unpadded 32-byte rows of :auto padding make the ldmatrix rows j and
# j + 4 conflict. In linear chunk indices ℓ = R j + c of the tile: ℓ ⊻ ((ℓ >> max(3, log2 R)) &
# (min(R, 8) - 1)). The permutation stays within a column, and every access of 16 bytes or less
# at a 16-byte-aligned offset (copies, cp.async, ldmatrix rows) stays contiguous: the kernels only
# access the tiles that way (Operator.MMAOp's loads; WMMA's loads take a stride and cannot follow
# it, so the GETT setup chooses these layouts only with MMAOp: Tensors.shared_layout). The index
# is relative to the workspace (the tile or its stage), as linearise gives it.
abstract type Swizzled{L} end

@inline eltype(::Type{<:Swizzled{L}}) where {L} = eltype(L)
@inline physical_size(::Type{<:Swizzled{L}}, logical_size::NamedTuple) where {L} = physical_size(L, logical_size)
contiguous_tiles(::Type{<:Swizzled{L}}) where {L} = contiguous_tiles(L)

# (MMA.swizzle_index: the swizzled 0-based element index; MMA.swizzle_ok: whether a column
# length can be swizzled)
const swizzle_index = MMA.swizzle_index
const swizzle_ok = MMA.swizzle_ok

@inline swizzled_coords(::Type{<:UnsafeAlignedColMajor}, x) = Tuple(x)
@inline swizzled_coords(::Type{<:UnsafeAlignedRowMajor}, x) = reverse(Tuple(x))

# the swizzled 1-based linear index of the first element of `tile` (whose elements, at most 16
# bytes, are contiguous in the unswizzled layout and stay so)
@inline function swizzled_index(::Type{<:Swizzled{L}}, workspace, tile::Tile) where {L}
    linear_base = linearise(swizzled_coords(L, tile.base), Base.size(workspace))
    linear_offset = linearise(swizzled_coords(L, tile.offset), Base.size(workspace))
    e = (linear_base + linear_offset - 2) % UInt32
    return Int(swizzle_index(Base.eltype(workspace), Base.size(workspace, 1), e)) + 1
end

@inline Base.@propagate_inbounds function load(::Type{<:Swizzled{L}}, workspace, tile::Tile{size}) where {L, size}
    T = eltype(L)
    N = size[1] * size[2]
    N * sizeof(T) <= 16 || throw(ArgumentError("a Swizzled layout's tiles are at most 16 bytes"))
    linear_idx = swizzled_index(Swizzled{L}, workspace, tile)
    @boundscheck checkbounds(workspace, linear_idx:(linear_idx+N-1))
    return vloada(Vec{N, T}, pointer(workspace, linear_idx))
end
@inline Base.@propagate_inbounds load(::Type{<:Swizzled{L}}, workspace, tile::Tile, logical_size::NamedTuple) where {L} =
    load(Swizzled{L}, workspace, tile)

@inline Base.@propagate_inbounds function store!(::Type{<:Swizzled{L}}, workspace, values, tile::Tile{size}) where {L, size}
    T = eltype(L)
    N = size[1] * size[2]
    N * sizeof(T) <= 16 || throw(ArgumentError("a Swizzled layout's tiles are at most 16 bytes"))
    linear_idx = swizzled_index(Swizzled{L}, workspace, tile)
    @boundscheck checkbounds(workspace, linear_idx:(linear_idx+length(values)-1))
    vstorea!(Vec{N, T}, pointer(workspace, linear_idx), values)
    return
end

@inline Base.@propagate_inbounds tile_pointer(::Type{<:Swizzled{L}}, workspace, tile::Tile) where {L} =
    pointer(workspace, swizzled_index(Swizzled{L}, workspace, tile))

end
