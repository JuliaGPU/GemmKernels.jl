export MMA
"""
    MMA

Warp-level matrix multiply-accumulate with PTX's `mma.sync`, its fragments loaded from shared
memory with `ldmatrix`: the same kind of abstraction for programming the tensor cores as CUDA.jl's
`WMMA` module, at the same level (it knows nothing of GemmKernels' tiles, layouts or operators;
`Operator.MMAOp` builds on it as `Operator.WMMAOp` builds on `WMMA`).

`mma.sync` is what cuBLAS's kernels use: for TCCG TC9, cuTENSOR runs cuBLAS's
`turing_fp16_s1688gemm_fp16_128x128` kernel on an RTX 2080 Ti (mma.sync m16n8k8, 4 warps, 234
registers per thread), 221 μs against GemmKernels' best WMMA kernel's 328 μs (December 2026).
Unlike WMMA, its fragments' thread mapping is documented, so the loads and stores can be chosen:
`ldmatrix` loads a warp's A or B fragment from shared memory in one instruction.

Supported, with Float16 A and B and Float32 C and D:
- `Config{16, 8, 16, Float32}`: D (16 × 8) = A (16 × 16) ⋅ B (16 × 8) + C, as one
  `mma.sync.aligned.m16n8k16` on devices of compute capability 8.0 and higher, and as two
  `mma.sync.aligned.m16n8k8` on 7.5 (chosen when the kernel is compiled, `compute_capability()`);
- `Config{16, 8, 8, Float32}`: D (16 × 8) = A (16 × 8) ⋅ B (8 × 8) + C, as one
  `mma.sync.aligned.m16n8k8` (7.5 and higher). With half the K per fragment, a kernel holds
  smaller A and B fragments and loads them more often (fewer registers: TCCG TC15's sliced kernel
  on sm_75 128 instead of 135 offline); which is faster depends on the configuration (p24).

As with `WMMA`, all functions take the address of the fragment's first element, the leading
dimension (`stride`, in elements) and the memory layout (`ColMajor`, `RowMajor`), and a warp
calls them together (in a one-dimensional thread block). A and B must be in shared memory, with
each run of 8 contiguous elements 16-byte aligned (`ldmatrix`); C and D can be anywhere.
"""
module MMA

using CUDA
using CUDA: compute_capability
using Core: LLVMPtr
import ..CUDA_INTERNALS

# compute capability 8.0, as `compute_capability()` gives it (CUDA.jl 6 no longer has `sv"..."`
# in `CUDA`)
const SM80 = CUDA_INTERNALS.@sv_str("8.0")

# --------------------------
# Configuration and layouts
# --------------------------

"""
    MMA.Config{M, N, K, d_type}

The shape of the operation (`M × K` A, `K × N` B, `M × N` C and D) and the type of D's elements,
as for `WMMA.Config`.
"""
struct Config{M, N, K, d_type} end

abstract type FragmentLayout end
struct ColMajor <: FragmentLayout end
struct RowMajor <: FragmentLayout end

abstract type FragmentUse end
struct MatrixA <: FragmentUse end
struct MatrixB <: FragmentUse end
struct Accumulator <: FragmentUse end

# ---------
# Fragments
# ---------

"""
    MMA.Fragment{U, T, N}

A thread's part of a warp's A (`U = MatrixA`), B (`MatrixB`) or C/D (`Accumulator`): `N`
elements of type `T`, for `Config{16, 8, 16}`:
- A: 4 pairs of Float16 (`T = Half2`), one per 8 × 8 matrix (rows 0-7/8-15 × columns 0-7/8-15):
  row lane ÷ 4, columns 2 (lane % 4) and the next;
- B: 2 pairs (`Half2`), the 8 × 8 matrices k 0-7 and 8-15: k = 2 (lane % 4) and the next,
  n = lane ÷ 4;
- C/D: 4 elements, (g, 2t), (g, 2t + 1), (g + 8, 2t), (g + 8, 2t + 1) with g = lane ÷ 4,
  t = lane % 4.
A and B keep each pair in one 32-bit register, as `ldmatrix` loads it and `mma` takes it: held
as separate Float16 values, LLVM repacked them with shifts and byte permutes before every `mma`
(about 1.9 times the integer instructions in TCCG TC12's main loop, p18). Broadcasting a function
over a fragment applies it to every element, the halves of a pair included, as for
`WMMA.Fragment`.
"""
struct Fragment{U <: FragmentUse, T, N}
    x::NTuple{N, T}
end

for f in (:getindex, :firstindex, :lastindex, :length)
    @eval Base.$f(frag::Fragment, args...) = $f(frag.x, args...)
end

# broadcasting over fragments, as CUDA.WMMA does it
struct FragmentBroadcastStyle <: Broadcast.BroadcastStyle end
Base.BroadcastStyle(::Type{<:Fragment}) = FragmentBroadcastStyle()
Base.BroadcastStyle(s::FragmentBroadcastStyle, ::Broadcast.DefaultArrayStyle{0}) = s
Base.broadcastable(frag::Fragment) = frag
Base.axes(frag::Fragment) = axes(frag.x)
@inline get_index(x, i) = x
@inline get_index(frag::Fragment, i) = frag.x[i]
@inline find_first_fragment(args::Tuple) = find_first_fragment(args[1], Base.tail(args))
@inline find_first_fragment(a::Fragment, tail) = a
@inline find_first_fragment(::Any, tail) = find_first_fragment(tail)
const Half2 = NTuple{2, VecElement{Float16}}
# f on one element; on a pair of halves (A and B), on each half
@inline half(x::NTuple{2, VecElement}, j) = x[j].value
@inline half(x, j) = x
# Inlined at every level: with an expensive f (GELU, SiLU, exp), Julia's inliner would leave the
# per-element function of the ntuple below as a call of its own, which takes the fragment through
# local memory and its index at run time, and makes the kernel save registers around every call
# (up to two orders of magnitude slower).
@inline elementwise(f, args...) = any(a -> a isa NTuple{2, VecElement}, args) ?
    (VecElement(@inline f(map(a -> half(a, 1), args)...)), VecElement(@inline f(map(a -> half(a, 2), args)...))) :
    @inline f(args...)
@inline function Base.copy(bc::Broadcast.Broadcasted{FragmentBroadcastStyle})
    frag = find_first_fragment(bc.args)
    N = length(frag.x)
    x = ntuple(@inline(i -> elementwise(bc.f, map(arg -> get_index(arg, i), bc.args)...)), Val(N))
    return Fragment{fragment_use(frag), eltype(x), N}(x)
end
fragment_use(::Fragment{U}) where {U} = U

# ----------
# Intrinsics
# ----------

# the LLVM types the intrinsics return: {i32, i32, ...} and {float, ...} (an NTuple would be an
# array, see CUDA.WMMA)
struct LLVMStruct2{T}
    x1::T
    x2::T
end
struct LLVMStruct4{T}
    x1::T
    x2::T
    x3::T
    x4::T
end

const SharedPtr{T} = LLVMPtr{T, CUDA.AS.Shared}
for (name, n) in (("x4", 4), ("x2", 2)), trans in ("", ".trans")
    f = Symbol("ldmatrix_", name, trans == "" ? "" : "_trans")
    intr = "llvm.nvvm.ldmatrix.sync.aligned.m8n8.$name$trans.b16"
    ret = n == 4 ? :(LLVMStruct4{UInt32}) : :(LLVMStruct2{UInt32})
    @eval @inline $f(p::SharedPtr{T}) where {T} = ccall($intr, llvmcall, $ret, (SharedPtr{T},), p)
end
@inline ldmatrix_x1(p::SharedPtr{T}) where {T} = ccall("llvm.nvvm.ldmatrix.sync.aligned.m8n8.x1.b16", llvmcall, UInt32, (SharedPtr{T},), p)
@inline ldmatrix_x1_trans(p::SharedPtr{T}) where {T} = ccall("llvm.nvvm.ldmatrix.sync.aligned.m8n8.x1.trans.b16", llvmcall, UInt32, (SharedPtr{T},), p)

@inline half2(x::UInt32) = Base.llvmcall("%r = bitcast i32 %0 to <2 x half>\nret <2 x half> %r", Half2, Tuple{UInt32}, x)
@inline unpack(r::LLVMStruct4{UInt32}) = (half2(r.x1), half2(r.x2), half2(r.x3), half2(r.x4))
@inline unpack(r::LLVMStruct2{UInt32}) = (half2(r.x1), half2(r.x2))

# --------------------
# Loads, stores, MMAs
# --------------------

# The lane (0-31) and the offsets from it in 32-bit unsigned arithmetic: shifts and masks, no
# signed division (p20: Int arithmetic on threadIdx added sign extensions and 64-bit multiplies).
# From threadIdx, not %laneid: ptxas can recompute it from the thread index where %laneid kept
# values in registers (TCCG TC15's sliced kernel on sm_75: 142 instead of 135 registers offline,
# 134 instead of 128 on the RTX 2080 Ti, where 128 is the most that lets two blocks of 256 threads
# share an SM; p23).
@inline lane() = ((threadIdx().x - Int32(1)) % UInt32) & 0x1f
# the address of element (row, col) (0-based) of a matrix at `addr` with leading dimension `stride`
# (shared memory: the offset fits in 32 bits)
@inline element(addr::LLVMPtr{T}, stride, row, col, ::Type{ColMajor}) where {T} =
    addr + (row % UInt32 + (col % UInt32) * (stride % UInt32)) * UInt32(sizeof(T))
@inline element(addr::LLVMPtr{T}, stride, row, col, ::Type{RowMajor}) where {T} =
    addr + ((row % UInt32) * (stride % UInt32) + col % UInt32) * UInt32(sizeof(T))

# Shared tiles swizzled as Layout.Swizzled (11 December 2026; see there): within each column of
# R 16-byte chunks (`ld` elements of type T, R a power of two), chunk c of column j is stored at
# chunk c ⊻ g(j), g(j) = j & 7 for R >= 8 and (j >> log2(8 ÷ R)) & (R - 1) for R < 8; on the
# 0-based element index e of the unswizzled tile: e ⊻ (((e >> (s + max(3, log2 R))) & (min(R, 8)
# - 1)) << s), s = log2 of the elements per chunk. `ld` is a constant where the kernels call it.
@inline function swizzle_index(::Type{T}, ld, e::UInt32) where {T}
    epc = 16 ÷ sizeof(T)                          # elements per chunk
    s = trailing_zeros(epc)
    R = ld ÷ epc                                  # chunks per column
    lr = trailing_zeros(R)
    mask = UInt32(min(R, 8) - 1)
    return e ⊻ (((e >> (s + max(3, lr))) & mask) << s)
end
swizzle_ok(::Type{T}, ld) where {T} = 16 % sizeof(T) == 0 && ld % (16 ÷ sizeof(T)) == 0 && ispow2(ld ÷ (16 ÷ sizeof(T)))

# The address of a fragment in a swizzled tile: `base`, the address of the fragment's first
# column (row, if row-major) in the unswizzled tile, a multiple of 8 columns from the tile's
# start; `c0`, the fragment's offset along the contiguous dimension; `ld`, the tile's column
# length. The swizzle moves chunks within a column according to the column's index mod 8, so
# whole groups of 8 columns can be skipped by adding to the address: `element` adds the lane's
# column group, and swizzles only the lane's offset within its group of 8 columns (as
# swizzle_index of the whole index would). Each lane's address then is a loop-invariant value
# (one per contiguous offset c0) plus the fragment's columns as a constant: when c0 is constant,
# as for A and B contiguous along K (the K step), the compiler adds the fragments' offsets as
# immediates, as with a padded tile (p53: swizzling the whole index instead kept an address per
# fragment live, 128 -> 150 registers in TCCG TC20's best kernel on an RTX 4070, one block per SM
# fewer).
struct SwizzledAddr{T}
    base::LLVMPtr{T, CUDA.AS.Shared}
    c0::UInt32
    ld::Int
end
@inline function swizzled_element(a::SwizzledAddr{T}, c, j) where {T}
    c = c % UInt32; j = j % UInt32
    jh = j & ~UInt32(7)
    lo = (j & UInt32(7)) * (a.ld % UInt32) + a.c0 + c
    return a.base + (jh * (a.ld % UInt32) + swizzle_index(T, a.ld, lo)) * UInt32(sizeof(T))
end
@inline element(a::SwizzledAddr{T}, stride, row, col, ::Type{ColMajor}) where {T} = swizzled_element(a, row, col)
@inline element(a::SwizzledAddr{T}, stride, row, col, ::Type{RowMajor}) where {T} = swizzled_element(a, col, row)

"""
    MMA.load_a(addr, stride, layout, config)

Load the warp's 16 × 16 A fragment at shared-memory address `addr` (`ldmatrix .x4`; `.trans` for
a column-major A, whose rows of 8 elements run along M).
"""
@inline function load_a(addr::Union{SharedPtr{Float16}, SwizzledAddr{Float16}}, stride, ::Type{L}, ::Type{Config{16, 8, 16, DT}}) where {L, DT}
    q, r = lane() >> 3, lane() & 0x7   # the 8 x 8 matrix whose row (8 contiguous elements) this lane addresses
    x = if L === ColMajor
        ldmatrix_x4_trans(element(addr, stride, (q & 0x1) << 3, ((q >> 1) << 3) + r, L))
    else
        ldmatrix_x4(element(addr, stride, ((q & 0x1) << 3) + r, (q >> 1) << 3, L))
    end
    return Fragment{MatrixA, Half2, 4}(unpack(x))
end

"""
    MMA.load_b(addr, stride, layout, config)

Load the warp's 16 × 8 B fragment at shared-memory address `addr` (`ldmatrix .x2`; `.trans` for
a row-major B, whose rows of 8 elements run along N).
"""
@inline function load_b(addr::Union{SharedPtr{Float16}, SwizzledAddr{Float16}}, stride, ::Type{L}, ::Type{Config{16, 8, 16, DT}}) where {L, DT}
    q, r = (lane() >> 3) & 0x1, lane() & 0x7   # .x2: lanes 0-15 give the addresses
    x = if L === ColMajor
        ldmatrix_x2(element(addr, stride, q << 3, r, L))
    else
        ldmatrix_x2_trans(element(addr, stride, (q << 3) + r, 0, L))
    end
    return Fragment{MatrixB, Half2, 2}(unpack(x))
end

"""
    MMA.load_b_pair(addr, stride, layout, config)

Load two of the warp's 16 × 8 B fragments, at `addr` and 8 columns (N) further, with one
`ldmatrix .x4` instead of two `.x2` (16 December 2026; p127: in cuBLAS's shape our async kernel
issued 0.62 ldmatrix per tensor-core instruction, cuBLAS 0.375). Matrix q of the four (lanes 8q
to 8q + 7 give its rows' addresses): K half q & 1, N half q >> 1.
"""
@inline function load_b_pair(addr::Union{SharedPtr{Float16}, SwizzledAddr{Float16}}, stride, ::Type{L}, ::Type{Config{16, 8, 16, DT}}) where {L, DT}
    q, r = lane() >> 3, lane() & 0x7
    x = if L === ColMajor
        ldmatrix_x4(element(addr, stride, (q & 0x1) << 3, ((q >> 1) << 3) + r, L))
    else
        ldmatrix_x4_trans(element(addr, stride, ((q & 0x1) << 3) + r, (q >> 1) << 3, L))
    end
    v = unpack(x)
    return Fragment{MatrixB, Half2, 2}((v[1], v[2])), Fragment{MatrixB, Half2, 2}((v[3], v[4]))
end

# 16 × 8 × 8: A is the first two 8 × 8 matrices of the 16 × 16 case (rows 0-7 and 8-15, k 0-7),
# loaded with .x2 (lanes 0-15 give the addresses); B is one 8 × 8 matrix (k 0-7), loaded with .x1
# (lanes 0-7 give the addresses).
@inline function load_a(addr::Union{SharedPtr{Float16}, SwizzledAddr{Float16}}, stride, ::Type{L}, ::Type{Config{16, 8, 8, DT}}) where {L, DT}
    q, r = (lane() >> 3) & 0x1, lane() & 0x7
    x = if L === ColMajor
        ldmatrix_x2_trans(element(addr, stride, q << 3, r, L))
    else
        ldmatrix_x2(element(addr, stride, (q << 3) + r, 0, L))
    end
    return Fragment{MatrixA, Half2, 2}(unpack(x))
end
@inline function load_b(addr::Union{SharedPtr{Float16}, SwizzledAddr{Float16}}, stride, ::Type{L}, ::Type{Config{16, 8, 8, DT}}) where {L, DT}
    r = lane() & 0x7
    x = if L === ColMajor
        ldmatrix_x1(element(addr, stride, 0, r, L))
    else
        ldmatrix_x1_trans(element(addr, stride, r, 0, L))
    end
    return Fragment{MatrixB, Half2, 1}((half2(x),))
end

# A thread's accumulator elements: v = 1, 2 at (g, 2t) and (g, 2t + 1), v = 3, 4 eight rows below
# (g = lane ÷ 4, t = lane % 4). The loads and stores below address them from the thread's first
# element with constant offsets, element by element in the source (a loop over v was left rolled
# by LLVM, its run-time index selecting the fragment's element with compares and selects; p20).
@inline function accumulator_base(addr, stride, ::Type{L}) where {L}
    g, t = lane() >> 2, lane() & 0x3
    return element(addr, stride, g, t << 1, L)
end

"""
    MMA.accumulator_position(config) -> (row, col)
    MMA.accumulator_offsets(config) -> ((row, col), ...)

Where a thread's accumulator elements lie in the warp's 16 × 8 tile of C or D (0-based):
element v at `accumulator_position(config) .+ accumulator_offsets(config)[v]`. The position
depends on the lane (g, 2t with g = lane ÷ 4, t = lane % 4), the offsets are constants. For
callers that access C or D element by element in a layout of their own, such as a kernel that
stores D from the registers straight to global memory (Kernel.matmul_direct).
"""
@inline accumulator_position(::Type{Config{16, 8, K, T}}) where {K, T} =
    (Int(lane() >> 2), Int((lane() & 0x3) << 1))
@inline accumulator_offsets(::Type{Config{16, 8, K, T}}) where {K, T} = ((0, 0), (0, 1), (8, 0), (8, 1))

# Whether two adjacent elements of a row, (g, 2t) and (g, 2t + 1), can be accessed as one
# 8-byte vector: in a row-major matrix whose rows start at addresses aligned to `A` bytes
# (`Val(A)`, given by the caller: GemmKernels' UnsafeAligned layouts guarantee 16), with an even
# number of 4-byte elements per row in between.
@inline vector_pairs(::Type{RowMajor}, ::Type{T}, ::Val{A}) where {T, A} = sizeof(T) == 4 && A >= 8
@inline vector_pairs(::Type{ColMajor}, ::Type{T}, ::Val{A}) where {T, A} = false

@inline load_pair(p::LLVMPtr{T, AS}) where {T, AS} =
    (v = unsafe_load(reinterpret(LLVMPtr{NTuple{2, VecElement{T}}, AS}, p), 1, Val(8)); (v[1].value, v[2].value))
@inline store_pair!(p::LLVMPtr{T, AS}, x1::T, x2::T) where {T, AS} =
    unsafe_store!(reinterpret(LLVMPtr{NTuple{2, VecElement{T}}, AS}, p), (VecElement(x1), VecElement(x2)), 1, Val(8))

"""
    MMA.load_c(addr, stride, layout, config[, Val(alignment)])

Load the warp's 16 × 8 C fragment at `addr`. With `Val(alignment)`, the caller guarantees that
the matrix's rows (columns, if column-major) start at addresses aligned to that many bytes;
row-major C of 4-byte elements is then loaded with 8-byte loads, a pair per instruction.
"""
@inline function load_c(addr::LLVMPtr{T}, stride, ::Type{L}, ::Type{Config{16, 8, K, T}},
                        align::Val = Val(sizeof(T))) where {K, T, L}
    base = accumulator_base(addr, stride, L)
    below = element(base, stride, 8, 0, L)
    x = if vector_pairs(L, T, align) && iseven(stride)
        (load_pair(base)..., load_pair(below)...)
    else
        (unsafe_load(base, 1, Val(sizeof(T))), unsafe_load(element(base, stride, 0, 1, L), 1, Val(sizeof(T))),
         unsafe_load(below, 1, Val(sizeof(T))), unsafe_load(element(below, stride, 0, 1, L), 1, Val(sizeof(T))))
    end
    return Fragment{Accumulator, T, 4}(x)
end

"""
    MMA.fill_c(value, config)

A C fragment with every element `value`.
"""
@inline fill_c(value, ::Type{Config{16, 8, K, T}}) where {K, T} =
    Fragment{Accumulator, T, 4}(ntuple(_ -> convert(T, value), Val(4)))

"""
    MMA.store_d(addr, frag, stride, layout, config[, Val(alignment)])

Store the warp's 16 × 8 D fragment `frag` at `addr` (`Val(alignment)` as for `load_c`).
"""
@inline function store_d(addr::LLVMPtr{T}, frag::Fragment{Accumulator, T, 4}, stride, ::Type{L},
                         ::Type{Config{16, 8, K, T}}, align::Val = Val(sizeof(T))) where {K, T, L}
    base = accumulator_base(addr, stride, L)
    below = element(base, stride, 8, 0, L)
    if vector_pairs(L, T, align) && iseven(stride)
        store_pair!(base, frag.x[1], frag.x[2])
        store_pair!(below, frag.x[3], frag.x[4])
    else
        unsafe_store!(base, frag.x[1], 1, Val(sizeof(T)))
        unsafe_store!(element(base, stride, 0, 1, L), frag.x[2], 1, Val(sizeof(T)))
        unsafe_store!(below, frag.x[3], 1, Val(sizeof(T)))
        unsafe_store!(element(below, stride, 0, 1, L), frag.x[4], 1, Val(sizeof(T)))
    end
    return
end

"""
    MMA.mma(a, b, c, config)

D = A ⋅ B + C for the warp's fragments.
"""
@inline function mma(a::Fragment{MatrixA, Half2, 4}, b::Fragment{MatrixB, Half2, 2},
                     c::Fragment{Accumulator, Float32, 4}, ::Type{Config{16, 8, 16, Float32}})
    if compute_capability() >= SM80
        d = ccall("llvm.nvvm.mma.m16n8k16.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
                  (Half2, Half2, Half2, Half2, Half2, Half2, Float32, Float32, Float32, Float32),
                  a.x[1], a.x[2], a.x[3], a.x[4], b.x[1], b.x[2],
                  c.x[1], c.x[2], c.x[3], c.x[4])
    else
        # K 0-7 (A's matrices 1 and 2, B's 1), then K 8-15 (A's 3 and 4, B's 2)
        d = ccall("llvm.nvvm.mma.m16n8k8.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
                  (Half2, Half2, Half2, Float32, Float32, Float32, Float32),
                  a.x[1], a.x[2], b.x[1], c.x[1], c.x[2], c.x[3], c.x[4])
        d = ccall("llvm.nvvm.mma.m16n8k8.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
                  (Half2, Half2, Half2, Float32, Float32, Float32, Float32),
                  a.x[3], a.x[4], b.x[2], d.x1, d.x2, d.x3, d.x4)
    end
    return Fragment{Accumulator, Float32, 4}((d.x1, d.x2, d.x3, d.x4))
end
@inline function mma(a::Fragment{MatrixA, Half2, 2}, b::Fragment{MatrixB, Half2, 1},
                     c::Fragment{Accumulator, Float32, 4}, ::Type{Config{16, 8, 8, Float32}})
    d = ccall("llvm.nvvm.mma.m16n8k8.row.col.f32.f32", llvmcall, LLVMStruct4{Float32},
              (Half2, Half2, Half2, Float32, Float32, Float32, Float32),
              a.x[1], a.x[2], b.x[1], c.x[1], c.x[2], c.x[3], c.x[4])
    return Fragment{Accumulator, Float32, 4}((d.x1, d.x2, d.x3, d.x4))
end

end
