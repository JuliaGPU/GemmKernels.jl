export Hopper
"""
    Hopper

Kernels for NVIDIA Hopper GPUs (compute capability 9.0, PTX target `sm_90a`): device primitives
for the Tensor Memory Accelerator (TMA), warpgroup MMAs (`wgmma`), transaction mbarriers and
register reallocation (`setmaxnreg`), and a persistent, warp-specialised FP16 GEMM built on them.

The GEMM, [`Hopper.matmul!`](@ref) (with [`Hopper.plan_gemm`](@ref) underneath it), is the
prototype that reached 106-118% of cuTENSOR's time on the GEMMs of TCCG TC20-30 and 98-115% of
cuBLAS's mainloop on plain GEMMs on an H100 NVL (December 2026): one block per SM working
through the output tiles (BM x BN, 128 x 256 by default) in groups of G row tiles; warpgroup 0
the producer (one thread issues the TMA loads of 64-wide K-tiles into S stages, 3 by default),
its other three warps the epilogue, and BM ÷ 64 consumer warpgroups (wgmma m64nBNk16, 64 rows
each) that hand their results, FP16, to the epilogue through a staging tile in shared memory and
go on with the next tile. `setmaxnreg` gives the producer warpgroup 56 registers per thread and
the consumers 224.

D is written through a table of offsets per row and per column (any interleaving of the row and
column modes, as a tensor contraction's output), so that the same kernel serves contractions by
TTGT; for a matrix those are a column's stride and 0, 1, 2, ...

Needs CUDA.jl 6 (which can target `sm_90a`) and a GPU of compute capability 9.0: see
[`Hopper.available`](@ref).
"""
module Hopper

using CUDA
using Core: LLVMPtr
using Base.Libc: Libdl     # (Libdl without a dependency of its own)

import ..GemmKernels: CUDA_INTERNALS, CUDA6
const CC = CUDA_INTERNALS

# PTX's architecture-specific target for Hopper (wgmma and setmaxnreg need it)
const SM90A = isdefined(CC, :SMVersion) ? CC.SMVersion("90a") : nothing

"""
    Hopper.available(dev = device())

Whether the Hopper kernels can run: CUDA.jl 6 or later (whose compiler targets `sm_90a`) and a
device of compute capability 9.0 (wgmma and `setmaxnreg` are specific to it).
"""
available(dev = device()) = SM90A !== nothing && capability(dev) == v"9.0"

# ------------------------------------------------------------------------------------------
# Device primitives: inline PTX through llvmcall

# conversions without the check for an inexact result (none of these values is out of range;
# the check's exception path would remain in the kernel)
@inline u32(x) = x % UInt32
@inline i32(x) = x % Int32

"""
    Hopper.smem_u32(p)

The shared-memory address (in PTX's shared state space, as TMA, mbarriers and wgmma descriptors
take it) of a shared pointer.
"""
@inline smem_u32(p::LLVMPtr{T,3}) where {T} = (Int(p) % UInt32)

"""
    Hopper.aligned_dynamic_smem(nbytes, align)

The start of dynamic shared memory rounded up to `align` bytes (TMA's 128-byte swizzle needs
1024), as a byte pointer and a shared-memory address. Allocates `nbytes + align` bytes.
"""
@inline function aligned_dynamic_smem(nbytes, align)
    raw = CuDynamicSharedArray(UInt8, nbytes + align)
    base = smem_u32(pointer(raw))
    off = ((base + u32(align - 1)) & ~u32(align - 1)) - base
    return pointer(raw) + off, base + off
end

## mbarriers

"""
    Hopper.mbar_init(addr, count)

Initialises the mbarrier at shared address `addr` (8 bytes, 8-byte aligned) for `count`
arrivals per phase. Make the initialisation visible with [`fence_mbar_init`](@ref) and a barrier.
"""
@inline mbar_init(addr::UInt32, count::UInt32) = Base.llvmcall(("""
    define void @entry(i32 %a, i32 %c) #0 {
      call void asm sideeffect "mbarrier.init.shared::cta.b64 [\$0], \$1;", "r,r,~{memory}"(i32 %a, i32 %c)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32,UInt32}, addr, count)

@inline fence_mbar_init() = Base.llvmcall(("""
    define void @entry() #0 {
      call void asm sideeffect "fence.mbarrier_init.release.cluster;", "~{memory}"()
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{})

"""
    Hopper.fence_proxy_async()

Orders this thread's shared-memory accesses with those of the async proxy (TMA, wgmma).
"""
@inline fence_proxy_async() = Base.llvmcall(("""
    define void @entry() #0 {
      call void asm sideeffect "fence.proxy.async.shared::cta;", "~{memory}"()
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{})

"""
    Hopper.mbar_arrive(addr)

An arrival on the mbarrier at `addr`.
"""
@inline mbar_arrive(addr::UInt32) = Base.llvmcall(("""
    define void @entry(i32 %a) #0 {
      call void asm sideeffect "{\\0A\\09.reg .b64 st;\\0A\\09mbarrier.arrive.shared::cta.b64 st, [\$0];\\0A\\09}", "r,~{memory}"(i32 %a)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32}, addr)

"""
    Hopper.mbar_expect_tx(addr, bytes)

An arrival on the mbarrier at `addr` that also makes its phase wait for `bytes` bytes of
asynchronous copies (TMA loads that complete on it).
"""
@inline mbar_expect_tx(addr::UInt32, bytes::UInt32) = Base.llvmcall(("""
    define void @entry(i32 %a, i32 %b) #0 {
      call void asm sideeffect "{\\0A\\09.reg .b64 st;\\0A\\09mbarrier.arrive.expect_tx.shared::cta.b64 st, [\$0], \$1;\\0A\\09}", "r,r,~{memory}"(i32 %a, i32 %b)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32,UInt32}, addr, bytes)

"""
    Hopper.mbar_try_wait(addr, parity)

1 when the phase of the mbarrier at `addr` with parity `parity` (0 or 1) has completed, else 0
(after a time-limited wait in hardware).
"""
@inline mbar_try_wait(addr::UInt32, phase::UInt32) = Base.llvmcall(("""
    define i32 @entry(i32 %a, i32 %p) #0 {
      %r = call i32 asm sideeffect "{\\0A\\09.reg .pred p;\\0A\\09mbarrier.try_wait.parity.shared::cta.b64 p, [\$1], \$2;\\0A\\09selp.u32 \$0, 1, 0, p;\\0A\\09}", "=r,r,r,~{memory}"(i32 %a, i32 %p)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }""", "entry"), UInt32, Tuple{UInt32,UInt32}, addr, phase)

"""
    Hopper.mbar_wait(addr, parity)

Waits until the phase of the mbarrier at `addr` with parity `parity` has completed.
"""
@inline function mbar_wait(addr::UInt32, phase::UInt32)
    while mbar_try_wait(addr, phase) == UInt32(0)
    end
end

## TMA

"""
    Hopper.tma_load_2d(dst, tmap, c0, c1, mbar)

A TMA load of the box at coordinates (`c0`, `c1`) (elements, 0-based, innermost first) of the
tensor map at global address `tmap` into shared memory at `dst`, completing (its bytes counted)
on the mbarrier at `mbar`. What lies beyond the tensor's extents arrives as zeros.
"""
@inline tma_load_2d(dst::UInt32, tmap::UInt64, c0::Int32, c1::Int32, mbar::UInt32) = Base.llvmcall(("""
    define void @entry(i32 %d, i64 %t, i32 %c0, i32 %c1, i32 %m) #0 {
      call void asm sideeffect "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [\$0], [\$1, {\$2, \$3}], [\$4];", "r,l,r,r,r,~{memory}"(i32 %d, i64 %t, i32 %c0, i32 %c1, i32 %m)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32,UInt64,Int32,Int32,UInt32}, dst, tmap, c0, c1, mbar)

"""
    Hopper.tma_load_3d(dst, tmap, c0, c1, c2, mbar)

[`tma_load_2d`](@ref) for a tensor map of three dimensions.
"""
@inline tma_load_3d(dst::UInt32, tmap::UInt64, c0::Int32, c1::Int32, c2::Int32, mbar::UInt32) = Base.llvmcall(("""
    define void @entry(i32 %d, i64 %t, i32 %c0, i32 %c1, i32 %c2, i32 %m) #0 {
      call void asm sideeffect "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [\$0], [\$1, {\$2, \$3, \$4}], [\$5];", "r,l,r,r,r,r,~{memory}"(i32 %d, i64 %t, i32 %c0, i32 %c1, i32 %c2, i32 %m)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32,UInt64,Int32,Int32,Int32,UInt32}, dst, tmap, c0, c1, c2, mbar)

## wgmma

"""
    Hopper.wgmma_fence()

`wgmma.fence`: before a warpgroup's first wgmma, and whenever its accumulators were touched by
other instructions since.
"""
@inline wgmma_fence() = Base.llvmcall(("""
    define void @entry() #0 {
      call void asm sideeffect "wgmma.fence.sync.aligned;", "~{memory}"()
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{})

"""
    Hopper.wgmma_commit()

Closes the warpgroup's current group of wgmmas.
"""
@inline wgmma_commit() = Base.llvmcall(("""
    define void @entry() #0 {
      call void asm sideeffect "wgmma.commit_group.sync.aligned;", "~{memory}"()
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{})

"""
    Hopper.wgmma_wait(Val(N))

Waits until at most N of the warpgroup's groups of wgmmas are still in flight (N = 0 to 7).
"""
function wgmma_wait end
for n in 0:7
    @eval @inline wgmma_wait(::Val{$n}) = Base.llvmcall(($("""
        define void @entry() #0 {
          call void asm sideeffect "wgmma.wait_group.sync.aligned $n;", "~{memory}"()
          ret void
        }
        attributes #0 = { alwaysinline }"""), "entry"), Cvoid, Tuple{})
end

"""
    Hopper.wgmma_desc(addr, lbo, sbo, swizzle)

A wgmma matrix descriptor: the operand's start address, leading and stride byte offsets (shared
memory, in bytes; encoded in units of 16) and swizzle mode (1: 128 bytes, as TMA's swizzle 3).
"""
@inline wgmma_desc(addr::UInt32, lbo::UInt32, sbo::UInt32, swizzle::UInt32) =
    UInt64((addr >> 4) & 0x3fff) | (UInt64((lbo >> 4) & 0x3fff) << 16) |
    (UInt64((sbo >> 4) & 0x3fff) << 32) | (UInt64(swizzle & 0x3) << 62)

"""
    Hopper.wgmma(Val(N), Val(TA), Val(TB), da, db, d, scale_d)

`wgmma.mma_async` m64nNk16, FP16 operands, FP32 accumulators: D (64 x N, N ÷ 2 values per
thread of the warpgroup, the tuple `d`) = A (64 x 16) * B (16 x N) (+ D if `scale_d` != 0),
A and B in shared memory through their descriptors `da` and `db`; TA = 1 (TB = 1): A (B)
MN-major in shared memory, else K-major. N: a multiple of 8 from 24 to 256. Returns the new accumulators;
asynchronous until [`wgmma_wait`](@ref). Register i (0-based) of a thread holds row 8 *
((i % 4) ÷ 2) below the thread's first row, column 8 * (i ÷ 4) + i % 2 after its first.
"""
function wgmma end
for N in 24:8:256, TA in (0, 1), TB in (0, 1)
    R = N ÷ 2
    outs = join(("\$$i" for i in 0:R-1), ", ")
    asm = "{\\0A\\09.reg .pred p;\\0A\\09setp.ne.b32 p, \$$(2R + 2), 0;\\0A\\09" *
          "wgmma.mma_async.sync.aligned.m64n$(N)k16.f32.f16.f16 {$outs}, \$$R, \$$(R + 1), p, 1, 1, $TA, $TB;\\0A\\09}"
    cons = join(vcat(fill("=f", R), ["l", "l"], string.(0:R-1), ["r", "~{memory}"]), ",")
    params = "i64 %a, i64 %b, " * join(("float %c$i" for i in 0:R-1), ", ") * ", i32 %s"
    st = "{ " * join(fill("float", R), ", ") * " }"
    body = IOBuffer()
    println(body, "define [$R x float] @entry($params) #0 {")
    println(body, "  %r = call $st asm sideeffect \"$asm\", \"$cons\"($params)")
    prev = "undef"
    for i in 0:R-1
        println(body, "  %e$i = extractvalue $st %r, $i")
        println(body, "  %v$i = insertvalue [$R x float] $prev, float %e$i, $i")
        prev = "%v$i"
    end
    println(body, "  ret [$R x float] $prev")
    println(body, "}")
    print(body, "attributes #0 = { alwaysinline }")
    ir = String(take!(body))
    AT = Tuple{UInt64, UInt64, ntuple(_ -> Float32, R)..., UInt32}
    @eval @inline wgmma(::Val{$N}, ::Val{$TA}, ::Val{$TB}, da::UInt64, db::UInt64, d::NTuple{$R,Float32}, s::UInt32) =
        Base.llvmcall(($ir, "entry"), NTuple{$R,Float32}, $AT, da, db, $([:(d[$i]) for i in 1:R]...), s)
end

## register reallocation

"""
    Hopper.setmaxnreg_dec(Val(n)), Hopper.setmaxnreg_inc(Val(n))

`setmaxnreg`: the calling warpgroup gives up registers down to n per thread, or waits for them
up to n (n a multiple of 8 from 24 to 256). Every warp of the warpgroup must execute it.
"""
function setmaxnreg_dec end
function setmaxnreg_inc end
for n in 24:8:256
    @eval @inline setmaxnreg_dec(::Val{$n}) = Base.llvmcall(($("""
        define void @entry() #0 {
          call void asm sideeffect "setmaxnreg.dec.sync.aligned.u32 $n;", "~{memory}"()
          ret void
        }
        attributes #0 = { alwaysinline }"""), "entry"), Cvoid, Tuple{})
    @eval @inline setmaxnreg_inc(::Val{$n}) = Base.llvmcall(($("""
        define void @entry() #0 {
          call void asm sideeffect "setmaxnreg.inc.sync.aligned.u32 $n;", "~{memory}"()
          ret void
        }
        attributes #0 = { alwaysinline }"""), "entry"), Cvoid, Tuple{})
end

## shared memory by address

@inline st_shared_u32(addr::UInt32, v::UInt32) = Base.llvmcall(("""
    define void @entry(i32 %a, i32 %v) #0 {
      call void asm sideeffect "st.shared.b32 [\$0], \$1;", "r,r,~{memory}"(i32 %a, i32 %v)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32,UInt32}, addr, v)

@inline ld_shared_v4(addr::UInt32) = Base.llvmcall(("""
    define [4 x i32] @entry(i32 %a) #0 {
      %r = call { i32, i32, i32, i32 } asm sideeffect "ld.shared.v4.b32 {\$0, \$1, \$2, \$3}, [\$4];", "=r,=r,=r,=r,r,~{memory}"(i32 %a)
      %x0 = extractvalue { i32, i32, i32, i32 } %r, 0
      %x1 = extractvalue { i32, i32, i32, i32 } %r, 1
      %x2 = extractvalue { i32, i32, i32, i32 } %r, 2
      %x3 = extractvalue { i32, i32, i32, i32 } %r, 3
      %a0 = insertvalue [4 x i32] undef, i32 %x0, 0
      %a1 = insertvalue [4 x i32] %a0, i32 %x1, 1
      %a2 = insertvalue [4 x i32] %a1, i32 %x2, 2
      %a3 = insertvalue [4 x i32] %a2, i32 %x3, 3
      ret [4 x i32] %a3
    }
    attributes #0 = { alwaysinline }""", "entry"), NTuple{4,UInt32}, Tuple{UInt32}, addr)

@inline st_shared_u16(addr::UInt32, v::UInt16) = Base.llvmcall(("""
    define void @entry(i32 %a, i16 %v) #0 {
      call void asm sideeffect "st.shared.b16 [\$0], \$1;", "r,h,~{memory}"(i32 %a, i16 %v)
      ret void
    }
    attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{UInt32,UInt16}, addr, v)

@inline ld_shared_i32(addr::UInt32) = Base.llvmcall(("""
    define i32 @entry(i32 %a) #0 {
      %r = call i32 asm sideeffect "ld.shared.b32 \$0, [\$1];", "=r,r"(i32 %a)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }""", "entry"), Int32, Tuple{UInt32}, addr)

# the same value, computed anew where it stands
@inline opaque(v::UInt32) = Base.llvmcall(("""
    define i32 @entry(i32 %v) #0 {
      %r = call i32 asm sideeffect "mov.u32 \$0, \$1;", "=r,r,~{memory}"(i32 %v)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }""", "entry"), UInt32, Tuple{UInt32}, v)

# a barrier among N threads of the block (whole warps: the epilogue's), apart from sync_threads()
for N in (96, 128)
    @eval @inline sync_epilogue(::Val{$N}) = Base.llvmcall(($("""
        declare void @llvm.nvvm.barrier.sync.cnt(i32, i32) #1
        define void @entry() #0 {
          call void @llvm.nvvm.barrier.sync.cnt(i32 1, i32 $N)
          ret void
        }
        attributes #0 = { alwaysinline convergent }
        attributes #1 = { convergent nounwind }"""), "entry"), Cvoid, Tuple{})
end

# two FP32 as FP16, `a` in the lower half, in one instruction (sm_90)
@inline pack_half2(a::Float32, b::Float32) = Base.llvmcall(("""
    define i32 @entry(float %a, float %b) #0 {
      %r = call i32 asm "cvt.rn.f16x2.f32 \$0, \$1, \$2;", "=r,f,f"(float %b, float %a)
      ret i32 %r
    }
    attributes #0 = { alwaysinline }""", "entry"), UInt32, Tuple{Float32,Float32}, a, b)

# ------------------------------------------------------------------------------------------
# Host side: TMA tensor maps

const ENCODE = Ref{Ptr{Cvoid}}(C_NULL)

"""
    Hopper.tensor_map(ptr, dims, strides_bytes, box; swizzle = 3)

A TMA tensor map (the driver's `cuTensorMapEncodeTiled`, 128 bytes) for an FP16 tensor at device
address `ptr` with extents `dims` (innermost first), the byte strides of all but the innermost
dimension (multiples of 16), and box extents `box` (at most 256 each; with swizzle 3, 128-byte
swizzling, the innermost box extent times 2 bytes must be 128). In device memory, as a
`CuVector{UInt8}`: the kernels take its address (keep it alive while they may run).
"""
function tensor_map(ptr::CuPtr, dims, strides_bytes, box; swizzle = 3)
    ENCODE[] == C_NULL && (ENCODE[] = Libdl.dlsym(Libdl.dlopen(CC.libcuda), :cuTensorMapEncodeTiled))
    rank = length(dims)
    length(strides_bytes) == rank - 1 && length(box) == rank ||
        throw(ArgumentError("tensor_map: $rank dimensions need $(rank - 1) strides and $rank box extents"))
    reinterpret(UInt, ptr) % 16 == 0 || throw(ArgumentError("tensor_map: the address must be 16-byte aligned"))
    all(s -> s % 16 == 0, strides_bytes) || throw(ArgumentError("tensor_map: strides must be multiples of 16 bytes"))
    buf = zeros(UInt8, 128 + 64)
    bytes = GC.@preserve buf begin
        p = Ptr{Cvoid}((UInt(pointer(buf)) + 63) & ~UInt(63))
        dims64 = UInt64.(collect(dims)); str64 = UInt64.(collect(strides_bytes))
        box32 = UInt32.(collect(box)); estr = ones(UInt32, rank)
        res = ccall(ENCODE[], Cint,
                    (Ptr{Cvoid}, Cint, UInt32, Ptr{Cvoid}, Ptr{UInt64}, Ptr{UInt64}, Ptr{UInt32}, Ptr{UInt32},
                     Cint, Cint, Cint, Cint),
                    p, 6 #= FLOAT16 =#, rank, Ptr{Cvoid}(reinterpret(UInt, ptr)), dims64, str64, box32, estr,
                    0 #= no interleave =#, swizzle, 2 #= L2 promotion 128B =#, 0 #= no OOB NaN =#)
        res == 0 || error("cuTensorMapEncodeTiled returned CUresult $res")
        copy(unsafe_wrap(Array, Ptr{UInt8}(p), 128))
    end
    return CuArray(bytes)
end

devaddr(a::CuArray) = reinterpret(UInt64, pointer(a))

# ------------------------------------------------------------------------------------------
# The GEMM kernel's pieces

# A stage: the A-role tile (BM rows) and the B-role tile (BN columns) of K-tile kt. K-major (TA or
# TB false): one TMA box of 64 K x BM (or BN), 128-byte rows. MN-major (true): BM ÷ 64 boxes of
# 64 MN x 64 K, 8192 bytes apart, each 64 rows of K of 128 bytes (LBO 8192 between the 64-wide
# atoms, SBO 1024, 2048 bytes per 16 along K).
# BN that is not a multiple of 64 (MN-major): the last box is loaded whole, its rest unused (pitch_mn).
# SLICED (the A role, MN-major): the operand is MR ÷ MS matrices of MS x K behind each other (free modes
# on both sides of the contracted ones), read through a tensor map of three dimensions, MS a multiple of 64.
# CN consumer warpgroups side by side along the columns: each has its BN ÷ CN columns in boxes of its own then.
# A K-major tile of more than 256 rows (columns) comes in several boxes (TMA's limit) of box_mn each.
@inline pitch_mn(::Val{BN}, ::Val{TB}, ::Val{CN} = Val(1)) where {BN,TB,CN} = TB ? CN * 64 * cld(BN ÷ CN, 64) : BN
@inline box_mn(n) = n <= 256 ? n : n % 16 == 0 && n ÷ 2 <= 256 ? n ÷ 2 : n % 24 == 0 && n ÷ 3 <= 256 ? n ÷ 3 : n % 40 == 0 ? n ÷ 5 : 8
@inline function load_stage!(base, mb0, tma, tmb, s, kt, m0, n0, MS, ::Val{BM}, ::Val{BN}, ::Val{S},
                             ::Val{TA}, ::Val{TB}, ::Val{ILV}, ::Val{SLICED}, ::Val{CN}) where {BM,BN,S,TA,TB,ILV,SLICED,CN}
    PN = pitch_mn(Val(BN), Val(TB), Val(CN))
    mb = mb0 + u32(8s)
    mbar_expect_tx(mb, u32((BM + PN) * 128))
    abase = stage_a(base, s, Val(BM), Val(PN), Val(S), Val(ILV))
    bbase = stage_b(base, s, Val(BM), Val(PN), Val(S), Val(ILV))
    if TA && SLICED > 0
        for j in 0:(BM ÷ 64)-1
            q = SLICED == 2 ? m0 ÷ MS : (m0 + 64j) ÷ MS     # (2: a tile stays in its slice, and reads zeros past it)
            tma_load_3d(abase + u32(8192j), tma, i32(m0 + 64j - q * MS), i32(64kt), i32(q), mb)
        end
    elseif TA
        for j in 0:(BM ÷ 64)-1
            tma_load_2d(abase + u32(8192j), tma, i32(m0 + 64j), i32(64kt), mb)
        end
    else
        for j in 0:(BM ÷ box_mn(BM))-1
            tma_load_2d(abase + u32(128 * box_mn(BM) * j), tma, i32(64kt), i32(m0 + box_mn(BM) * j), mb)
        end
    end
    if TB
        for g in 0:CN-1, j in 0:(PN ÷ CN ÷ 64)-1
            tma_load_2d(bbase + u32(8192 * (g * (PN ÷ CN ÷ 64) + j)), tmb, i32(n0 + g * (BN ÷ CN) + 64j), i32(64kt), mb)
        end
    else
        for j in 0:(BN ÷ box_mn(BN))-1
            tma_load_2d(bbase + u32(128 * box_mn(BN) * j), tmb, i32(64kt), i32(n0 + box_mn(BN) * j), mb)
        end
    end
end

# A stage's A-role and B-role tiles in shared memory: all S A-tiles, then all S B-tiles (ILV
# false), or each stage's A-tile and B-tile next to each other (ILV)
@inline stage_a(base, s, ::Val{BM}, ::Val{BN}, ::Val{S}, ::Val{ILV}) where {BM,BN,S,ILV} =
    ILV ? base + u32(s * (BM + BN) * 128) : base + u32(s * BM * 128)
@inline stage_b(base, s, ::Val{BM}, ::Val{BN}, ::Val{S}, ::Val{ILV}) where {BM,BN,S,ILV} =
    ILV ? base + u32(s * (BM + BN) * 128 + BM * 128) : base + u32(S * BM * 128 + s * BN * 128)

# the next stage and its phase (counters instead of divisions by S)
@inline next_stage(s, ph, ::Val{S}) where {S} = s + 1 == S ? (0, ph ⊻ UInt32(1)) : (s + 1, ph)

@inline opdesc(addr, ks, ::Val{false}) = wgmma_desc(addr + u32(32ks), UInt32(16), UInt32(1024), UInt32(1))
@inline opdesc(addr, ks, ::Val{true}) = wgmma_desc(addr + u32(2048ks), UInt32(8192), UInt32(1024), UInt32(1))

# a K-tile's four steps of 16 (written out: not a loop LLVM might keep)
@inline function mma_ktile(acc, a0, b0, ::Val{BN}, ::Val{TA}, ::Val{TB}) where {BN,TA,TB}
    Base.Cartesian.@nexprs 4 ks -> (acc = wgmma(Val(BN), Val(TA ? 1 : 0), Val(TB ? 1 : 0),
                                                opdesc(a0, ks - 1, Val(TA)), opdesc(b0, ks - 1, Val(TB)), acc, UInt32(1)))
    return acc
end
# the last K-tile's first KL steps, where K ends in it
@inline function mma_klast(acc, a0, b0, ::Val{BN}, ::Val{TA}, ::Val{TB}, ::Val{KL}) where {BN,TA,TB,KL}
    KL >= 1 && (acc = wgmma(Val(BN), Val(TA ? 1 : 0), Val(TB ? 1 : 0), opdesc(a0, 0, Val(TA)), opdesc(b0, 0, Val(TB)), acc, UInt32(1)))
    KL >= 2 && (acc = wgmma(Val(BN), Val(TA ? 1 : 0), Val(TB ? 1 : 0), opdesc(a0, 1, Val(TA)), opdesc(b0, 1, Val(TB)), acc, UInt32(1)))
    KL >= 3 && (acc = wgmma(Val(BN), Val(TA ? 1 : 0), Val(TB ? 1 : 0), opdesc(a0, 2, Val(TA)), opdesc(b0, 2, Val(TB)), acc, UInt32(1)))
    return acc
end

# the same for a consumer's WM blocks of 64 rows, one after another (acc: a tuple of accumulators per block)
@inline mma_blocks(acc::NTuple{WM,Any}, a0, b0, bn, ta, tb) where {WM} =
    ntuple(j -> (Base.@_inline_meta; mma_ktile(acc[j], a0 + u32(8192 * (j - 1)), b0, bn, ta, tb)), Val(WM))
@inline mma_blocks_last(acc::NTuple{WM,Any}, a0, b0, bn, ta, tb, kl) where {WM} =
    ntuple(j -> (Base.@_inline_meta; mma_klast(acc[j], a0 + u32(8192 * (j - 1)), b0, bn, ta, tb, kl)), Val(WM))

# the staging tile's pitch, in halves: rows of BN halves and 0 or 8 more, so that the 8 rows a warp
# writes at once fall in different banks (the pitch in 4-byte words an odd multiple of 4)
@inline spitch(n) = n + (isodd(n ÷ 8) ? 0 : 8)
@inline staging_bytes(BM, BN, DROWS) = DROWS ? 2 * BN * spitch(BM) : 2 * BM * spitch(BN)

# The tile order of the persistent kernel: groups of G row tiles, column tiles in turn within a
# group, rows fastest within a column of the group; the blocks at work at once then share G
# tiles of the A role and about #SMs ÷ G of the B role. Tile coordinates (m, n), 0-based.
@inline function tile_mn(tile, TM, TN, ::Val{G}) where {G}
    per = G * TN
    group = tile ÷ per
    first = group * G
    gsize = min(TM - first, G)
    r = tile - group * per
    return first + r % gsize, r ÷ gsize
end

# a consumer's accumulators (rows row0 and row0 + 8 of the tile, columns 8j + col0 and + 1),
# times alpha, into the staging tile as FP16 (rows of spitch(BN) halves); DROWS: the tile
# column-major, columns of spitch(BM) halves, for a D whose contiguous runs are along the rows
@generated function stage_acc!(sbase::UInt32, acc::NTuple{R,Float32}, alpha::Float32, row0::Int, col0::Int,
                               ::Val{BM}, ::Val{BN}, ::Val{DROWS}) where {R,BM,BN,DROWS}
    ex = Expr(:block, Expr(:meta, :inline))
    if DROWS
        P = spitch(BM)
        push!(ex.args, :(at = sbase + u32(2 * (col0 * $P + row0))))
        for j in 0:(R ÷ 4)-1, (i, row) in ((1, 0), (3, 8))
            push!(ex.args, quote
                x = pack_half2(alpha * acc[$(4j + i)], alpha * acc[$(4j + i + 1)])
                st_shared_u16(at + $(UInt32(2 * (8j * P + row))), x % UInt16)
                st_shared_u16(at + $(UInt32(2 * ((8j + 1) * P + row))), (x >> 16) % UInt16)
            end)
        end
        push!(ex.args, :(return nothing))
        return ex
    end
    P = spitch(BN)
    push!(ex.args, :(at = sbase + u32(2 * (row0 * $P + col0))))
    for j in 0:(R ÷ 4)-1
        push!(ex.args, quote
            st_shared_u32(at + $(UInt32(16j)), pack_half2(alpha * acc[$(4j + 1)], alpha * acc[$(4j + 2)]))
            st_shared_u32(at + $(UInt32(16j + 16P)), pack_half2(alpha * acc[$(4j + 3)], alpha * acc[$(4j + 4)]))
        end)
    end
    push!(ex.args, :(return nothing))
    return ex
end

# SOFF: the tile's offsets (its BM of rowoff, then its BN of coloff) in shared memory, where the epilogue's
# threads put them together before the tile is there: without, every 16-byte store waits for a load of its offsets from global
# memory, one after another. Two buffers in turn; a thread's values of the next tile are loaded while it stores this one.
@inline offset_rounds(BM, BN, NTH) = cld(BM + BN, NTH)
@inline offset_bytes(BM, BN, NTH) = 4 * NTH * offset_rounds(BM, BN, NTH)      # (one buffer)
@inline function load_offsets(rowoff, coloff, te, ::Val{NTH}, tile, TM, TN, MR, NR, ::Val{BM}, ::Val{BN}, ::Val{G}, MS, TMS) where {NTH,BM,BN,G}
    tm, tn = tile_mn(tile, TM, TN, Val(G))
    m0, n0 = tile_row(tm, Val(BM), MS, TMS), tn * BN
    # (clamped: past the end whatever comes is not used)
    ntuple(Val(offset_rounds(BM, BN, NTH))) do q
        Base.@_inline_meta
        i = te + NTH * (q - 1)
        p = ifelse(i < BM, pointer(rowoff), pointer(coloff))
        unsafe_load(p, ifelse(i < BM, min(m0 + i, MR - 1), min(n0 + i - BM, NR - 1)) + 1, Val(4))      # (Val(4): aligned; without, byte by byte)
    end
end
# the first row of row tile tm: with TMS > 0 the operand's slices of MS rows have TMS tiles each, the last one's rows past the slice
# are padding (MS no multiple of 64); and the first row past the tile's slice (or the matrix)
@inline tile_row(tm, ::Val{BM}, MS, TMS) where {BM} = TMS > 0 ? (tm ÷ TMS) * MS + (tm % TMS) * BM : tm * BM
@inline tile_rows_end(tm, MR, MS, TMS) = TMS > 0 ? (tm ÷ TMS + 1) * MS : MR

# A tile from the staging tile to D (VEC8, SOFF): the first `lines` of R lines of W whole chunks of 8 contiguous elements, the lines'
# offsets at ob + 4(ROUT + line), the chunks' at ob + 4(RIN + 8 chunk). All of the thread's chunks written out, UNR at a time: their loads
# together, then their stores (a loop over the chunks with divisions waited 300 cycles per store, p279).
@generated function store_tile!(d, sbase::UInt32, ob::UInt32, lines::UInt32, te, ::Val{NTH}, ::Val{R}, ::Val{W}, ::Val{SP}, ::Val{ROUT}, ::Val{RIN}, ::Val{UNR}) where {NTH,R,W,SP,ROUT,RIN,UNR}
    rounds = cld(R * W, NTH)
    a, b = NTH ÷ W, NTH % W
    ex = quote
        Base.@_inline_meta
        p = reinterpret(Core.LLVMPtr{UInt8,1}, pointer(d))
        # (hidden from LLVM: it would compute all the chunks' positions once, before the loop over the tiles, and keep them in registers)
        t = opaque(te % UInt32)
        r = t ÷ $(UInt32(W))
        c = t - r * $(UInt32(W))
    end
    for first in 1:UNR:rounds
        qs = first:min(first + UNR - 1, rounds)
        for q in qs
            x, o, ok = Symbol(:x, q), Symbol(:o, q), Symbol(:ok, q)
            partial = q * NTH > R * W          # (some threads have no chunk in the last round)
            push!(ex.args, quote
                $ok = r < lines
                rr = $(partial ? :(ifelse($ok, r, 0x00000000)) : :r)
                $x = ld_shared_v4(sbase + rr * $(UInt32(2SP)) + c * 0x00000010)
                $o = ld_shared_i32(ob + $(UInt32(4ROUT)) + rr * 0x00000004) + ld_shared_i32(ob + $(UInt32(4RIN)) + c * 0x00000020)
                c += $(UInt32(b))
                $(b == 0 ? nothing : quote
                    carry = c >= $(UInt32(W))
                    c = ifelse(carry, c - $(UInt32(W)), c)
                    r += carry % UInt32
                end)
                r += $(UInt32(a))
            end)
        end
        for q in qs
            x, o, ok = Symbol(:x, q), Symbol(:o, q), Symbol(:ok, q)
            st = :(unsafe_store!(reinterpret(LLVMPtr{NTuple{4,VecElement{UInt32}},1}, p + 2 * Int64($o)),
                                 (VecElement($x[1]), VecElement($x[2]), VecElement($x[3]), VecElement($x[4])), 1, Val(16)))
            push!(ex.args, :($ok && $st))
        end
    end
    push!(ex.args, :(return nothing))
    return ex
end
@inline function put_offsets(obase::UInt32, te, v::NTuple{Q,Int32}, ::Val{NTH}) where {Q,NTH}
    Base.Cartesian.@nexprs 11 q -> (q <= Q && st_shared_u32(obase + u32(4 * (te + NTH * (q - 1))), v[q <= Q ? q : 1] % UInt32))
    return
end

# the epilogue's loop: thread te of NTH stores the staged tiles to D, 16 bytes at a time (VEC8:
# D's columns in runs of 8 contiguous elements, 16-byte aligned) or an element at a time
@inline function epilogue_loop!(d, rowoff, coloff, sbase, ws, epi_full, epi_empty, te, ::Val{NTH}, TM, TN, NT, MR, NR,
                                ::Val{BM}, ::Val{BN}, ::Val{G}, ::Val{VEC8}, ::Val{DROWS}, obase, ::Val{SOFF}, MS, TMS) where {NTH,BM,BN,G,VEC8,DROWS,SOFF}
    if DROWS        # the same with rows and columns exchanged: runs of 8 along the rows
        epilogue_loop_rows!(d, rowoff, coloff, sbase, ws, epi_full, epi_empty, te, Val(NTH), TM, TN, NT, MR, NR, Val(BM), Val(BN), Val(G), Val(VEC8), obase, Val(SOFF), MS, TMS)
        return
    end
    SP = spitch(BN)
    n = 0
    tile = blockIdx().x - 1
    p8 = reinterpret(LLVMPtr{NTuple{4,VecElement{UInt32}},1}, pointer(d))
    v = SOFF && tile < NT ? load_offsets(rowoff, coloff, te, Val(NTH), tile, TM, TN, MR, NR, Val(BM), Val(BN), Val(G), MS, TMS) :
                            ntuple(_ -> Int32(0), Val(offset_rounds(BM, BN, NTH)))
    while tile < NT
        tm, tn = tile_mn(tile, TM, TN, Val(G))
        m0, n0, MRE = tile_row(tm, Val(BM), MS, TMS), tn * BN, tile_rows_end(tm, MR, MS, TMS)
        ob = obase + u32((n & 1) * offset_bytes(BM, BN, NTH))
        if SOFF
            put_offsets(ob, te, v, Val(NTH))
            sync_epilogue(Val(NTH))
            v = load_offsets(rowoff, coloff, te, Val(NTH), min(tile + gridDim().x, NT - 1), TM, TN, MR, NR, Val(BM), Val(BN), Val(G), MS, TMS)
        end
        mbar_wait(epi_full, u32(n & 1))
        # (almost all tiles)
        whole = VEC8 && SOFF && n0 + BN <= NR
        whole && store_tile!(d, sbase, ob, u32(min(BM, MRE - m0)), te, Val(NTH), Val(BM), Val(BN ÷ 8), Val(spitch(BN)), Val(0), Val(BM), Val(4))
        idx = whole ? BM * (BN ÷ 8) : te
        while idx < BM * (BN ÷ 8)
            r = idx ÷ (BN ÷ 8)
            c8 = idx - r * (BN ÷ 8)
            row, col = m0 + r, n0 + 8c8
            if row < MRE && col < NR
                x = ld_shared_v4(sbase + u32(2 * (r * SP + 8c8)))
                ro = SOFF ? ld_shared_i32(ob + u32(4r)) : @inbounds rowoff[row + 1]
                if VEC8
                    co = SOFF ? ld_shared_i32(ob + u32(4 * (BM + 8c8))) : @inbounds coloff[col + 1]
                    unsafe_store!(p8, (VecElement(x[1]), VecElement(x[2]), VecElement(x[3]), VecElement(x[4])),
                                  (ro + co) ÷ 8 + 1, Val(16))
                else
                    for q in 0:7
                        if col + q < NR
                            w = x[q ÷ 2 + 1]
                            h = reinterpret(Float16, UInt16(q % 2 == 0 ? (w & 0xffff) : (w >> 16)))
                            cq = SOFF ? ld_shared_i32(ob + u32(4 * (BM + 8c8 + q))) : @inbounds coloff[col + q + 1]
                            @inbounds d[ro + cq + 1] = h
                        end
                    end
                end
            end
            idx += NTH
        end
        mbar_arrive(epi_empty)
        n += 1
        tile += gridDim().x
    end
end

@inline function epilogue_loop_rows!(d, rowoff, coloff, sbase, ws, epi_full, epi_empty, te, ::Val{NTH}, TM, TN, NT, MR, NR,
                                     ::Val{BM}, ::Val{BN}, ::Val{G}, ::Val{VEC8}, obase, ::Val{SOFF}, MS, TMS) where {NTH,BM,BN,G,VEC8,SOFF}
    SP = spitch(BM)
    n = 0
    tile = blockIdx().x - 1
    p8 = reinterpret(LLVMPtr{NTuple{4,VecElement{UInt32}},1}, pointer(d))
    v = SOFF && tile < NT ? load_offsets(rowoff, coloff, te, Val(NTH), tile, TM, TN, MR, NR, Val(BM), Val(BN), Val(G), MS, TMS) :
                            ntuple(_ -> Int32(0), Val(offset_rounds(BM, BN, NTH)))
    while tile < NT
        tm, tn = tile_mn(tile, TM, TN, Val(G))
        m0, n0, MRE = tile_row(tm, Val(BM), MS, TMS), tn * BN, tile_rows_end(tm, MR, MS, TMS)
        ob = obase + u32((n & 1) * offset_bytes(BM, BN, NTH))
        if SOFF
            put_offsets(ob, te, v, Val(NTH))
            sync_epilogue(Val(NTH))
            v = load_offsets(rowoff, coloff, te, Val(NTH), min(tile + gridDim().x, NT - 1), TM, TN, MR, NR, Val(BM), Val(BN), Val(G), MS, TMS)
        end
        mbar_wait(epi_full, u32(n & 1))
        whole = VEC8 && SOFF && m0 + BM <= MRE
        whole && store_tile!(d, sbase, ob, u32(min(BN, NR - n0)), te, Val(NTH), Val(BN), Val(BM ÷ 8), Val(spitch(BM)), Val(BM), Val(0), Val(4))
        idx = whole ? BN * (BM ÷ 8) : te
        while idx < BN * (BM ÷ 8)
            c = idx ÷ (BM ÷ 8)
            r8 = idx - c * (BM ÷ 8)
            row, col = m0 + 8r8, n0 + c
            if row < MRE && col < NR
                x = ld_shared_v4(sbase + u32(2 * (c * SP + 8r8)))
                co = SOFF ? ld_shared_i32(ob + u32(4 * (BM + c))) : @inbounds coloff[col + 1]
                if VEC8
                    ro = SOFF ? ld_shared_i32(ob + u32(32r8)) : @inbounds rowoff[row + 1]
                    unsafe_store!(p8, (VecElement(x[1]), VecElement(x[2]), VecElement(x[3]), VecElement(x[4])),
                                  (ro + co) ÷ 8 + 1, Val(16))
                else
                    for q in 0:7
                        if row + q < MRE
                            w = x[q ÷ 2 + 1]
                            h = reinterpret(Float16, UInt16(q % 2 == 0 ? (w & 0xffff) : (w >> 16)))
                            rq = SOFF ? ld_shared_i32(ob + u32(4 * (8r8 + q))) : @inbounds rowoff[row + q + 1]
                            @inbounds d[co + rq + 1] = h
                        end
                    end
                end
            end
            idx += NTH
        end
        mbar_arrive(epi_empty)
        n += 1
        tile += gridDim().x
    end
end

# split-K: a consumer's accumulators (as stage_acc!'s) as FP32 partial sums into the workspace,
# row-major per part (`base`: the part's offset), within the matrix only
@generated function store_partials!(ws, acc::NTuple{R,Float32}, base::Int, row0::Int, col0::Int,
                                    MR::Int, NR::Int) where {R}
    ex = Expr(:block, Expr(:meta, :inline))
    for j in 0:(R ÷ 4)-1
        push!(ex.args, quote
            col = col0 + $(8j)
            if col < NR
                c1ok = col + 1 < NR
                if row0 < MR
                    @inbounds ws[base + row0 * NR + col + 1] = acc[$(4j + 1)]
                    c1ok && @inbounds(ws[base + row0 * NR + col + 2] = acc[$(4j + 2)])
                end
                if row0 + 8 < MR
                    @inbounds ws[base + (row0 + 8) * NR + col + 1] = acc[$(4j + 3)]
                    c1ok && @inbounds(ws[base + (row0 + 8) * NR + col + 2] = acc[$(4j + 4)])
                end
            end
        end)
    end
    push!(ex.args, :(return nothing))
    return ex
end

"""
    Hopper.splitk_reduce_kernel(d, rowoff, coloff, ws, alpha, P, MR, NR)

Split-K's second step: D[rowoff[i] + coloff[j]] = alpha * the sum of the P parts' partial sums
of element (i, j) in the workspace, in FP32.
"""
function splitk_reduce_kernel(d, rowoff, coloff, ws, alpha::Float32, P32::Int32, MR32::Int32, NR32::Int32)
    P, MR, NR = Int(P32), Int(MR32), Int(NR32)
    n = MR * NR
    i = Int((blockIdx().x - 1) * blockDim().x + threadIdx().x - 1)
    stride = Int(gridDim().x * blockDim().x)
    while i < n
        row = i ÷ NR
        col = i - row * NR
        s = 0f0
        for q in 0:P-1
            s += @inbounds ws[q * n + i + 1]
        end
        @inbounds d[rowoff[row + 1] + coloff[col + 1] + 1] = Float16(alpha * s)
        i += stride
    end
    return
end

"""
    Hopper.gemm_kernel(d, rowoff, coloff, alpha, tma, tmb, KT, MR, NR, Val(BM), Val(BN), Val(S),
                       Val(KEEP1), Val(G), Val(VEC8), Val(TA), Val(TB), Val(RDEC), Val(REPI),
                       Val(RINC), Val(EPIWG), Val(ILV))

The persistent, warp-specialised GEMM kernel (one block per SM): D[rowoff[i] + coloff[j]] =
alpha * sum_k A[k, i] * B[k, j] in FP16, accumulated in FP32, for rows i < MR and columns
j < NR, with A (the A role, the rows) and B (the B role, the columns) read through the TMA
tensor maps at `tma` and `tmb`, K-major (TA, TB false: K x MR and K x NR) or MN-major (MR x K,
NR x K); KT K-tiles of 64. Warpgroup 0 is the producer (thread 0 issues the TMA loads into S
stages), warpgroups 1 to NC the consumers (WM blocks of 64 rows each, CN of them side by side along the columns,
BN ÷ CN columns each: NC = BM ÷ (64 WM) * CN), and the epilogue either warps 1-3 of the
producer's warpgroup (EPIWG false) or a warpgroup of its own after the consumers. KEEP1: a
consumer keeps one group of wgmmas in flight while it waits for the next stage. setmaxnreg:
producer RDEC, epilogue warpgroup REPI, consumers RINC registers per thread (0: none). Split-K
(SPLIT; P parts of KC K-tiles, part-major work items): the consumers store FP32 partial sums into
the workspace `ws` instead of handing their tiles to the epilogue, and
[`splitk_reduce_kernel`](@ref) sums them into D. KL < 4: the last K-tile has only KL steps of 16 (without
split-K). DROWS: D's contiguous runs are along the rows. SLICED: the A role is MR ÷ MS matrices of
MS x K (MN-major): 1 if MS is a multiple of 64 (tiles may span slices), 2 if not (each slice has tiles of its own), else 0. SOFF: the epilogue reads D's offsets from shared memory, where they are put a tile ahead. Launch it through [`plan_gemm`](@ref).
"""
function gemm_kernel(d, rowoff, coloff, alpha::Float32, tma::UInt64, tmb::UInt64, KT32::Int32,
                     MR32::Int32, NR32::Int32, ws, P32::Int32, KC32::Int32, ::Val{BM}, ::Val{BN}, ::Val{S},
                     ::Val{KEEP1}, ::Val{G}, ::Val{VEC8}, ::Val{TA}, ::Val{TB}, ::Val{RDEC}, ::Val{REPI},
                     ::Val{RINC}, ::Val{EPIWG}, ::Val{ILV}, ::Val{SPLIT}, ::Val{KL}, ::Val{DROWS}, ::Val{SLICED},
                     MS32::Int32, ::Val{WM}, ::Val{CN}, ::Val{SOFF}) where {BM,BN,S,KEEP1,G,VEC8,TA,TB,RDEC,REPI,RINC,EPIWG,ILV,SPLIT,KL,DROWS,SLICED,WM,CN,SOFF}
    KT, MR, NR = Int(KT32), Int(MR32), Int(NR32)
    MS = Int(MS32)
    PN = pitch_mn(Val(BN), Val(TB), Val(CN))        # the B-role tile's columns in shared memory
    BG, PG = BN ÷ CN, PN ÷ CN              # a consumer's columns, and their pitch
    CM = BM ÷ (64 * WM)                    # consumers along the rows (CN along the columns)
    NTE = EPIWG ? 128 : 96
    P, KC = Int(P32), Int(KC32)            # split-K: P parts of KC K-tiles (P = 1: KC = KT)
    TMS = SLICED == 2 ? cld(MS, BM) : 0
    TM, TN = SLICED == 2 ? TMS * (MR ÷ MS) : cld(MR, BM), cld(NR, BN)
    NT = TM * TN
    NW = NT * P                            # work items: part-major, the tiles in tile_mn's order
    NC = CM * CN
    sm, base = aligned_dynamic_smem(S * (BM + PN) * 128 + staging_bytes(BM, BN, DROWS) + (SOFF ? 2 * offset_bytes(BM, BN, NTE) : 0), 1024)
    sbase = base + u32(S * (BM + PN) * 128)            # the staging tile
    obase = sbase + u32(staging_bytes(BM, BN, DROWS))  # SOFF: the tile's offsets
    mbar = CuStaticSharedArray(UInt64, 2S + 2)
    full0 = smem_u32(pointer(mbar))
    empty0 = full0 + u32(8S)
    epi_full = full0 + u32(16S)                        # the staging tile holds a tile to store
    epi_empty = epi_full + u32(8)                      # the staging tile may be written
    t = threadIdx().x - 1
    wg = t ÷ 128
    if t == 0
        for s in 0:S-1
            mbar_init(full0 + u32(8s), UInt32(1))
            mbar_init(empty0 + u32(8s), u32(NC))
        end
        mbar_init(epi_full, u32(NC * 128))
        mbar_init(epi_empty, UInt32(EPIWG ? 128 : 96))
        fence_mbar_init()
    end
    sync_threads()
    if wg == 0
        RDEC > 0 && setmaxnreg_dec(Val(RDEC))
        if !EPIWG && t >= 32
            # (EPIWG false: the producer warpgroup's warps 1-3 are the epilogue; with split-K the
            # consumers store their partial sums themselves)
            SPLIT && return
            epilogue_loop!(d, rowoff, coloff, sbase, ws, epi_full, epi_empty, t - 32, Val(96), TM, TN, NT, MR, NR,
                           Val(BM), Val(BN), Val(G), Val(VEC8), Val(DROWS), obase, Val(SOFF), MS, TMS)
        elseif t == 0
            it = 0
            s, ph = 0, UInt32(0)
            w = blockIdx().x - 1
            while w < NW
                part = w ÷ NT
                tm, tn = tile_mn(w - part * NT, TM, TN, Val(G))
                m0, n0 = tile_row(tm, Val(BM), MS, TMS), tn * BN
                for kt in part*KC:min(KT, (part + 1) * KC)-1
                    it >= S && mbar_wait(empty0 + u32(8s), ph ⊻ UInt32(1))
                    load_stage!(base, full0, tma, tmb, s, kt, m0, n0, MS, Val(BM), Val(BN), Val(S), Val(TA), Val(TB), Val(ILV), Val(SLICED), Val(CN))
                    it += 1
                    s, ph = next_stage(s, ph, Val(S))
                end
                w += gridDim().x
            end
        end
        return
    elseif EPIWG && wg == NC + 1
        # the epilogue warpgroup
        REPI > 0 && setmaxnreg_dec(Val(REPI))
        SPLIT && return
        epilogue_loop!(d, rowoff, coloff, sbase, ws, epi_full, epi_empty, t - 128 * (NC + 1), Val(128), TM, TN, NT, MR, NR,
                       Val(BM), Val(BN), Val(G), Val(VEC8), Val(DROWS), obase, Val(SOFF), MS, TMS)
        return
    end
    RINC > 0 && setmaxnreg_inc(Val(RINC))
    cn, cm = (wg - 1) ÷ CM, (wg - 1) % CM         # its place along the columns and the rows
    arow, bcol = u32(cm * WM * 64 * 128), u32(cn * PG * 128)      # its part of a stage's tiles
    tw = t % 128
    wq, l = tw ÷ 32, tw % 32
    s, ph, sp = 0, UInt32(0), 0
    n = 0
    w = blockIdx().x - 1
    while w < NW
        part = w ÷ NT
        k0 = part * KC
        acc = ntuple(_ -> ntuple(_ -> 0f0, Val(BG ÷ 2)), Val(WM))
        # (KL < 4: K ends within the last K-tile, which comes after the loop; no split-K then)
        for kt in k0:(KL < 4 ? KT - 1 : min(KT, k0 + KC))-1
            mbar_wait(full0 + u32(8s), ph)
            wgmma_fence()
            acc = mma_blocks(acc, stage_a(base, s, Val(BM), Val(PN), Val(S), Val(ILV)) + arow,
                             stage_b(base, s, Val(BM), Val(PN), Val(S), Val(ILV)) + bcol, Val(BG), Val(TA), Val(TB))
            wgmma_commit()
            if KEEP1
                wgmma_wait(Val(1))
                kt > k0 && tw == 0 && mbar_arrive(empty0 + u32(8sp))
            else
                wgmma_wait(Val(0))
                tw == 0 && mbar_arrive(empty0 + u32(8s))
            end
            sp = s
            s, ph = next_stage(s, ph, Val(S))
        end
        if KEEP1 && (KL == 4 || KT > 1)
            wgmma_wait(Val(0))
            tw == 0 && mbar_arrive(empty0 + u32(8sp))
        end
        if KL < 4
            mbar_wait(full0 + u32(8s), ph)
            wgmma_fence()
            acc = mma_blocks_last(acc, stage_a(base, s, Val(BM), Val(PN), Val(S), Val(ILV)) + arow,
                                  stage_b(base, s, Val(BM), Val(PN), Val(S), Val(ILV)) + bcol, Val(BG), Val(TA), Val(TB), Val(KL))
            wgmma_commit()
            wgmma_wait(Val(0))
            tw == 0 && mbar_arrive(empty0 + u32(8s))
            s, ph = next_stage(s, ph, Val(S))
        end
        if SPLIT
            tm, tn = tile_mn(w - part * NT, TM, TN, Val(G))
            Base.Cartesian.@nexprs 8 j -> (j <= WM && store_partials!(ws, acc[j <= WM ? j : 1], part * MR * NR,
                tm * BM + 64 * (cm * WM + j - 1) + 16wq + l ÷ 4, tn * BN + cn * BG + 2 * (l % 4), MR, NR))
        else
            n >= 1 && mbar_wait(epi_empty, u32((n - 1) & 1))     # the epilogue is done with the last tile
            Base.Cartesian.@nexprs 8 j -> (j <= WM && stage_acc!(sbase, acc[j <= WM ? j : 1], alpha,
                64 * (cm * WM + j - 1) + 16wq + l ÷ 4, cn * BG + 2 * (l % 4), Val(BM), Val(BN), Val(DROWS)))
            mbar_arrive(epi_full)
            n += 1
        end
        w += gridDim().x
    end
    return
end

# ------------------------------------------------------------------------------------------
# Host side: plans

"""
    Hopper.GemmPlan

A compiled [`gemm_kernel`](@ref) with its arguments and launch configuration, from
[`plan_gemm`](@ref); `plan()` launches it. Holds the tensor maps and the offset tables, and
references the operands and D, which must stay where they are while the plan is used.
"""
struct GemmPlan{K,A}
    kernel::K
    args::A
    threads::Int
    blocks::Int
    shmem::Int
    keep::Any                   # the tensor maps, the operands (their memory) and the tables
    config::NamedTuple
    post::Any                   # split-K: the reduction of the parts into D (a closure), or nothing
end

function (p::GemmPlan)()
    p.kernel(p.args...; threads = p.threads, blocks = p.blocks, shmem = p.shmem)
    p.post === nothing || p.post()
    return
end

Base.show(io::IO, p::GemmPlan) = print(io, "Hopper.GemmPlan(", p.config, "; ", p.blocks, " blocks of ", p.threads,
                                       " threads, ", p.shmem, " bytes of shared memory)")

"""
    Hopper.DEFAULT_CONFIG

The GEMM kernel's default configuration (the fastest on an H100 NVL in December 2026 for the
GEMMs of TCCG TC20-30 and plain GEMMs): tiles of 128 x 256, 3 stages, groups of 16 row tiles,
the epilogue in the producer's warpgroup, setmaxnreg 56 / 224. Groups of 16 rather than 8: ALGO_TTGT
on TCCG TC12 and TC20-30 1.5% faster in the geometric mean (0.7-2.0%, all 12 faster; 32: as 8;
p216, 22 December 2026), and the fastest for large plain GEMMs at the power cap (p203).
"""
const DEFAULT_CONFIG = (BM = 128, BN = 256, S = 3, G = 16, KEEP1 = true, EPIWG = false,
                        RDEC = 56, REPI = 56, RINC = 224, ILV = false, SPLITK = 1, DROWS = false, WM = 1, CN = 1, SOFF = true)

# opt-in shared memory per block on compute capability 9.0
const MAX_SHMEM = 227 * 1024

"""
    Hopper.plan_gemm(d, rowoff, coloff, alpha, a, lda, b, ldb, K, MR, NR; TA = false, TB = false,
                     VEC8 = nothing, config...)

Compiles [`gemm_kernel`](@ref) for D (`d`, FP16, written at `rowoff[i] + coloff[j]`: `CuVector{Int32}`
tables of MR and NR offsets in elements) = alpha * A * B, with the A-role operand `a` (FP16; K x
MR with leading dimension `lda`, or MR x K if TA) and the B-role operand `b` (K x NR, or NR x K
if TB), and returns a [`GemmPlan`](@ref). The operands may be any device arrays (or views) whose
memory starts at `pointer(a)`, 16-byte aligned, with leading dimensions that are multiples of 8.
VEC8 (16-byte stores of D; default: worked out from the tables) needs D's columns in runs of 8
contiguous elements, 16-byte aligned. `config`: the fields of [`DEFAULT_CONFIG`](@ref); with
`SPLITK` > 1 the K-tiles are split into that many parts (fewer where they would be empty), for
outputs with too few tiles to fill the GPU, at the cost of a workspace of FP32 partial sums and a
second kernel that sums them.

`WM` and `CN` (25 December 2026): a consumer warpgroup computes WM blocks of 64 rows, and CN of them share the tile's
columns (BM ÷ (64 WM) * CN consumers), so that two of them can compute a tile of 384 x 80 or 128 x 288 as well as one of 128 x 256
(a thread needs (BN ÷ CN) WM ÷ 2 registers for its accumulators). `SOFF`: D's offsets of a tile in shared memory (if they fit).

`tail`: the last rows or columns of the GEMM in a second launch with another configuration. With
one block per SM, every round of tiles takes as long however few tiles the last one has: on an
H100 NVL (132 SMs), 5120 x 5136 x 5136 is 6.08 rounds of work, in 7 rounds. `tail = (; dim, main,
config...)`: the first `main` tiles along `dim` (`:rows` or `:cols`) by the configuration above, the
rest by the same one with `config` merged into it, e.g. smaller tiles, more of which fill a round
(p222: 5-8% faster on six of seven large GEMMs). `nothing` (the default): one launch.

`slices = (MS, stride)` (24 December 2026): the A-role operand is MR ÷ MS matrices of MS x K (TA; MS a
multiple of 64), each `stride` elements after the one before.
"""
function plan_gemm(d::CuArray{Float16}, rowoff::CuVector{Int32}, coloff::CuVector{Int32}, alpha,
                   a::CC.StridedCuArray{Float16}, lda::Integer, b::CC.StridedCuArray{Float16}, ldb::Integer,
                   K::Integer, MR::Integer, NR::Integer; tail::Union{Nothing,NamedTuple} = nothing,
                   TA::Bool = false, TB::Bool = false, config...)
    tail === nothing && return plan_gemm_part(d, rowoff, coloff, alpha, a, lda, b, ldb, K, MR, NR; TA, TB, config...)
    dim, main = get(tail, :dim, :rows), get(tail, :main, 0)
    dim === :rows && get(config, :slices, nothing) !== nothing && throw(ArgumentError("tail: not along the rows of a sliced operand"))
    dim in (:rows, :cols) || throw(ArgumentError("tail: dim must be :rows or :cols, not $dim"))
    length(rowoff) >= MR && length(coloff) >= NR || throw(DimensionMismatch("the offset tables are shorter than MR, NR"))
    first_config = merge(DEFAULT_CONFIG, Base.structdiff(values(config), NamedTuple{(:VEC8, :sms, :slices)}))
    tail_config = merge(values(config), Base.structdiff(tail, NamedTuple{(:dim, :main)}))
    n, tile = dim === :rows ? (MR, first_config.BM) : (NR, first_config.BN)
    n1 = main * tile
    0 < n1 < n || throw(ArgumentError("tail: $main tiles of $tile leave nothing for one of the two parts of $n $dim"))
    p1, p2 = if dim === :rows
        plan_gemm_part(d, view(rowoff, 1:n1), coloff, alpha, a, lda, b, ldb, K, n1, NR; TA, TB, config...),
        plan_gemm_part(d, view(rowoff, n1+1:n), coloff, alpha, a, lda, b, ldb, K, n - n1, NR; TA, TB,
                       skip_a = TA ? n1 : n1 * lda, tail_config...)
    else
        plan_gemm_part(d, rowoff, view(coloff, 1:n1), alpha, a, lda, b, ldb, K, MR, n1; TA, TB, config...),
        plan_gemm_part(d, rowoff, view(coloff, n1+1:n), alpha, a, lda, b, ldb, K, MR, n - n1; TA, TB,
                       skip_b = TB ? n1 : n1 * ldb, tail_config...)
    end
    return GemmPlan(p1.kernel, p1.args, p1.threads, p1.blocks, p1.shmem, (p1.keep, p2),
                    merge(p1.config, (; tail = merge(p2.config, (; dim, main)))),
                    () -> (p1.post === nothing || p1.post(); p2()))
end

# one launch (or, with split-K, two): plan_gemm without a tail, on the operands from element
# `skip_a` and `skip_b` on (the rows' and columns' parts of plan_gemm's `tail`)
function plan_gemm_part(d::CuArray{Float16}, rowoff::CuVector{Int32}, coloff::CuVector{Int32}, alpha,
                   a::CC.StridedCuArray{Float16}, lda::Integer, b::CC.StridedCuArray{Float16}, ldb::Integer,
                   K::Integer, MR::Integer, NR::Integer; TA::Bool = false, TB::Bool = false, VEC8 = nothing,
                   skip_a::Integer = 0, skip_b::Integer = 0, slices::Union{Nothing,NTuple{2,Int}} = nothing,
                   sms = CC.attribute(device(), CC.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT), config...)
    available() || error("Hopper.plan_gemm needs CUDA.jl 6 and a device of compute capability 9.0 " *
                         "(here: CUDA.jl $(CUDA6 ? "6" : "5 or older"), compute capability $(capability(device())))")
    cfg = merge(DEFAULT_CONFIG, values(config))
    keys(cfg) == keys(DEFAULT_CONFIG) ||
        throw(ArgumentError("unknown configuration fields $(setdiff(keys(cfg), keys(DEFAULT_CONFIG)))"))
    (; BM, BN, S, G, KEEP1, EPIWG, RDEC, REPI, RINC, ILV, SPLITK, DROWS, WM, CN, SOFF) = cfg
    SPLITK >= 1 || throw(ArgumentError("SPLITK = $SPLITK: at least 1"))
    1 <= WM <= 8 && BM >= 64 && BM % (64 * WM) == 0 && BM <= 512 ||
        throw(ArgumentError("BM = $BM, WM = $WM: a multiple of 64 WM up to 512 (WM blocks of 64 rows per consumer warpgroup)"))
    CN >= 1 && BN % (8 * CN) == 0 && 24 <= BN ÷ CN <= 256 && BN <= 512 ||
        throw(ArgumentError("BN = $BN, CN = $CN: up to 512, and BN ÷ CN a multiple of 8 from 24 to 256 (wgmma's N)"))
    S >= 1 && G >= 1 || throw(ArgumentError("S = $S, G = $G: at least 1"))
    for r in (RDEC, REPI, RINC)
        r == 0 || (r % 8 == 0 && 24 <= r <= 256) || throw(ArgumentError("setmaxnreg $r: 0, or a multiple of 8 from 24 to 256"))
    end
    NC = BM ÷ (64 * WM) * CN
    nthreads = (NC + 1 + EPIWG) * 128
    nthreads <= 1024 || throw(ArgumentError("$NC consumer warpgroups: $nthreads threads"))
    # (the consumers can only grow into what the others gave up)
    (RDEC == 0) == (RINC == 0) && (!EPIWG || RINC == 0 || REPI > 0) ||
        throw(ArgumentError("setmaxnreg $RDEC / $REPI / $RINC: RINC needs RDEC (and REPI with EPIWG), and the other way round"))
    # (setmaxnreg.inc takes from what the block's threads were launched with, not from all of the
    # SM's 64K registers: at most a multiple of 8 per thread, e.g. 96 for 640 threads. Asking for more
    # waits forever: BM = 192 with EPIWG and RINC = 128 hung, p225)
    pool = nthreads * min(248, 8 * (65536 ÷ (8 * nthreads)))
    RINC == 0 || 128 * (RDEC + EPIWG * REPI) + NC * 128 * RINC <= pool ||
        throw(ArgumentError("setmaxnreg $RDEC / $REPI / $RINC: more than the $pool registers that $nthreads threads can be launched with"))
    length(rowoff) >= MR && length(coloff) >= NR || throw(DimensionMismatch("the offset tables are shorter than MR, NR"))
    MR >= 1 && NR >= 1 && K >= 1 || throw(ArgumentError("empty GEMM ($MR x $NR x $K)"))
    lda % 8 == 0 && ldb % 8 == 0 ||
        throw(ArgumentError("leading dimensions $lda and $ldb: TMA needs multiples of 8 FP16 elements (16 bytes)"))
    opmap(x, skip, ld, MN, B, T) = T ?
        (ld >= MN || throw(ArgumentError("leading dimension $ld < $MN")); tensor_map(pointer(x) + 2skip, (MN, K), (2ld,), (64, 64))) :
        (ld >= K || throw(ArgumentError("leading dimension $ld < K = $K")); tensor_map(pointer(x) + 2skip, (K, MN), (2ld,), (64, box_mn(B))))
    MS = MR
    tma = if slices === nothing
        opmap(a, skip_a, lda, MR, BM, TA)
    else        # rows per slice, and the elements from one slice to the next
        MS, slice_stride = slices
        TA && skip_a == 0 && MS % 8 == 0 && MR % MS == 0 && lda >= MS && (MS % 64 == 0 || SPLITK == 1) ||
            throw(ArgumentError("slices of $MS rows: MN-major, a multiple of 8 (of 64 with split-K) and a divisor of MR = $MR"))
        tensor_map(pointer(a), (MS, K, MR ÷ MS), (2lda, 2slice_stride), (64, 64, 1))
    end
    tmb = opmap(b, skip_b, ldb, NR, BN, TB)
    SL = slices === nothing ? 0 : MS % 64 == 0 ? 1 : 2
    if VEC8 === nothing
        ro, co = Array(rowoff), Array(coloff)
        (runs, n, other, no) = DROWS ? (ro, MR, co, NR) : (co, NR, ro, MR)
        VEC8 = reinterpret(UInt, pointer(d)) % 16 == 0 && n % 8 == 0 && all(x -> x % 8 == 0, view(other, 1:no)) &&
               all(i -> runs[i] == runs[8 * ((i - 1) ÷ 8) + 1] + (i - 1) % 8 && runs[8 * ((i - 1) ÷ 8) + 1] % 8 == 0, 1:n)
    end
    # split-K: P parts of KC K-tiles each (no empty part), FP32 partial sums in a workspace
    KT = cld(K, 64)
    KC = cld(KT, SPLITK)
    P = cld(KT, KC)
    KL = P > 1 ? 4 : min(4, cld(K - 64 * (KT - 1), 16))      # the last K-tile's steps
    MR * NR * P < typemax(Int32) || throw(ArgumentError("split-K: a workspace of $(MR * NR * P) elements"))
    ws = CuArray{Float32}(undef, P > 1 ? P * MR * NR : 1)
    shmem = S * (BM + pitch_mn(Val(BN), Val(TB), Val(CN))) * 128 + staging_bytes(BM, BN, DROWS) + 1024
    shmem <= MAX_SHMEM || throw(ArgumentError("$S stages of $BM x $BN: $shmem bytes of shared memory, more than $MAX_SHMEM"))
    # (split-K has no epilogue; without room for the offsets they stay in global memory)
    obytes = 2 * offset_bytes(BM, BN, EPIWG ? 128 : 96)
    SOFF = SOFF && P == 1 && shmem + obytes <= MAX_SHMEM
    SOFF && (shmem += obytes)
    args = (d, rowoff, coloff, Float32(alpha), devaddr(tma), devaddr(tmb), Int32(KT), Int32(MR), Int32(NR),
            ws, Int32(P), Int32(KC), Val(BM), Val(BN), Val(S), Val(KEEP1), Val(G), Val(VEC8), Val(TA), Val(TB),
            Val(RDEC), Val(REPI), Val(RINC), Val(EPIWG), Val(ILV), Val(P > 1), Val(KL), Val(DROWS), Val(SL), Int32(MS),
            Val(WM), Val(CN), Val(SOFF))
    # @static: CUDA.jl 5's @cuda rejects the arch keyword when the macro expands, before available() can refuse
    k = @static if SM90A === nothing
        error("Hopper.plan_gemm needs CUDA.jl 6")
    else
        # (maxregs: without the number of registers the kernel starts with, ptxas ignores setmaxnreg for some tiles
        # and then serialises the wgmmas for want of registers)
        RINC == 0 ? (@cuda launch = false arch = SM90A maxthreads = nthreads gemm_kernel(args...)) :
                    (@cuda launch = false arch = SM90A maxthreads = nthreads maxregs = pool ÷ nthreads gemm_kernel(args...))
    end
    attributes(k.fun)[CC.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = shmem
    blocks = min((SL == 2 ? cld(MS, BM) * (MR ÷ MS) : cld(MR, BM)) * cld(NR, BN) * P, sms)
    post = nothing
    if P > 1
        rargs = (d, rowoff, coloff, ws, Float32(alpha), Int32(P), Int32(MR), Int32(NR))
        rk = @cuda launch = false splitk_reduce_kernel(rargs...)
        rblocks = min(cld(MR * NR, 256), 8 * sms)
        post = () -> rk(rargs...; threads = 256, blocks = rblocks)
    end
    return GemmPlan(k, args, nthreads, blocks, shmem, (tma, tmb, a, b, ws), merge(cfg, (; TA, TB, VEC8, SPLITK = P, SOFF)), post)
end

"""
    Hopper.plan_matmul(C, A, B; alpha = 1, transA = false, transB = false, config...)

A [`GemmPlan`](@ref) for C = alpha * op(A) * op(B) on FP16 matrices (column-major; op: the
transpose if transA, transB), accumulated in FP32. C is a dense `CuMatrix{Float16}`; A and B
dense or strided views with stride 1 along their first dimension. Their leading dimensions must
be multiples of 8 (TMA's 16-byte rows); C's rows are stored 16 bytes at a time when its leading
dimension is a multiple of 8. The kernel's rows are C's columns (tiles of BN along C's columns):
the A role is op(B), the B role op(A).
"""
function plan_matmul(C::CuMatrix{Float16}, A::CC.StridedCuMatrix{Float16}, B::CC.StridedCuMatrix{Float16};
                     alpha = 1, transA::Bool = false, transB::Bool = false, config...)
    M, N = size(C)
    K = transA ? size(A, 1) : size(A, 2)
    (transA ? size(A, 2) : size(A, 1)) == M && (transB ? size(B, 1) : size(B, 2)) == N &&
        (transB ? size(B, 2) : size(B, 1)) == K ||
        throw(DimensionMismatch("C $(size(C)), A $(size(A))$(transA ? "ᵀ" : ""), B $(size(B))$(transB ? "ᵀ" : "")"))
    stride(A, 1) == 1 && stride(B, 1) == 1 || throw(ArgumentError("A and B need stride 1 along their first dimension"))
    length(C) < typemax(Int32) || throw(ArgumentError("C has $(length(C)) elements: 32-bit offsets"))
    lda, ldb = stride(A, 2), stride(B, 2)
    # the kernel's rows: C's columns j (offset M * j), the A role op(B) (K x N: B itself, K-major,
    # or Bᵀ stored N x K, MN-major); its columns: C's rows i (offset i), the B role op(A)
    # (M x K: A itself, MN-major, or Aᵀ stored K x M, K-major)
    rowoff = CuArray(Int32.(M .* (0:N-1)))
    coloff = CuArray(Int32.(0:M-1))
    # (DROWS: the two exchanged, C's contiguous runs along the kernel's rows)
    get(config, :DROWS, false) && return plan_gemm(C, coloff, rowoff, alpha, A, lda, B, ldb, K, M, N; TA = !transA, TB = transB, config...)
    plan_gemm(C, rowoff, coloff, alpha, B, ldb, A, lda, K, N, M; TA = transB, TB = !transA, config...)
end

"""
    Hopper.matmul!(C, A, B; alpha = 1, transA = false, transB = false, config...)

C = alpha * op(A) * op(B) with the Hopper GEMM kernel: [`plan_matmul`](@ref), launched once,
waiting for it to finish. Returns C.
"""
function matmul!(C::CuMatrix{Float16}, A::CC.StridedCuMatrix{Float16}, B::CC.StridedCuMatrix{Float16}; kwargs...)
    plan = plan_matmul(C, A, B; kwargs...)
    plan()
    # the kernel reads the plan's tensor maps from device memory, which CUDA.jl does not know:
    # wait until it is done before the plan may be collected (launch a plan repeatedly instead)
    synchronize()
    return C
end

end # module Hopper
