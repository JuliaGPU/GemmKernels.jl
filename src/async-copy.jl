export AsyncCopy
"""
    AsyncCopy

Asynchronous copies from global to shared memory with PTX's `cp.async` (compute capability 8.0
and higher): device primitives at the level of CUDA.jl's intrinsics, below GemmKernels' layouts
and kernels (`Layout.copy_async!` and the asynchronous kernels build on them).

Copies are grouped per thread: `commit()` closes the current group, and `wait(Val(N))` blocks until
at most N of the calling thread's groups are still in flight (`wait_all()`: none). Other threads'
copies only become visible after a barrier.
"""
module AsyncCopy

using CUDA
using Core: LLVMPtr

"""
    AsyncCopy.prefetch_size()

The L2 prefetch size the copies ask for (`cp.async`'s `.L2::64B`, `.L2::128B` or `.L2::256B`
qualifier). By default `:auto`: per operand, as its layout suggests (`Layout.prefetch_size`: 128
bytes where a block's tile of the operand reads runs of at least 64 contiguous bytes, none for
shorter runs), which is where ptxas adds a 128-byte prefetch (LDGSTS.LTC128B) by itself when it can
see how the addresses are computed. It cannot always: TCCG TC2's best kernel lost the prefetch with
the PTX of CUDA.jl 6.6's LLVM 23 back-end and took 20% longer on an RTX 4070, 94% longer on an RTX
6000 Ada; with `:auto` it is within 1.1% of CUDA.jl 5.11 again, and 5.11's kernels are unchanged
(p158, 20 December 2026). A fixed 64, 128 or 256 for every copy, or 0 for none (leaving it to ptxas,
as before): TCCG TC9's tiles read runs of 32 bytes, and its best kernels took 4-7% longer with a
forced 128-byte prefetch. Set it with [`set_prefetch_size!`](@ref), before any kernel is compiled;
part of the kernel cache's key.
"""
@inline prefetch_size() = :auto

const PREFETCH_SIZES = (0, 64, 128, 256, :auto)

"""
    AsyncCopy.set_prefetch_size!(bytes)

Sets [`prefetch_size`](@ref) to 0, 64, 128, 256 or `:auto`, by redefining it (so that kernels
compiled afterwards use it as a constant).
"""
function set_prefetch_size!(bytes::Union{Integer, Symbol})
    bytes in PREFETCH_SIZES || throw(ArgumentError("L2 prefetch size $bytes: not one of $PREFETCH_SIZES"))
    prefetch_size() === bytes && return bytes
    @eval AsyncCopy prefetch_size() = $(QuoteNode(bytes isa Integer ? Int(bytes) : bytes))
    return bytes
end

# the prefetch size of a copy: the setting, or with :auto the one its layout suggests
@inline effective_prefetch(suggested) = prefetch_size() === :auto ? suggested : prefetch_size()

# a copy with an L2 prefetch size, as inline PTX (LLVM's cp.async intrinsics have no such
# qualifier): the shared address as PTX's 32-bit shared state space has it
@inline shared_u32(p::LLVMPtr) = reinterpret(UInt, p) % UInt32
@inline global_u64(p::LLVMPtr) = reinterpret(UInt64, p)
@inline @generated function copy_hinted!(dst::UInt32, src::UInt64, ::Val{Bytes}, ::Val{Prefetch}) where {Bytes, Prefetch}
    op = Bytes == 16 ? "cg" : "ca"
    ir = """
        define void @entry(i32 %d, i64 %s) #0 {
          call void asm sideeffect "cp.async.$op.shared.global.L2::$(Prefetch)B [\$0], [\$1], $Bytes;", "r,l"(i32 %d, i64 %s)
          ret void
        }
        attributes #0 = { alwaysinline }"""
    :(Base.llvmcall(($ir, "entry"), Cvoid, Tuple{UInt32, UInt64}, dst, src))
end
@inline @generated function copy_zfill_hinted!(dst::UInt32, src::UInt64, ::Val{Bytes}, ::Val{Prefetch},
                                       src_bytes::Int32) where {Bytes, Prefetch}
    op = Bytes == 16 ? "cg" : "ca"
    ir = """
        define void @entry(i32 %d, i64 %s, i32 %n) #0 {
          call void asm sideeffect "cp.async.$op.shared.global.L2::$(Prefetch)B [\$0], [\$1], $Bytes, \$2;", "r,l,r"(i32 %d, i64 %s, i32 %n)
          ret void
        }
        attributes #0 = { alwaysinline }"""
    :(Base.llvmcall(($ir, "entry"), Cvoid, Tuple{UInt32, UInt64, Int32}, dst, src, src_bytes))
end

"""
    AsyncCopy.copy!(dst, src, Val(bytes)[, Val(prefetch)])

Copy 4, 8 or 16 bytes from global memory at `src` to shared memory at `dst`, asynchronously;
`prefetch`: the L2 prefetch size the layout suggests (used with `prefetch_size() == :auto`).
"""
@inline function copy!(dst::LLVMPtr{T, AS.Shared}, src::LLVMPtr{T, AS.Global}, ::Val{Bytes},
                       ::Val{Suggested} = Val(0)) where {T, Bytes, Suggested}
    if effective_prefetch(Suggested) == 0
        copy_plain!(dst, src, Val(Bytes))
    else
        Bytes in (4, 8, 16) || error("cp.async can only copy 4, 8 or 16 bytes, not ", Bytes)
        copy_hinted!(shared_u32(dst), global_u64(src), Val(Bytes), Val(effective_prefetch(Suggested)))
    end
end
@inline @generated function copy_plain!(dst::LLVMPtr{T, AS.Shared}, src::LLVMPtr{T, AS.Global},
                                        ::Val{Bytes}) where {T, Bytes}
    Bytes in (4, 8, 16) || return :(error("cp.async can only copy 4, 8 or 16 bytes, not ", $Bytes))
    # .cg bypasses L1, which is preferable for streaming GEMM operands, but only exists for
    # 16-byte copies.
    intr = Bytes == 16 ? "llvm.nvvm.cp.async.cg.shared.global.16" :
                         "llvm.nvvm.cp.async.ca.shared.global.$Bytes"
    quote
        $(Expr(:meta, :inline))
        ccall($intr, llvmcall, Cvoid,
              (LLVMPtr{UInt8, AS.Shared}, LLVMPtr{UInt8, AS.Global}),
              reinterpret(LLVMPtr{UInt8, AS.Shared}, dst),
              reinterpret(LLVMPtr{UInt8, AS.Global}, src))
    end
end

"""
    AsyncCopy.copy_zfill!(dst, src, Val(bytes), src_bytes)

As `copy!`, but read only `src_bytes` (0 or `bytes`) from `src` and fill the rest of the `bytes`
at `dst` with zeros (`cp.async`'s source size; 16 December 2026): with `src_bytes = 0` nothing is
read from global memory, so that a copy beyond a tensor's edge costs neither L2 nor DRAM traffic.
`src` must still be a valid address.
"""
@inline function copy_zfill!(dst::LLVMPtr{T, AS.Shared}, src::LLVMPtr{T, AS.Global},
                             ::Val{Bytes}, src_bytes, ::Val{Suggested} = Val(0)) where {T, Bytes, Suggested}
    if effective_prefetch(Suggested) == 0
        copy_zfill_plain!(dst, src, Val(Bytes), src_bytes)
    else
        Bytes in (4, 8, 16) || error("cp.async can only copy 4, 8 or 16 bytes, not ", Bytes)
        copy_zfill_hinted!(shared_u32(dst), global_u64(src), Val(Bytes), Val(effective_prefetch(Suggested)), src_bytes % Int32)
    end
end
@inline @generated function copy_zfill_plain!(dst::LLVMPtr{T, AS.Shared}, src::LLVMPtr{T, AS.Global},
                                              ::Val{Bytes}, src_bytes) where {T, Bytes}
    Bytes in (4, 8, 16) || return :(error("cp.async can only copy 4, 8 or 16 bytes, not ", $Bytes))
    intr = Bytes == 16 ? "llvm.nvvm.cp.async.cg.shared.global.16.s" :
                         "llvm.nvvm.cp.async.ca.shared.global.$Bytes.s"
    quote
        $(Expr(:meta, :inline))
        ccall($intr, llvmcall, Cvoid,
              (LLVMPtr{UInt8, AS.Shared}, LLVMPtr{UInt8, AS.Global}, Int32),
              reinterpret(LLVMPtr{UInt8, AS.Shared}, dst),
              reinterpret(LLVMPtr{UInt8, AS.Global}, src), src_bytes % Int32)
    end
end

"""
    AsyncCopy.commit()

Close the calling thread's current group of asynchronous copies.
"""
@inline commit() = ccall("llvm.nvvm.cp.async.commit.group", llvmcall, Cvoid, ())

"""
    AsyncCopy.wait(Val(N))

Wait until at most `N` of the calling thread's groups of copies are in flight (`cp.async.wait_group`
takes an immediate operand, so N must be a compile-time constant).
"""
@inline wait(::Val{N}) where {N} = ccall("llvm.nvvm.cp.async.wait.group", llvmcall, Cvoid, (Int32,), Int32(N))

"""
    AsyncCopy.wait_all()

Wait until all of the calling thread's asynchronous copies have completed.
"""
@inline wait_all() = ccall("llvm.nvvm.cp.async.wait.all", llvmcall, Cvoid, ())

end
