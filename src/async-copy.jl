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
    AsyncCopy.copy!(dst, src, Val(bytes))

Copy 4, 8 or 16 bytes from global memory at `src` to shared memory at `dst`, asynchronously.
"""
@inline @generated function copy!(dst::LLVMPtr{T, AS.Shared}, src::LLVMPtr{T, AS.Global},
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
