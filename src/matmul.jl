using GemmKernels: CTASwizzle
using Serialization, Scratch
import LLVM

# The folder plan_matmul caches compiled kernels in: by default the "matmul_cache" scratch
# folder of GemmKernels (shared by all its users, and never cleaned up). The tuner sets a
# folder per run and problem, so that it can delete the kernels it no longer needs.
const KERNEL_CACHE_DIR = Ref{Union{Nothing,String}}(nothing)

# The default of plan_matmul's `maxregs`: a limit on the registers per thread of the GEMM kernels
# (ptxas's maxrregcount), or nothing: ptxas's own choice. An experiment: the tuner's best kernel for TCCG TC12 on the RTX 4070
# (512 threads, so up to 128 registers) came out with 64 and spilled 16 bytes (3 December 2026).
const MAXREGS = Ref{Union{Nothing,Int}}(nothing)
# A limit on the local memory per thread of a GEMM kernel (bytes), or nothing: none. A kernel
# above it is refused when it is linked, with a ConfigError, before it runs. With few warps per
# tile (TCCG TC19: 256 x 32 tiles, 2 warps, 32 x 8 x 16 WMMA), the fragment loops can be more than
# LLVM unrolls by default (its pragma unroll threshold): they stay loops, the fragments go to
# local memory (32 registers and 6-7 KB of local memory per thread, 100-500 times as slow as with
# 4 warps on the A100) and on the RTX 2080 Ti such a kernel made an illegal memory access (p165,
# 21 December 2026). Kernels that spill only a little keep well under 1 KB. The tuner sets 2048
# (GK_LOCAL_MEMORY_LIMIT, wmma-contraction.jl). The fragment loops now carry full-unroll metadata
# (kernel.jl), which LLVM follows whatever its threshold: such a kernel keeps about 1 KB.
const LOCAL_MEMORY_LIMIT = Ref{Union{Nothing,Int}}(nothing)
# the cache file of the kernel planned last (the tuner keeps those of its best configurations)
const LAST_KERNEL_CACHE_PATH = Ref{String}("")

#
# low-level
#

# where the parts of split-K are combined by default (plan_matmul's split_reduce): by the last
# block of every output tile (:block), or by a second kernel (:launch)
const SPLIT_REDUCE = Ref(:block)

mutable struct MatmulPlan
    const conf::Config

    #hostkernel::CUDA.HostKernel
    const job
    const compiled
    linked

    const threads::CuDim
    const blocks::CuDim
    const shmem::Int

    const kernel
    const args

    # with split-K: the workspace and the counters (or the kernel that combines the parts), made
    # when the plan is first executed
    workspace
end

# cache some device properties so that we can plan without a context
OVERRIDE_max_shmem = Ref{Any}(nothing)
OVERRIDE_cap = Ref{Any}(nothing)

is_identity_transform(::Transform.Elementwise{typeof(identity)}) = true
is_identity_transform(_) = false

# Throws a ConfigError if `kernel` cannot be used with this configuration.
check_kernel(@nospecialize(conf::Config), kernel, cap, transforms) = nothing

function check_kernel(@nospecialize(conf::Config), kernel::Kernel.MatmulSliced, cap, transforms)
    check_slices(conf, Kernel.slice_count(kernel))
    check_kernel(conf, Kernel.base_kernel(kernel), cap, transforms)
end

check_kernel(@nospecialize(conf::Config), kernel::Kernel.MatmulSinglestageSliced, cap, transforms) =
    check_slices(conf, Kernel.slice_count(kernel))

function check_slices(@nospecialize(conf::Config), slices)
    conf.block_shape.N % slices == 0 ||
        throw(ConfigError("block_shape.N ($(conf.block_shape.N)) must be a multiple of the number of slices ($slices)"))
    W = conf.block_shape.N ÷ slices
    # every fragment and every copy of C and D must lie in one slice
    (W % conf.compute_op_shape.N == 0 && W % conf.mem_cd_thread.N == 0) ||
        throw(ConfigError("A slice of $W columns must be a multiple of the operator's N ($(conf.compute_op_shape.N)) and of the copies of C and D ($(conf.mem_cd_thread))"))
    return
end

# The direct kernels (Kernel.matmul_direct) load C and store D through the operator's own
# accesses to global memory: the operator must have them, and the base kernel's requirements hold.
function check_kernel(@nospecialize(conf::Config), kernel::Kernel.MatmulDirect, cap, transforms)
    Operator.has_direct_cd(conf.operator) ||
        throw(ConfigError("The direct kernels need an operator that loads C and stores D in global memory itself (Operator.has_direct_cd: MMAOp), not $(conf.operator)"))
    check_kernel(conf, Kernel.base_kernel(kernel), cap, transforms)
end

# the operator's requirements of the device (see Operator.MMAOp: mma.sync m16n8k8 and ldmatrix)
check_operator_device(@nospecialize(conf::Config), cap) =
    conf.operator <: Operator.MMAOp && cap < v"7.5" &&
        throw(ConfigError("MMAOp needs compute capability 7.5 or higher, but the device has $cap"))

function check_kernel(@nospecialize(conf::Config), ::Kernel.MatmulPipelinedAsync, cap, transforms)
    cap ≥ v"8.0" ||
        throw(ConfigError("Asynchronous copies need compute capability 8.0 or higher, but the device has $cap"))
    # An operand that can't be copied asynchronously is copied through registers instead
    # (see Kernel.copies_async), but if neither can, the kernel has nothing to overlap.
    async_a = Kernel.copies_async(conf.global_a_layout, conf.shared_a_layout, conf.mem_a_thread, transforms.global_to_shared_a)
    async_b = Kernel.copies_async(conf.global_b_layout, conf.shared_b_layout, conf.mem_b_thread, transforms.global_to_shared_b)
    async_a || async_b ||
        throw(ConfigError("Neither A nor B can be copied asynchronously (A from $(conf.global_a_layout) in tiles of $(conf.mem_a_thread), B from $(conf.global_b_layout) in tiles of $(conf.mem_b_thread), or a global-to-shared transform)"))
    # Diagonal layouts rely on the other kernels skipping K-tiles (Layout.threadblock_condition).
    conf.global_a_layout <: Layout.Diagonal &&
        throw(ConfigError("The asynchronous-copy kernel does not support Diagonal layouts"))
    return
end

function plan_matmul(@nospecialize(conf::Config), a, b, c, d;
                     transform_global_to_shared_a = Transform.Elementwise(),
                     transform_global_to_shared_b = Transform.Elementwise(),
                     transform_global_to_shared_c = Transform.Elementwise(),
                     transform_shared_to_global_d = Transform.Elementwise(),
                     transform_shared_to_regs_a = Transform.Elementwise(),
                     transform_shared_to_regs_b = Transform.Elementwise(),
                     transform_shared_to_regs_c = Transform.Elementwise(),
                     transform_regs_to_shared_d = Transform.Elementwise(),
                     epilogue = Epilogue.Default(),
                     kernel = Kernel.matmul_singlestage,
                     split_k::Integer = 1,
                     split_reduce::Symbol = SPLIT_REDUCE[],
                     maxregs::Union{Nothing,Int} = MAXREGS[])
    threads = conf.warps_per_block * 32
    # a part of the output's tiles only (CTASwizzle.Region): whole tiles, copies that start where the
    # layouts expect them to (at multiples of their size), and no split-K
    if conf.cta_swizzle <: CTASwizzle.Region
        problem = CTASwizzle.region_error(conf.cta_swizzle, conf.block_shape, conf.matmul_shape)
        problem === nothing || throw(ConfigError("CTASwizzle.Region: $problem"))
        M0, N0 = conf.cta_swizzle.parameters[2:3]
        all(==(0), (M0 % conf.mem_a_thread.M, M0 % conf.mem_cd_thread.M, N0 % conf.mem_b_thread.N, N0 % conf.mem_cd_thread.N)) ||
            throw(ConfigError("CTASwizzle.Region: row $M0 and column $N0 are not multiples of the copies ($(conf.mem_a_thread), $(conf.mem_b_thread), $(conf.mem_cd_thread))"))
        split_k == 1 || throw(ConfigError("CTASwizzle.Region: not with split-K"))
    end
    blocks = CTASwizzle.number_of_blocks(conf.cta_swizzle, conf.block_shape, conf.matmul_shape)

    # The sliced kernels copy D themselves (in slices), so only with the default epilogue
    (kernel isa Kernel.MatmulSinglestageSliced || kernel isa Kernel.MatmulSliced) && !(epilogue isa Epilogue.Default) &&
        throw(ConfigError("The sliced kernels only support the default epilogue, not $(typeof(epilogue))"))
    # The direct kernels store D themselves (from the registers), so only with the default
    # epilogue, and the parts of split-K would need a reduction in global memory
    if Kernel.is_direct(kernel)
        epilogue isa Epilogue.Default ||
            throw(ConfigError("The direct kernels only support the default epilogue, not $(typeof(epilogue))"))
        split_k == 1 ||
            throw(ConfigError("The direct kernels do not support split-K"))
    end

    # Split-K: split_k thread blocks per output tile (blockIdx().z), each computing part of
    # the K dimension, reduced by the split-K epilogue (see Epilogue.SplitK).
    if split_k != 1
        k_tiles = cld(conf.matmul_shape.K, conf.block_shape.K)
        1 ≤ split_k ≤ k_tiles ||
            throw(ConfigError("split_k must be between 1 and the number of K-tiles ($k_tiles), but is $split_k"))
        kernel isa Union{typeof(Kernel.matmul_singlestage), typeof(Kernel.matmul_pipelined),
                         typeof(Kernel.matmul_pipelined_ng), Kernel.MatmulPipelinedAsync} ||
            throw(ConfigError("Split-K is only supported by matmul_singlestage, matmul_pipelined, matmul_pipelined_ng and matmul_pipelined_async, not $kernel"))
        # every part stores its partial sum to shared memory through this transform
        is_identity_transform(transform_regs_to_shared_d) ||
            throw(ConfigError("Split-K needs the identity as transform_regs_to_shared_d"))
        Operator.supports_split_k(conf.operator) ||
            throw(ConfigError("Split-K needs to know how $(conf.operator) combines partial results: define Operator.supports_split_k, combine_parts and neutral_element for it"))
        # :launch: a second kernel combines the parts, on all SMs (Epilogue.SplitKStore)
        split_reduce in (:block, :launch) ||
            throw(ArgumentError("split_reduce must be :block or :launch, not $(repr(split_reduce))"))
        split_reduce === :launch && !(epilogue isa Epilogue.Default) &&
            throw(ConfigError("split_reduce = :launch only supports the default epilogue, not $(typeof(epilogue))"))
        SplitEpilogue = split_reduce === :launch ? Epilogue.SplitKStore : Epilogue.SplitK
        epilogue = SplitEpilogue{Int(split_k), Layout.eltype(conf.shared_d_layout)}(epilogue)
        blocks = ((blocks isa Integer ? (blocks, 1) : Tuple(blocks))..., Int(split_k))
    end

    shmem = Kernel.shmem_size(conf, kernel)
    #max_shmem = attribute(device(), CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    max_shmem = @something OVERRIDE_max_shmem[] attribute(device(), CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
    if shmem > max_shmem
        throw(ConfigError("Requested too much shared memory: The current GPU can use at most $(Base.format_bytes(max_shmem)), while this configuration required $(Base.format_bytes(shmem))"))
    end

    # Check that there are at least two stages for pipelined kernels.
    if Kernel.base_kernel(kernel) == Kernel.matmul_pipelined
        conf.block_shape.K ≥ 2 * conf.compute_op_shape.K || throw(ConfigError("Need at least two stages to use a pipelined kernel, i.e. BLOCK_K ≥ 2 * OPERATOR_K"))
    end

    cap = @something OVERRIDE_cap[] CUDA.capability(device())
    check_operator_device(conf, cap)
    check_kernel(conf, kernel, cap, (; global_to_shared_a = transform_global_to_shared_a,
                                       global_to_shared_b = transform_global_to_shared_b))

    args = [transform_global_to_shared_a, transform_global_to_shared_b,
            transform_global_to_shared_c, transform_shared_to_global_d,
            transform_shared_to_regs_a, transform_shared_to_regs_b,
            transform_shared_to_regs_c, transform_regs_to_shared_d,
            epilogue]

    # XXX: to avoid the tuning process recompiling kernels, we load them from disk.
    #      this relies on hashes being identical across processes, i.e., that the
    #      hashed values are immutable or otherwise special (like type objects)
    #@cuda launch=false kernel(conf, a, b, c, d, args...)

    # create a compiler job
    kernel_args = map(cudaconvert, (conf, a, b, c, d, args...))
    F = typeof(kernel)
    tt = Tuple{map(Core.Typeof, kernel_args)...}
    source = CUDA_INTERNALS.GPUCompiler.methodinstance(F, tt)
    config = maxregs === nothing ? kernel_compiler_config(cap; maxthreads=threads) :
                                   kernel_compiler_config(cap; maxthreads=threads, maxregs)
    job = CUDA_INTERNALS.GPUCompiler.CompilerJob(source, config)

    # compile or load from disk
    compiled = let
        # generate a unique id/path for the kernel. this must include everything the
        # generated code depends on: the kernel function itself (the config does not
        # contain it), the target device, and the GemmKernels code (module_build_id
        # changes whenever GemmKernels or one of its dependencies is recompiled), and the
        # tile loop mode (Tiling.tile_loop_mode, which is set at run time), and LLVM's options
        # of this session (JULIA_LLVM_ARGS, read when Julia starts: e.g. the pragma unroll
        # threshold, which decides whether the fragment loops are unrolled).
        loop_mode = Tiling.tile_loop_mode()
        id = hash((Base.module_build_id(GemmKernels), pkgversion(CUDA), cap, typeof(kernel),
                   conf, typeof(a), typeof(b), typeof(c), typeof(d), args...,
                   maxregs === nothing ? () : (:maxregs, maxregs),
                   (:tile_loops, loop_mode), (:prefetch, AsyncCopy.prefetch_size()),
                   (:llvm_args, get(ENV, "JULIA_LLVM_ARGS", ""))))
        tmpdir = something(KERNEL_CACHE_DIR[], get_scratch!(GemmKernels, "matmul_cache"))
        path = joinpath(tmpdir, "matmul_$(id).ptx")
        LAST_KERNEL_CACHE_PATH[] = path

        # compile the kernel (or load it, unless it lacks its launch bounds: see
        # compile_with_bounds; such kernels may be in caches written before)
        cached = isfile(path) ? deserialize(path) : nothing
        if cached !== nothing && has_bounds(cached, threads, maxregs)
            cached
        else
            compiled = compile_with_bounds(job, threads, maxregs)
            # (CUDA.jl 6: a kernel that refers to Julia values has relocations, resolved per
            # session when it is linked; such kernels are not cached)
            has_relocations(compiled) || serialize(path, compiled)
            compiled
        end
    end

    return MatmulPlan(conf, job, compiled, nothing, threads, blocks, shmem, kernel, args, nothing)
end

# Launch bounds that LLVM 20 drops (9 December 2026). The kernel's maximum number of threads
# (and, with `maxregs`, its register limit) reach ptxas as `.maxntid` (`.maxnreg`) directives,
# which the NVPTX back end of LLVM 20 takes from the module's `nvvm.annotations` through a cache
# keyed by the address of the LLVM module. Entries of modules that were freed stay in that cache,
# so a kernel module that is allocated at the address of an earlier module can see that module's
# (usually empty) entry instead of its own annotations: its PTX then has no `.maxntid`, and ptxas
# allocates registers without the bound. In a process that compiles many kernels, as the tuner's
# workers do, this hit some kernels and not others: TCCG TC21's best configuration on the RTX
# 4070 came out with 134 registers in one run (one block per SM, 6145 μs) and 128 in another
# (5059 μs), and a 1024-thread kernel needed more registers than such a block can have, so it
# could not be launched ("at most 896 threads"). (LLVM 21 reads the bounds from function
# attributes instead.)
#
# So each compiled kernel is checked for its bounds in the machine code (the EIATTR_MAX_THREADS
# and EIATTR_MAXREG_COUNT attributes), and compiled again if they are missing or wrong, after
# taking a few freed module-sized blocks of memory out of circulation (LLVM modules that are kept
# alive), so that the new module is allocated elsewhere.
const LAUNCH_BOUNDS_ATTEMPTS = 5
const PINNED_LLVM_MODULES = Ptr{Cvoid}[]
# how many kernels were compiled again for their launch bounds in this process
const LAUNCH_BOUNDS_RETRIES = Ref(0)

# The attributes of the kernel in a cubin (ELF), from its `.nv.info.<kernel>` section: the
# maximum number of threads (EIATTR_MAX_THREADS, 0x05: x, y, z) and the register limit
# (EIATTR_MAXREG_COUNT, 0x1b). `nothing` where the attribute is absent.
function cubin_bounds(image::Vector{UInt8})
    max_threads = nothing; maxreg = nothing
    length(image) > 0x40 && image[1:4] == UInt8[0x7f, 0x45, 0x4c, 0x46] || return (; max_threads, maxreg)
    u16(o) = Int(image[o + 1]) | Int(image[o + 2]) << 8
    u32(o) = u16(o) | u16(o + 2) << 16
    u64(o) = u32(o) | u32(o + 4) << 32
    shoff = u64(0x28); shentsize = u16(0x3a); shnum = u16(0x3c); shstrndx = u16(0x3e)
    section(i) = (name = u32(shoff + i * shentsize), offset = u64(shoff + i * shentsize + 0x18),
                  size = u64(shoff + i * shentsize + 0x20))
    strtab = section(shstrndx).offset
    function name(n)
        stop = findnext(==(0x00), image, strtab + n + 1)
        String(image[strtab + n + 1 : stop - 1])
    end
    for i in 0 : shnum - 1
        sec = section(i)
        startswith(name(sec.name), ".nv.info.") || continue
        o, stop = sec.offset, sec.offset + sec.size
        while o < stop
            fmt, attr = image[o + 1], image[o + 2]
            if fmt == 0x04                      # EIFMT_SVAL: a 16-bit size, then the value
                size = u16(o + 2)
                attr == 0x05 && size >= 12 && (max_threads = (u32(o + 4), u32(o + 8), u32(o + 12)))
                o += 4 + size
            elseif fmt == 0x03                  # EIFMT_HVAL: a 16-bit value
                attr == 0x1b && (maxreg = u16(o + 2))
                o += 4
            elseif fmt == 0x01 || fmt == 0x02   # EIFMT_NVAL, EIFMT_BVAL
                o += 4
            else
                break
            end
        end
    end
    return (; max_threads, maxreg)
end

has_bounds(compiled, threads, maxregs) =
    let b = cubin_bounds(compiled.image)
        b.max_threads == (threads, 1, 1) && (maxregs === nothing || b.maxreg == maxregs)
    end

# the compiler configuration for a kernel for compute capability `cap` (CUDA.jl 6 renamed
# `compiler_config`'s keyword `cap` to `arch`)
kernel_compiler_config(cap; kwargs...) =
    CUDA6 ? CUDA_INTERNALS.compiler_config(nothing; arch=cap, kwargs...) :
            CUDA_INTERNALS.compiler_config(nothing; cap, kwargs...)

has_relocations(compiled) =
    hasproperty(compiled, :relocations) && !isempty(compiled.relocations.records)

# link a compiled kernel into the current context: its function and its kernel state, as
# `cufunction` does (CUDA.jl 6: `link_kernel`, with relocations, and a kernel state with the
# kernel's exception sites)
function link_compiled(job, compiled)
    if CUDA6
        fun = CUDA_INTERNALS.link_kernel(compiled.image, compiled.entry, compiled.relocations)
        info, sites = CUDA_INTERNALS.create_exceptions!(fun.mod, compiled.exception_sites)
        state = CUDA_INTERNALS.KernelState(info, sites, UInt32(0))
    else
        fun = CUDA_INTERNALS.link(job, compiled)
        state = CUDA_INTERNALS.KernelState(CUDA_INTERNALS.create_exceptions!(fun.mod), UInt32(0))
    end
    return fun, state
end

function compile_with_bounds(job, threads, maxregs)
    compiled = CUDA_INTERNALS.compile(job)
    for attempt in 2 : LAUNCH_BOUNDS_ATTEMPTS
        has_bounds(compiled, threads, maxregs) && return compiled
        LAUNCH_BOUNDS_RETRIES[] += 1
        @info "Kernel compiled without its launch bounds ($(cubin_bounds(compiled.image))): compiling it again (attempt $attempt)"
        ctx = LLVM.API.LLVMContextCreate()
        for _ in 1:32
            push!(PINNED_LLVM_MODULES, LLVM.API.LLVMModuleCreateWithNameInContext("pinned", ctx))
        end
        compiled = CUDA_INTERNALS.compile(job)
    end
    has_bounds(compiled, threads, maxregs) ||
        @warn "Kernel compiled without its launch bounds after $LAUNCH_BOUNDS_ATTEMPTS attempts: $(cubin_bounds(compiled.image)), expected $threads threads$(maxregs === nothing ? "" : " and $maxregs registers")"
    return compiled
end

function matmul(plan::MatmulPlan, a, b, c, d)
    # only link the kernel when executing so that we can compile without a context
    if plan.linked === nothing
        fun, state = link_compiled(plan.job, plan.compiled)

        kernel_args = map(cudaconvert, (plan.conf, a, b, c, d, plan.args...))
        F = typeof(plan.kernel)
        tt = Tuple{map(Core.Typeof, kernel_args)...}

        # mimic the rest of CUDA.jl compilation flow (see `cufunction`)
        hostkernel = CUDA.HostKernel{F,tt}(plan.kernel, fun, state)

        attributes(hostkernel.fun)[CUDA_INTERNALS.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] =
            plan.shmem

        plan.threads ≤ CUDA.maxthreads(hostkernel) || throw(ConfigError("Requested too many threads for this kernel: This kernel can be launched using at most $(CUDA.maxthreads(hostkernel)) threads, while this configuration required $(plan.threads)"))
        if LOCAL_MEMORY_LIMIT[] !== nothing
            local_bytes = attributes(hostkernel.fun)[CUDA_INTERNALS.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES]
            local_bytes ≤ LOCAL_MEMORY_LIMIT[] || throw(ConfigError("The kernel needs $local_bytes bytes of local memory per thread, more than the limit of $(LOCAL_MEMORY_LIMIT[]) (GemmKernels.LOCAL_MEMORY_LIMIT): its fragments do not stay in registers"))
        end

        plan.linked = hostkernel
    end

    args = plan.args
    epilogue = last(args)
    if epilogue isa Union{Epilogue.SplitK, Epilogue.SplitKStore}
        # once: allocate the workspace (one partial tile per part and output tile, as laid out in
        # shared memory), and the counters (zero, and reset to zero by every launch) or compile the
        # kernel that combines the parts
        if plan.workspace === nothing
            conf = plan.conf
            tiles = cld(conf.matmul_shape.M, conf.block_shape.M) * cld(conf.matmul_shape.N, conf.block_shape.N)
            tile_size = prod(Layout.physical_size(conf.shared_d_layout,
                                                  (; M = conf.block_shape.M, N = conf.block_shape.N)))
            T = Layout.eltype(conf.shared_d_layout)
            workspace = CuArray{T}(undef, Epilogue.split_count(epilogue) * tiles * tile_size)
            plan.workspace = if epilogue isa Epilogue.SplitK
                (workspace, CUDA.zeros(Int32, tiles))
            else
                sms = Int(attribute(device(), CUDA_INTERNALS.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
                shares = Val(Epilogue.reduce_shares(tiles, sms))
                store = typeof(epilogue)(pointer(workspace), epilogue.inner)
                transform = args[4]   # transform_shared_to_global_d
                reduce = @cuda launch = false Epilogue.splitk_reduce(conf, store, d, transform, shares)
                (workspace, store, reduce, transform, shares, (tiles, Epilogue.reduce_shares(tiles, sms)))
            end
        end
    end
    if epilogue isa Epilogue.SplitKStore
        _, store, reduce, transform, shares, blocks = plan.workspace
        plan.linked(plan.conf, a, b, c, d, args[1:end-1]..., store; plan.threads, plan.blocks, plan.shmem)
        return reduce(plan.conf, store, d, transform, shares; plan.threads, blocks)
    elseif epilogue isa Epilogue.SplitK
        workspace, counters = plan.workspace
        args = (args[1:end-1]..., typeof(epilogue)(pointer(workspace), pointer(counters), epilogue.inner))
    end

    plan.linked(plan.conf, a, b, c, d, args...; plan.threads, plan.blocks, plan.shmem)
end

function matmul(@nospecialize(conf::Config), a, b, c, d; kwargs...)
    plan = plan_matmul(conf, a, b, c, d; kwargs...)
    matmul(plan, a, b, c, d)
end


#
# BLAS-like
#

# Select the best kernel
kernel(layout_a, layout_b) = Kernel.matmul_singlestage
kernel(::Type{Layout.UnsafeAlignedColMajor{T}}, ::Type{Layout.UnsafeAlignedColMajor{T}}) where {T} = Kernel.matmul_pipelined
kernel(::Type{Layout.UnsafeAlignedColMajor{T}}, ::Type{Layout.UnsafeAlignedRowMajor{T}}) where {T} = Kernel.matmul_pipelined
kernel(::Type{Layout.UnsafeAlignedRowMajor{T}}, ::Type{Layout.UnsafeAlignedColMajor{T}}) where {T} = Kernel.matmul_pipelined
kernel(::Type{Layout.UnsafeAlignedRowMajor{T}}, ::Type{Layout.UnsafeAlignedRowMajor{T}}) where {T} = Kernel.matmul_pipelined

const configs = Dict{}()
@inline function get_config(args...)
    val = get(configs, args, nothing)
    if val === nothing
        val = configs[args] = create_config(args...)
    end
    return val
end
@noinline function create_config(A::Type, sizeA::Dims, stridesA::Dims, transA::Bool,
                                 B::Type, sizeB::Dims, stridesB::Dims, transB::Bool,
                                 C::Type, sizeC::Dims, stridesC::Dims,
                                 alpha::Type, zeroAlpha::Bool,
                                 beta::Type, zeroBeta::Bool,
                                 wmma::Union{Bool,Nothing})
    m = sizeA[transA ? 2 : 1]
    k = sizeA[transA ? 1 : 2]
    n = sizeB[transB ? 1 : 2]
    if m != sizeC[1] || n != sizeC[2] || k != sizeB[transB ? 2 : 1]
        throw(DimensionMismatch("Dimensions do not match"))
    end

    a_layout_base = transA ? Layout.RowMajor : Layout.ColMajor
    b_layout_base = transB ? Layout.RowMajor : Layout.ColMajor
    a_aligned_layout_base = transA ? Layout.UnsafeAlignedRowMajor : Layout.UnsafeAlignedColMajor
    b_aligned_layout_base = transB ? Layout.UnsafeAlignedRowMajor : Layout.UnsafeAlignedColMajor

    # determine operator to use
    wmma_types = [
        (Float16, Float16, Float16),
        (Float16, Float16, Float32),
        # TODO: more, and device-capability dependent
    ]
    compute_type = promote_type(eltype(A), eltype(B))
    use_wmma = something(wmma, (compute_type, compute_type, eltype(C)) in wmma_types)

    # determine shared memory layouts
    ## padded to avoid bank conflicts
    if use_wmma
        # in the case of WMMA, the shared memory needs to have the correct type already,
        # as we'll use WMMA intrinsics to load from it.
        shared_a_layout = Layout.Padded{a_aligned_layout_base{compute_type}, 8}
        shared_b_layout = Layout.Padded{b_aligned_layout_base{compute_type}, 8}
    else
        shared_a_layout = Layout.Padded{a_aligned_layout_base{eltype(A)}, 8}
        shared_b_layout = Layout.Padded{b_aligned_layout_base{eltype(B)}, 8}
    end
    ## outputs are never transposed, and padding them doesn't seem worth it
    shared_c_layout = if zeroBeta
        Layout.Zero{eltype(C)}
    else
        Layout.UnsafeAlignedColMajor{eltype(C)}
    end
    shared_d_layout = Layout.UnsafeAlignedColMajor{eltype(C)}

    # determine block shape
    # XXX: heuristic should take much more into account (GEMM size, at least)
    block_shape = if use_wmma
        heuristic_block_shape(shared_a_layout, shared_b_layout, shared_c_layout, shared_d_layout)
    else
        # XXX: heuristic for FPU
        (M = 128, N = 128, K = 32)
    end

    # determine global memory layouts
    ## check if columns begin at aligned addresses, allowing use of vectorized loads & stores
    a_aligned = (stridesA[2] * sizeof(eltype(A))) % 16 == 0
    b_aligned = (stridesB[2] * sizeof(eltype(B))) % 16 == 0
    c_aligned = (stridesC[2] * sizeof(eltype(C))) % 16 == 0
    ## if alpha is zero, we don't need to load A or B
    if zeroAlpha
        global_a_layout = Layout.Zero{eltype(A)}
        global_b_layout = Layout.Zero{eltype(B)}
    else
        global_a_layout = if a_aligned && m%block_shape.M == 0 &&  k%block_shape.K == 0
            a_aligned_layout_base{eltype(A)}
        else
            a_layout_base{eltype(A)}
        end
        global_b_layout = if b_aligned && k%block_shape.K == 0 && n%block_shape.N == 0
            b_aligned_layout_base{eltype(B)}
        else
            b_layout_base{eltype(B)}
        end
    end
    ## if beta is zero, we don't need to load C
    global_c_layout = if zeroBeta
        Layout.Zero{eltype(C)}
    else
        if c_aligned && m%block_shape.M == 0 && n%block_shape.N == 0
            Layout.UnsafeAlignedColMajor{eltype(C)}
        else
            Layout.ColMajor{eltype(C)}
        end
    end
    global_d_layout = if c_aligned && m%block_shape.M == 0 && n%block_shape.N == 0
        Layout.UnsafeAlignedColMajor{eltype(C)}
    else
        Layout.ColMajor{eltype(C)}
    end

    conf = if use_wmma
        get_config(;
            gemm_shape = (M = m, N = n, K = k), block_shape,
            operator = Operator.WMMAOp{16, 16, 16, compute_type, eltype(C)},

            global_a_layout, global_b_layout, global_c_layout, global_d_layout,
            shared_a_layout, shared_b_layout, shared_c_layout, shared_d_layout,

            is_a_col_major = !transA,
            is_b_col_major = !transB
        )
    else
        get_config(;
            gemm_shape = (M = m, N = n, K = k), block_shape,
            operator = Operator.FPUOp{8, 8, 1, 4, 8, 1, compute_type, eltype(C)},

            global_a_layout, global_b_layout, global_c_layout, global_d_layout,
            shared_a_layout, shared_b_layout, shared_c_layout, shared_d_layout,

            is_a_col_major = !transA,
            is_b_col_major = !transB
        )
    end

    return conf, compute_type, kernel(global_a_layout, global_b_layout)
end

function matmatmul!(C::CuArray, transA::Char, transB::Char, A::CuArray, B::CuArray,
                    alpha::Number, beta::Number; wmma::Union{Bool,Nothing}=nothing)
    conf, compute_type, kernel = get_config(
        typeof(A), size(A), strides(A), transA=='T',
        typeof(B), size(B), strides(B), transB=='T',
        typeof(C), size(C), strides(C),
        typeof(alpha), iszero(alpha),
        typeof(beta), iszero(beta),
        wmma
    )

    alpha = convert(compute_type, alpha)
    beta = convert(eltype(C), beta)
    matmul(conf, A, B, C, C;
           transform_shared_to_regs_a = Transform.Elementwise(x -> x * alpha),
           transform_shared_to_regs_c = Transform.Elementwise(x -> x * beta),
           kernel
          )
    C
end

# convenience function
function mul!(C::CuArray,
              A::Union{CuArray, Adjoint{<:Any,<:CuArray}, Transpose{<:Any,<:CuArray}},
              B::Union{CuArray, Adjoint{<:Any,<:CuArray}, Transpose{<:Any,<:CuArray}},
              alpha=true, beta=false)
    transA = A isa Adjoint || A isa Transpose
    transB = B isa Adjoint || B isa Transpose
    matmatmul!(C, transA ? 'T' : 'N', transB ? 'T' : 'N',
               parent(A), parent(B), alpha, beta; info)
end
