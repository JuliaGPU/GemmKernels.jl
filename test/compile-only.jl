# Checks that need no NVIDIA GPU or CUDA driver:
#
#  1. host-side logic: CTA swizzle coverage, async-copy layout support;
#  2. GPU code generation for every kernel (including Kernel.matmul_pipelined_async) on a
#     plain GEMM and on a tensor contraction: type inference + LLVM + PTX generation, which
#     catches most errors in kernel code (InvalidIRError: dynamic dispatch, type
#     instabilities, undefined functions, ...). It needs neither a driver nor the CUDA
#     toolkit, and it does not run anything;
#  3. optionally (PTXAS=/path/to/ptxas, from a CUDA toolkit), assembling that PTX into
#     machine code for the target GPU, which reports per kernel the registers, shared
#     memory and register spills that ptxas needs. Still no GPU or driver needed, so this
#     also checks targets you don't have, e.g. CAP=8.0 (A100) or CAP=8.6 (RTX 30x0, A10).
#
# Usage, from the repository root:
#
#     julia --project test/compile-only.jl
#
# Environment variables: CAP=8.9 (target compute capability), QUICK=1 (fewer cases),
# PTXAS=path to ptxas (assemble the generated PTX for sm_CAP).

using CUDA, GemmKernels
using GemmKernels: Layout, Operator, Kernel, CTASwizzle, Transform, Epilogue, Tensors
const GPUCompiler = GemmKernels.CUDA_INTERNALS.GPUCompiler

const CAP = VersionNumber(get(ENV, "CAP", "8.9"))
const QUICK = get(ENV, "QUICK", "0") == "1"
const PTXAS = get(ENV, "PTXAS", "")
# opt-in shared memory per block, by compute capability
const MAX_SHMEM = CAP == v"8.0" ? 166912 : CAP == v"8.7" ? 166912 : CAP >= v"9.0" ? 232448 :
                  CAP >= v"8.6" ? 101376 : CAP == v"7.5" ? 65536 : 98304

GemmKernels.OVERRIDE_cap[] = CAP
GemmKernels.OVERRIDE_max_shmem[] = MAX_SHMEM

failures = String[]
warnings = String[]
function check(f, label)
    try
        result = f()
        println("  ok      $label", result === nothing ? "" : "  ($result)")
    catch err
        msg = sprint(showerror, err)
        # Offline, GPUCompiler's exception runtime is not linked, so code that can throw
        # (e.g. a division by a run-time value) shows up as calls to unknown gpu_*
        # functions. That compiles on a real system, but is worth knowing about.
        reasons = [m.captures[1] for m in eachmatch(r"Reason: (.*)", msg)]
        if isa(err, GPUCompiler.InvalidIRError) && !HAVE_CUDA_RUNTIME && !isempty(reasons) &&
           all(r -> occursin("(call to gpu_", r), reasons)
            # the caller of the throwing function (frame [2]), e.g. cta_swizzle rather than div
            where_ = unique([m.captures[1] * " (" * m.captures[2] * ")"
                             for m in eachmatch(r"\n\s*\[2\] ([^\n]*)\n\s*@ ([^\n]+)", msg)])
            println("  ok*     $label  (contains an exception path, at: $(join(where_, "; ")))")
            push!(warnings, label)
            return
        end
        println("  FAILED  $label\n", join(map(l -> "          " * l, first(split(msg, '\n'), 30)), "\n"))
        push!(failures, label)
    end
end

################################################################################
println("== Host-side checks")

check("CTA swizzles: one block per tile") do
    block_shape = (M = 16, N = 32, K = 8)
    for swizzle in [CTASwizzle.Identity, CTASwizzle.HorizontallyTiled{4}, CTASwizzle.HorizontallyTiled{16},
                    CTASwizzle.VerticallyTiled{4}, CTASwizzle.VerticallyTiled{16}],
        rows in 1:23, cols in 1:23
        matmul_shape = (M = rows * block_shape.M, N = cols * block_shape.N, K = 64)
        count = zeros(Int, rows, cols)
        BX, BY = CTASwizzle.number_of_blocks(swizzle, block_shape, matmul_shape)
        for by in 1:BY, bx in 1:BX
            i, j = CTASwizzle.cta_swizzle(swizzle, (x = bx, y = by), block_shape, matmul_shape)
            count[i ÷ block_shape.M + 1, j ÷ block_shape.N + 1] += 1
        end
        all(==(1), count) || error("$swizzle on $rows x $cols tiles is not a bijection")
    end
end

check("async-copy layout support") do
    F16 = Layout.UnsafeAlignedColMajor{Float16}
    P16 = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8}
    Layout.can_copy_async(F16, P16, (M = 8, K = 1)) || error("16-byte copy rejected")
    Layout.can_copy_async(F16, P16, (M = 1, K = 1)) && error("2-byte copy accepted")
    Layout.can_copy_async(Layout.UnsafeAlignedColMajor{Float32}, P16, (M = 4, K = 1)) && error("type conversion accepted")
    nothing
end

################################################################################
# GPU code generation, mirroring plan_matmul up to (but excluding) ptxas.

devarray(T, dims...) = CuDeviceArray{T, length(dims), CUDA.AS.Global}(
    reinterpret(Core.LLVMPtr{T, CUDA.AS.Global}, C_NULL), Tuple(dims))

# CUDA.compiler_config asks the CUDA runtime library which PTX ISA versions the toolkit
# supports, which fails without a CUDA installation (e.g. on macOS: "libcudart not
# defined"). In that case, build the same configuration ourselves, choosing the PTX ISA
# from what LLVM supports (PTX 7.8 is needed for sm_89; cp.async needs PTX 7.0).
const HAVE_CUDA_RUNTIME = try
    CUDA.runtime_version()
    true
catch
    false
end

function offline_compiler_config(; maxthreads)
    HAVE_CUDA_RUNTIME && return GemmKernels.kernel_compiler_config(CAP; maxthreads)

    CI = GemmKernels.CUDA_INTERNALS
    llvm_support = CI.llvm_compat()
    ptx = v"7.8" in llvm_support.ptx ? v"7.8" : maximum(llvm_support.ptx)
    if GemmKernels.CUDA6
        # (CUDA.jl 6: the targets are SMVersions, and the parameters name the one for ptxas)
        llvm_cap = maximum(filter(<=(CAP), map(CI.base_version, collect(llvm_support.sm))))
        target = GPUCompiler.PTXCompilerTarget(; cap = llvm_cap, ptx, maxthreads)
        params = CI.CUDACompilerParams(; sm = CI.SMVersion(CAP), ptx)
    else
        llvm_cap = maximum(filter(<=(CAP), llvm_support.cap))
        target = GPUCompiler.PTXCompilerTarget(; cap = llvm_cap, ptx, maxthreads)
        params = CI.CUDACompilerParams(; cap = CAP, ptx)
    end
    return GPUCompiler.CompilerConfig(target, params; kernel = true, name = nothing, always_inline = false)
end

function codegen(conf, a, b, c, d; kernel,
                 transforms = ntuple(_ -> Transform.Elementwise(), 8), epilogue = Epilogue.Default())
    # the same host-side checks as plan_matmul
    GemmKernels.check_kernel(conf, kernel, CAP, (; global_to_shared_a = transforms[1],
                                                   global_to_shared_b = transforms[2]))
    shmem = Kernel.shmem_size(conf, kernel)
    shmem ≤ MAX_SHMEM || throw(GemmKernels.ConfigError("needs $shmem bytes of shared memory"))

    kernel_args = map(cudaconvert, (conf, a, b, c, d, transforms..., epilogue))
    source = GPUCompiler.methodinstance(typeof(kernel), Tuple{map(Core.Typeof, kernel_args)...})
    config = offline_compiler_config(maxthreads = conf.warps_per_block * 32)
    job = GPUCompiler.CompilerJob(source, config)
    # Without a CUDA installation, libdevice (NVIDIA's math library, linked when kernels
    # call e.g. __nv_* functions) is unavailable; skip linking it. Type inference and IR
    # validation happen before that, and the calls stay external declarations in the PTX.
    asm = GPUCompiler.JuliaContext() do ctx
        # (GPUCompiler 2, for CUDA.jl 6, links libraries as the back-end decides)
        first(GemmKernels.CUDA6 ? GPUCompiler.compile(:asm, job) :
                                  GPUCompiler.compile(:asm, job; libraries = HAVE_CUDA_RUNTIME))
    end
    # sanity checks on the generated PTX
    if kernel isa Kernel.MatmulPipelinedAsync
        occursin("cp.async", asm) || error("no cp.async instructions in the generated PTX")
    end
    summary = "$(count(==('\n'), asm)) lines of PTX, $(shmem) bytes of dynamic shared memory"
    isempty(PTXAS) && return summary
    return summary * ", " * assemble(asm)
end

# Assemble PTX into machine code with ptxas, as relocatable code (-c: the exception
# variables are resolved when CUDA.jl links the kernel), and report what ptxas -v prints.
function assemble(asm)
    mktempdir() do dir
        ptx = joinpath(dir, "kernel.ptx")
        write(ptx, asm)
        out = IOBuffer()
        cmd = `$PTXAS -c -v -arch=sm_$(CAP.major)$(CAP.minor) -o $(joinpath(dir, "kernel.o")) $ptx`
        ok = success(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
        log = String(take!(out))
        ok || error("ptxas failed:\n" * log)
        # with -c, ptxas also reports on non-kernel functions; use the kernel's section
        i = findfirst("Compiling entry function", log)
        i === nothing || (log = log[first(i):end])
        regs = match(r"Used (\d+) registers", log)
        spills = match(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
        smem = match(r"(\d+) bytes smem", log)
        "sm_$(CAP.major)$(CAP.minor): $(regs === nothing ? "?" : regs[1]) registers" *
            (spills === nothing ? "" : ", spills $(spills[1])/$(spills[2]) bytes stored/loaded") *
            (smem === nothing ? "" : ", $(smem[1]) bytes static shared memory")
    end
end

# the asynchronous kernels need compute capability 8.0 or higher
supported(kname) = CAP >= v"8.0" || !startswith(kname, "async")

const KERNELS = filter(k -> supported(k[1]), [
    "singlestage" => Kernel.matmul_singlestage,
    "pipelined" => Kernel.matmul_pipelined,
    "pipelined_ng" => Kernel.matmul_pipelined_ng,
    "async_2" => Kernel.matmul_pipelined_async(2),
    "async_3" => Kernel.matmul_pipelined_async(3),
    "async_4" => Kernel.matmul_pipelined_async(4),
])

println("== GPU code generation for sm_$(CAP.major)$(CAP.minor) (no driver needed",
        HAVE_CUDA_RUNTIME ? ")" : "; no CUDA runtime found: building the compiler configuration manually, not linking libdevice)")
isempty(PTXAS) || println("   assembling with $PTXAS (", last(split(readchomp(`$PTXAS --version`), '\n')), ")")

# Plain FP16 GEMM, all transpose combinations.
for transpose_a in [false, true], transpose_b in [false, true],
        swizzle in (QUICK ? [CTASwizzle.Identity] : [CTASwizzle.Identity, CTASwizzle.HorizontallyTiled{4}]),
        (kname, kernel) in KERNELS
    (transpose_a || transpose_b) && swizzle != CTASwizzle.Identity && continue
    M, N, K = 512, 256, 256
    layout_a = transpose_a ? Layout.UnsafeAlignedRowMajor{Float16} : Layout.UnsafeAlignedColMajor{Float16}
    layout_b = transpose_b ? Layout.UnsafeAlignedRowMajor{Float16} : Layout.UnsafeAlignedColMajor{Float16}
    label = "GEMM $(transpose_a ? 'T' : 'N')$(transpose_b ? 'T' : 'N'), $kname, $(nameof(swizzle))"
    check(label) do
        conf = GemmKernels.get_config(
            gemm_shape = (; M, N, K),
            block_shape = (M = 128, N = 64, K = 32),
            warps_per_block = 4,
            compute_warp = (M = 64, N = 32, K = 16),
            global_a_layout = layout_a, global_b_layout = layout_b,
            global_c_layout = Layout.UnsafeAlignedColMajor{Float32},
            global_d_layout = Layout.UnsafeAlignedColMajor{Float32},
            shared_a_layout = Layout.Padded{layout_a, 8}, shared_b_layout = Layout.Padded{layout_b, 8},
            shared_c_layout = Layout.UnsafeAlignedColMajor{Float32},
            shared_d_layout = Layout.UnsafeAlignedColMajor{Float32},
            operator = Operator.WMMAOp{16, 16, 16, Float16, Float32},
            is_a_col_major = !transpose_a, is_b_col_major = !transpose_b,
            cta_swizzle = swizzle)
        a = devarray(Float16, (transpose_a ? (K, M) : (M, K))...)
        b = devarray(Float16, (transpose_b ? (N, K) : (K, N))...)
        c = devarray(Float32, M, N)
        d = devarray(Float32, M, N)
        codegen(conf, a, b, c, d; kernel)
    end
end

# Tensor contraction abc-bda-dc (TC1, with padded extents), via the GETT plan, for a
# non-strided (PERM_M = [2, 1]) and a strided (PERM_M = [1, 2]) layout of A. With the
# strided one, the async kernels copy A through registers and B with cp.async.
let modes = ([1, 2, 3], [2, 4, 1], [4, 3]), extents = [320, 312, 32, 320]
    packed(ext) = cumprod([1; ext[1:end-1]])
    desc_for(mode, T) = Tensors.TensorDescriptor(length(mode), extents[mode], packed(extents[mode]), T, identity)
    descD = desc_for(modes[1], Float16)
    desc = Tensors.ContractionDescriptor(desc_for(modes[2], Float16), modes[2],
                                         desc_for(modes[3], Float16), modes[3],
                                         descD, modes[1], descD, modes[1], Float16, Float32)
    for perm_m in [[2, 1], [1, 2]], (kname, kernel) in KERNELS
        QUICK && kname in ("pipelined", "async_2", "async_4") && continue
        label = "TC abc-bda-dc, PERM_M = $perm_m, $kname"
        check(label) do
            Tensors.OVERRIDE_do_override = true
            Tensors.OVERRIDE_is_A_col_major = true
            Tensors.OVERRIDE_is_B_col_major = true
            Tensors.OVERRIDE_is_D_col_major = true
            Tensors.OVERRIDE_perm_M = perm_m
            Tensors.OVERRIDE_perm_N = [3]
            Tensors.OVERRIDE_perm_K = [4]
            Tensors.OVERRIDE_cta_swizzle = CTASwizzle.HorizontallyTiled{4}
            plan = try
                Tensors.setUpGETTKernel(desc, Operator.WMMAOp{32, 8, 16, Float16, Float32},
                                        (M = 128, N = 16, K = 32), 2, (M = 64, N = 16, K = 16), 2, 0)
            finally
                Tensors.OVERRIDE_do_override = false
            end
            a = devarray(Float16, extents[modes[2]]...)
            b = devarray(Float16, extents[modes[3]]...)
            d = devarray(Float16, extents[modes[1]]...)
            codegen(plan.gemmConf, a, b, d, d; kernel)
        end
    end
end

# The sliced kernels (C and D through shared memory in slices), with both schemes of copies of
# C and D (over the slice only, or over the whole block tile) and D column- and row-major
let modes = ([1, 2, 3], [2, 4, 1], [4, 3]), extents = [128, 64, 256, 64]
    packed(ext) = cumprod([1; ext[1:end-1]])
    desc_for(mode, T) = Tensors.TensorDescriptor(length(mode), extents[mode], packed(extents[mode]), T, identity)
    descD = desc_for(modes[1], Float16)
    desc = Tensors.ContractionDescriptor(desc_for(modes[2], Float16), modes[2],
                                         desc_for(modes[3], Float16), modes[3],
                                         descD, modes[1], descD, modes[1], Float16, Float32)
    sliced = [("singlestage_sliced_4", c -> Kernel.matmul_singlestage_sliced(4; copies = c)),
              ("pipelined_sliced_2", c -> Kernel.matmul_sliced(Kernel.matmul_pipelined, 2; copies = c)),
              ("async_3_sliced_4", c -> Kernel.matmul_sliced(Kernel.matmul_pipelined_async(3), 4; copies = c))]
    filter!(s -> supported(s[1]), sliced)
    for (kname, make) in sliced, copies in (:block, :slice, :interleaved), d_col in (true, false)
        QUICK && kname == "pipelined_sliced_2" && continue
        check("TC abc-bda-dc, $kname, copies over the $copies, D col-major $d_col") do
            Tensors.OVERRIDE_do_override = true
            Tensors.OVERRIDE_is_A_col_major = true
            Tensors.OVERRIDE_is_B_col_major = true
            Tensors.OVERRIDE_is_D_col_major = d_col
            Tensors.OVERRIDE_perm_M = [2, 1]
            Tensors.OVERRIDE_perm_N = [3]
            Tensors.OVERRIDE_perm_K = [4]
            Tensors.OVERRIDE_cta_swizzle = CTASwizzle.HorizontallyTiled{1}
            plan = try
                Tensors.setUpGETTKernel(desc, Operator.WMMAOp{16, 16, 16, Float16, Float32},
                                        (M = 128, N = 128, K = 32), 8, (M = 64, N = 32, K = 32), 1, 0)
            finally
                Tensors.OVERRIDE_do_override = false
            end
            a = devarray(Float16, extents[modes[2]]...)
            b = devarray(Float16, extents[modes[3]]...)
            d = devarray(Float16, extents[modes[1]]...)
            codegen(plan.gemmConf, a, b, d, d; kernel = make(copies))
        end
    end
end

# The direct kernels (Kernel.matmul_direct: C and D straight between the registers and global
# memory, MMAOp only): every base kernel the GPU supports, on a plain GEMM (D column- and
# row-major, aligned; and ColMajor, whose accesses are bounds-checked per element) and on a
# tensor contraction (GETT layouts, D column-
# and row-major, with padding, partial edge tiles and partial K tiles), each with C (β ≠ 0)
# and without (β = 0: Layout.Zero).
let mma = Operator.MMAOp{16, 8, 16, Float16, Float32}
    direct_kernels = [(kname, Kernel.matmul_direct(kernel)) for (kname, kernel) in KERNELS
                      if CAP >= v"8.0" || !startswith(kname, "async")]
    QUICK && filter!(k -> k[1] in ("singlestage", "pipelined_ng", "async_3"), direct_kernels)

    check("direct kernels: rejected with WMMA, a non-default epilogue or split-K") do
        conf = GemmKernels.get_config(
            gemm_shape = (M = 256, N = 256, K = 256), block_shape = (M = 128, N = 64, K = 32),
            warps_per_block = 4, compute_warp = (M = 64, N = 32, K = 16),
            global_a_layout = Layout.UnsafeAlignedColMajor{Float16}, global_b_layout = Layout.UnsafeAlignedColMajor{Float16},
            global_c_layout = Layout.UnsafeAlignedColMajor{Float32}, global_d_layout = Layout.UnsafeAlignedColMajor{Float32},
            shared_a_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
            shared_b_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
            shared_c_layout = Layout.UnsafeAlignedColMajor{Float32}, shared_d_layout = Layout.UnsafeAlignedColMajor{Float32},
            operator = Operator.WMMAOp{16, 16, 16, Float16, Float32}, is_a_col_major = true, is_b_col_major = true)
        kernel = Kernel.matmul_direct(Kernel.matmul_singlestage)
        try
            GemmKernels.check_kernel(conf, kernel, CAP, (; global_to_shared_a = Transform.Elementwise(),
                                                           global_to_shared_b = Transform.Elementwise()))
            error("WMMA accepted")
        catch err
            err isa GemmKernels.ConfigError || rethrow()
        end
        a, b, c = devarray(Float16, 256, 256), devarray(Float16, 256, 256), devarray(Float32, 256, 256)
        for kw in ((; epilogue = Epilogue.Bias(c)), (; split_k = 2))
            try
                GemmKernels.plan_matmul(conf, a, b, c, c; kernel, kw...)
                error("$kw accepted")
            catch err
                err isa GemmKernels.ConfigError || rethrow()
            end
        end
        try
            Kernel.matmul_direct(Kernel.matmul_singlestage_sliced(2))
            error("a sliced kernel accepted")
        catch err
            err isa ArgumentError || rethrow()
        end
        Kernel.shmem_size(conf, kernel) == (128 + 8) * 32 * 2 + (32 + 8) * 64 * 2 || error("shared memory not only A and B")
        nothing
    end

    for (kname, kernel) in direct_kernels, d_layout in (:col, :row, :unaligned), beta in (1, 0)
        QUICK && d_layout == :unaligned && kname != "singlestage" && continue
        check("GEMM NN, direct $kname, D $d_layout, $(beta == 0 ? "Zero C" : "C")") do
            M, N, K = 512, 256, 256
            LD = d_layout == :col ? Layout.UnsafeAlignedColMajor{Float32} :
                 d_layout == :row ? Layout.UnsafeAlignedRowMajor{Float32} : Layout.ColMajor{Float32}
            conf = GemmKernels.get_config(
                gemm_shape = (; M, N, K),
                block_shape = (M = 128, N = 64, K = 32),
                warps_per_block = 4,
                compute_warp = (M = 64, N = 32, K = 16),
                global_a_layout = Layout.UnsafeAlignedColMajor{Float16}, global_b_layout = Layout.UnsafeAlignedColMajor{Float16},
                global_c_layout = beta == 0 ? Layout.Zero{Float32} : LD,
                global_d_layout = LD,
                shared_a_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
                shared_b_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
                shared_c_layout = beta == 0 ? Layout.Zero{Float32} : Layout.UnsafeAlignedColMajor{Float32},
                shared_d_layout = Layout.UnsafeAlignedColMajor{Float32},
                operator = mma, is_a_col_major = true, is_b_col_major = true, is_cd_col_major = d_layout != :row)
            a = devarray(Float16, M, K)
            b = devarray(Float16, K, N)
            c = d_layout == :row ? devarray(Float32, N, M) : devarray(Float32, M, N)
            codegen(conf, a, b, c, c; kernel)
        end
    end

    # (with padding, N and K multiples of the block; else c = 200 and with partial K tiles d = 72)
    modes = ([1, 2, 3], [2, 4, 1], [4, 3])
    packed(ext) = cumprod([1; ext[1:end-1]])
    for (kname, kernel) in direct_kernels, d_col in (true, false), edge in (:pad, :partial, :partialk), beta in (1, 0)
        QUICK && (edge == :partial || beta == 0 && !d_col) && continue
        extents = [72, 64, edge == :pad ? 192 : 200, edge == :partialk ? 72 : 64]
        desc_for(mode, T) = Tensors.TensorDescriptor(length(mode), extents[mode], packed(extents[mode]), T, identity)
        descD = desc_for(modes[1], Float16)
        desc = Tensors.ContractionDescriptor(desc_for(modes[2], Float16), modes[2],
                                             desc_for(modes[3], Float16), modes[3],
                                             descD, modes[1], descD, modes[1], Float16, Float32)
        check("TC abc-bda-dc $(extents), direct $kname, D col-major $d_col, edge $edge, $(beta == 0 ? "Zero C" : "C")") do
            Tensors.OVERRIDE_do_override = true
            Tensors.OVERRIDE_is_A_col_major = true
            Tensors.OVERRIDE_is_B_col_major = true
            Tensors.OVERRIDE_is_D_col_major = d_col
            Tensors.OVERRIDE_perm_M = [2, 1]
            Tensors.OVERRIDE_perm_N = [3]
            Tensors.OVERRIDE_perm_K = [4]
            Tensors.OVERRIDE_cta_swizzle = CTASwizzle.HorizontallyTiled{1}
            plan = try
                Tensors.setUpGETTKernel(desc, mma, (M = 128, N = 64, K = 32), 4, (M = 64, N = 32, K = 32), 1, beta;
                                        edge)
            finally
                Tensors.OVERRIDE_do_override = false
            end
            a = devarray(Float16, extents[modes[2]]...)
            b = devarray(Float16, extents[modes[3]]...)
            d = devarray(Float16, extents[modes[1]]...)
            codegen(plan.gemmConf, a, b, d, d; kernel)
        end
    end
end

println()
isempty(warnings) || println("$(length(warnings)) kernel(s) contain exception paths (ok*); these compile, but cost a branch.")
if isempty(failures)
    println("All checks passed.")
else
    println("$(length(failures)) check(s) failed:\n  ", join(failures, "\n  "))
    exit(1)
end
