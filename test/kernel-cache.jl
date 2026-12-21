using CUDA
using GemmKernels

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")

################################################################################

code(compiled) = (compiled.image, compiled.entry)

@testset "Kernel cache" begin
    # plan_matmul caches compiled kernels on disk. The three kernels for the same
    # configuration generate different code, so each must get its own cache entry;
    # if the key ignores the kernel, all three load whichever was compiled first.
    @testcase "one entry per kernel" begin
        problem = WMMAMatrixMultiplication(; M = 256, N = 256, K = 256, AB_type = Float16, CD_type = Float32,
                                             transpose_a = false, transpose_b = false, zero_c = true)
        a, b, c, d = allocate_data(problem)
        kernels = [Kernel.matmul_singlestage, Kernel.matmul_pipelined, Kernel.matmul_pipelined_ng]
        compiled = map(kernels) do kernel
            (; config) = prepare(problem; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 64, WARPS_M = 2, WARPS_N = 2,
                                          OP_M = 16, OP_N = 16, OP_K = 16, zero_c = true, kernel)
            # (the kernel's code and name: with CUDA.jl 6 the compiled kernel also holds its
            # relocations, which `==` compares by identity)
            code(GemmKernels.plan_matmul(config, a, b, c, d; kernel).compiled)
        end
        @test allunique(compiled)

        # planning the same kernel again reuses its entry
        (; config) = prepare(problem; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 64, WARPS_M = 2, WARPS_N = 2,
                                      OP_M = 16, OP_N = 16, OP_K = 16, zero_c = true, kernel = kernels[1])
        @test code(GemmKernels.plan_matmul(config, a, b, c, d; kernel = kernels[1]).compiled) == compiled[1]
    end

    # Every kernel carries its launch bounds (its maximum number of threads, and the register
    # limit if one was asked for) into the machine code; LLVM 20 sometimes dropped them (see
    # compile_with_bounds). A cached kernel without the right bounds is compiled again.
    @testcase "launch bounds" begin
        problem = WMMAMatrixMultiplication(; M = 256, N = 256, K = 256, AB_type = Float16, CD_type = Float32,
                                             transpose_a = false, transpose_b = false, zero_c = true)
        a, b, c, d = allocate_data(problem)
        conf(wm, wn) = prepare(problem; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 64, WARPS_M = wm, WARPS_N = wn,
                               OP_M = 16, OP_N = 16, OP_K = 16, zero_c = true,
                               kernel = Kernel.matmul_singlestage).config
        small = GemmKernels.plan_matmul(conf(2, 2), a, b, c, d)
        @test GemmKernels.cubin_bounds(small.compiled.image).max_threads == (128, 1, 1)
        limited = GemmKernels.plan_matmul(conf(2, 2), a, b, c, d; maxregs = 96)
        @test GemmKernels.cubin_bounds(limited.compiled.image) == (max_threads = (128, 1, 1), maxreg = 96)
        @test CUDA.registers(GemmKernels.plan_matmul(conf(2, 2), a, b, c, d; maxregs = 96) |>
                             p -> (GemmKernels.matmul(p, a, b, c, d); p.linked)) <= 96

        # a cached kernel with the wrong bounds (here: another configuration's) is replaced
        big = GemmKernels.plan_matmul(conf(4, 2), a, b, c, d)
        @test GemmKernels.cubin_bounds(big.compiled.image).max_threads == (256, 1, 1)
        GemmKernels.plan_matmul(conf(2, 2), a, b, c, d)
        path = GemmKernels.LAST_KERNEL_CACHE_PATH[]
        GemmKernels.serialize(path, big.compiled)
        again = GemmKernels.plan_matmul(conf(2, 2), a, b, c, d)
        @test GemmKernels.cubin_bounds(again.compiled.image).max_threads == (128, 1, 1)
        @test GemmKernels.cubin_bounds(GemmKernels.deserialize(path).image).max_threads == (128, 1, 1)
    end

    # A kernel that needs more local memory per thread than LOCAL_MEMORY_LIMIT is refused with a
    # ConfigError when it is linked, before it runs; none (nothing) is the default.
    @testcase "local memory limit" begin
        problem = WMMAMatrixMultiplication(; M = 256, N = 256, K = 256, AB_type = Float16, CD_type = Float32,
                                             transpose_a = false, transpose_b = false, zero_c = true)
        a, b, c, d = allocate_data(problem)
        (; config) = prepare(problem; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 64, WARPS_M = 2, WARPS_N = 2,
                                      OP_M = 16, OP_N = 16, OP_K = 16, zero_c = true,
                                      kernel = Kernel.matmul_singlestage)
        plan_and_run() = GemmKernels.matmul(GemmKernels.plan_matmul(config, a, b, c, d), a, b, c, d)
        old = GemmKernels.LOCAL_MEMORY_LIMIT[]
        try
            # (no kernel needs less than 0 bytes)
            GemmKernels.LOCAL_MEMORY_LIMIT[] = -1
            @test_throws GemmKernels.ConfigError plan_and_run()
            # the tuner's limit: this kernel keeps its fragments in registers
            GemmKernels.LOCAL_MEMORY_LIMIT[] = 2048
            @test (plan_and_run(); synchronize(); true)
        finally
            GemmKernels.LOCAL_MEMORY_LIMIT[] = old
        end
    end
end
