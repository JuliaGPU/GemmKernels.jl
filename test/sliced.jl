using CUDA
using GemmKernels
using LinearAlgebra

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")

# Kernel.matmul_singlestage_sliced(slices): matmul_singlestage with C and D passed through
# shared memory in `slices` slices along N, so that larger tiles fit.

# A WMMA GEMM with a non-zero C, α and β, and an element-wise transform of D, through the
# low-level API: the sliced kernel must give the same result as the plain one.
function run_sliced_gemm(; kernel, BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32, WARPS_M = 4, WARPS_N = 2,
                           OP_N = 16, transpose_a = false, transpose_b = false, M = 512, N = 384, K = 256)
    problem = WMMAMatrixMultiplication(; M, N, K, AB_type = Float16, CD_type = Float32,
                                         transpose_a, transpose_b, zero_c = false)
    a, b, c, d = allocate_data(problem)
    initialize_data(problem, a, b, c, d)
    reference = Array(calculate_reference(problem, a, b, c, d))
    OP_M = 256 ÷ OP_N
    (; config) = prepare(problem; BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N,
                                  OP_M, OP_N, OP_K = 16, zero_c = false, kernel)
    alpha, beta = problem.alpha, problem.beta
    plan = GemmKernels.plan_matmul(config, a, b, c, d;
                                   transform_shared_to_regs_a = Transform.Elementwise(x -> x * alpha),
                                   transform_shared_to_regs_c = Transform.Elementwise(x -> x * beta),
                                   transform_shared_to_global_d = Transform.Elementwise(x -> 2 * x + 1),
                                   kernel)
    fill!(d, 0)
    GemmKernels.matmul(plan, a, b, c, d)
    return Array(d), 2 .* reference .+ 1
end

@testset "Sliced kernels" begin
    @testcase "construction" begin
        @test Kernel.matmul_singlestage_sliced(4) isa Kernel.MatmulSinglestageSliced{4}
        @test_throws ArgumentError Kernel.matmul_singlestage_sliced(3)
        @test_throws ArgumentError Kernel.matmul_singlestage_sliced(0)
    end

    if CUDA.functional()
        # every fragment must lie in one slice: BN / slices a multiple of OP_N
        cases = [(slices, BM, BN, WM, WN, OP_N, ta, tb)
                 for slices in [1, 2, 4], (BM, BN, WM, WN) in [(128, 128, 4, 2), (64, 128, 2, 2), (128, 64, 2, 2)],
                     OP_N in [16, 32], (ta, tb) in [(false, false), (true, true)]
                 if (BN ÷ slices) % OP_N == 0 && BN ÷ WN >= OP_N]
        @testcase "GEMM, $slices slices, $(BM)x$(BN) block, OP_N = $OP_N, transposed $ta $tb" for (slices, BM, BN, WM, WN, OP_N, ta, tb) in cases
            result, expected = run_sliced_gemm(; kernel = Kernel.matmul_singlestage_sliced(slices),
                                                 BLOCK_M = BM, BLOCK_N = BN, WARPS_M = WM, WARPS_N = WN, OP_N,
                                                 transpose_a = ta, transpose_b = tb)
            @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
        end

        @testcase "GEMM: the same result as matmul_singlestage" begin
            sliced, _ = run_sliced_gemm(; kernel = Kernel.matmul_singlestage_sliced(4))
            plain, _ = run_sliced_gemm(; kernel = Kernel.matmul_singlestage)
            @test sliced == plain
        end

        @testcase "a 256 x 128 tile, which only fits sliced" begin
            result, expected = run_sliced_gemm(; kernel = Kernel.matmul_singlestage_sliced(4), BLOCK_M = 256,
                                                 BLOCK_N = 128, WARPS_M = 4, WARPS_N = 2, M = 768, N = 512)
            @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
        end

        @testcase "Rejections" begin
            problem = WMMAMatrixMultiplication(; M = 512, N = 256, K = 160, AB_type = Float16, CD_type = Float32,
                                                 transpose_a = false, transpose_b = false, zero_c = false)
            a, b, c, d = allocate_data(problem)
            (; config) = prepare(problem; BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                                          OP_M = 16, OP_N = 16, OP_K = 16, zero_c = false,
                                          kernel = Kernel.matmul_singlestage)
            # a slice of 64 / 8 = 8 columns is narrower than a fragment (16)
            @test_throws GemmKernels.ConfigError GemmKernels.plan_matmul(config, a, b, c, d;
                                                                         kernel = Kernel.matmul_singlestage_sliced(8))
            # no split-K, and only the default epilogue
            @test_throws GemmKernels.ConfigError GemmKernels.plan_matmul(config, a, b, c, d; split_k = 2,
                                                                         kernel = Kernel.matmul_singlestage_sliced(2))
            @test_throws GemmKernels.ConfigError GemmKernels.plan_matmul(config, a, b, c, d;
                                                                         kernel = Kernel.matmul_singlestage_sliced(2),
                                                                         epilogue = Epilogue.Bias(CU_NULL))
            @test GemmKernels.plan_matmul(config, a, b, c, d; kernel = Kernel.matmul_singlestage_sliced(2)) isa GemmKernels.MatmulPlan
        end

        # tensor contractions through the tuner's configurations: D column- and row-major,
        # padding and partial edge tiles
        run_contraction(problem, params) = begin
            data = allocate_data(problem)
            initialize_data(problem, data...)
            reference = Array(calculate_reference(problem, data...))
            args = try
                prepare(problem, data...; params...)
            finally
                GemmKernels.Tensors.OVERRIDE_do_override = false
            end
            initialize_data(problem, data...; params...)
            result = Array(execute(problem, data...; args...))
            verify(problem, reference, result)
        end
        @testcase "contraction $name, $slices slices, D col-major $d_col, $edge" for (name, extents, PERM_M, PERM_N, PERM_K, a_col, b_col) in
                    [("1.2-1.3-3.2", [200, 136, 128], [1], [2], [3], true, true),
                     ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [4, 3], [6, 5], true, false)],
                slices in [2, 4], d_col in [true, false], edge in ["pad", "partial"]
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32, WARPS_M = 4, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel = Kernel.matmul_singlestage_sliced(slices),
                        is_A_col_major = a_col, is_B_col_major = b_col, is_D_col_major = d_col,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity, EDGE = edge)
            @test run_contraction(problem, params)
        end

        # The other kernels, sliced (Kernel.matmul_sliced): the same results as unsliced
        sliced_bases = Any[Kernel.matmul_pipelined, Kernel.matmul_pipelined_ng]
        if capability(device()) >= v"8.0"
            push!(sliced_bases, Kernel.matmul_pipelined_async(3), Kernel.matmul_pipelined_async(2; double_buffer = true))
        end
        @testcase "GEMM: $base sliced in $slices, the same result as unsliced" for base in sliced_bases, slices in [2, 4]
            sliced, expected = run_sliced_gemm(; kernel = Kernel.matmul_sliced(base, slices))
            plain, _ = run_sliced_gemm(; kernel = base)
            @test sliced == plain
            @test isapprox(sliced, expected; rtol = sqrt(eps(Float16)))
        end

        @testcase "a 256 x 128 tile with $base, sliced in 4" for base in sliced_bases
            result, expected = run_sliced_gemm(; kernel = Kernel.matmul_sliced(base, 4), BLOCK_M = 256,
                                                 BLOCK_N = 128, WARPS_M = 4, WARPS_N = 2, M = 768, N = 512)
            @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
        end

        @testcase "matmul_sliced: construction and rejections" begin
            @test Kernel.matmul_sliced(Kernel.matmul_singlestage, 4) isa Kernel.MatmulSinglestageSliced{4}
            @test Kernel.matmul_sliced(Kernel.matmul_pipelined, 2) isa Kernel.MatmulSliced
            @test Kernel.base_kernel(Kernel.matmul_sliced(Kernel.matmul_pipelined_ng, 2)) === Kernel.matmul_pipelined_ng
            @test_throws ArgumentError Kernel.matmul_sliced(Kernel.matmul_pipelined, 3)
            problem = WMMAMatrixMultiplication(; M = 512, N = 256, K = 160, AB_type = Float16, CD_type = Float32,
                                                 transpose_a = false, transpose_b = false, zero_c = false)
            a, b, c, d = allocate_data(problem)
            (; config) = prepare(problem; BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                                          OP_M = 16, OP_N = 16, OP_K = 16, zero_c = false,
                                          kernel = Kernel.matmul_pipelined)
            kernel = Kernel.matmul_sliced(Kernel.matmul_pipelined, 2)
            @test_throws GemmKernels.ConfigError GemmKernels.plan_matmul(config, a, b, c, d;
                                                                         kernel = Kernel.matmul_sliced(Kernel.matmul_pipelined, 8))
            @test_throws GemmKernels.ConfigError GemmKernels.plan_matmul(config, a, b, c, d; kernel,
                                                                         epilogue = Epilogue.Bias(CU_NULL))
            @test GemmKernels.plan_matmul(config, a, b, c, d; kernel) isa GemmKernels.MatmulPlan
        end

        # contractions with the sliced kernels and both paddings of the shared tiles of A and B
        # (Tensors.SHARED_PADDING: :auto leaves columns of 32 or 64 bytes unpadded)
        contraction_kernels = Any[(Kernel.matmul_singlestage_sliced(2), 16), (Kernel.matmul_sliced(Kernel.matmul_pipelined, 2), 32),
                                  (Kernel.matmul_sliced(Kernel.matmul_pipelined_ng, 4), 32)]
        capability(device()) >= v"8.0" &&
            push!(contraction_kernels, (Kernel.matmul_sliced(Kernel.matmul_pipelined_async(3), 4), 32))
        @testcase "contraction $name, $kernel, BLOCK_K $bk, $padding padding, $edge" for (name, extents, PERM_M, PERM_N, PERM_K, a_col, b_col) in
                    [("1.2-1.3-3.2", [200, 136, 128], [1], [2], [3], true, true),
                     ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [4, 3], [6, 5], true, false)],
                (kernel, bk) in contraction_kernels, padding in [:default, :auto], edge in ["pad", "partial"]
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = bk, WARPS_M = 4, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                        is_A_col_major = a_col, is_B_col_major = b_col, is_D_col_major = true,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity, EDGE = edge)
            GemmKernels.Tensors.SHARED_PADDING[] = padding
            try
                @test run_contraction(problem, params)
            finally
                GemmKernels.Tensors.SHARED_PADDING[] = :default
            end
        end

        # the padding as setUpGETTKernel's and ContractionPlan's sharedPadding (SHARED_PADDING[] is its default)
        @testcase "shared padding as a parameter" begin
            T = GemmKernels.Tensors
            @test T.shared_padding((M = 64, N = 64, K = 16), :K, Float16, :auto) == 0
            @test T.shared_padding((M = 64, N = 64, K = 16), :K, Float16, :default) == 8
            @test T.shared_padding((M = 64, N = 64, K = 16), :K, Float16) == 8
            @test T.shared_padding(nothing, :K, Float16, :auto) == 8
            @test_throws ArgumentError T.shared_padding(nothing, :K, Float16, :none)
        end
    end
end
