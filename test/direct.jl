using CUDA
using GemmKernels
using LinearAlgebra

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")

# Kernel.matmul_direct(kernel): the kernel with C loaded from global memory straight into the
# accumulator fragments and D stored from them straight to global memory (no shared memory
# for C and D, none of their barriers), for operators whose fragment layout is known
# (Operator.has_direct_cd: MMAOp). The same results as the kernel through shared memory.

@testset "Direct C and D (registers <-> global memory)" begin
    @testcase "construction and checks" begin
        @test Kernel.matmul_direct(Kernel.matmul_singlestage) isa Kernel.MatmulDirect{typeof(Kernel.matmul_singlestage)}
        @test Kernel.matmul_direct(Kernel.matmul_pipelined_async(3)) isa Kernel.MatmulDirect{Kernel.MatmulPipelinedAsync{3, false}}
        @test Kernel.base_kernel(Kernel.matmul_direct(Kernel.matmul_pipelined_ng)) === Kernel.matmul_pipelined_ng
        @test Kernel.is_direct(Kernel.matmul_direct(Kernel.matmul_pipelined))
        @test !Kernel.is_direct(Kernel.matmul_pipelined)
        @test_throws ArgumentError Kernel.matmul_direct(Kernel.matmul_singlestage_sliced(2))
        @test_throws ArgumentError Kernel.matmul_direct(Kernel.matmul_sliced(Kernel.matmul_pipelined, 2))
        @test Operator.has_direct_cd(Operator.MMAOp{16, 8, 16, Float16, Float32})
        @test !Operator.has_direct_cd(Operator.WMMAOp{16, 16, 16, Float16, Float32})

        # the accumulator layout of mma.sync m16n8: lane 4g + t holds (g, 2t), (g, 2t + 1),
        # (g + 8, 2t), (g + 8, 2t + 1)
        @test GemmKernels.MMA.accumulator_offsets(GemmKernels.MMA.Config{16, 8, 16, Float32}) == ((0, 0), (0, 1), (8, 0), (8, 1))

        conf(operator) = GemmKernels.get_config(
            gemm_shape = (M = 256, N = 256, K = 256), block_shape = (M = 128, N = 64, K = 32),
            warps_per_block = 4, compute_warp = (M = 64, N = 32, K = 16),
            global_a_layout = Layout.UnsafeAlignedColMajor{Float16}, global_b_layout = Layout.UnsafeAlignedColMajor{Float16},
            global_c_layout = Layout.UnsafeAlignedColMajor{Float32}, global_d_layout = Layout.UnsafeAlignedColMajor{Float32},
            shared_a_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
            shared_b_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
            shared_c_layout = Layout.UnsafeAlignedColMajor{Float32}, shared_d_layout = Layout.UnsafeAlignedColMajor{Float32},
            operator = operator, is_a_col_major = true, is_b_col_major = true)
        transforms = (; global_to_shared_a = Transform.Elementwise(), global_to_shared_b = Transform.Elementwise())
        direct = Kernel.matmul_direct(Kernel.matmul_singlestage)
        @test_throws GemmKernels.ConfigError GemmKernels.check_kernel(conf(Operator.WMMAOp{16, 16, 16, Float16, Float32}), direct, v"8.9", transforms)
        @test GemmKernels.check_kernel(conf(Operator.MMAOp{16, 8, 16, Float16, Float32}), direct, v"8.9", transforms) === nothing
        # the base kernel's requirements: the async kernels need sm_80
        @test_throws GemmKernels.ConfigError GemmKernels.check_kernel(conf(Operator.MMAOp{16, 8, 16, Float16, Float32}),
                                                                      Kernel.matmul_direct(Kernel.matmul_pipelined_async(3)), v"7.5", transforms)
        # shared memory for A and B only (padded by 8 elements)
        c = conf(Operator.MMAOp{16, 8, 16, Float16, Float32})
        @test Kernel.shmem_size(c, direct) == (128 + 8) * 32 * 2 + (32 + 8) * 64 * 2
        @test Kernel.shmem_size(c, Kernel.matmul_direct(Kernel.matmul_pipelined_async(3))) == 3 * ((128 + 8) * 32 * 2 + (32 + 8) * 64 * 2)
    end

    if CUDA.functional() && capability(device()) >= v"7.5"
        # A GEMM with a non-zero C, α and β, and element-wise transforms of C (between global
        # and shared memory, which the direct kernels apply per element, or between shared
        # memory and the registers, per fragment) and of D, through the low-level API
        function run_gemm(; kernel, transpose_a, transpose_b, zero_c = false, c_transform = :sh2rf,
                            BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 4,
                            M = 512, N = 384, K = 256)
            problem = WMMAMatrixMultiplication(; M, N, K, AB_type = Float16, CD_type = Float32,
                                                 transpose_a, transpose_b, zero_c)
            a, b, c, d = allocate_data(problem)
            initialize_data(problem, a, b, c, d)
            reference = Array(calculate_reference(problem, a, b, c, d))
            (; config) = prepare(problem; BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M = 16, OP_N = 8, OP_K = 16,
                                          zero_c, kernel, OPERATOR = "mma")
            alpha, beta = problem.alpha, problem.beta
            scale_c = Transform.Elementwise(x -> x * beta)
            plan = GemmKernels.plan_matmul(config, a, b, c, d;
                                           transform_shared_to_regs_a = Transform.Elementwise(x -> x * alpha),
                                           transform_global_to_shared_c = c_transform == :gl2sh ? scale_c : Transform.Elementwise(),
                                           transform_shared_to_regs_c = c_transform == :sh2rf ? scale_c : Transform.Elementwise(),
                                           transform_shared_to_global_d = Transform.Elementwise(x -> 2 * x + 1),
                                           kernel)
            fill!(d, 0)
            GemmKernels.matmul(plan, a, b, c, d)
            result = Array(d)
            foreach(CUDA.unsafe_free!, (a, b, c, d))
            return result, 2 .* reference .+ 1
        end

        base_kernels = Any[Kernel.matmul_singlestage, Kernel.matmul_pipelined, Kernel.matmul_pipelined_ng]
        capability(device()) >= v"8.0" &&
            push!(base_kernels, Kernel.matmul_pipelined_async(3), Kernel.matmul_pipelined_async(2; double_buffer = true))

        @testcase "GEMM, direct $base, transposed $ta $tb, $(zero_c ? "C = 0" : "C, transformed $c_transform")" for base in base_kernels,
                (ta, tb) in [(false, false), (true, true)], (zero_c, c_transform) in [(false, :sh2rf), (false, :gl2sh), (true, :sh2rf)]
            result, expected = run_gemm(; kernel = Kernel.matmul_direct(base), transpose_a = ta, transpose_b = tb, zero_c, c_transform)
            @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
            shared, _ = run_gemm(; kernel = base, transpose_a = ta, transpose_b = tb, zero_c, c_transform)
            @test isapprox(result, shared; rtol = sqrt(eps(Float16)))
        end

        @testcase "GEMM, direct, warp tiles of 64 x 64 and 32 x 16" begin
            for (BLOCK_M, BLOCK_N, WARPS_M, WARPS_N) in [(128, 128, 2, 2), (64, 64, 2, 4)]
                result, expected = run_gemm(; kernel = Kernel.matmul_direct(Kernel.matmul_singlestage),
                                              transpose_a = false, transpose_b = true, BLOCK_M, BLOCK_N, WARPS_M, WARPS_N)
                @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
            end
        end

        # tensor contractions through the tuner's configurations: GETT layouts, D column- and
        # row-major, the three edges (partial edge tiles: the masked, predicated stores),
        # default and lean indexing, β = 0 (Layout.Zero) and β ≠ 0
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
            ok = verify(problem, reference, result)
            foreach(CUDA.unsafe_free!, data)
            ok
        end
        contraction_kernels = Any[Kernel.matmul_direct(Kernel.matmul_singlestage), Kernel.matmul_direct(Kernel.matmul_pipelined_ng)]
        capability(device()) >= v"8.0" && push!(contraction_kernels, Kernel.matmul_direct(Kernel.matmul_pipelined_async(3)))
        @testcase "contraction $name, $kernel, D col-major $d_col, $edge, $indexing, zero C $zero_c" for (name, extents, PERM_M, PERM_N, PERM_K, a_col, b_col) in
                    [("1.2-1.3-3.2", [200, 136, 128], [1], [2], [3], true, true),
                     ("1.2.3.4-5.1-5.2.3.4", [72, 24, 24, 24, 72], [1], [2, 3, 4], [5], false, true),
                     ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [4, 3], [6, 5], true, false)],
                kernel in contraction_kernels, d_col in [true, false], edge in ["pad", "partial", "partialk"],
                indexing in ["default", "lean32"], zero_c in [true, false]
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 8, OP_K = 16, OPERATOR = "mma", kernel,
                        is_A_col_major = a_col, is_B_col_major = b_col, is_D_col_major = d_col,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity, EDGE = edge, INDEXING = indexing)
            @test run_contraction(problem, params)
        end

        @testcase "contraction, direct: rejected with WMMA and with split-K" begin
            problem = WMMATensorContraction(; name = "1.2-3.1.4-4.3.2", extents = [64, 48, 64, 32],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            base = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                      kernel = Kernel.matmul_direct(Kernel.matmul_singlestage),
                      is_A_col_major = true, is_B_col_major = true, is_D_col_major = true,
                      PERM_M = [1], PERM_N = [2], PERM_K = [3, 4], cta_swizzle = CTASwizzle.Identity)
            @test_throws GemmKernels.ConfigError run_contraction(problem, (; base..., OP_M = 16, OP_N = 16, OP_K = 16, OPERATOR = "wmma"))
            @test_throws GemmKernels.ConfigError run_contraction(problem, (; base..., OP_M = 16, OP_N = 8, OP_K = 16, OPERATOR = "mma", SPLIT_K = 4))
        end
    end
end
