using CUDA
using GemmKernels
using GemmKernels: MMA
using LinearAlgebra

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")

# Operator.MMAOp: the tensor cores through mma.sync (the MMA module), with fragments loaded by
# ldmatrix. The same results as WMMAOp, for every layout of A, B, C and D in shared memory.

@testset "MMA (mma.sync)" begin
    @testcase "fragments and the operator" begin
        frag = MMA.Fragment{MMA.Accumulator, Float32, 4}((1f0, 2f0, 3f0, 4f0))
        doubled = 2 .* frag
        @test doubled isa MMA.Fragment{MMA.Accumulator, Float32, 4}
        @test doubled.x == (2f0, 4f0, 6f0, 8f0)
        @test (x -> x + 1).(frag).x == (2f0, 3f0, 4f0, 5f0)
        op = Operator.MMAOp{16, 8, 16, Float16, Float32}
        @test Operator.shape(op) == (M = 16, N = 8, K = 16)
        @test Operator.fragtype_a(op, Layout.Padded{Layout.UnsafeAlignedRowMajor{Float16}, 8}) == MMA.Fragment{MMA.MatrixA, MMA.Half2, 4}
        @test Operator.fragtype_b(op, Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8}) == MMA.Fragment{MMA.MatrixB, MMA.Half2, 2}
        # A and B hold pairs of halves (one register each); broadcasting applies to every half
        h2(x, y) = (VecElement(Float16(x)), VecElement(Float16(y)))
        afrag = MMA.Fragment{MMA.MatrixA, MMA.Half2, 4}((h2(1, 2), h2(3, 4), h2(5, 6), h2(7, 8)))
        scaled = (x -> x * Float16(2)).(afrag)
        @test scaled isa MMA.Fragment{MMA.MatrixA, MMA.Half2, 4}
        @test [v.value for p in scaled.x for v in p] == Float16[2, 4, 6, 8, 10, 12, 14, 16]
        @test [v.value for p in (Float16(1) .+ afrag).x for v in p] == Float16[2, 3, 4, 5, 6, 7, 8, 9]
        @test Operator.fragtype_accum(op, Layout.Zero{Float32}) == MMA.Fragment{MMA.Accumulator, Float32, 4}
        @test Configs.operator_type("mma", 16, 8, 16, Float16, Float32) == op
        # 16 x 8 x 8: A 2 pairs, B 1
        op8 = Operator.MMAOp{16, 8, 8, Float16, Float32}
        @test Configs.operator_type("mma", 16, 8, 8, Float16, Float32) == op8
        @test Operator.fragtype_a(op8, Layout.UnsafeAlignedColMajor{Float16}) == MMA.Fragment{MMA.MatrixA, MMA.Half2, 2}
        @test Operator.fragtype_b(op8, Layout.UnsafeAlignedRowMajor{Float16}) == MMA.Fragment{MMA.MatrixB, MMA.Half2, 1}
        @test GemmKernels.check_operator_config(op8)
        # the padding of C and D in shared memory that the operators want (none for WMMA)
        @test Operator.shared_cd_padding(op, true) == 0
        @test Operator.shared_cd_padding(op, false) == 8
        @test Operator.shared_cd_padding(Operator.WMMAOp{16, 16, 16, Float16, Float32}, false) == 0
        @test_throws GemmKernels.ConfigError Configs.operator_type("mma", 16, 16, 16, Float16, Float32)
        @test_throws ArgumentError Configs.operator_type("tensor", 16, 8, 16, Float16, Float32)
        @test_throws GemmKernels.ConfigError GemmKernels.check_operator_config(Operator.MMAOp{16, 8, 16, Float16, Float16})
    end

    if CUDA.functional() && capability(device()) >= v"7.5"
        # A GEMM with a non-zero C (loaded into fragments), α and β, through the low-level API
        # (2 x 4 warps of 64 x 32: 16 accumulator fragments of 16 x 8; with 64 x 64, 32, the
        # sliced pipelined kernels exceed the fragment limit, as they do with WMMA)
        function run_gemm(; OPERATOR, kernel, transpose_a, transpose_b, BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 32,
                            WARPS_M = 2, WARPS_N = 4, M = 512, N = 384, K = 256, OP_K_MMA = 16)
            problem = WMMAMatrixMultiplication(; M, N, K, AB_type = Float16, CD_type = Float32,
                                                 transpose_a, transpose_b, zero_c = false)
            a, b, c, d = allocate_data(problem)
            initialize_data(problem, a, b, c, d)
            reference = Array(calculate_reference(problem, a, b, c, d))
            OP_M, OP_N, OP_K = OPERATOR == "mma" ? (16, 8, OP_K_MMA) : (16, 16, 16)
            (; config) = prepare(problem; BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M, OP_N, OP_K,
                                          zero_c = false, kernel, OPERATOR)
            alpha, beta = problem.alpha, problem.beta
            plan = GemmKernels.plan_matmul(config, a, b, c, d;
                                           transform_shared_to_regs_a = Transform.Elementwise(x -> x * alpha),
                                           transform_shared_to_regs_c = Transform.Elementwise(x -> x * beta),
                                           kernel)
            fill!(d, 0)
            GemmKernels.matmul(plan, a, b, c, d)
            result = Array(d)
            foreach(CUDA.unsafe_free!, (a, b, c, d))
            return result, reference
        end

        kernels = Any[Kernel.matmul_singlestage, Kernel.matmul_pipelined, Kernel.matmul_pipelined_ng,
                      Kernel.matmul_singlestage_sliced(2), Kernel.matmul_sliced(Kernel.matmul_pipelined, 2)]
        if capability(device()) >= v"8.0"
            push!(kernels, Kernel.matmul_pipelined_async(3), Kernel.matmul_pipelined_async(2; double_buffer = true),
                  Kernel.matmul_sliced(Kernel.matmul_pipelined_async(3), 2))
        end
        # 16 x 8 x 16 and 16 x 8 x 8
        @testcase "GEMM, 16 x 8 x $op_k, $kernel, transposed $ta $tb" for op_k in (16, 8), kernel in kernels,
                                                                          (ta, tb) in [(false, false), (true, false), (false, true), (true, true)]
            result, expected = run_gemm(; OPERATOR = "mma", OP_K_MMA = op_k, kernel, transpose_a = ta, transpose_b = tb)
            @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
            wmma, _ = run_gemm(; OPERATOR = "wmma", kernel, transpose_a = ta, transpose_b = tb)
            @test isapprox(result, wmma; rtol = sqrt(eps(Float16)))
        end

        @testcase "GEMM, warp tiles of 64 x 64 and 32 x 16" begin
            for (BLOCK_M, BLOCK_N, WARPS_M, WARPS_N) in [(128, 128, 2, 2), (64, 64, 2, 4)]
                result, expected = run_gemm(; OPERATOR = "mma", kernel = Kernel.matmul_singlestage,
                                              transpose_a = false, transpose_b = true, BLOCK_M, BLOCK_N, WARPS_M, WARPS_N)
                @test isapprox(result, expected; rtol = sqrt(eps(Float16)))
            end
        end

        # tensor contractions through the tuner's configurations: D column- and row-major, the
        # three edges, split-K and a pre-permuted operand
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
        contraction_kernels = Any[Kernel.matmul_singlestage, Kernel.matmul_singlestage_sliced(2)]
        capability(device()) >= v"8.0" && push!(contraction_kernels, Kernel.matmul_pipelined_async(3))
        @testcase "contraction $name, 16 x 8 x $op_k, $kernel, D col-major $d_col, $edge" for (name, extents, PERM_M, PERM_N, PERM_K, a_col, b_col) in
                    [("1.2-1.3-3.2", [200, 136, 128], [1], [2], [3], true, true),
                     ("1.2.3.4-5.1-5.2.3.4", [72, 24, 24, 24, 72], [1], [2, 3, 4], [5], false, true),
                     ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [4, 3], [6, 5], true, false)],
                kernel in contraction_kernels, d_col in [true, false], edge in ["pad", "partial", "partialk"], op_k in (16, 8)
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 8, OP_K = op_k, OPERATOR = "mma", kernel,
                        is_A_col_major = a_col, is_B_col_major = b_col, is_D_col_major = d_col,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity, EDGE = edge)
            @test run_contraction(problem, params)
        end

        # the async kernels with the options of TC14's fastest configurations: mma.sync, swizzled
        # shared tiles (B's fragments in pairs), partial edge tiles in M and N (their copies read
        # nothing), B pre-permuted, split-K with α on A's fragments or on the accumulators; 3 and
        # 4 stages (K-tiles in whole groups of stages and a rest), double-buffered or not
        if capability(device()) >= v"8.0"
            @testcase "async kernel, swizzled shared tiles, partial edges, split-K $split, α on the $alpha, $kernel" for
                    kernel in Any[Kernel.matmul_pipelined_async(3), Kernel.matmul_pipelined_async(4),
                                  Kernel.matmul_pipelined_async(3; double_buffer = true),
                                  Kernel.matmul_pipelined_async(4; double_buffer = true)],
                    split in [1, 3], alpha in ["fragments", "accumulators"]
                # M = 72 and N = 40: partial edge tiles; K = 40 x 24 = 960: 15 K-tiles of 64,
                # 5 per part with split-K 3
                problem = WMMATensorContraction(; name = "1.2-3.1.4-4.3.2", extents = [72, 40, 40, 24],
                                                  data_type = Float16, compute_type = Float16,
                                                  accumulate_type = Float32, zero_c = true)
                params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 64, WARPS_M = 2, WARPS_N = 2,
                            OP_M = 16, OP_N = 8, OP_K = 16, OPERATOR = "mma", kernel,
                            is_A_col_major = false, is_B_col_major = true, is_D_col_major = true,
                            PERM_M = [1], PERM_N = [2], PERM_K = [3, 4], cta_swizzle = CTASwizzle.Identity,
                            EDGE = "partial", PERMUTE = "B", INDEXING = "lean32", SPLIT_K = split, ALPHA = alpha)
                GemmKernels.Tensors.SHARED_PADDING[] = :swizzle_all
                try
                    @test run_contraction(problem, params)
                finally
                    GemmKernels.Tensors.SHARED_PADDING[] = :default
                end
            end
        end

        @testcase "contraction with split-K and a pre-permuted operand" begin
            problem = WMMATensorContraction(; name = "1.2-3.1.4-4.3.2", extents = [64, 48, 64, 32],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            for (split, permute) in [(1, "none"), (4, "none"), (1, "B"), (4, "AB")], op_k in (16, 8)
                params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                            OP_M = 16, OP_N = 8, OP_K = op_k, OPERATOR = "mma", kernel = Kernel.matmul_singlestage,
                            is_A_col_major = true, is_B_col_major = true, is_D_col_major = true,
                            PERM_M = [1], PERM_N = [2], PERM_K = [3, 4], cta_swizzle = CTASwizzle.Identity,
                            SPLIT_K = split, PERMUTE = permute)
                @test run_contraction(problem, params)
            end
        end
    end
end
