using CUDA, GemmKernels
using GemmKernels: CTASwizzle, Kernel, Tensors

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")
using .Configs

################################################################################

# The last rows or columns of the output in a second launch, with a block shape, warps, kernel and
# tile order of their own (Tensors.set_tail!, Configs' TAIL)
@testset "second launch" begin
    if CUDA.functional()
        kernels = Any["singlestage" => Kernel.matmul_singlestage, "pipelined" => Kernel.matmul_pipelined]
        capability(device()) ≥ v"8.0" && push!(kernels, "async_3" => Kernel.matmul_pipelined_async(3))
        # TCCG TC12's (a GEMM) and TC20's pattern, the latter also with a permuted operand
        cases = [("1.2-1.3-3.2", [328, 392, 96], [1], [2], [3], "none"),
                 ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 16, 24, 16, 16, 8], [1, 2], [4, 3], [5, 6], "none"),
                 ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 16, 24, 16, 16, 8], [1, 2], [3, 4], [5, 6], "B")]
        tail_block = (; BLOCK_M = 64, BLOCK_N = 32, WARPS_M = 2, WARPS_N = 1)
        problem_of(name, extents) = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                                            accumulate_type = Float32, zero_c = true)
        parameters(perms, PERMUTE, kernel, EDGE, TAIL) =
            (; BLOCK_M = 128, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2, OP_M = 16, OP_N = 16, OP_K = 16, kernel,
               is_A_col_major = true, is_B_col_major = true, is_D_col_major = true, PERM_M = perms[1], PERM_N = perms[2], PERM_K = perms[3],
               cta_swizzle = CTASwizzle.HorizontallyTiled{2}, EDGE, PERMUTE, TAIL)

        @testcase "$name, PERMUTE = $PERMUTE, $kname, $EDGE, from $(dim)-tile $main" for (name, extents, M, N, K, PERMUTE) in cases,
                (kname, kernel) in kernels, EDGE in ("partial", "partialk"), (dim, main) in ((:M, 1), (:M, 2), (:N, 1), (:N, 3))
            problem = problem_of(name, extents)
            data = allocate_data(problem)
            initialize_data(problem, data...)
            reference = Array(calculate_reference(problem, data...))
            TAIL = (; dim, main, tail_kernel = Kernel.matmul_singlestage, tail_swizzle = CTASwizzle.VerticallyTiled{1}, tail = tail_block)
            args = prepare(problem, data...; parameters((M, N, K), PERMUTE, kernel, EDGE, TAIL)...)
            @test args.plan.tail !== nothing
            fill!(data[4], NaN16)       # (what neither launch writes stays NaN)
            initialize_data(problem, data...; parameters((M, N, K), PERMUTE, kernel, EDGE, TAIL)...)
            result = Array(execute(problem, data...; args...))
            @test all(isapprox.(result, reference; rtol = sqrt(eps(Float16))))
            foreach(CUDA.unsafe_free!, data)
        end

        @testcase "refused" begin
            problem = problem_of("1.2-1.3-3.2", [328, 392, 96])
            data = allocate_data(problem)
            TAIL(main) = (; dim = :M, main, tail_kernel = Kernel.matmul_singlestage, tail_swizzle = CTASwizzle.VerticallyTiled{1}, tail = tail_block)
            make(EDGE, main) = prepare(problem, data...; parameters(([1], [2], [3]), "none", Kernel.matmul_singlestage, EDGE, TAIL(main))...)
            @test_throws GemmKernels.ConfigError make("pad", 1)         # padded tensors
            @test_throws GemmKernels.ConfigError make("partial", 3)     # nothing left for the second launch
        end
    else
        @info "Skipping the second launch's tests: no functional GPU"
    end
end
