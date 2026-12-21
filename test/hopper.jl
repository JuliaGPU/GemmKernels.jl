using CUDA
using GemmKernels
using LinearAlgebra

# GemmKernels.Hopper: the persistent wgmma GEMM kernel, on plain GEMMs against cuBLAS (FP32 on the
# FP16 operands, so that only the kernel's FP32 accumulation and FP16 output differ from it).
# Only on a GPU of compute capability 9.0 with CUDA.jl 6 (Hopper.available()).

@testset "Hopper" begin
    @testcase "configuration checks" begin
        @test GemmKernels.Hopper.DEFAULT_CONFIG.BM == 128 && GemmKernels.Hopper.DEFAULT_CONFIG.BN == 256
        if CUDA.functional() && !GemmKernels.Hopper.available()
            # elsewhere planning refuses, with the reason
            C = CUDA.zeros(Float16, 64, 64); A = CUDA.zeros(Float16, 64, 64)
            @test_throws ErrorException GemmKernels.Hopper.plan_matmul(C, A, A)
        end
    end

    if CUDA.functional() && GemmKernels.Hopper.available()
        # the relative error of C against cuBLAS's FP32 product of the same FP16 operands
        function hopper_error(M, N, K, transA, transB; alpha = 1, config...)
            A = CuArray(Float16.(randn(Float32, transA ? (K, M) : (M, K)) ./ 2))
            B = CuArray(Float16.(randn(Float32, transB ? (N, K) : (K, N)) ./ 2))
            C = CUDA.fill(Float16(NaN), M, N)
            Hopper.matmul!(C, A, B; alpha, transA, transB, config...)
            A32, B32 = Float32.(A), Float32.(B)
            ref = Float32(alpha) .* (transA ? transpose(A32) : A32) * (transB ? transpose(B32) : B32)
            Ch, refh = Float32.(Array(C)), Array(ref)
            all(isfinite, Ch) || return Inf32
            return maximum(abs.(Ch .- refh)) / maximum(abs.(refh))
        end

        # FP16's rounding of the output: 2^-11 of the largest value, and a little for the order
        # of the FP32 sums
        tol = 2f-3

        @testcase "GEMM $(transA ? 'T' : 'N')$(transB ? 'T' : 'N'), $M x $N x $K" for
                transA in [false, true], transB in [false, true],
                (M, N, K) in [(4096, 4096, 4096), (1000, 1528, 520), (256, 128, 64), (8, 8, 8), (2048, 4096, 8192)]
            @test hopper_error(M, N, K, transA, transB) < tol
        end

        # C's leading dimension not a multiple of 8: an element at a time (VEC8 false); M, N, K
        # not multiples of the tiles or of 64
        @testcase "GEMM TN, $M x $N x $K, C stored an element at a time" for (M, N, K) in [(1001, 777, 264), (5, 300, 8)]
            plan = Hopper.plan_matmul(CUDA.zeros(Float16, M, N), CUDA.zeros(Float16, K, M), CUDA.zeros(Float16, K, N);
                                      transA = true)
            @test !plan.config.VEC8
            @test hopper_error(M, N, K, true, false) < tol
        end

        @testcase "alpha" begin
            @test hopper_error(512, 768, 1024, false, false; alpha = 0.5) < tol
            @test hopper_error(512, 768, 1024, true, true; alpha = -3) < tol
        end

        # the other configurations of the prototype: 128 x 192 with 4 stages, 128 x 128 with 5
        # and an epilogue warpgroup of its own, 64 x 256, no setmaxnreg, the interleaved stages,
        # one group of wgmmas in flight, G = 1
        @testcase "configuration $(i)" for (i, config) in enumerate([
                (BN = 192, S = 4), (BN = 128, S = 5, EPIWG = true, RDEC = 40, REPI = 56, RINC = 208),
                (BM = 64, BN = 256, S = 4), (RDEC = 0, RINC = 0), (ILV = true,), (KEEP1 = false,), (G = 1,)])
            @test hopper_error(2000, 1032, 1000, false, false; config...) < tol
            @test hopper_error(1032, 2000, 1000, true, true; config...) < tol
        end

        # A and B as views of larger matrices (their leading dimensions those of the parents)
        @testcase "strided operands" begin
            M, N, K = 520, 264, 200
            Ap = CuArray(Float16.(randn(Float32, M + 8, K + 3) ./ 2))
            Bp = CuArray(Float16.(randn(Float32, K + 16, N) ./ 2))
            A, B = view(Ap, 1:M, 1:K), view(Bp, 1:K, 1:N)
            C = CUDA.zeros(Float16, M, N)
            Hopper.matmul!(C, A, B)
            ref = Array(Float32.(Ap)[1:M, 1:K] * Float32.(Bp)[1:K, 1:N])
            @test maximum(abs.(Float32.(Array(C)) .- ref)) / maximum(abs.(ref)) < tol
        end

        # a plan launched again gives the same result; the errors of planning
        @testcase "plans" begin
            A = CuArray(Float16.(randn(Float32, 512, 256)))
            B = CuArray(Float16.(randn(Float32, 256, 384)))
            C = CUDA.zeros(Float16, 512, 384)
            plan = Hopper.plan_matmul(C, A, B)
            plan()
            first = Array(C)
            fill!(C, 0)
            plan()
            @test Array(C) == first
            @test_throws DimensionMismatch Hopper.plan_matmul(C, B, A)
            @test_throws ArgumentError Hopper.plan_matmul(CUDA.zeros(Float16, 511, 384), CUDA.zeros(Float16, 511, 256), B)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; BN = 96)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; S = 6)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; RDEC = 0)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; NOPE = 1)
        end
    end
end
