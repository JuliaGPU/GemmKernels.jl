using CUDA
using GemmKernels
using GemmKernels.Tensors
using LinearAlgebra

# GemmKernels.Hopper: the persistent wgmma GEMM kernel, on plain GEMMs against cuBLAS (FP32 on the
# FP16 operands, so that only the kernel's FP32 accumulation and FP16 output differ from it), and
# on contractions by ALGO_TTGT.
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

        # split-K: the parts' FP32 partial sums in a workspace, summed by a second kernel (the
        # shapes of TCCG TC13 and TC19, smaller; parts that do not divide the K-tiles, and more
        # parts than K-tiles)
        @testcase "split-K $(splitk), $M x $N x $K" for (M, N, K, splitk) in [(320, 320, 8192, 4), (520, 72, 5184, 3),
                                                                             (104, 304, 1000, 5), (256, 256, 128, 4)]
            @test hopper_error(M, N, K, false, false; SPLITK = splitk) < tol
            @test hopper_error(M, N, K, true, true; alpha = 2, SPLITK = splitk) < tol
            plan = Hopper.plan_matmul(CUDA.zeros(Float16, M, N), CUDA.zeros(Float16, M, K), CUDA.zeros(Float16, K, N); SPLITK = splitk)
            @test plan.config.SPLITK == cld(cld(K, 64), cld(cld(K, 64), splitk))   # (no empty parts)
        end

        # the last rows or columns in a second launch (plan_gemm's `tail`): both dimensions, every
        # layout of the operands, other tiles, split-K in either part
        @testcase "tail $tail, $M x $N x $K" for (M, N, K, main, tail) in [
                (1032, 1000, 520, (;), (dim = :rows, main = 6, BN = 128, S = 4)),
                (1032, 1000, 520, (;), (dim = :cols, main = 3, BM = 64, BN = 128, S = 5, RINC = 240)),
                (520, 1000, 2000, (SPLITK = 2,), (dim = :rows, main = 5, BM = 192, BN = 128, S = 4, RINC = 152, SPLITK = 3)),
                (1001, 777, 264, (;), (dim = :rows, main = 1, SPLITK = 2))]
            for (transA, transB) in ((false, false), (false, true), (true, false), (true, true))
                (transA ? K : M) % 8 == 0 && (transB ? N : K) % 8 == 0 || continue     # (TMA's rows)
                @test hopper_error(M, N, K, transA, transB; main..., tail) < tol
                @test hopper_error(M, N, K, transA, transB; alpha = 2, main..., tail) < tol
            end
        end
        @testcase "tail errors" begin
            C = CUDA.zeros(Float16, 512, 384); A = CUDA.zeros(Float16, 512, 256); B = CUDA.zeros(Float16, 256, 384)
            for tail in ((dim = :rows, main = 0), (dim = :rows, main = 3), (dim = :other, main = 1), (dim = :cols, main = 1, NOPE = 1))
                @test_throws ArgumentError Hopper.plan_matmul(C, A, B; tail)
            end
            @test Hopper.plan_matmul(C, A, B; tail = (dim = :rows, main = 2, BN = 128)).config.tail.BN == 128
        end

        # tiles whose width is no multiple of 64, 256 rows, and a K that ends within a K-tile, for every
        # layout of the operands; with C's contiguous runs along the kernel's rows too (DROWS)
        @testcase "tile $(c.BM) x $(c.BN), DROWS $(DROWS), $M x $N x $K" for DROWS in (false, true), (M, N, K, c) in [
                (296, 1024, 312, (BM = 128, BN = 152, S = 4)), (72, 4096, 72, (BM = 192, BN = 72, S = 4, RINC = 144)),
                (312, 2000, 296, (BM = 64, BN = 160, S = 5, RINC = 240)), (1000, 760, 40, (BM = 256, BN = 72, S = 3, RINC = 104)),
                (520, 1032, 1000, (BM = 128, BN = 216, S = 3, KEEP1 = false)), (520, 1032, 16, (BM = 128, BN = 40, S = 6, ILV = true)),
                (300, 1032, 4096, (BM = 64, BN = 160, S = 5, RINC = 240, SPLITK = 5))]
            for (transA, transB) in ((false, false), (false, true), (true, false), (true, true))
                (transA ? K : M) % 8 == 0 && (transB ? N : K) % 8 == 0 || continue     # (TMA's rows)
                @test hopper_error(M, N, K, transA, transB; c..., DROWS) < tol
                @test hopper_error(N, M, K, transB, transA; alpha = 2, c..., DROWS) < tol skip = !((transB ? K : N) % 8 == 0 && (transA ? M : K) % 8 == 0)
            end
        end

        # several blocks of 64 rows per consumer (WM), consumers side by side along the columns (CN), tiles of
        # more than 256 rows or columns, and D's offsets in shared memory (SOFF) or not
        @testcase "tile $(c.BM) x $(c.BN), WM $(c.WM), CN $(c.CN), DROWS $(DROWS), SOFF $(SOFF), $M x $N x $K" for DROWS in (false, true), SOFF in (true, false),
                (M, N, K, c) in [
                (1032, 1000, 520, (BM = 128, BN = 256, WM = 2, CN = 2, S = 3)), (1032, 1000, 520, (BM = 192, BN = 192, WM = 3, CN = 2, S = 2)),
                (1160, 1000, 264, (BM = 128, BN = 288, WM = 2, CN = 2, S = 2)), (72, 4096, 72, (BM = 384, BN = 72, WM = 3, CN = 1, S = 2)),
                (72, 4096, 72, (BM = 512, BN = 40, WM = 4, CN = 1, S = 2)), (1000, 760, 200, (BM = 256, BN = 72, WM = 2, CN = 1, S = 3)),
                (4096, 72, 72, (BM = 64, BN = 512, WM = 1, CN = 2, S = 2)), (1032, 1000, 2000, (BM = 256, BN = 160, WM = 2, CN = 1, S = 2, SPLITK = 3)),
                (1001, 777, 264, (BM = 320, BN = 112, WM = 5, CN = 2, S = 2))]
            c = merge(c, (; DROWS, SOFF, RDEC = 72, RINC = 208))
            for (transA, transB) in ((false, false), (false, true), (true, false), (true, true))
                (transA ? K : M) % 8 == 0 && (transB ? N : K) % 8 == 0 || continue     # (TMA's rows)
                @test hopper_error(M, N, K, transA, transB; c...) < tol
                @test hopper_error(M, N, K, transA, transB; alpha = 2, c...) < tol
            end
        end
        @testcase "tile errors" begin
            C = CUDA.zeros(Float16, 512, 384); A = CUDA.zeros(Float16, 512, 256); B = CUDA.zeros(Float16, 256, 384)
            for c in ((BM = 128, WM = 3), (BM = 576, BN = 40), (BN = 264,), (BN = 256, CN = 3), (BN = 32, CN = 2), (BM = 512, WM = 1, BN = 40))
                @test_throws ArgumentError Hopper.plan_matmul(C, A, B; c...)
            end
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
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; BN = 100)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; S = 6)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; RDEC = 0)
            # more registers than the block's 640 threads can be launched with (it would hang)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; BM = 192, BN = 128, EPIWG = true, RINC = 128)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; NOPE = 1)
            @test_throws ArgumentError Hopper.plan_matmul(C, A, B; SPLITK = 0)
        end

        # ALGO_TTGT: contractions through the Hopper GEMM (permute_tensor! on the operands, D written
        # through offset tables), against a reference by Float32 GEMM on the permuted operands
        function ttgt_reference(a, modeA, b, modeB, modeD, ext; alpha = 1)
            Mm = [m for m in modeD if m in modeA]; Nm = [m for m in modeD if m in modeB]
            Km = [m for m in modeA if m in modeB]
            E(ms) = prod((ext[m] for m in ms); init = 1)
            am = reshape(permutedims(Float32.(Array(a)), [findfirst(==(m), modeA) for m in [Mm; Km]]), E(Mm), E(Km))
            bm = reshape(permutedims(Float32.(Array(b)), [findfirst(==(m), modeB) for m in [Km; Nm]]), E(Km), E(Nm))
            dm = reshape(Float32(alpha) .* (am * bm), Tuple(ext[m] for m in [Mm; Nm]))
            return permutedims(dm, [findfirst(==(m), [Mm; Nm]) for m in modeD])
        end
        function ttgt_error(modeD, modeA, modeB, ext; alpha = 1, kwargs...)
            a = CuArray(Float16.(randn(Float32, Tuple(ext[m] for m in modeA)) ./ 2))
            b = CuArray(Float16.(randn(Float32, Tuple(ext[m] for m in modeB)) ./ 2))
            d = CUDA.fill(Float16(NaN), Tuple(ext[m] for m in modeD))
            c = similar(d)
            plan = Tensors.ContractionPlan(alpha, a, TensorDescriptor(a), modeA, b, TensorDescriptor(b), modeB,
                                           0, c, TensorDescriptor(c), modeD, d, TensorDescriptor(d), modeD;
                                           algo = Tensors.ALGO_TTGT, accumulateType = Float32, kwargs...)
            Tensors.contraction!(plan, alpha, a, b, 0, c, d)
            Tensors.contraction!(plan, alpha, a, b, 0, c, d)     # (again: the plan's buffers and GEMM reused)
            ref = ttgt_reference(a, modeA, b, modeB, modeD, ext; alpha)
            dh = Float32.(Array(d))
            all(isfinite, dh) || return Inf32
            return maximum(abs.(dh .- ref)) / maximum(abs.(ref))
        end
        # (modes of D, A, B; extents): TCCG TC20 and TC28 (operands with contracted stride-1 modes)
        # at extent 24, TC12 (no permutation), B MN-major with D's columns stored by element
        ttgt_cases = [("TC20", [1, 2, 3, 4], [1, 5, 2, 6], [4, 6, 3, 5], Dict(i => 24 for i in 1:6)),
                      ("TC28", [1, 2, 3, 4], [5, 1, 6, 2], [6, 4, 5, 3], Dict(i => 24 for i in 1:6)),
                      ("TC12", [1, 2], [1, 3], [3, 2], Dict(1 => 1000, 2 => 1032, 3 => 520)),
                      ("odd", [1, 2], [3, 1], [2, 3], Dict(1 => 13, 2 => 40, 3 => 64)),
                      ("TC13", [1, 2], [1, 3, 4], [4, 2, 3], Dict(1 => 40, 2 => 48, 3 => 16, 4 => 24)),
                      ("TC14", [1, 2], [3, 1, 4], [4, 3, 2], Dict(1 => 40, 2 => 48, 3 => 16, 4 => 24)),
                      ("TC2", [1, 2, 3], [4, 3, 1], [2, 4], Dict(1 => 40, 2 => 16, 3 => 24, 4 => 48)),
                      ("TC9", [1, 2, 3, 4], [5, 1], [5, 2, 3, 4], Dict(1 => 72, 2 => 24, 3 => 16, 4 => 6, 5 => 72)),
                      ("TC11", [1, 2, 3, 4], [5, 3], [1, 2, 5, 4], Dict(1 => 16, 2 => 20, 3 => 72, 4 => 6, 5 => 72)),
                      ("TC15", [1, 2, 3], [1, 3, 4], [4, 2], Dict(1 => 40, 2 => 296, 3 => 24, 4 => 312))]
        @testcase "ALGO_TTGT $name, layout $layout" for (name, modeD, modeA, modeB, ext) in ttgt_cases,
                                                        layout in [:keep, :kmajor, :auto, :swap]
            @test ttgt_error(modeD, modeA, modeB, ext; layout) < tol
        end
        # tiles that fit the extents (as in TCCG TC9, TC11, TC15): no permutation, TC11's B read in slices
        @testcase "ALGO_TTGT $name, tiles of $(c.BM) x $(c.BN), $layout" for (name, layout, c) in [
                ("TC9", :auto, (BM = 192, BN = 72, S = 4, RINC = 144)), ("TC11", :swap, (BM = 192, BN = 72, S = 4, RINC = 144)),
                ("TC11", :swap, (BM = 128, BN = 72, S = 5)),
                ("TC15", :swap, (BM = 128, BN = 152, S = 4)), ("TC15", :auto, (BM = 64, BN = 192, S = 5, RINC = 240))]
            modeD, modeA, modeB, ext = only(x[2:end] for x in ttgt_cases if x[1] == name)
            @test ttgt_error(modeD, modeA, modeB, ext; layout, hopperConfig = c) < tol
        end
        # the rows' operand in slices that are no multiple of 64 (TCCG TC16's B), D's runs along the columns and along the rows
        @testcase "ALGO_TTGT slices of $m, tiles of $(c.BM) x $(c.BN), $layout" for m in (72, 104, 312), (layout, c) in [
                (:slices, (BM = 64, BN = 160, S = 3)), (:slices, (BM = 128, BN = 72, S = 3, EPIWG = true, RDEC = 56, RINC = 144)), (:slices, (BM = 64, BN = 320, CN = 2, S = 2, RDEC = 72, RINC = 208))]
            ext = Dict(1 => 152, 2 => m, 3 => 24, 4 => 104)
            @test ttgt_error([1, 2, 3], [1, 4], [2, 4, 3], ext; layout, hopperConfig = c) < tol
        end
        @testcase "ALGO_TTGT slices of $m, D's runs along the rows" for m in (72, 104, 320)
            ext = Dict(1 => m, 2 => 152, 3 => 24, 4 => 104)
            @test ttgt_error([1, 2, 3], [2, 4], [1, 4, 3], ext; layout = :swap, hopperConfig = (BM = 128, BN = 152, S = 3)) < tol
        end
        @testcase "ALGO_TTGT plans" begin
            modeD, modeA, modeB, ext = ttgt_cases[1][2:end]
            @test ttgt_error(modeD, modeA, modeB, ext; alpha = 2) < tol
            @test ttgt_error(modeD, modeA, modeB, ext; hopperConfig = (BN = 128, S = 4)) < tol
            @test ttgt_error(modeD, modeA, modeB, ext; hopperConfig = (tail = (dim = :rows, main = 3, BN = 128, S = 4),)) < tol
            a = CUDA.zeros(Float16, 24, 24); b = CUDA.zeros(Float16, 24, 24); d = CUDA.zeros(Float16, 24, 24)
            plan(; algo = Tensors.ALGO_TTGT, β = 0, A = a, kw...) =
                Tensors.ContractionPlan(1, A, TensorDescriptor(A), [1, 3], b, TensorDescriptor(b), [3, 2],
                                        β, d, TensorDescriptor(d), [1, 2], d, TensorDescriptor(d), [1, 2]; algo, kw...)
            p = plan()
            @test p.algorithmPlan isa Tensors.TTGTPlan && p.algorithmPlan.rowperm === nothing && p.algorithmPlan.colperm === nothing
            @test_throws ArgumentError plan(; β = 1)
            @test_throws ArgumentError plan(; A = CUDA.zeros(Float32, 24, 24))
            @test_throws ArgumentError plan(; layout = :other)
            # :auto: TC13's A as it is (MN-major), only B permuted; :keep permutes both
            a13 = CUDA.zeros(Float16, 40, 16, 24); b13 = CUDA.zeros(Float16, 24, 48, 16); d13 = CUDA.zeros(Float16, 40, 48)
            plan13(layout) = Tensors.ContractionPlan(1, a13, TensorDescriptor(a13), [1, 3, 4], b13, TensorDescriptor(b13), [4, 2, 3],
                                                     0, d13, TensorDescriptor(d13), [1, 2], d13, TensorDescriptor(d13), [1, 2];
                                                     algo = Tensors.ALGO_TTGT, layout).algorithmPlan
            @test plan13(:auto).colperm === nothing && plan13(:auto).rowperm !== nothing
            @test plan13(:keep).colperm !== nothing && plan13(:keep).rowperm !== nothing
            # :auto: TC2's A permuted as :keep does, so that D's stride-1 mode stays the columns'
            # first and D's stores vectorised (unpermuted, it would not be)
            a2 = CUDA.zeros(Float16, 48, 24, 40); b2 = CUDA.zeros(Float16, 16, 48); d2 = CUDA.zeros(Float16, 40, 16, 24)
            plan2(layout) = Tensors.ContractionPlan(1, a2, TensorDescriptor(a2), [4, 3, 1], b2, TensorDescriptor(b2), [2, 4],
                                                    0, d2, TensorDescriptor(d2), [1, 2, 3], d2, TensorDescriptor(d2), [1, 2, 3];
                                                    algo = Tensors.ALGO_TTGT, layout).algorithmPlan
            @test plan2(:auto).colperm == plan2(:keep).colperm !== nothing && plan2(:auto).vec8
        end
    end
end
