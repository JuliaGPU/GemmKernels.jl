using CUDA
using GemmKernels
using GemmKernels.Tensors

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")

# ALGO_TGETT: A and/or B permuted into GEMM order (Tensors.permute_tensor!) before the GETT
# kernel, the configs' PERMUTE = "A", "B" or "AB".

@testset "Permuted operands (ALGO_TGETT)" begin
    @testcase "gemm_order" begin
        # TCCG TC14, ab-cad-dcb: A (c, a, d) -> (a, c, d), B (d, c, b) -> (c, d, b)
        @test Tensors.gemm_order([3, 1, 4], [4, 3, 2], [1, 2]) == ([1, 3, 4], [3, 4, 2])
        # TCCG TC28, abcd-eafb-fdec
        @test Tensors.gemm_order([5, 1, 6, 2], [6, 4, 5, 3], [1, 2, 3, 4]) == ([1, 2, 5, 6], [5, 6, 3, 4])
        @test Tensors.gemm_order(['m', 'k'], ['k', 'n'], ['m', 'n']) == (['m', 'k'], ['k', 'n'])
    end

    if CUDA.functional()
        @testcase "permute_tensor! $(size) $perm" for (size, perm) in [
                ((5, 7), (2, 1)), ((40, 33, 3), (2, 1, 3)), ((40, 33, 3), (1, 3, 2)),
                ((72, 24, 16, 8), (2, 4, 1, 3)), ((9, 8, 7, 6), (3, 1, 4, 2)),
                ((6, 5, 4, 3, 2), (5, 4, 3, 2, 1)), ((33, 2, 70), (3, 1, 2)),
                ((4, 3, 5, 2, 3, 2), (2, 4, 6, 1, 3, 5)), ((7, 6, 5), (1, 2, 3)),
                ((312, 64, 40), (2, 1, 3)),
                # modes merged (they stay next to each other), 64 x 64 and 32 x 32 tiles,
                # rows longer than a segment, mode-2 carries, the TCCG TC20 and TC28 permutations
                ((9, 4, 6, 5), (4, 2, 3, 1)), ((40, 2, 2, 3), (1, 4, 2, 3)), ((130, 70, 3), (2, 1, 3)),
                ((72, 72, 72, 72), (4, 2, 3, 1)), ((72, 72, 72, 72), (1, 3, 2, 4)),
                ((72, 72, 72, 72), (2, 4, 1, 3)), ((1100, 3, 2), (1, 3, 2)), ((2, 1300), (2, 1)),
                ((8, 1, 8, 1), (1, 2, 4, 3)), ((1, 4, 3, 9, 3), (2, 4, 5, 3, 1)),
                # dst's leading modes taken together (permute_tiled_q_kernel), tiles of 96 and
                # 128 (permute_tile_shape): TCCG TC28's B, and partial tiles of every size
                ((72, 72, 72, 72), (3, 1, 4, 2)), ((200, 9, 7, 30), (3, 4, 1, 2)),
                ((100, 9, 7), (3, 2, 1)), ((70, 3, 5, 2), (4, 2, 1, 3)), ((130, 3, 50), (2, 3, 1))]
            src = CUDA.rand(Float16, size)
            dst = CuArray{Float16}(undef, ntuple(i -> size[perm[i]], length(perm)))
            Tensors.permute_tensor!(dst, src, perm)
            @test Array(dst) == permutedims(Array(src), perm)
            # a contiguous view of a larger buffer, as the tuner's padded tensors
            buffer = CUDA.rand(Float16, prod(size) + 100)
            view_src = reshape(view(buffer, 1:prod(size)), size)
            Tensors.permute_tensor!(dst, view_src, perm)
            @test Array(dst) == permutedims(Array(view_src), perm)
            # every variant of the tiled transpose (PERMUTE_VARIANT), where they apply
            for qmerge in (false, true), shape in (:square, :cost), pairs in (false, true)
                fill!(dst, 0)
                Tensors.permute_tensor!(dst, src, perm; variant = (; qmerge, shape, pairs))
                @test Array(dst) == permutedims(Array(src), perm)
            end
            # in boxes (permute_boxes_kernel), where that applies: the smallest and the largest box
            if Tensors.permute_boxes_eligible(dst, src, perm)
                most = Int(attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN))
                C = Tensors.box_candidates(size, perm; max_shmem = most)
                @test !isempty(C) || prod(size) < 2048
                for box in unique(isempty(C) ? C : [first(C), last(C)]), order in (:src, :dst), threads in (128, 512)
                    fill!(dst, 0)
                    Tensors.permute_tensor!(dst, src, perm; variant = Tensors.box_variant(box, order, threads))
                    @test Array(dst) == permutedims(Array(src), perm)
                end
            end
        end

        # src's stride-1 mode kept first (permute_rows_vec_kernel): rows of 1, 3, 9 and 275
        # words (32 ÷ W rows per copy, up to 128 per step of 4 copies; a row longer than a warp),
        # row counts that are no multiple of a step, every number of steps and warps per block
        @testcase "permute_tensor! rows, $steps steps, $warps warps" for steps in [1, 2, 4, 10], warps in [8, 16]
            old = (Tensors.PERMUTE_VEC_STEPS[], Tensors.PERMUTE_VEC_WARPS[])
            Tensors.PERMUTE_VEC_STEPS[], Tensors.PERMUTE_VEC_WARPS[] = steps, warps
            try
                for (size, perm) in [((8, 7, 5, 3), (1, 3, 2, 4)), ((24, 13, 11), (1, 3, 2)),
                                     ((72, 72, 72, 72), (1, 4, 3, 2)), ((72, 5, 3, 7), (1, 3, 4, 2)),
                                     ((1100, 3, 2), (1, 3, 2)), ((8, 1, 8, 1), (1, 2, 4, 3))]
                    src = CUDA.rand(Float16, size)
                    dst = CuArray{Float16}(undef, ntuple(i -> size[perm[i]], length(perm)))
                    fill!(dst, NaN16)
                    Tensors.permute_tensor!(dst, src, perm)
                    @test Array(dst) == permutedims(Array(src), perm)
                end
            finally
                Tensors.PERMUTE_VEC_STEPS[], Tensors.PERMUTE_VEC_WARPS[] = old
            end
        end

        @testcase "permute_tensor! variants" begin
            pairs = (qmerge = false, shape = :square, pairs = true)
            merged = (qmerge = true, shape = :square, pairs = false)
            launched(dst, src, perm, v) = Tensors.permute_tensor!(dst, src, perm; variant = v, dry = true)
            # two elements per thread: 2-byte elements, even extents of both stride-1 modes, aligned
            for (size, perm) in [((72, 72, 72, 72), (2, 4, 1, 3)), ((72, 72, 72, 72), (3, 1, 4, 2)),
                                 ((312, 64, 40), (2, 1, 3)), ((6, 5, 4, 3, 2), (5, 4, 3, 2, 1))]
                src = CUDA.rand(Float16, size)
                dst = CuArray{Float16}(undef, ntuple(i -> size[perm[i]], length(perm)))
                @test launched(dst, src, perm, pairs)[1] == :pairs
                @test launched(dst, src, perm, merge(pairs, (; qmerge = true)))[1] == :pairs
            end
            @test launched(CuArray{Float16}(undef, 7, 5), CUDA.rand(Float16, 5, 7), (2, 1), pairs)[1] == :tiled
            @test launched(CuArray{Float32}(undef, 8, 6), CUDA.rand(Float32, 6, 8), (2, 1), pairs)[1] == :tiled
            buffer = CUDA.rand(Float16, 6 * 8 + 1)
            odd = reshape(view(buffer, 2:6 * 8 + 1), 6, 8)
            dst = CuArray{Float16}(undef, 8, 6)
            @test launched(dst, odd, (2, 1), pairs)[1] == :tiled
            Tensors.permute_tensor!(dst, odd, (2, 1); variant = pairs)
            @test Array(dst) == permutedims(Array(odd), (2, 1))
            # no tiled transpose: rows
            @test launched(CuArray{Float16}(undef, 8, 2, 6), CUDA.rand(Float16, 8, 6, 2), (1, 3, 2), pairs) === nothing
            # dst's leading modes merged (TC28's A) or not
            src = CUDA.rand(Float16, 72, 72, 72, 72)
            dst = similar(src)
            @test launched(dst, src, (2, 4, 1, 3), merged)[1:2] == (:q, (2, 4))
            @test launched(dst, src, (2, 4, 1, 3), Tensors.PERMUTE_VARIANT_DEFAULT)[1:2] == (:tiled, (2,))
            # the choice: the fastest variant, kept per element type, permutation and size, used
            # by default; it leaves dst permuted
            key = (Float16, (2, 4, 1, 3), size(src))
            fill!(dst, 0)
            timed = Tensors.choose_permute_variant!(dst, src, (2, 4, 1, 3))
            @test Array(dst) == permutedims(Array(src), (2, 4, 1, 3))
            @test length(timed) >= 4 && issorted(last.(timed)) && all(t -> t > 0, last.(timed))
            @test Tensors.PERMUTE_VARIANT[key] == first(first(timed))
            fill!(dst, 0)
            Tensors.permute_tensor!(dst, src, (2, 4, 1, 3))
            @test Array(dst) == permutedims(Array(src), (2, 4, 1, 3))
            delete!(Tensors.PERMUTE_VARIANT, key)
            # another size of the same permutation has no choice of its own
            src2 = CUDA.rand(Float16, 64, 72, 72, 72)
            @test !haskey(Tensors.PERMUTE_VARIANT, (Float16, (2, 4, 1, 3), size(src2)))
            # with PERMUTE_CHOOSE, permute_tensor! chooses for a size without a choice, once
            dst2 = CuArray{Float16}(undef, 72, 72, 64, 72)
            Tensors.PERMUTE_CHOOSE[] = true
            try
                Tensors.permute_tensor!(dst2, src2, (2, 4, 1, 3))
                @test haskey(Tensors.PERMUTE_VARIANT, (Float16, (2, 4, 1, 3), size(src2)))
                @test Array(dst2) == permutedims(Array(src2), (2, 4, 1, 3))
                fill!(dst2, 0)
                Tensors.permute_tensor!(dst2, src2, (2, 4, 1, 3))
                @test Array(dst2) == permutedims(Array(src2), (2, 4, 1, 3))
            finally
                Tensors.PERMUTE_CHOOSE[] = false
                delete!(Tensors.PERMUTE_VARIANT, (Float16, (2, 4, 1, 3), size(src2)))
            end
            # the choice by several tasks at once, for several sizes: all permute correctly, and every
            # size gets its choice
            sizes = [(64, 72, 24, 8 * i) for i in 1:8]
            Tensors.PERMUTE_CHOOSE[] = true
            try
                correct = fetch.([Threads.@spawn begin
                    x = CUDA.rand(Float16, sz...)
                    y = CuArray{Float16}(undef, sz[2], sz[4], sz[1], sz[3])
                    Tensors.permute_tensor!(y, x, (2, 4, 1, 3))
                    Array(y) == permutedims(Array(x), (2, 4, 1, 3))
                end for sz in sizes])
                @test all(correct)
                @test all(sz -> haskey(Tensors.PERMUTE_VARIANT, (Float16, (2, 4, 1, 3), sz)), sizes)
            finally
                Tensors.PERMUTE_CHOOSE[] = false
                foreach(sz -> delete!(Tensors.PERMUTE_VARIANT, (Float16, (2, 4, 1, 3), sz)), sizes)
            end
            # rows only: the default, timed
            src = CUDA.rand(Float16, 8, 6, 2)
            @test first.(Tensors.choose_permute_variant!(similar(src, 8, 2, 6), src, (1, 3, 2))) == [Tensors.PERMUTE_VARIANT_DEFAULT]
            delete!(Tensors.PERMUTE_VARIANT, (Float16, (1, 3, 2), size(src)))
        end

        @testcase "permute_tensor! $T $(size) $perm" for T in (Float32, Float64),
                                                         (size, perm) in [((72, 72, 72, 72), (2, 4, 1, 3)),
                                                                          ((130, 70, 3), (2, 1, 3)),
                                                                          ((96, 4, 128), (3, 2, 1))]
            src = CUDA.rand(T, size)
            dst = CuArray{T}(undef, ntuple(i -> size[perm[i]], length(perm)))
            Tensors.permute_tensor!(dst, src, perm)
            @test Array(dst) == permutedims(Array(src), perm)
        end

        @testcase "permute_tensor! rejects wrong arguments" begin
            src = CUDA.rand(Float16, 4, 6)
            @test_throws ArgumentError Tensors.permute_tensor!(CuArray{Float16}(undef, 6, 4), src, (1, 1))
            @test_throws DimensionMismatch Tensors.permute_tensor!(CuArray{Float16}(undef, 4, 6), src, (2, 1))
        end

        kernels = Any[Kernel.matmul_singlestage, Kernel.matmul_pipelined]
        capability(device()) ≥ v"8.0" && push!(kernels, Kernel.matmul_pipelined_async(3))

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
            # twice: the second run reuses the plan's buffers
            execute(problem, data...; args...)
            result = Array(execute(problem, data...; args...))
            verify(problem, reference, result)
        end

        # (name, extents, PERM_M, PERM_N, PERM_K in the GEMM order of the permuted operands):
        # the patterns of TCCG TC14 (both operands with a contracted stride-1 mode, in different
        # orders), TC20 (M and K modes interleaved in A, N and K in B) and TC28, with small
        # extents (multiples of 8, as the GETT layouts' vectorised copies need)
        contractions = [("1.2-3.1.4-4.3.2", [64, 48, 32, 24], [1], [2], [3, 4]),
                        ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [3, 4], [5, 6]),
                        ("1.2.3.4-5.1.6.2-6.4.5.3", [16, 24, 16, 24, 16, 24], [1, 2], [3, 4], [5, 6])]

        @testcase "$name, PERMUTE = $permute, $kernel, $edge" for (name, extents, PERM_M, PERM_N, PERM_K) in contractions,
                                                                  permute in ["A", "B", "AB", "At", "Bt", "ABt", "AtB", "AtBt"],
                                                                  kernel in kernels, edge in ["pad", "partial"]
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                        is_A_col_major = !occursin("At", permute), is_B_col_major = !occursin("Bt", permute), is_D_col_major = true,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity,
                        EDGE = edge, PERMUTE = permute)
            @test run_contraction(problem, params)
        end

        @testcase "PERMUTE with split-K and lean32 indexing" begin
            problem = WMMATensorContraction(; name = "1.2-3.1.4-4.3.2", extents = [64, 48, 64, 32],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            for permute in ["A", "B", "AB"], split in [1, 4]
                params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                            OP_M = 16, OP_N = 16, OP_K = 16, kernel = Kernel.matmul_singlestage,
                            is_A_col_major = false, is_B_col_major = true, is_D_col_major = true,
                            PERM_M = [1], PERM_N = [2], PERM_K = [3, 4], cta_swizzle = CTASwizzle.Identity,
                            SPLIT_K = split, INDEXING = "lean32", PERMUTE = permute)
                @test run_contraction(problem, params)
            end
        end

        @testcase "tropical contraction with ALGO_TGETT" begin
            # D[m, n] = max(C[m, n], maxₖ A[m, k] + B[k, n]), with C = -Inf, and A stored as
            # (K, M), so that ALGO_TGETT permutes it
            M = N = K = 256
            A_km = CUDA.rand(Float32, K, M)
            B = CUDA.rand(Float32, K, N)
            C = CUDA.fill(-Inf32, M, N)
            D = CUDA.zeros(Float32, M, N)
            plan = Tensors.ContractionPlan(1, A_km, TensorDescriptor(A_km), [3, 1], B, TensorDescriptor(B), [3, 2],
                                           1, C, TensorDescriptor(C), [1, 2], D, TensorDescriptor(D), [1, 2];
                                           algo = Tensors.ALGO_TGETT, permute = :A, operator = Operator.FPUOp,
                                           computeType = Float32, accumulateType = Float32)
            Tensors.contraction!(plan, 1, A_km, B, 1, C, D, +, max)
            A_host, B_host = Array(A_km), Array(B)
            reference = [maximum(A_host[k, m] + B_host[k, n] for k in 1:K) for m in 1:M, n in 1:N]
            @test Array(D) ≈ reference
        end

        @testcase "the plan's arguments" begin
            # modes 1 (M) and 2 (N): 64; modes 3 and 4 (K): 32
            a = CUDA.rand(Float16, 32, 64, 32); b = CUDA.rand(Float16, 32, 32, 64)
            c = CUDA.zeros(Float16, 64, 64); d = CUDA.zeros(Float16, 64, 64)
            desc(x) = Tensors.TensorDescriptor(x)
            plan(; kwargs...) = Tensors.ContractionPlan(1, a, desc(a), [3, 1, 4], b, desc(b), [4, 3, 2], 0,
                                                        c, desc(c), [1, 2], d, desc(d), [1, 2];
                                                        blockShape = (M = 64, N = 64, K = 32),
                                                        accumulateType = Float32, kwargs...)
            @test_throws ArgumentError plan(; permute = :A)              # needs ALGO_TGETT
            @test_throws ArgumentError plan(; algo = Tensors.ALGO_TGETT, permute = :C)
            p = plan(; algo = Tensors.ALGO_TGETT)                         # permute = :AB by default
            @test p.permA == (2, 1, 3) && p.permB == (2, 1, 3)
            @test p.desc.modeA == [1, 3, 4] && p.desc.modeB == [3, 4, 2]
            @test p.desc.descA.extent == [64, 32, 32] && p.desc.descA.stride == [1, 64, 2048]
            # executing it: D = A B over modes 3 and 4
            Tensors.contraction!(p, 1, a, b, 0, c, d)
            ref = reshape(permutedims(Array{Float32}(a), (2, 1, 3)), 64, :) *
                  reshape(permutedims(Array{Float32}(b), (2, 1, 3)), :, 64)
            @test isapprox(Array{Float32}(d), ref; rtol = 1e-2)
        end
    end
end
