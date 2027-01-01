using CUDA
using GemmKernels
using GemmKernels.Tensors.GETTLayout

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")

# Partial edge tiles (createGETTLayout's `bounds`, the configs' EDGE = "partial"): M and N need
# not be multiples of the block shape; the layouts skip the stores of the tiles beyond them,
# and clamp their loads to the last tile within them.

@testset "GETT partial edge tiles" begin
    @testcase "layout types" begin
        args = (Float16, [72, 72, 72, 72], ([1, 3], [4, 2]), true, false)
        @test GETTLayout.createGETTLayout(args...; bounds = (0, 0)) == GETTLayout.createGETTLayout(args...)
        masked = GETTLayout.createGETTLayout(args...; bounds = (5184, 0))
        @test masked <: GETTLayout.GETTLayoutMasked{Float16, GETTLayout.createGETTLayout(args...), 5184, 0}
        @test !GemmKernels.require_tile_sized_global(masked)
        @test GETTLayout.createGETTLayout(args...; indexing = :lean32, bounds = (0, 5184)) <:
              GETTLayout.GETTLayoutMasked{Float16, <:GETTLayout.GETTLayoutLeanColMajor}
        # loads beyond the bound are clamped to the last tile within it
        tile = GemmKernels.Tiling.Tile{(M = 8, K = 1), (:M, :K), Tuple{Int, Int}}((M = 5184, K = 3), (M = 8, K = 0))
        @test GETTLayout.clamp_tile(masked, tile).base.M + 8 == 5176
        @test GETTLayout.clamp_tile(masked, tile).base.K == 3
        tile = GemmKernels.Tiling.Tile{(M = 8, K = 1), (:M, :K), Tuple{Int, Int}}((M = 64, K = 3), (M = 8, K = 0))
        @test GETTLayout.clamp_tile(masked, tile) == tile

        # partial K tiles (EDGE = "partialk"): zeros beyond K, here K = 72 (dimension 2)
        kmasked = GETTLayout.createGETTLayout(args...; bounds = (5184, 0), kmask = (2, 72))
        @test kmasked <: GETTLayout.GETTLayoutKMasked{Float16, masked, 2, 72}
        @test !GemmKernels.require_tile_sized_global(kmasked)
        tile = GemmKernels.Tiling.Tile{(M = 1, K = 8), (:M, :K), Tuple{Int, Int}}((M = 0, K = 64), (M = 3, K = 8))
        @test !GETTLayout.in_k(kmasked, tile)
        @test GETTLayout.clamp_k(kmasked, tile).base.K + 8 == 64 && GETTLayout.clamp_k(kmasked, tile).base.M == 0
        tile = GemmKernels.Tiling.Tile{(M = 1, K = 8), (:M, :K), Tuple{Int, Int}}((M = 0, K = 32), (M = 3, K = 32))
        @test GETTLayout.in_k(kmasked, tile)
        @test GETTLayout.zero_like(ntuple(i -> VecElement(Float16(i)), 4)) == ntuple(_ -> VecElement(Float16(0)), 4)

        # mode fusion: the same offsets with fewer modes (TC9's D: N = b, c, d is one mode)
        fused = GETTLayout.precomputeGETTLayoutConstants([72, 72, 72, 72], ([1], [2, 3, 4]), false; fuse = true)
        @test fused[4] == (72^3,) && fused[6] == (72,)
        offset(c, G1, G2) = 1 + sum(((G1 ÷ c[1][i]) % c[3][i]) * c[5][i] for i in eachindex(c[1]); init = 0) +
                                sum(((G2 ÷ c[2][i]) % c[4][i]) * c[6][i] for i in eachindex(c[2]); init = 0)
        for (ext, dims) in (([6, 4, 5, 3], ([1], [2, 3, 4])), ([6, 4, 5, 3], ([3, 1], [2, 4])),
                            ([2, 3, 4, 5, 6], ([1, 2, 5], [4, 3])), ([4, 4, 4], ([2, 3], [1])))
            plain = GETTLayout.precomputeGETTLayoutConstants(ext, dims, false; fuse = false)
            fusedc = GETTLayout.precomputeGETTLayoutConstants(ext, dims, false; fuse = true)
            M, N = prod(ext[dims[1]]), prod(ext[dims[2]])
            @test all(offset(plain, g1, g2) == offset(fusedc, g1, g2) for g1 in 0:M-1, g2 in 0:N-1)
        end
    end

    if CUDA.functional()
        kernels = Any[Kernel.matmul_singlestage, Kernel.matmul_pipelined, Kernel.matmul_pipelined_ng]
        capability(device()) ≥ v"8.0" && push!(kernels, Kernel.matmul_pipelined_async(3))

        # (name, extents, block shape, PERM_M, PERM_N, PERM_K, A col-major, B col-major):
        # a GEMM-like contraction with M = 200 and N = 136 (64-wide tiles: 3.1 and 2.1 tiles),
        # and TCCG TC20's pattern with M = N = 576 (128-wide tiles: 4.5). Every mode is a
        # multiple of 8, as the vectorised copies of the GETT layouts require.
        contractions = [("1.2-1.3-3.2", [200, 136, 128], (64, 64, 32), [1], [2], [3], true, true),
                        ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], (128, 128, 32),
                         [1, 2], [4, 3], [6, 5], true, false)]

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

        @testcase "$name, $kernel, $edge, indexing = $indexing" for (name, extents, (BM, BN, BK), PERM_M, PERM_N, PERM_K, a_col, b_col) in contractions,
                                                                   kernel in kernels, edge in ["pad", "partial"],
                                                                   indexing in ["default", "lean32"]
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                        is_A_col_major = a_col, is_B_col_major = b_col, is_D_col_major = true,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity,
                        INDEXING = indexing, EDGE = edge)
            @test run_contraction(problem, params)
        end

        # partial K tiles: K (72, 200) not a multiple of BLOCK_K, nothing padded, with every kind
        # of kernel. For K = 72, A (3.1) has K contiguous and is row-major, so A's 8-element
        # copies run along K, and B (2.3) copies along N; for K = 200, A (1.3) copies along M and
        # B (3.2), col-major, along K. Every operand is copied contiguously, so the asynchronous
        # kernels copy both with cp.async (with a layout against the tensor's memory order, both
        # operands load strided and the asynchronous kernels reject the configuration: ripper,
        # 3 December 2026)
        kernels_k = Any[kernels..., Kernel.matmul_sliced(Kernel.matmul_singlestage, 2),
                        Kernel.matmul_sliced(Kernel.matmul_pipelined, 2)]
        capability(device()) ≥ v"8.0" &&
            push!(kernels_k, Kernel.matmul_pipelined_async(2; double_buffer = true),
                  Kernel.matmul_sliced(Kernel.matmul_pipelined_async(3), 2))
        @testcase "partial K tiles, K = $K, $kernel, indexing = $indexing" for K in [72, 200],
                                                                              kernel in kernels_k,
                                                                              indexing in ["default", "lean32"]
            problem = WMMATensorContraction(; name = K == 72 ? "1.2-3.1-2.3" : "1.2-1.3-3.2", extents = [200, 136, K],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                        is_A_col_major = K == 200, is_B_col_major = K == 200, is_D_col_major = true,
                        PERM_M = [1], PERM_N = [2], PERM_K = [3], cta_swizzle = CTASwizzle.Identity,
                        INDEXING = indexing, EDGE = "partialk")
            @test run_contraction(problem, params)
        end

        @testcase "partial K tiles, TC20's pattern and split-K" begin
            # K = 24 × 8 = 192 over two modes, BLOCK_K = 128: one and a half K-tiles
            problem = WMMATensorContraction(; name = "1.2.3.4-1.5.2.6-4.6.3.5", extents = [24, 24, 24, 24, 24, 8],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 128, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel = Kernel.matmul_singlestage,
                        is_A_col_major = true, is_B_col_major = false, is_D_col_major = true,
                        PERM_M = [1, 2], PERM_N = [4, 3], PERM_K = [6, 5], cta_swizzle = CTASwizzle.Identity,
                        EDGE = "partialk")
            @test run_contraction(problem, params)
            problem = WMMATensorContraction(; name = "1.2-1.3-3.2", extents = [200, 136, 520],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            split_kernels = Any[Kernel.matmul_singlestage, Kernel.matmul_pipelined, Kernel.matmul_pipelined_ng]
            capability(device()) ≥ v"8.0" && push!(split_kernels, Kernel.matmul_pipelined_async(3))
            for split in [2, 3, 4], kernel in split_kernels, split_reduce in [:block, :launch]
                params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                            OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                            is_A_col_major = true, is_B_col_major = true, is_D_col_major = true,
                            PERM_M = [1], PERM_N = [2], PERM_K = [3], cta_swizzle = CTASwizzle.Identity,
                            EDGE = "partialk", SPLIT_K = split)
                GemmKernels.SPLIT_REDUCE[] = split_reduce   # (what plan_matmul does by default)
                try
                    @test run_contraction(problem, params)
                finally
                    GemmKernels.SPLIT_REDUCE[] = :block
                end
            end
        end

        # mode fusion (GETTLayout.FUSE_MODES): modes consecutive in a GEMM dimension and
        # adjacent in a tensor are handled as one. TC9's pattern (abcd-ea-ebcd) fuses N = b, c, d
        # in B and D; TC20's (with PERM_N = [3, 4]) fuses M = a, b and N = c, d in D only.
        fusions = [("1.2.3.4-5.1-5.2.3.4", [72, 24, 24, 24, 72], [1], [2, 3, 4], [5], false, true),
                   ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [3, 4], [6, 5], true, false)]
        @testcase "mode fusion, $name, $kernel, $edge, indexing = $indexing" for (name, extents, PERM_M, PERM_N, PERM_K, a_col, b_col) in fusions,
                                                                             kernel in kernels, edge in ["pad", "partial", "partialk"],
                                                                             indexing in ["default", "lean32"]
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                        is_A_col_major = a_col, is_B_col_major = b_col, is_D_col_major = true,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.Identity,
                        INDEXING = indexing, EDGE = edge)
            GETTLayout.FUSE_MODES[] = true
            try
                @test run_contraction(problem, params)
            finally
                GETTLayout.FUSE_MODES[] = false
            end
        end

        @testcase "partial K tiles need K to be a multiple of the copies along K" begin
            # K = 100: A is row-major, so its 8-element copies run along K
            problem = WMMATensorContraction(; name = "1.2-1.3-3.2", extents = [200, 136, 100],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel = Kernel.matmul_singlestage,
                        is_A_col_major = false, is_B_col_major = true, is_D_col_major = true,
                        PERM_M = [1], PERM_N = [2], PERM_K = [3], cta_swizzle = CTASwizzle.Identity,
                        EDGE = "partialk")
            data = allocate_data(problem)
            @test_throws GemmKernels.ConfigError try
                prepare(problem, data...; params...)
            finally
                GemmKernels.Tensors.OVERRIDE_do_override = false
            end
        end

        @testcase "split-K with partial edge tiles" begin
            problem = WMMATensorContraction(; name = "1.2-1.3-3.2", extents = [200, 136, 512],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            for split in [2, 4]
                params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                            OP_M = 16, OP_N = 16, OP_K = 16, kernel = Kernel.matmul_singlestage,
                            is_A_col_major = true, is_B_col_major = true, is_D_col_major = true,
                            PERM_M = [1], PERM_N = [2], PERM_K = [3], cta_swizzle = CTASwizzle.Identity,
                            EDGE = "partial", SPLIT_K = split)
                @test run_contraction(problem, params)
            end
        end

        # α (2 in these problems) on the accumulators with split-K: applied once the parts are
        # summed, as the partial tiles are stored to D
        @testcase "split-K with α on the accumulators, $kernel" for kernel in
                Any[Kernel.matmul_singlestage, Kernel.matmul_pipelined,
                    (capability(device()) ≥ v"8.0" ? [Kernel.matmul_pipelined_async(3)] : [])...]
            problem = WMMATensorContraction(; name = "1.2-1.3-3.2", extents = [200, 136, 512],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            for split in [1, 2, 4], alpha in ["fragments", "accumulators"]
                params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                            OP_M = 16, OP_N = 16, OP_K = 16, kernel,
                            is_A_col_major = true, is_B_col_major = true, is_D_col_major = true,
                            PERM_M = [1], PERM_N = [2], PERM_K = [3], cta_swizzle = CTASwizzle.Identity,
                            EDGE = "partial", SPLIT_K = split, ALPHA = alpha)
                @test run_contraction(problem, params)
            end
        end

        @testcase "dimensions that are not multiples of the copy tiles are rejected" begin
            # M = 100 is not a multiple of the 8-element copies of A
            problem = WMMATensorContraction(; name = "1.2-1.3-3.2", extents = [100, 136, 128],
                                              data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            params = (; BLOCK_M = 64, BLOCK_N = 64, BLOCK_K = 32, WARPS_M = 2, WARPS_N = 2,
                        OP_M = 16, OP_N = 16, OP_K = 16, kernel = Kernel.matmul_singlestage,
                        is_A_col_major = true, is_B_col_major = true, is_D_col_major = true,
                        PERM_M = [1], PERM_N = [2], PERM_K = [3], cta_swizzle = CTASwizzle.Identity,
                        EDGE = "partial")
            data = allocate_data(problem)
            @test_throws GemmKernels.ConfigError try
                prepare(problem, data...; params...)
            finally
                GemmKernels.Tensors.OVERRIDE_do_override = false
            end
        end
    end
end
