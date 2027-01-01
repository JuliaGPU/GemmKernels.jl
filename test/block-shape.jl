using GemmKernels

isdefined(@__MODULE__, :Configs) || include("../configs/configs.jl")
isdefined(@__MODULE__, :ModelOrder) || include("../tuning/model-order.jl")

# Block shapes, powers of two or not: the warps of a block share the copies of its tiles of A, B,
# C and D (Tiling.parallelise, get_config's mem_*_warp and mem_*_thread).

function wmma_config(block_shape; gemm_shape = (M = 1440, N = 1024, K = 1024), warps...)
    GemmKernels.get_config(;
        gemm_shape, block_shape, warps...,
        operator = Operator.WMMAOp{16, 16, 16, Float16, Float32},
        global_a_layout = Layout.UnsafeAlignedColMajor{Float16},
        global_b_layout = Layout.UnsafeAlignedColMajor{Float16},
        global_c_layout = Layout.UnsafeAlignedColMajor{Float32},
        global_d_layout = Layout.UnsafeAlignedColMajor{Float32},
        shared_a_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
        shared_b_layout = Layout.Padded{Layout.UnsafeAlignedColMajor{Float16}, 8},
        shared_c_layout = Layout.UnsafeAlignedColMajor{Float32},
        shared_d_layout = Layout.UnsafeAlignedColMajor{Float32},
        is_a_col_major = true, is_b_col_major = true)
end

@testset "Block shapes" begin
    @testcase "powers of two are accepted" begin
        for block_shape in [(M = 128, N = 128, K = 32), (M = 64, N = 32, K = 16), (M = 32, N = 256, K = 64)]
            @test wmma_config(block_shape; gemm_shape = (M = 1024, N = 1024, K = 1024)) isa GemmKernels.Config
        end
    end

    # the tuner's cost model pads the extents as the kernels' tensors are padded
    # (tuning/model-order.jl, which only uses Base)
    @testcase "the cost model's padding, multiple of $multiple" for multiple in [32, 64, 128, 48, 80, 96, 160, 192]
        for extents in [(72,), (200,), (72, 72), (24, 200), (312, 7), (24, 20, 72)]
            padded = ModelOrder.minimal_padding(extents, multiple)
            @test prod(padded) % multiple == 0 && all(padded .>= extents)
            @test prod(padded) == prod(Configs.find_minimal_padding(extents, multiple))
        end
    end

    # the copies of a `parent` tile by all threads of `warps` warps: every element once, and as
    # many by every thread
    function copied_once(parent, warp, thread, warps, col_major)
        T = GemmKernels.Tiling
        count, per_thread = Dict{Tuple{Int, Int}, Int}(), Int[]
        for w in 1:warps, lane in 1:32
            n = 0
            for warp_tile in T.parallelise(T.Tile(parent), T.Tile(warp), w, warps, col_major),
                thread_tile in T.parallelise(warp_tile, T.Tile(thread), lane, 32, col_major)
                (i, j) = Tuple(thread_tile.index)
                for di in 0:Tuple(thread)[1]-1, dj in 0:Tuple(thread)[2]-1
                    count[(i + di, j + dj)] = get(count, (i + di, j + dj), 0) + 1
                end
                n += 1
            end
            push!(per_thread, n)
        end
        return length(count) == prod(parent) && all(==(1), values(count)) && allequal(per_thread) &&
               all(((i, j),) -> 0 <= i < Tuple(parent)[1] && 0 <= j < Tuple(parent)[2], keys(count))
    end

    @testcase "the copies cover the block: $(block_shape), $warps warps" for (block_shape, warps) in [
            ((M = 128, N = 128, K = 32), 8), ((M = 96, N = 128, K = 32), 4), ((M = 96, N = 96, K = 32), 4),
            ((M = 80, N = 128, K = 32), 4), ((M = 192, N = 128, K = 32), 8), ((M = 128, N = 128, K = 48), 4),
            ((M = 96, N = 96, K = 32), 3), ((M = 96, N = 96, K = 16), 6), ((M = 160, N = 64, K = 32), 4)]
        compute_warp = warps == 3 ? (M = 32, N = 96, K = 16) : warps == 6 ? (M = 32, N = 48, K = 16) : nothing
        warp_params = compute_warp === nothing ? (; warps_per_block = warps) : (; warps_per_block = warps, compute_warp)
        conf = wmma_config(block_shape; gemm_shape = map(x -> 4x, block_shape), warp_params...)
        (; M, N, K) = block_shape
        @test copied_once((; M, K), conf.mem_a_warp, conf.mem_a_thread, warps, true)
        @test copied_once((; K, N), conf.mem_b_warp, conf.mem_b_thread, warps, true)
        @test copied_once((; M, N), conf.mem_cd_warp, conf.mem_cd_thread, warps, true)
    end

    @testcase "powers of two: as many consecutive elements as before" begin
        conf = wmma_config((M = 128, N = 128, K = 32); gemm_shape = (M = 1024, N = 1024, K = 1024), warps_per_block = 8)
        @test conf.mem_a_warp == (M = 128, K = 2) && conf.mem_a_thread == (M = 8, K = 1)
        @test conf.mem_b_warp == (K = 32, N = 8) && conf.mem_b_thread == (K = 8, N = 1)
    end

    @testcase "a block that the warps cannot share evenly is refused" begin
        # 3 warps cannot share the 2,048 elements of B's 32 x 64 tile
        err = try
            wmma_config((M = 96, N = 64, K = 32); gemm_shape = (M = 960, N = 640, K = 320),
                        warps_per_block = 3, compute_warp = (M = 32, N = 64, K = 16))
            nothing
        catch err
            err
        end
        @test err isa GemmKernels.ConfigError && occursin("evenly", err.message)
        # and the block must consist of whole operations
        @test_throws GemmKernels.ConfigError wmma_config((M = 72, N = 64, K = 32); gemm_shape = (M = 720, N = 640, K = 320))
    end

    # Each warp computes one compute_warp tile: warps_per_block alone gets a compute warp that
    # divides the block into that many tiles (before, the default assumed 8 warps: 4 warps gave
    # wrong results, 16 a type error in the kernel), and a pair that does not fit is refused.
    @testcase "warps_per_block alone" begin
        block_shape = (M = 128, N = 128, K = 32)
        for w in (2, 4, 8, 16)
            conf = wmma_config(block_shape; gemm_shape = (M = 1024, N = 1024, K = 1024), warps_per_block = w)
            @test conf.warps_per_block == w
            @test (block_shape.M ÷ conf.compute_warp.M) * (block_shape.N ÷ conf.compute_warp.N) == w
        end
        conf = wmma_config(block_shape; gemm_shape = (M = 1024, N = 1024, K = 1024), warps_per_block = 4)
        @test (conf.compute_warp.M, conf.compute_warp.N) == (64, 64)
    end

    @testcase "warps_per_block and compute_warp that do not fit are refused" begin
        err = try
            wmma_config((M = 128, N = 128, K = 32); gemm_shape = (M = 1024, N = 1024, K = 1024),
                        warps_per_block = 4, compute_warp = (M = 32, N = 64, K = 16))
            nothing
        catch err
            err
        end
        @test err isa GemmKernels.ConfigError && occursin("each warp computes exactly one", err.message)
    end

    # contractions with such blocks give cuTENSOR's results: every kernel, both operators, the
    # edges padded or partial
    if CUDA.functional()
        kernels = Any["singlestage" => Kernel.matmul_singlestage, "pipelined" => Kernel.matmul_pipelined,
                      "pipelined_ng" => Kernel.matmul_pipelined_ng,
                      "sliced" => Kernel.matmul_singlestage_sliced(2)]
        if capability(device()) ≥ v"8.0"
            append!(kernels, ["async_3" => Kernel.matmul_pipelined_async(3),
                              "async_db_3" => Kernel.matmul_pipelined_async(3; double_buffer = true),
                              "sliced async_4" => Kernel.matmul_sliced(Kernel.matmul_pipelined_async(4), 2)])
        end
        # (name, extents, PERM_M, PERM_N, PERM_K): GEMM's pattern, TCCG TC9's and TC20's
        contractions = [("1.2-1.3-3.2", [200, 136, 176], [1], [2], [3]),
                        ("1.2.3.4-5.1-5.2.3.4", [72, 24, 16, 24, 72], [1], [2, 3, 4], [5]),
                        ("1.2.3.4-1.5.2.6-4.6.3.5", [24, 24, 24, 24, 16, 16], [1, 2], [4, 3], [6, 5])]
        # (block shape, warps along M and N)
        blocks = [((96, 128, 32), (2, 2)), ((128, 96, 32), (2, 2)), ((96, 96, 32), (1, 3)), ((96, 96, 32), (3, 2)),
                  ((192, 128, 32), (4, 2)), ((80, 64, 32), (1, 4)), ((64, 128, 48), (2, 2)), ((96, 192, 48), (2, 4))]
        operators = [("wmma", (16, 16, 16)), ("mma", (16, 8, 16))]
        # whether the result is right; nothing for a configuration that does not apply
        function right(name, extents, perms, (BM, BN, BK), (WM, WN), OPERATOR, (OP_M, OP_N, OP_K), kernel, EDGE, col_major)
            (BM ÷ WM) % OP_M == 0 && (BN ÷ WN) % OP_N == 0 || return nothing
            problem = WMMATensorContraction(; name, extents, data_type = Float16, compute_type = Float16,
                                              accumulate_type = Float32, zero_c = true)
            data = allocate_data(problem)
            initialize_data(problem, data...)
            reference = Array(calculate_reference(problem, data...))
            PERM_M, PERM_N, PERM_K = perms
            params = (; BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, WARPS_M = WM, WARPS_N = WN, OP_M, OP_N, OP_K, kernel,
                        is_A_col_major = col_major, is_B_col_major = col_major, is_D_col_major = col_major,
                        PERM_M, PERM_N, PERM_K, cta_swizzle = CTASwizzle.HorizontallyTiled{1}, EDGE, OPERATOR)
            args = try
                prepare(problem, data...; params...)
            catch err
                err isa GemmKernels.ConfigError || rethrow()   # e.g. K not divisible, or nothing to copy asynchronously
                return nothing
            end
            initialize_data(problem, data...; params...)
            result = Array(execute(problem, data...; args...))
            foreach(CUDA.unsafe_free!, data)
            return all(isapprox.(result, reference; rtol = sqrt(eps(Float16))))
        end
        # (each combination of contraction, block and kernel once, with the operators, edges and
        # layouts in turn; GK_TEST_ALL_BLOCKS=1: with all of them)
        variants = [(o, e, c) for c in (true, false) for e in ("pad", "partial", "partialk") for o in operators]
        all_variants = get(ENV, "GK_TEST_ALL_BLOCKS", "0") == "1"
        ran, turn = Ref(0), Ref(0)
        @testcase "$name, $(block_shape), $warps warps, $kname" for (name, extents, perms...) in contractions,
                (block_shape, warps) in blocks, (kname, kernel) in kernels
            turn[] += 1
            for offset in (all_variants ? eachindex(variants) : (5turn[], 5turn[] + 7))
                (operator, op_shape), EDGE, col_major = variants[mod1(offset, length(variants))]
                r = right(name, extents, perms, block_shape, warps, operator, op_shape, kernel, EDGE, col_major)
                r === nothing && continue
                @test r
                ran[] += 1
            end
        end
        @testcase "most of those configurations ran" begin
            @test ran[] >= 50
        end
    end
end
