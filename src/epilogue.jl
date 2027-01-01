export Epilogue
module Epilogue

using CUDA
using GemmKernels
using GemmKernels: CTASwizzle, Operator
using GemmKernels.Tiling
using LLVMLoopInfo: @loopinfo

# ----------------
# Default epilogue
# ----------------

struct Default end

@inline function (ep::Default)(conf::GemmKernels.Config, d, shmem_d, transform)
    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    # Cooperatively store a block_shape.M x block_shape.N tile of D from shared to global memory within one threadblock
    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block, conf.is_cd_col_major)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32, conf.is_cd_col_major)
            x = @inbounds Layout.load(conf.shared_d_layout, shmem_d, thread_tile)
            x = transform(x, thread_tile)
            @inbounds Layout.store!(conf.global_d_layout, d, x, translate_base(thread_tile, (M = block_i, N = block_j)))
        end
    end
end

# -------------
# Bias epilogue
# -------------

struct Bias{B}
    bias_pointer::B
end

@inline function apply_bias(x, bias_pointer::CuPtr{Float32}, thread_tile)
    dev_ptr = reinterpret(Core.LLVMPtr{Float32, AS.Global}, bias_pointer)

    # Load bias value for this column
    col = thread_tile.index.N + 1
    b = unsafe_load(dev_ptr, col)

    return ntuple(k -> VecElement{Float32}(x[k].value + b), Val(4))
end

@inline function (ep::Bias{B})(conf::GemmKernels.Config, d, shmem_d, transform) where {B}
    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    # Cooperatively store a block_shape.M x block_shape.N tile of D from shared to global memory within one threadblock
    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32)
            x = @inbounds Layout.load(conf.shared_d_layout, shmem_d, thread_tile)
            x = apply_bias(x, ep.bias_pointer, translate_base(thread_tile, (M = block_i, N = block_j)))
            x = transform(x, thread_tile)
            @inbounds Layout.store!(conf.global_d_layout, d, x, translate_base(thread_tile, (M = block_i, N = block_j)))
        end
    end
end


# ------------------
# Split-K reduction
# ------------------

# Split-K: the grid has `S` thread blocks per output tile (blockIdx().z), each of which
# computes the product over its own part of the K dimension. Each block writes its partial
# tile, as it is laid out in shared memory, to a workspace in global memory, and counts the
# finished parts of its tile with an atomic counter. The block that finishes last combines the
# S partial tiles as the operator says (Operator.combine_parts: a sum, or a maximum for
# (+, max)), always in the order of their part (so the result does not depend on the order in
# which blocks finish), resets the counter for the next launch, and runs the `inner` epilogue
# on the result.
#
# Use with `plan_matmul(...; split_k = S)`, which wraps the epilogue and allocates the
# workspace (S partial tiles per output tile) and the counters (one per output tile) when
# the plan is first executed. Here, the pointers are still null.
struct SplitK{S, T, E}
    workspace::CuPtr{T}
    counters::CuPtr{Int32}
    inner::E
end

SplitK{S, T}(inner) where {S, T} = SplitK{S, T, typeof(inner)}(CuPtr{T}(0), CuPtr{Int32}(0), inner)

# The number of parts the K dimension is split into (1 for any other epilogue).
split_count(::SplitK{S}) where {S} = S
split_count(_) = 1

@inline function (ep::SplitK{S, T})(conf::GemmKernels.Config, d, shmem_d, transform) where {S, T}
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)
    tiles_m = cld(conf.matmul_shape.M, conf.block_shape.M)
    tile = (block_j ÷ conf.block_shape.N) * tiles_m + block_i ÷ conf.block_shape.M   # 0-based
    part = blockIdx().z - 1                                                         # 0-based

    n = length(shmem_d)
    base = tile * S * n
    workspace = reinterpret(Core.LLVMPtr{T, AS.Global}, ep.workspace)
    counter = reinterpret(Core.LLVMPtr{Int32, AS.Global}, ep.counters) + tile * sizeof(Int32)

    # store this part of the tile
    i = Int(threadIdx().x)
    while i <= n
        @inbounds unsafe_store!(workspace, shmem_d[i], base + part * n + i)
        i += Int(blockDim().x)
    end
    threadfence()
    sync_threads()

    # count the finished parts; the block that finishes the last one does the reduction
    is_last = false
    if threadIdx().x == 1
        is_last = CUDA.atomic_add!(counter, Int32(1)) == Int32(S - 1)
    end
    sync_threads_or(is_last) || return
    threadfence()

    i = Int(threadIdx().x)
    while i <= n
        acc = Operator.neutral_element(conf.operator, T)
        for p in 0:S-1
            acc = Operator.combine_parts(conf.operator, acc, unsafe_load(workspace, base + p * n + i))
        end
        @inbounds shmem_d[i] = acc
        i += Int(blockDim().x)
    end
    threadIdx().x == 1 && unsafe_store!(counter, Int32(0))
    sync_threads()

    ep.inner(conf, d, shmem_d, transform)
end

# Split-K whose parts are combined by a second kernel (`plan_matmul(...; split_reduce = :launch)`).
# With `SplitK`, one thread block per output tile combines all of its parts. With few output tiles in
# many parts, that is all of the reduction on a few SMs while the others wait: a tile of 160 x 160
# in 27 parts is 2.8 MB. Here, every block of the first launch only stores its partial tile, and
# `splitk_reduce` then combines the parts, with `R` thread blocks per output tile, so that all SMs
# take part. The parts are combined in the same order as by `SplitK`.
struct SplitKStore{S, T, E}
    workspace::CuPtr{T}
    inner::E
end

SplitKStore{S, T}(inner) where {S, T} = SplitKStore{S, T, typeof(inner)}(CuPtr{T}(0), inner)

split_count(::SplitKStore{S}) where {S} = S

@inline function (ep::SplitKStore{S, T})(conf::GemmKernels.Config, d, shmem_d, transform) where {S, T}
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)
    tiles_m = cld(conf.matmul_shape.M, conf.block_shape.M)
    tile = (block_j ÷ conf.block_shape.N) * tiles_m + block_i ÷ conf.block_shape.M   # 0-based
    n = length(shmem_d)
    base = (tile * S + blockIdx().z - 1) * n
    workspace = reinterpret(Core.LLVMPtr{T, AS.Global}, ep.workspace)

    i = Int(threadIdx().x)
    while i <= n
        @inbounds unsafe_store!(workspace, shmem_d[i], base + i)
        i += Int(blockDim().x)
    end
    return
end

# The second kernel: D = the transform of the S partial tiles combined. blockIdx().x is the output
# tile, blockIdx().y which of the R shares of it this block does: the copies to D of a warp are
# divided among 32 R threads instead of 32.
function splitk_reduce(conf::GemmKernels.Config, ep::SplitKStore{S, T}, d, transform, ::Val{R}) where {S, T, R}
    tile = Int(blockIdx().x) - 1   # 0-based
    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1 + 32 * (blockIdx().y - 1)

    tiles_m = cld(conf.matmul_shape.M, conf.block_shape.M)
    block_i = (tile % tiles_m) * conf.block_shape.M
    block_j = (tile ÷ tiles_m) * conf.block_shape.N
    block_tile = Tile(conf.block_shape)
    size_ = Layout.physical_size(conf.shared_d_layout, block_tile.MN.size)
    n = prod(size_)
    workspace = reinterpret(Core.LLVMPtr{T, AS.Global}, ep.workspace)

    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block, conf.is_cd_col_major)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32 * R, conf.is_cd_col_major)
            parts = ntuple(Val(S)) do p
                Base.@_inline_meta
                part = CuDeviceArray{T, length(size_), AS.Global}(workspace + (tile * S + p - 1) * n * sizeof(T), size_)
                @inbounds Layout.load(conf.shared_d_layout, part, thread_tile)
            end
            x = transform(combine_all(conf.operator, parts), thread_tile)
            @inbounds Layout.store!(conf.global_d_layout, d, x, translate_base(thread_tile, (M = block_i, N = block_j)))
        end
    end
    return
end

@inline combine(op::Type, x::VecElement, y::VecElement) = VecElement(Operator.combine_parts(op, x.value, y.value))
@inline combine(op::Type, x::Tuple, y::Tuple) = ntuple(i -> combine(op, x[i], y[i]), Val(length(x)))
@inline combine(op::Type, x, y) = Operator.combine_parts(op, x, y)
@generated function combine_all(::Type{O}, parts::NTuple{S, Any}) where {O, S}
    ex = foldl((x, p) -> :(combine(O, $x, parts[$p])), 2:S; init = :(parts[1]))
    return :(Base.@_inline_meta; $ex)
end

# how many blocks share the reduction of an output tile: about one block per SM in total
reduce_shares(tiles, sms) = clamp(cld(sms, tiles), 1, 16)

end
