export Kernel
module Kernel

using CUDA
using GemmKernels
using GemmKernels.Tiling
using GemmKernels: LocalArray, @immutable, CTASwizzle, AsyncCopy
using LLVMLoopInfo: @loopinfo

# The K range [k_begin, k_end) of the product that this thread block computes: all of it, or
# with split-K (Epilogue.SplitK, blockIdx().z selects the part), an equal number of K-tiles
# per part, with fewer (possibly none) in the last parts. Without split-K this folds to the
# constant range (0, K), so those kernels are unchanged.
@inline function k_range(conf, epilogue)
    parts = Epilogue.split_count(epilogue)
    parts == 1 && return 0, conf.matmul_shape.K
    k_tiles = cld(conf.matmul_shape.K, conf.block_shape.K)   # (partial K tiles: K need not be a multiple)
    per_part = cld(k_tiles, parts)
    part = Int(blockIdx().z) - 1
    return min(part * per_part, k_tiles) * conf.block_shape.K,
           min((part + 1) * per_part, k_tiles) * conf.block_shape.K
end

# With split-K, only the first part adds C: the other parts start from the operator's neutral
# element (zero; for (+, max) the smallest value).
@inline function c_for_this_part(frag, tile, epilogue, ::Type{O}) where {O}
    Epilogue.split_count(epilogue) == 1 && return frag
    return blockIdx().z == 1 ? frag :
           Transform.Elementwise(x -> Operator.neutral_element(O, typeof(x)))(frag, tile)
end

# The barriers around C's trip through shared memory. With β = 0, C's shared layout is
# Layout.Zero: its stores do nothing and its loads return zeros, so there is nothing to wait
# for, and the barriers would stand back to back at the kernel's start (two per slice).
@inline sync_c(::Type{<:Layout.Zero}) = nothing
@inline sync_c(::Type) = sync_threads()

# The main loop over K of a kernel: `@loopinfo unroll` (LLVM unrolls it as far as its threshold
# allows) for the tensor-core operators, but kept rolled (`unrollcount=1`) for the CUDA-core
# ones (Operator.GeneralFPUOp, e.g. the (+, max) contraction). With counted tile loops (Tiling,
# 11 December 2026) their loop body is straight-line code of some 1,200 instructions per K-tile,
# and LLVM unrolled the K loop over all of a small K (TCCG TC1: 10 K-tiles, 13,000 lines of PTX),
# which ptxas compiled with 40 registers and 7-11 KB of local memory per thread, 10-100 times
# slower than the same kernel with the K loop rolled (RTX 6000 Ada, p193 and p195, 21 December
# 2026). The condition is a constant of the kernel's type, so only one loop is compiled.
@inline unroll_main_loop(::Type{<:Operator.GeneralFPUOp}) = false
@inline unroll_main_loop(::Type) = true
macro mainloop(conf, ex)
    unrolled = Expr(:macrocall, Symbol("@loopinfo"), __source__, :unroll, deepcopy(ex))
    rolled = Expr(:macrocall, Symbol("@loopinfo"), __source__, :(unrollcount = 1), deepcopy(ex))
    esc(:(if $unroll_main_loop($conf.operator)
              $unrolled
          else
              $rolled
          end))
end

function matmul_singlestage(conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue)
    run_kernel(matmul_singlestage, Val(1), Val(:slice), conf, a, b, c, d,
               transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
               transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
               epilogue)
end

# the kernel, with C and D passed through shared memory whole (SLICES = 1) or directly between
# the registers and global memory (SLICES = 0, see matmul_direct)
@inline function run_kernel(::typeof(matmul_singlestage), ::Val{SLICES}, ::Val{COPIES}, conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue) where {SLICES, COPIES}
    # Calculate the number of fragments needed to fully cover a warp tile
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    if SLICES == 1
    # (1) Cooperatively load a block_shape.M x block_shape.N tile of C from global to shared memory within one threadblock
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, block_tile.MN.size))

    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32)
            x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
            x = transf_gl2sh_c(x, thread_tile)
            @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, thread_tile)
        end
    end

    sync_c(conf.shared_c_layout)

    # (2) Load a compute_warp.M x compute_warp.N tile of C from shared memory into registers
    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, tile), tile), tile, epilogue, conf.operator)
        end
    end

    sync_c(conf.shared_c_layout)
    else
        # (1, 2) C from global memory straight into registers (see matmul_direct)
        c_frags = load_c_direct(conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue, block_i, block_j,
                                @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    end

    # (3) Compute a block_shape.M x block_shape.N x block_shape.K matrix product within one threadblock
    shmem_a = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_a_layout), Layout.physical_size(conf.shared_a_layout, block_tile.MK.size))
    shmem_b = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_b_layout), Layout.physical_size(conf.shared_b_layout, block_tile.KN.size),
                                  length(shmem_a) * sizeof(Layout.eltype(conf.shared_a_layout)))

    k_begin, k_end = k_range(conf, epilogue)
    @mainloop conf for block_k = k_begin : block_tile.size.K : k_end - 1
        if Layout.threadblock_condition(conf.global_a_layout, conf.global_b_layout, block_i, block_j, block_k, block_tile)
            # (3.1) Cooperatively load a block_shape.M x block_shape.K tile of A from global to shared memory within one threadblock
            @tileloop conf for warp_tile = parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major)
                @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major)
                    x = @inbounds Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = block_k)))
                    x = transf_gl2sh_a(x, thread_tile)
                    @inbounds Layout.store!(conf.shared_a_layout, shmem_a, x, thread_tile)
                end
            end

            # (3.2) Cooperatively load a block_shape.K x block_shape.N tile of B from global to shared memory within one threadblock
            @tileloop conf for warp_tile = parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major)
                @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major)
                    x = @inbounds Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = block_k, N = block_j)))
                    x = transf_gl2sh_b(x, thread_tile)
                    @inbounds Layout.store!(conf.shared_b_layout, shmem_b, x, thread_tile)
                end
            end

            sync_threads()

            # (3.3) Calculate a compute_warp.M x compute_warp.N tile of D, using a compute_warp.M x compute_warp.N x compute_warp.K operation
            @tileloop conf for warp_tile = parallelise(block_tile, Tile(conf.compute_warp), warpId, conf.warps_per_block)
                # (3.3.1) Load a compute_warp.M x compute_warp.K tile of A from shared memory into registers
                a_frags = LocalArray{Tuple{num_fragments_m}, Operator.fragtype_a(conf.operator, conf.shared_a_layout)}(undef)

                @loopinfo unrollfull for i = 1 : num_fragments_m
                    a_tile = translate_offset(warp_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
                    @inbounds @immutable a_frags[i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, shmem_a, a_tile), a_tile)
                end

                # (3.3.2) Load a compute_warp.K x compute_warp.N tile of B from shared memory into registers
                b_frags = LocalArray{Tuple{num_fragments_n}, Operator.fragtype_b(conf.operator, conf.shared_b_layout)}(undef)

                @loopinfo unrollfull for j = 1 : num_fragments_n
                    b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                    @inbounds @immutable b_frags[j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, shmem_b, b_tile), b_tile)
                end

                # (3.3.3) Compute a compute_warp.M x compute_warp.N x compute_warp.K matrix product within one warp
                @loopinfo unrollfull for i = 1 : num_fragments_m
                    @loopinfo unrollfull for j = 1 : num_fragments_n
                        @inbounds @immutable c_frags[i, j] = Operator.mma(conf.operator, a_frags[i], b_frags[j], c_frags[i, j])
                    end
                end
            end
        end

        sync_threads()
    end

    if SLICES == 1
    # (4) Store the compute_warp.M x compute_warp.N tile of D from registers to shared memory
    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, block_tile.MN.size))

    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), tile)
        end
    end

    sync_threads()

    # (5) Run the epilogue
    epilogue(conf, d, shmem_d, transf_sh2gl_d)
    else
        # (4, 5) D from the registers straight to global memory (see matmul_direct)
        store_d_direct(conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d, block_i, block_j,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    end

    return
end

function shmem_size(@nospecialize(conf::GemmKernels.Config), ::typeof(matmul_singlestage))
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    size_c = sizeof(Layout.eltype(conf.shared_c_layout)) *
             prod(Layout.physical_size(conf.shared_c_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    size_d = sizeof(Layout.eltype(conf.shared_d_layout)) *
             prod(Layout.physical_size(conf.shared_d_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    max(size_c, size_a + size_b, size_d)
end

# --------------------------------------------------------------------
# Single-stage kernel with C and D sliced through shared memory
# --------------------------------------------------------------------

# matmul_singlestage passes the whole block tile of C and of D through shared memory, in the
# accumulator type (Float32): 64 KiB for a 128 x 128 tile, all that an RTX 2080 Ti gives a
# block, so one block per SM, and 128 KiB for 256 x 128, which no GPU allows. cuBLAS's kernels
# for these GEMMs use such tiles (256 x 128 x 32 on the RTX 2080 Ti, 128 x 128 x 32 on the
# RTX 4070, for TCCG TC12 and TC20) and write D through a smaller buffer. This variant does the
# same: it passes C and D through shared memory in `SLICES` slices along N, each
# block_shape.M x (block_shape.N / SLICES), in turn. Warps store (or load) the fragments that
# lie in the current slice; then all threads copy the slice to global memory (or from it),
# as the default epilogue does with the whole tile. The main loop is that of
# matmul_singlestage. Element-wise transforms are applied where the other kernels apply them.
#
# Use as `kernel = Kernel.matmul_singlestage_sliced(slices)`. Requirements (checked by
# `check_kernel`): block_shape.N / slices a multiple of the operator's N (so that every
# fragment lies in one slice) and of the thread tiles of C and D, the default epilogue, and
# no split-K.

struct MatmulSinglestageSliced{Slices, Copies} end

function matmul_singlestage_sliced(slices::Integer = 2; copies::Symbol = SLICE_COPIES[])
    1 ≤ slices ≤ 64 && ispow2(slices) || throw(ArgumentError("The number of slices must be a power of two between 1 and 64"))
    copies in (:block, :slice, :interleaved) ||
        throw(ArgumentError("copies must be :block, :slice or :interleaved, not $(repr(copies))"))
    return MatmulSinglestageSliced{Int(slices), copies}()
end

slice_count(::MatmulSinglestageSliced{SLICES}) where {SLICES} = SLICES

@inline tile_n(tile) = tile.index.N

# How the sliced kernels pass C and D through shared memory, slice by slice (`copies`):
#   :block        slice s is columns s W to (s + 1) W - 1 of the block tile (W = block_shape.N /
#                 SLICES); the copies between shared and global memory iterate over the copy tiles
#                 of the whole block tile, as the unsliced kernels do, and skip those outside the
#                 slice, so (SLICES - 1) / SLICES of their iterations do nothing;
#   :slice        the same slices, but the copies iterate over the slice only, in warp tiles of as
#                 many elements as mem_cd_warp, laid out within the slice as mem_cd_warp is within
#                 the block tile (adjacent_elements);
#   :interleaved  slice s is the s-th of SLICES equal parts (along N) of every warp's tile, so that
#                 every warp stores (or loads) fragments in every slice; the copies iterate over
#                 the slice, as with :slice, and map its columns to the block tile's.
# With :block and :slice, a warp's tile lies wholly in one slice where its N is at most W: then
# only the warps with that slice's columns store their fragments to shared memory, while the
# others wait at the barrier. In the p14 profiles of TCCG TC9's best kernel on the RTX 2080 Ti
# (singlestage_sliced_4: 2 x 4 warps of 32 columns, 4 slices of 32), the epilogue took 46% of the
# stall samples, a third of them at barriers; :slice cut the epilogue's instructions by a quarter
# but made TC9 only 0.9% faster (p16). Where a scheme doesn't fit the configuration, :block (see
# slice_scheme).

# the scheme a sliced kernel uses (see above): Val(COPIES), or Val(:block) where it doesn't fit
@inline slice_scheme(conf, ::Val{SLICES}, ::Val{COPIES}) where {SLICES, COPIES} =
    slice_scheme(Val(COPIES), Val(SLICES), Val(conf.block_shape.M), Val(conf.block_shape.N),
                 Val(conf.compute_warp.N), Val(conf.compute_op_shape.N), Val(conf.mem_cd_warp),
                 Val(conf.mem_cd_thread), Val(conf.is_cd_col_major), Val(conf.warps_per_block))

@generated function slice_scheme(::Val{COPIES}, ::Val{SLICES}, ::Val{BM}, ::Val{BN}, ::Val{WN}, ::Val{OPN},
                                 ::Val{mem_warp}, ::Val{mem_thread}, ::Val{col_major}, ::Val{WARPS}) where
                                 {COPIES, SLICES, BM, BN, WN, OPN, mem_warp, mem_thread, col_major, WARPS}
    COPIES === :block && return :(Val(:block))
    slice_warp_shape(BM, BN ÷ SLICES, mem_warp, mem_thread, col_major, WARPS) === nothing && return :(Val(:block))
    if COPIES === :interleaved
        part = WN ÷ SLICES
        (BN % WN == 0 && WN % SLICES == 0 && part % OPN == 0 && part % mem_thread.N == 0) ||
            return :(Val(:block))
    end
    return :(Val($(QuoteNode(COPIES))))
end

# the shape of the warp tiles of the copies of a slice (:slice, :interleaved), or nothing where
# none fits
function slice_warp_shape(BM, W, mem_warp, mem_thread, col_major, warps)
    n = mem_warp.M * mem_warp.N
    # as get_config lays mem_cd_warp out within the block tile
    shape = GemmKernels.adjacent_elements(n, (M = BM, N = W), col_major)
    shape.M * shape.N == n && BM % shape.M == 0 && W % shape.N == 0 &&
        shape.M % mem_thread.M == 0 && shape.N % mem_thread.N == 0 || return nothing
    # (a slice may have fewer warp tiles than the block has warps)
    shares_evenly((BM ÷ shape.M, W ÷ shape.N), warps) &&
        shares_evenly((shape.M ÷ mem_thread.M, shape.N ÷ mem_thread.N), 32) || return nothing
    return shape
end

# the warp tile of the copies of a slice, or nothing (copies = :block, or where none fits)
@generated function slice_warp_tile(::Val{COPIES}, ::Val{BM}, ::Val{W}, ::Val{mem_warp}, ::Val{mem_thread},
                                    ::Val{col_major}, ::Val{WARPS}) where {COPIES, BM, W, mem_warp, mem_thread, col_major, WARPS}
    COPIES === :block && return :(nothing)
    shape = slice_warp_shape(BM, W, mem_warp, mem_thread, col_major, WARPS)
    shape === nothing && return :(nothing)
    return :(Tile($shape))
end

# The copy tiles of C and D for slice s that the warp copies, and whether the caller must skip
# those outside the slice (:block). Each is a tile of the block tile (:block, :slice) or of the
# slice (:interleaved); copy_block_tile and copy_shared_tile map it to the block tile and to the
# slice in shared memory.
@inline function slice_copy_tiles(::Val{:block}, conf, ::Val{SLICES}, s, warpId) where {SLICES}
    return parallelise(Tile(conf.block_shape).MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block, conf.is_cd_col_major), true
end
@inline function slice_copy_tiles(::Val{SCHEME}, conf, ::Val{SLICES}, s, warpId) where {SCHEME, SLICES}
    W = conf.block_shape.N ÷ SLICES
    warp = slice_warp_tile(Val(:slice), Val(conf.block_shape.M), Val(W), Val(conf.mem_cd_warp),
                           Val(conf.mem_cd_thread), Val(conf.is_cd_col_major), Val(conf.warps_per_block))
    slice = Tile((M = conf.block_shape.M, N = W))
    SCHEME === :slice && (slice = translate_offset(slice, (M = 0, N = s * W)))
    return parallelise(slice, warp, warpId, conf.warps_per_block, conf.is_cd_col_major), false
end

@inline copy_block_tile(::Val{SCHEME}, conf, ::Val{SLICES}, s, tile) where {SCHEME, SLICES} = tile
@inline function copy_block_tile(::Val{:interleaved}, conf, ::Val{SLICES}, s, tile) where {SLICES}
    WN = conf.compute_warp.N
    part = WN ÷ SLICES
    k = tile_n(tile) ÷ part   # the warp column whose part of the slice this is
    return translate_offset(tile, (M = 0, N = k * (WN - part) + s * part))
end

@inline copy_shared_tile(::Val{SCHEME}, conf, ::Val{SLICES}, s, tile) where {SCHEME, SLICES} =
    translate_offset(tile, (M = 0, N = -s * (conf.block_shape.N ÷ SLICES)))
@inline copy_shared_tile(::Val{:interleaved}, conf, ::Val{SLICES}, s, tile) where {SLICES} = tile

# whether the fragment `tile` (the j-th along N of the warp's tile) lies in slice s, and where
# in the slice
@inline function fragment_in_slice(::Val{SCHEME}, conf, ::Val{SLICES}, s, j, tile) where {SCHEME, SLICES}
    W = conf.block_shape.N ÷ SLICES
    return s * W <= tile_n(tile) < (s + 1) * W
end
@inline fragment_in_slice(::Val{:interleaved}, conf, ::Val{SLICES}, s, j, tile) where {SLICES} =
    ((j - 1) * conf.compute_op_shape.N) ÷ (conf.compute_warp.N ÷ SLICES) == s

@inline fragment_to_slice(::Val{SCHEME}, conf, ::Val{SLICES}, s, tile) where {SCHEME, SLICES} =
    translate_offset(tile, (M = 0, N = -s * (conf.block_shape.N ÷ SLICES)))
@inline function fragment_to_slice(::Val{:interleaved}, conf, ::Val{SLICES}, s, tile) where {SLICES}
    WN = conf.compute_warp.N
    part = WN ÷ SLICES
    k = tile_n(tile) ÷ WN     # the warp column
    return translate_offset(tile, (M = 0, N = k * (part - WN) - s * part))
end

# the scheme of new sliced kernels (see above): :block (the default), :slice or :interleaved.
# Re-timing the p12 sweep's best configurations of all 48 TCCG contractions with :block and
# :slice (p16, 4 December 2026): :slice was not faster on the whole (geometric mean -0.8% on the
# RTX 2080 Ti, -0.3% on the RTX 4070, over the TCs whose best kernel is sliced), 3-7% faster for
# TC36, TC42, TC45 and TC48, but 10% slower for TC11 and 37% for TC41 on the RTX 2080 Ti.
# Likewise :interleaved against :block (p17), on the TCs whose best configuration it applies to
# (28 on the RTX 2080 Ti, 19 on the RTX 4070): geometric mean +0.5% and 0.0%; 3-5% faster for
# TC42, TC45 and TC48, but 4.7% slower for TC9 on the RTX 2080 Ti (so the barrier stalls are not
# what limits its epilogue) and 2-3% slower for TC8, TC10 and TC11.
const SLICE_COPIES = Ref(:block)

function (kernel::MatmulSinglestageSliced{SLICES, COPIES})(conf::GemmKernels.Config, a, b, c, d,
                                                   transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                                                   transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                                                   epilogue) where {SLICES, COPIES}
    # Calculate the number of fragments needed to fully cover a warp tile
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)
    W = conf.block_shape.N ÷ SLICES
    scheme = slice_scheme(conf, Val(SLICES), Val(COPIES))

    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    # (1, 2) Load C, slice by slice: cooperatively from global to shared memory, then each warp
    #        loads the fragments of its tile that lie in this slice into registers
    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, (M = conf.block_shape.M, N = W)))

    @loopinfo unroll for s = 0 : SLICES - 1
        mem_tiles, skip = slice_copy_tiles(scheme, conf, Val(SLICES), s, warpId)
        @tileloop conf for mem_tile = mem_tiles
            @tileloop conf for copy_tile = parallelise(mem_tile, Tile(conf.mem_cd_thread), laneId, 32, conf.is_cd_col_major)
                if !skip || s * W <= tile_n(copy_tile) < (s + 1) * W
                    thread_tile = copy_block_tile(scheme, conf, Val(SLICES), s, copy_tile)
                    x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
                    x = transf_gl2sh_c(x, thread_tile)
                    @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, copy_shared_tile(scheme, conf, Val(SLICES), s, copy_tile))
                end
            end
        end

        sync_c(conf.shared_c_layout)

        @loopinfo unrollfull for i = 1 : num_fragments_m
            @loopinfo unrollfull for j = 1 : num_fragments_n
                tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
                if fragment_in_slice(scheme, conf, Val(SLICES), s, j, tile)
                    in_slice = fragment_to_slice(scheme, conf, Val(SLICES), s, tile)
                    @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, in_slice), tile), tile, epilogue, conf.operator)
                end
            end
        end

        sync_c(conf.shared_c_layout)
    end

    # (3) Compute a block_shape.M x block_shape.N x block_shape.K matrix product within one threadblock
    shmem_a = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_a_layout), Layout.physical_size(conf.shared_a_layout, block_tile.MK.size))
    shmem_b = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_b_layout), Layout.physical_size(conf.shared_b_layout, block_tile.KN.size),
                                  length(shmem_a) * sizeof(Layout.eltype(conf.shared_a_layout)))

    k_begin, k_end = k_range(conf, epilogue)
    @mainloop conf for block_k = k_begin : block_tile.size.K : k_end - 1
        if Layout.threadblock_condition(conf.global_a_layout, conf.global_b_layout, block_i, block_j, block_k, block_tile)
            # (3.1) Cooperatively load a block_shape.M x block_shape.K tile of A from global to shared memory within one threadblock
            @tileloop conf for warp_tile = parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major)
                @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major)
                    x = @inbounds Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = block_k)))
                    x = transf_gl2sh_a(x, thread_tile)
                    @inbounds Layout.store!(conf.shared_a_layout, shmem_a, x, thread_tile)
                end
            end

            # (3.2) Cooperatively load a block_shape.K x block_shape.N tile of B from global to shared memory within one threadblock
            @tileloop conf for warp_tile = parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major)
                @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major)
                    x = @inbounds Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = block_k, N = block_j)))
                    x = transf_gl2sh_b(x, thread_tile)
                    @inbounds Layout.store!(conf.shared_b_layout, shmem_b, x, thread_tile)
                end
            end

            sync_threads()

            # (3.3) Calculate a compute_warp.M x compute_warp.N tile of D, using a compute_warp.M x compute_warp.N x compute_warp.K operation
            @tileloop conf for warp_tile = parallelise(block_tile, Tile(conf.compute_warp), warpId, conf.warps_per_block)
                # (3.3.1) Load a compute_warp.M x compute_warp.K tile of A from shared memory into registers
                a_frags = LocalArray{Tuple{num_fragments_m}, Operator.fragtype_a(conf.operator, conf.shared_a_layout)}(undef)

                @loopinfo unrollfull for i = 1 : num_fragments_m
                    a_tile = translate_offset(warp_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
                    @inbounds @immutable a_frags[i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, shmem_a, a_tile), a_tile)
                end

                # (3.3.2) Load a compute_warp.K x compute_warp.N tile of B from shared memory into registers
                b_frags = LocalArray{Tuple{num_fragments_n}, Operator.fragtype_b(conf.operator, conf.shared_b_layout)}(undef)

                @loopinfo unrollfull for j = 1 : num_fragments_n
                    b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                    @inbounds @immutable b_frags[j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, shmem_b, b_tile), b_tile)
                end

                # (3.3.3) Compute a compute_warp.M x compute_warp.N x compute_warp.K matrix product within one warp
                @loopinfo unrollfull for i = 1 : num_fragments_m
                    @loopinfo unrollfull for j = 1 : num_fragments_n
                        @inbounds @immutable c_frags[i, j] = Operator.mma(conf.operator, a_frags[i], b_frags[j], c_frags[i, j])
                    end
                end
            end
        end

        sync_threads()
    end

    # (4, 5) Store D, slice by slice: each warp stores the fragments of its tile that lie in this
    #        slice to shared memory, then the threads cooperatively copy the slice to global memory
    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, (M = conf.block_shape.M, N = W)))

    @loopinfo unroll for s = 0 : SLICES - 1
        @loopinfo unrollfull for i = 1 : num_fragments_m
            @loopinfo unrollfull for j = 1 : num_fragments_n
                tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
                if fragment_in_slice(scheme, conf, Val(SLICES), s, j, tile)
                    in_slice = fragment_to_slice(scheme, conf, Val(SLICES), s, tile)
                    @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), in_slice)
                end
            end
        end

        sync_threads()

        mem_tiles, skip = slice_copy_tiles(scheme, conf, Val(SLICES), s, warpId)
        @tileloop conf for mem_tile = mem_tiles
            @tileloop conf for copy_tile = parallelise(mem_tile, Tile(conf.mem_cd_thread), laneId, 32, conf.is_cd_col_major)
                if !skip || s * W <= tile_n(copy_tile) < (s + 1) * W
                    thread_tile = copy_block_tile(scheme, conf, Val(SLICES), s, copy_tile)
                    x = @inbounds Layout.load(conf.shared_d_layout, shmem_d, copy_shared_tile(scheme, conf, Val(SLICES), s, copy_tile))
                    x = transf_sh2gl_d(x, thread_tile)
                    @inbounds Layout.store!(conf.global_d_layout, d, x, translate_base(thread_tile, (M = block_i, N = block_j)))
                end
            end
        end

        sync_threads()
    end

    return
end

function shmem_size(@nospecialize(conf::GemmKernels.Config), kernel::MatmulSinglestageSliced)
    W = conf.block_shape.N ÷ slice_count(kernel)
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    size_c = sizeof(Layout.eltype(conf.shared_c_layout)) *
             prod(Layout.physical_size(conf.shared_c_layout, (; conf.block_shape.M, N = W)))
    size_d = sizeof(Layout.eltype(conf.shared_d_layout)) *
             prod(Layout.physical_size(conf.shared_d_layout, (; conf.block_shape.M, N = W)))
    max(size_c, size_a + size_b, size_d)
end

function matmul_pipelined(conf::GemmKernels.Config, a, b, c, d,
                          transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                          transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                          epilogue)
    run_kernel(matmul_pipelined, Val(1), Val(:slice), conf, a, b, c, d,
               transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
               transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
               epilogue)
end

# the kernel, with C and D passed through shared memory whole (SLICES = 1) or in slices (see
# matmul_sliced)
@inline function run_kernel(::typeof(matmul_pipelined), ::Val{SLICES}, ::Val{COPIES}, conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue) where {SLICES, COPIES}
    # Calculate the number of fragments needed to fully cover a warp tile
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    if SLICES == 1
    # (1) Cooperatively load a block_shape.M x block_shape.N tile of C from global to shared memory within one threadblock
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, block_tile.MN.size))

    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32)
            x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
            x = transf_gl2sh_c(x, thread_tile)
            @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, thread_tile)
        end
    end

    sync_c(conf.shared_c_layout)

    # (2) Load a compute_warp.M x compute_warp.N tile of C from shared memory into registers
    warp_tile = subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, tile), tile), tile, epilogue, conf.operator)
        end
    end

    sync_c(conf.shared_c_layout)
    elseif SLICES == 0
        # (1, 2) C from global memory straight into registers (see matmul_direct)
        c_frags = load_c_direct(conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue, block_i, block_j,
                                @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (1, 2) C, slice by slice (see matmul_sliced)
        warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)
        c_frags = load_c_sliced(Val(SLICES), Val(COPIES), conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue,
                                block_i, block_j, warpId, laneId, warp_tile)
    end

    # (3) Compute a block_shape.M x block_shape.N x block_shape.K matrix product within one threadblock
    shmem_a = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_a_layout), Layout.physical_size(conf.shared_a_layout, block_tile.MK.size))
    shmem_b = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_b_layout), Layout.physical_size(conf.shared_b_layout, block_tile.KN.size),
                                  length(shmem_a) * sizeof(Layout.eltype(conf.shared_a_layout)))

    # Sizes of a_fragment and b_fragment
    a_frag_i = (block_tile.size.M * block_tile.size.K) ÷ (conf.mem_a_warp.M * conf.mem_a_warp.K * conf.warps_per_block)
    a_frag_j = (conf.mem_a_warp.M * conf.mem_a_warp.K) ÷ (conf.mem_a_thread.M * conf.mem_a_thread.K * 32)
    b_frag_i = (block_tile.size.K * block_tile.size.N) ÷ (conf.mem_b_warp.K * conf.mem_b_warp.N * conf.warps_per_block)
    b_frag_j = (conf.mem_b_warp.K * conf.mem_b_warp.N) ÷ (conf.mem_b_thread.K * conf.mem_b_thread.N * 32)

    a_fragment = LocalArray{Tuple{a_frag_i, a_frag_j}, Layout.fragtype(conf.global_a_layout, conf.mem_a_thread)}(undef)
    b_fragment = LocalArray{Tuple{b_frag_i, b_frag_j}, Layout.fragtype(conf.global_b_layout, conf.mem_b_thread)}(undef)

    a_frags = LocalArray{Tuple{2, num_fragments_m}, Operator.fragtype_a(conf.operator, conf.shared_a_layout)}(undef)
    b_frags = LocalArray{Tuple{2, num_fragments_n}, Operator.fragtype_b(conf.operator, conf.shared_b_layout)}(undef)

    warp_tile_mn = subdivide(block_tile, Tile(conf.compute_warp), warpId, conf.warps_per_block)

    # this block's part of K (all of it without split-K); the loads below stay inside it, and a
    # part without K-tiles loads nothing (its products stay those of C, or zero)
    k_begin, k_end = k_range(conf, epilogue)

    # ld.global(k_begin : k_begin + block_shape.K)
    if k_begin < k_end
    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
            @inbounds @immutable a_fragment[i,j] = Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = k_begin)))
        end
    end

    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
            @inbounds @immutable b_fragment[i,j] = Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = k_begin, N = block_j)))
        end
    end
    end

    # st.shared()
    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
            x = transf_gl2sh_a(@inbounds(a_fragment[i, j]), thread_tile)
            @inbounds Layout.store!(conf.shared_a_layout, shmem_a, x, thread_tile)
        end
    end

    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
            x = transf_gl2sh_b(@inbounds(b_fragment[i, j]), thread_tile)
            @inbounds Layout.store!(conf.shared_b_layout, shmem_b, x, thread_tile)
        end
    end

    sync_threads()

    # ld.shared(0 : compute_op_shape.K, stage = 1)
    warp_tile = translate_offset(warp_tile_mn, (M = 0, N = 0, K = 0))

    @loopinfo unrollfull for i = 1 : num_fragments_m
        a_tile = translate_offset(warp_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
        @inbounds @immutable a_frags[1, i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, shmem_a, a_tile), a_tile)
    end

    @loopinfo unrollfull for j = 1 : num_fragments_n
        b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
        @inbounds @immutable b_frags[1, j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, shmem_b, b_tile), b_tile)
    end

    # ld.global(k_begin + block_shape.K : k_begin + 2 * block_shape.K)
    if k_begin + block_tile.size.K < k_end
    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
            @inbounds @immutable a_fragment[i, j] = Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = k_begin + block_tile.size.K)))
        end
    end

    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
            @inbounds @immutable b_fragment[i, j] = Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = k_begin + block_tile.size.K, N = block_j)))
        end
    end
    end

    @loopinfo unrollcount=1 for block_k = k_begin : block_tile.size.K : k_end - 1
        @loopinfo unrollfull for i = 1 : block_tile.size.K ÷ conf.compute_op_shape.K
            local warp_k = (i - 1) * conf.compute_op_shape.K
            cur_stage = mod1(i, 2)
            nxt_stage = mod1(i + 1, 2)

            if i == block_tile.size.K ÷ conf.compute_op_shape.K # last iteration
                sync_threads()

                # st.shared()
                @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
                    @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
                        x = transf_gl2sh_a(@inbounds(a_fragment[i, j]), thread_tile)
                        @inbounds Layout.store!(conf.shared_a_layout, shmem_a, x, thread_tile)
                    end
                end

                @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
                    @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
                        x = transf_gl2sh_b(@inbounds(b_fragment[i, j]), thread_tile)
                        @inbounds Layout.store!(conf.shared_b_layout, shmem_b, x, thread_tile)
                    end
                end

                sync_threads()

                # avoid out of bounds access for global memory
                if block_k < (k_end - 2 * block_tile.size.K)
                    # ld.global(block_k + 2 * block_shape.K : block_k + 3 * block_shape.K)
                    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
                        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
                            @inbounds @immutable a_fragment[i, j] = Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = block_k + 2 * block_tile.size.K)))
                        end
                    end

                    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
                        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
                            @inbounds @immutable b_fragment[i, j] = Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = block_k + 2 * block_tile.size.K, N = block_j)))
                        end
                    end
                end
            end

            # ld.shared((warp_k + compute_op_shape.K) % block_shape.K, stage = nxt_stage)
            warp_tile = translate_offset(warp_tile_mn, (M = 0, N = 0, K = (warp_k + conf.compute_op_shape.K) % block_tile.size.K))

            @loopinfo unrollfull for i = 1 : num_fragments_m
                a_tile = translate_offset(warp_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
                @inbounds @immutable a_frags[nxt_stage, i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, shmem_a, a_tile), a_tile)
            end

            @loopinfo unrollfull for j = 1 : num_fragments_n
                b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                @inbounds @immutable b_frags[nxt_stage, j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, shmem_b, b_tile), b_tile)
            end

            # mma(cur_stage)
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @loopinfo unrollfull for j = 1 : num_fragments_n
                    @inbounds @immutable c_frags[i, j] = Operator.mma(conf.operator, a_frags[cur_stage, i], b_frags[cur_stage, j], c_frags[i, j])
                end
            end
        end

        # Every K-tile starts with stage 1, and the last step loaded the next K-tile's first
        # fragments into stage mod1(STEPS + 1, 2): stage 2 for an odd number of steps (a block
        # of 48 along K with operators of 16). Then move them into stage 1 (as the
        # double-buffered asynchronous kernel does).
        if isodd(block_tile.size.K ÷ conf.compute_op_shape.K)
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @inbounds @immutable a_frags[1, i] = a_frags[2, i]
            end
            @loopinfo unrollfull for j = 1 : num_fragments_n
                @inbounds @immutable b_frags[1, j] = b_frags[2, j]
            end
        end

        sync_threads()
    end

    if SLICES == 1
    # (4) Store the compute_warp.M x compute_warp.N tile of D from registers to shared memory
    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, block_tile.MN.size))

    warp_tile = subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), tile)
        end
    end

    sync_threads()

    # (5) Run the epilogue
    epilogue(conf, d, shmem_d, transf_sh2gl_d)
    elseif SLICES == 0
        # (4, 5) D from the registers straight to global memory (see matmul_direct)
        store_d_direct(conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d, block_i, block_j,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (4, 5) D, slice by slice (see matmul_sliced)
        store_d_sliced(Val(SLICES), Val(COPIES), conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d,
                       block_i, block_j, warpId, laneId,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    end

    return
end

function shmem_size(@nospecialize(conf::GemmKernels.Config), ::typeof(matmul_pipelined))
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    size_c = sizeof(Layout.eltype(conf.shared_c_layout)) *
             prod(Layout.physical_size(conf.shared_c_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    size_d = sizeof(Layout.eltype(conf.shared_d_layout)) *
             prod(Layout.physical_size(conf.shared_d_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    max(size_c, size_a + size_b, size_d)
end

function matmul_pipelined_ng(conf::GemmKernels.Config, a, b, c, d,
                             transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                             transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                             epilogue)
    run_kernel(matmul_pipelined_ng, Val(1), Val(:slice), conf, a, b, c, d,
               transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
               transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
               epilogue)
end

@inline function run_kernel(::typeof(matmul_pipelined_ng), ::Val{SLICES}, ::Val{COPIES}, conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue) where {SLICES, COPIES}
    # Calculate the number of fragments needed to fully cover a warp tile
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    if SLICES == 1
    # (1) Cooperatively load a block_shape.M x block_shape.N tile of C from global to shared memory within one threadblock
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, block_tile.MN.size))

    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32)
            x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
            x = transf_gl2sh_c(x, thread_tile)
            @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, thread_tile)
        end
    end

    sync_c(conf.shared_c_layout)

    # (2) Load a compute_warp.M x compute_warp.N tile of C from shared memory into registers
    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, tile), tile), tile, epilogue, conf.operator)
        end
    end

    sync_c(conf.shared_c_layout)
    elseif SLICES == 0
        # (1, 2) C from global memory straight into registers (see matmul_direct)
        c_frags = load_c_direct(conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue, block_i, block_j,
                                @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (1, 2) C, slice by slice (see matmul_sliced)
        warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)
        c_frags = load_c_sliced(Val(SLICES), Val(COPIES), conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue,
                                block_i, block_j, warpId, laneId, warp_tile)
    end

    # (3) Compute a block_shape.M x block_shape.N x block_shape.K matrix product within one threadblock
    shmem_a = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_a_layout), (Layout.physical_size(conf.shared_a_layout, block_tile.MK.size)..., 2))
    shmem_b = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_b_layout), (Layout.physical_size(conf.shared_b_layout, block_tile.KN.size)..., 2),
                                  length(shmem_a) * sizeof(Layout.eltype(conf.shared_a_layout)))

    # Sizes of a_fragment and b_fragment
    a_frag_i = (block_tile.size.M * block_tile.size.K) ÷ (conf.mem_a_warp.M * conf.mem_a_warp.K * conf.warps_per_block)
    a_frag_j = (conf.mem_a_warp.M * conf.mem_a_warp.K) ÷ (conf.mem_a_thread.M * conf.mem_a_thread.K * 32)
    b_frag_i = (block_tile.size.K * block_tile.size.N) ÷ (conf.mem_b_warp.K * conf.mem_b_warp.N * conf.warps_per_block)
    b_frag_j = (conf.mem_b_warp.K * conf.mem_b_warp.N) ÷ (conf.mem_b_thread.K * conf.mem_b_thread.N * 32)

    # Fragments to buffer the loads from global memory for A and B.
    a_fragment = LocalArray{Tuple{a_frag_i, a_frag_j}, Layout.fragtype(conf.global_a_layout, conf.mem_a_thread)}(undef)
    b_fragment = LocalArray{Tuple{b_frag_i, b_frag_j}, Layout.fragtype(conf.global_b_layout, conf.mem_b_thread)}(undef)

    # Fragments to buffer the loads from shared memory for A and B.
    a_frags = LocalArray{Tuple{2, num_fragments_m}, Operator.fragtype_a(conf.operator, conf.shared_a_layout)}(undef)
    b_frags = LocalArray{Tuple{2, num_fragments_n}, Operator.fragtype_b(conf.operator, conf.shared_b_layout)}(undef)

    warp_tile_mn = subdivide(block_tile, Tile(conf.compute_warp), warpId, conf.warps_per_block)

    # Prologue.

    # this block's part of K (all of it without split-K); the loads below stay inside it, and a
    # part without K-tiles loads nothing (its products stay those of C, or zero)
    k_begin, k_end = k_range(conf, epilogue)

    # ld_global(main_loop_it = 0)
    if k_begin < k_end
    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
            @inbounds @immutable a_fragment[i, j] = Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = k_begin)))
        end
    end

    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
            @inbounds @immutable b_fragment[i, j] = Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = k_begin, N = block_j)))
        end
    end
    end

    # st_shared(main_loop_it = 0)
    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
            x = transf_gl2sh_a(@inbounds(a_fragment[i, j]), thread_tile)
            @inbounds Layout.store!(conf.shared_a_layout, view(shmem_a, :, :, 1), x, thread_tile)
        end
    end

    @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
        @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
            x = transf_gl2sh_b(@inbounds(b_fragment[i, j]), thread_tile)
            @inbounds Layout.store!(conf.shared_b_layout, view(shmem_b, :, :, 1), x, thread_tile)
        end
    end

    sync_threads()

    # ld_shared(main_loop_it = 0, warp_mma_k = 0)
    warp_mma_k = 0
    warp_k = warp_mma_k * conf.compute_op_shape.K
    warp_tile = translate_offset(warp_tile_mn, (M = 0, N = 0, K = warp_k))
    @loopinfo unrollfull for i = 1 : num_fragments_m
        a_tile = translate_offset(warp_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
        @inbounds @immutable a_frags[warp_mma_k % 2 + 1, i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, view(shmem_a, :, :, 1), a_tile), a_tile)
    end

    @loopinfo unrollfull for j = 1 : num_fragments_n
        b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
        @inbounds @immutable b_frags[warp_mma_k % 2 + 1, j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, view(shmem_b, :, :, 1), b_tile), b_tile)
    end

    NUM_MAIN_LOOP_ITERS = cld(k_end - k_begin, block_tile.size.K)   # (partial K tiles: K need not be a multiple)
    @loopinfo unrollcount=2 for main_loop_it = 0 : NUM_MAIN_LOOP_ITERS - 1
        block_k = k_begin + main_loop_it * block_tile.size.K

        main_loop_it_next = (main_loop_it + 1) % NUM_MAIN_LOOP_ITERS
        block_k_next = k_begin + main_loop_it_next * block_tile.size.K

        NUM_WARP_MMA_K_ITERS = conf.block_shape.K ÷ conf.compute_op_shape.K
        @loopinfo unrollfull for warp_mma_k = 0 : NUM_WARP_MMA_K_ITERS - 1
            warp_k = warp_mma_k * conf.compute_op_shape.K
            warp_tile = translate_offset(warp_tile_mn, (M = 0, N = 0, K = warp_k))

            warp_mma_k_next = (warp_mma_k + 1) % NUM_WARP_MMA_K_ITERS
            warp_k_next = warp_mma_k_next * conf.compute_op_shape.K
            warp_tile_next = translate_offset(warp_tile_mn, (M = 0, N = 0, K = warp_k_next))

            # Stage buffers alternate strictly between iterations of the main loop. Select
            # them with main_loop_it + 1, not with main_loop_it_next: the latter wraps around
            # to 0 in the last iteration, which for an odd number of iterations selects the
            # buffer of the previous iteration, while other warps may still be reading it.
            main_loop_it_next_warp_k = if warp_mma_k_next == 0
                main_loop_it + 1
            else
                main_loop_it
            end

            if warp_mma_k == conf.block_shape.K ÷ conf.compute_op_shape.K - 1 # last iteration of inner warp loop.
                # st.shared(main_loop_it_next)
                @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
                    @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
                        x = transf_gl2sh_a(@inbounds(a_fragment[i, j]), thread_tile)
                        @inbounds Layout.store!(conf.shared_a_layout, view(shmem_a, :, :, (main_loop_it + 1) % 2 + 1), x, thread_tile)
                    end
                end

                @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
                    @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
                        x = transf_gl2sh_b(@inbounds(b_fragment[i, j]), thread_tile)
                        @inbounds Layout.store!(conf.shared_b_layout, view(shmem_b, :, :, (main_loop_it + 1) % 2 + 1), x, thread_tile)
                    end
                end

                sync_threads()
            end

            # ld.shared(main_loop_it, warp_mma_k_next) (with a single step, into stage 1, before the mma below reads it:
            # the shared memory still holds this K-tile, as the next one is loaded after it was stored)
            stage_next = NUM_WARP_MMA_K_ITERS == 1 ? 1 : (warp_mma_k + 1) % 2 + 1
            @loopinfo unrollfull for i = 1 : num_fragments_m
                a_tile = translate_offset(warp_tile_next.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
                @inbounds @immutable a_frags[stage_next, i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, view(shmem_a, :, :, main_loop_it_next_warp_k % 2 + 1), a_tile), a_tile)
            end

            @loopinfo unrollfull for j = 1 : num_fragments_n
                b_tile = translate_offset(warp_tile_next.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                @inbounds @immutable b_frags[stage_next, j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, view(shmem_b, :, :, main_loop_it_next_warp_k % 2 + 1), b_tile), b_tile)
            end

            if warp_mma_k == 0 # first iteration of inner warp loop.
                # ld.global(main_loop_it_next)
                @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major))
                    @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major))
                        @inbounds @immutable a_fragment[i, j] = Layout.load(conf.global_a_layout, a, translate_base(thread_tile, (M = block_i, K = block_k_next)))
                    end
                end

                @tileloop conf for (i, warp_tile) = enumerate(parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major))
                    @tileloop conf for (j, thread_tile) = enumerate(parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major))
                        @inbounds @immutable b_fragment[i, j] = Layout.load(conf.global_b_layout, b, translate_base(thread_tile, (K = block_k_next, N = block_j)))
                    end
                end
            end

            # mma(main_loop_it, warp_mma_k)
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @loopinfo unrollfull for j = 1 : num_fragments_n
                    @inbounds @immutable c_frags[i, j] = Operator.mma(conf.operator, a_frags[warp_mma_k % 2 + 1, i], b_frags[warp_mma_k % 2 + 1, j], c_frags[i, j])
                end
            end
        end

        # with an odd number of steps, the next K-tile's first fragments are in stage 2
        # (see matmul_pipelined): move them into stage 1, where its first step reads them
        if isodd(NUM_WARP_MMA_K_ITERS) && NUM_WARP_MMA_K_ITERS > 1
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @inbounds @immutable a_frags[1, i] = a_frags[2, i]
            end
            @loopinfo unrollfull for j = 1 : num_fragments_n
                @inbounds @immutable b_frags[1, j] = b_frags[2, j]
            end
        end
    end

    # Shared memory for D aliases the A and B buffers, from which warps load fragments until
    # the very last iteration above. Wait until all warps are done before overwriting them.
    sync_threads()

    if SLICES == 1
    # (4) Store the compute_warp.M x compute_warp.N tile of D from registers to shared memory
    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, block_tile.MN.size))

    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), tile)
        end
    end

    sync_threads()

    # (5) Run the epilogue
    epilogue(conf, d, shmem_d, transf_sh2gl_d)
    elseif SLICES == 0
        # (4, 5) D from the registers straight to global memory (see matmul_direct)
        store_d_direct(conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d, block_i, block_j,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (4, 5) D, slice by slice (see matmul_sliced)
        store_d_sliced(Val(SLICES), Val(COPIES), conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d,
                       block_i, block_j, warpId, laneId,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    end

    return
end

function shmem_size(@nospecialize(conf::GemmKernels.Config), ::typeof(matmul_pipelined_ng))
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    size_c = sizeof(Layout.eltype(conf.shared_c_layout)) *
             prod(Layout.physical_size(conf.shared_c_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    size_d = sizeof(Layout.eltype(conf.shared_d_layout)) *
             prod(Layout.physical_size(conf.shared_d_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    max(size_c, 2 * (size_a + size_b), size_d)
end

# --------------------------------------------------------------------
# Multi-stage pipelined kernel using asynchronous copies (sm_80+, PROTOTYPE)
# --------------------------------------------------------------------

# Tiles of A and B are copied from global to shared memory into a ring of `Stages` buffers,
# so that the copies of the next `Stages - 1` K-tiles overlap with the computation on the
# current one. An operand is copied with cp.async, without staging it in registers, when
#  - its element type is the same in global and shared memory,
#  - every thread copies a contiguous 4, 8 or 16-byte piece of a tile (so not e.g. a strided
#    GETT layout), and
#  - its global-to-shared transform is the identity.
# Otherwise it is copied through registers, like in the other kernels, into the same ring
# of buffers; then only the other operand's copies overlap with the computation.
#
# Requirements (checked by `check_kernel` when planning): compute capability 8.0 or higher,
# at least one of A and B copied with cp.async, and no Diagonal layout.
#
# Use as `kernel = Kernel.matmul_pipelined_async(stages)`, or with the fragments
# double-buffered in registers, `Kernel.matmul_pipelined_async(stages; double_buffer = true)`.

struct MatmulPipelinedAsync{Stages, DoubleBuffer} end

# Whether the async kernel copies an operand with cp.async (true) or through registers.
# All arguments are compile-time constants (Config fields are type parameters), so the
# kernel selects the copy method below by dispatching on Val(copies_async(...)).
@inline copies_async(global_layout, shared_layout, thread_tile_size, transform) =
    Layout.can_copy_async(global_layout, shared_layout, thread_tile_size) &&
    GemmKernels.is_identity_transform(transform)

# (`prefetch`: the L2 prefetch size the global layout suggests for the block's tile, see
# Layout.prefetch_size, which AsyncCopy.prefetch_size() == :auto uses)
@inline Base.@propagate_inbounds copy_operand!(::Val{true}, global_layout, shared_layout, shared_workspace,
                                               global_workspace, transform, shared_tile, global_tile,
                                               prefetch::Val = Val(0)) =
    Layout.copy_async!(global_layout, shared_layout, shared_workspace, global_workspace, shared_tile, global_tile, prefetch)

@inline Base.@propagate_inbounds function copy_operand!(::Val{false}, global_layout, shared_layout, shared_workspace,
                                                        global_workspace, transform, shared_tile, global_tile,
                                                        prefetch::Val = Val(0))
    x = Layout.load(global_layout, global_workspace, global_tile)
    x = transform(x, shared_tile)
    Layout.store!(shared_layout, shared_workspace, x, shared_tile)
end

function matmul_pipelined_async(stages::Integer = 3; double_buffer::Bool = false)
    2 ≤ stages ≤ 8 || throw(ArgumentError("The number of stages must be between 2 and 8"))
    return MatmulPipelinedAsync{Int(stages), double_buffer}()
end

function (kernel::MatmulPipelinedAsync)(conf::GemmKernels.Config, a, b, c, d,
                                        transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                                        transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                                        epilogue)
    run_kernel(kernel, Val(1), Val(:slice), conf, a, b, c, d,
               transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
               transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
               epilogue)
end

@inline function run_kernel(::MatmulPipelinedAsync{STAGES, false}, ::Val{SLICES}, ::Val{COPIES}, conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue) where {STAGES, SLICES, COPIES}
    # Calculate the number of fragments needed to fully cover a warp tile
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    if SLICES == 1
    # (1) Cooperatively load a block_shape.M x block_shape.N tile of C from global to shared memory within one threadblock
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, block_tile.MN.size))

    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32)
            x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
            x = transf_gl2sh_c(x, thread_tile)
            @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, thread_tile)
        end
    end

    sync_c(conf.shared_c_layout)

    # (2) Load a compute_warp.M x compute_warp.N tile of C from shared memory into registers
    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, tile), tile), tile, epilogue, conf.operator)
        end
    end

    sync_c(conf.shared_c_layout)
    elseif SLICES == 0
        # (1, 2) C from global memory straight into registers (see matmul_direct)
        c_frags = load_c_direct(conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue, block_i, block_j,
                                @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (1, 2) C, slice by slice (see matmul_sliced)
        warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)
        c_frags = load_c_sliced(Val(SLICES), Val(COPIES), conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue,
                                block_i, block_j, warpId, laneId, warp_tile)
    end

    # (3) Compute a block_shape.M x block_shape.N x block_shape.K matrix product within one threadblock,
    #     using a ring of STAGES shared memory buffers for A and B.
    shmem_a = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_a_layout), (Layout.physical_size(conf.shared_a_layout, block_tile.MK.size)..., STAGES))
    shmem_b = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_b_layout), (Layout.physical_size(conf.shared_b_layout, block_tile.KN.size)..., STAGES),
                                             length(shmem_a) * sizeof(Layout.eltype(conf.shared_a_layout)))

    # the K-tiles of this block: all of them, or with split-K, those of its part
    k_begin, k_end = k_range(conf, epilogue)
    FIRST_K_TILE = k_begin ÷ block_tile.size.K
    NUM_K_TILES = cld(k_end - k_begin, block_tile.size.K)   # (partial K tiles: K need not be a multiple)

    # Copy K-tile `kt` into stage buffer `stage`: asynchronously, or through registers. The
    # buffer was last read in iteration kt - STAGES, before the barrier that precedes this
    # call, and is next read after at least one more barrier, so plain stores are safe too.
    @inline function copy_tile(kt, stage)
        block_k = (FIRST_K_TILE + kt) * block_tile.size.K
        shmem_a_stage = view(shmem_a, :, :, stage)
        shmem_b_stage = view(shmem_b, :, :, stage)

        @tileloop conf for warp_tile = parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major)
            @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major)
                @inbounds copy_operand!(Val(copies_async(conf.global_a_layout, conf.shared_a_layout, conf.mem_a_thread, transf_gl2sh_a)),
                                        conf.global_a_layout, conf.shared_a_layout, shmem_a_stage, a, transf_gl2sh_a,
                                        thread_tile, translate_base(thread_tile, (M = block_i, K = block_k)),
                                        GemmKernels.layout_prefetch(conf.global_a_layout, Val((block_tile.size.M, block_tile.size.K))))
            end
        end

        @tileloop conf for warp_tile = parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major)
            @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major)
                @inbounds copy_operand!(Val(copies_async(conf.global_b_layout, conf.shared_b_layout, conf.mem_b_thread, transf_gl2sh_b)),
                                        conf.global_b_layout, conf.shared_b_layout, shmem_b_stage, b, transf_gl2sh_b,
                                        thread_tile, translate_base(thread_tile, (K = block_k, N = block_j)),
                                        GemmKernels.layout_prefetch(conf.global_b_layout, Val((block_tile.size.K, block_tile.size.N))))
            end
        end
    end

    # Prologue: start copying the first STAGES - 1 K-tiles. We always commit a group, even
    # an empty one, so that the number of committed groups is the same for every thread
    # and iteration, which keeps the wait_group arithmetic below simple.
    @loopinfo unroll for kt = 0 : STAGES - 2
        if kt < NUM_K_TILES
            copy_tile(kt, kt + 1)
        end
        AsyncCopy.commit()
    end

    # One K-tile: wait for it, start copying K-tile kt + STAGES - 1 into the buffer that K-tile
    # kt - 1 used, and compute on stage buffer s. Before this point, STAGES - 1 + kt groups were
    # committed; K-tile kt is in group kt, so it has arrived once at most STAGES - 2 groups are
    # still pending. The barrier makes the copies of all threads visible, and guarantees that
    # every warp is done computing on K-tile kt - 1, whose buffer we refill.
    @inline function k_step(kt, s, c_frags)
        AsyncCopy.wait(Val(STAGES - 2))
        sync_threads()

        kt_next = kt + STAGES - 1
        if kt_next < NUM_K_TILES
            copy_tile(kt_next, mod1(s - 1, STAGES))
        end
        AsyncCopy.commit()

        shmem_a_stage = view(shmem_a, :, :, s)
        shmem_b_stage = view(shmem_b, :, :, s)

        # (3.3) Calculate a compute_warp.M x compute_warp.N tile of D, using a compute_warp.M x compute_warp.N x compute_warp.K operation
        @tileloop conf for warp_tile = parallelise(block_tile, Tile(conf.compute_warp), warpId, conf.warps_per_block)
            # (3.3.1) Load a compute_warp.M x compute_warp.K tile of A from shared memory into registers
            a_frags = LocalArray{Tuple{num_fragments_m}, Operator.fragtype_a(conf.operator, conf.shared_a_layout)}(undef)

            @loopinfo unrollfull for i = 1 : num_fragments_m
                a_tile = translate_offset(warp_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
                @inbounds @immutable a_frags[i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, shmem_a_stage, a_tile), a_tile)
            end

            # (3.3.2) Load a compute_warp.K x compute_warp.N tile of B from shared memory into registers:
            #         two fragments per load where the operator can (Operator.has_b_pair)
            b_frags = LocalArray{Tuple{num_fragments_n}, Operator.fragtype_b(conf.operator, conf.shared_b_layout)}(undef)

            if Operator.has_b_pair(conf.operator, conf.shared_b_layout) && num_fragments_n % 2 == 0
                @loopinfo unroll for jj = 1 : num_fragments_n ÷ 2
                    j = 2 * jj - 1
                    b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                    b_tile2 = translate_offset(warp_tile.KN, (K = 0, N = j*conf.compute_op_shape.N))
                    b1, b2 = Operator.load_b_pair(conf.operator, conf.shared_b_layout, shmem_b_stage, b_tile)
                    @inbounds @immutable b_frags[j] = transf_sh2rf_b(b1, b_tile)
                    @inbounds @immutable b_frags[j + 1] = transf_sh2rf_b(b2, b_tile2)
                end
            else
                @loopinfo unrollfull for j = 1 : num_fragments_n
                    b_tile = translate_offset(warp_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                    @inbounds @immutable b_frags[j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, shmem_b_stage, b_tile), b_tile)
                end
            end

            # (3.3.3) Compute a compute_warp.M x compute_warp.N x compute_warp.K matrix product within one warp
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @loopinfo unrollfull for j = 1 : num_fragments_n
                    @inbounds @immutable c_frags[i, j] = Operator.mma(conf.operator, a_frags[i], b_frags[j], c_frags[i, j])
                end
            end
        end
        return c_frags
    end

    # The K-tile loop is unrolled by STAGES: K-tile kt uses stage buffer s = kt % STAGES + 1,
    # which in the unrolled body is a compile-time constant, so the addresses of the copies
    # and the fragment loads need no division and can be computed once instead of per K-tile.
    # The loop runs over whole groups of STAGES K-tiles, the rest (fewer than STAGES) after it
    # (16 December 2026): with the rest in the loop, behind a test per K-tile, the accumulators
    # took 1 register move per tensor-core instruction where those tests join (p126: TCCG TC14,
    # 64 x 128 x 64 tiles, 3 stages, 1.04 moves per HMMA of 4.55 instructions).
    NUM_FULL_K_TILES = NUM_K_TILES - NUM_K_TILES % STAGES
    for kt0 = 0 : STAGES : NUM_FULL_K_TILES - 1
        @loopinfo unroll for s = 1 : STAGES
            c_frags = k_step(kt0 + s - 1, s, c_frags)
        end
    end
    @loopinfo unroll for s = 1 : STAGES - 1
        kt = NUM_FULL_K_TILES + s - 1
        if kt < NUM_K_TILES
            c_frags = k_step(kt, s, c_frags)
        end
    end

    # Shared memory for D aliases the A and B buffers: make sure that no copies are still in
    # flight (only empty groups should remain), and that all warps are done computing.
    AsyncCopy.wait_all()
    sync_threads()

    if SLICES == 1
    # (4) Store the compute_warp.M x compute_warp.N tile of D from registers to shared memory
    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, block_tile.MN.size))

    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), tile)
        end
    end

    sync_threads()

    # (5) Run the epilogue
    epilogue(conf, d, shmem_d, transf_sh2gl_d)
    elseif SLICES == 0
        # (4, 5) D from the registers straight to global memory (see matmul_direct)
        store_d_direct(conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d, block_i, block_j,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (4, 5) D, slice by slice (see matmul_sliced)
        store_d_sliced(Val(SLICES), Val(COPIES), conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d,
                       block_i, block_j, warpId, laneId,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    end

    return
end

# The same kernel with the fragments of A and B double-buffered in registers (as in
# matmul_pipelined): while the tensor cores work on one compute_op_shape.K step, the fragments
# of the next one are loaded from shared memory, also across K-tiles. Neither variant is faster
# everywhere: on an RTX 6000 Ada, double buffering made TCCG TC13 (32 x 32 tiles, 4 warps)
# 34-40% faster, but TC20 with 128 x 128 tiles and 8 warps 7-8% slower, where the other warps
# already hide the fragment loads. Use as `Kernel.matmul_pipelined_async(stages; double_buffer = true)`.
@inline function run_kernel(::MatmulPipelinedAsync{STAGES, true}, ::Val{SLICES}, ::Val{COPIES}, conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue) where {STAGES, SLICES, COPIES}
    # Calculate the number of fragments needed to fully cover a warp tile
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    # Constants
    block_i, block_j = CTASwizzle.cta_swizzle(conf.cta_swizzle, blockIdx(), conf.block_shape, conf.matmul_shape)

    warpId = (threadIdx().x - 1) ÷ 32 + 1
    laneId = (threadIdx().x - 1) % 32 + 1

    gemm_sz = Tile(conf.matmul_shape)
    block_tile = Tile(conf.block_shape)

    if SLICES == 1
    # (1) Cooperatively load a block_shape.M x block_shape.N tile of C from global to shared memory within one threadblock
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, block_tile.MN.size))

    @tileloop conf for warp_tile = parallelise(block_tile.MN, Tile(conf.mem_cd_warp), warpId, conf.warps_per_block)
        @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_cd_thread), laneId, 32)
            x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
            x = transf_gl2sh_c(x, thread_tile)
            @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, thread_tile)
        end
    end

    sync_c(conf.shared_c_layout)

    # (2) Load a compute_warp.M x compute_warp.N tile of C from shared memory into registers
    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, tile), tile), tile, epilogue, conf.operator)
        end
    end

    sync_c(conf.shared_c_layout)
    elseif SLICES == 0
        # (1, 2) C from global memory straight into registers (see matmul_direct)
        c_frags = load_c_direct(conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue, block_i, block_j,
                                @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (1, 2) C, slice by slice (see matmul_sliced)
        warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)
        c_frags = load_c_sliced(Val(SLICES), Val(COPIES), conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue,
                                block_i, block_j, warpId, laneId, warp_tile)
    end

    # (3) Compute a block_shape.M x block_shape.N x block_shape.K matrix product within one threadblock,
    #     using a ring of STAGES shared memory buffers for A and B.
    shmem_a = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_a_layout), (Layout.physical_size(conf.shared_a_layout, block_tile.MK.size)..., STAGES))
    shmem_b = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_b_layout), (Layout.physical_size(conf.shared_b_layout, block_tile.KN.size)..., STAGES),
                                             length(shmem_a) * sizeof(Layout.eltype(conf.shared_a_layout)))

    # the K-tiles of this block: all of them, or with split-K, those of its part
    k_begin, k_end = k_range(conf, epilogue)
    FIRST_K_TILE = k_begin ÷ block_tile.size.K
    NUM_K_TILES = cld(k_end - k_begin, block_tile.size.K)   # (partial K tiles: K need not be a multiple)

    # Copy K-tile `kt` into stage buffer `stage`: asynchronously, or through registers. The
    # buffer was last read in iteration kt - STAGES, before the barrier that precedes this
    # call, and is next read after at least one more barrier, so plain stores are safe too.
    @inline function copy_tile(kt, stage)
        block_k = (FIRST_K_TILE + kt) * block_tile.size.K
        shmem_a_stage = view(shmem_a, :, :, stage)
        shmem_b_stage = view(shmem_b, :, :, stage)

        @tileloop conf for warp_tile = parallelise(block_tile.MK, Tile(conf.mem_a_warp), warpId, conf.warps_per_block, conf.is_a_col_major)
            @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_a_thread), laneId, 32, conf.is_a_col_major)
                @inbounds copy_operand!(Val(copies_async(conf.global_a_layout, conf.shared_a_layout, conf.mem_a_thread, transf_gl2sh_a)),
                                        conf.global_a_layout, conf.shared_a_layout, shmem_a_stage, a, transf_gl2sh_a,
                                        thread_tile, translate_base(thread_tile, (M = block_i, K = block_k)),
                                        GemmKernels.layout_prefetch(conf.global_a_layout, Val((block_tile.size.M, block_tile.size.K))))
            end
        end

        @tileloop conf for warp_tile = parallelise(block_tile.KN, Tile(conf.mem_b_warp), warpId, conf.warps_per_block, conf.is_b_col_major)
            @tileloop conf for thread_tile = parallelise(warp_tile, Tile(conf.mem_b_thread), laneId, 32, conf.is_b_col_major)
                @inbounds copy_operand!(Val(copies_async(conf.global_b_layout, conf.shared_b_layout, conf.mem_b_thread, transf_gl2sh_b)),
                                        conf.global_b_layout, conf.shared_b_layout, shmem_b_stage, b, transf_gl2sh_b,
                                        thread_tile, translate_base(thread_tile, (K = block_k, N = block_j)),
                                        GemmKernels.layout_prefetch(conf.global_b_layout, Val((block_tile.size.K, block_tile.size.N))))
            end
        end
    end

    # Prologue: start copying the first STAGES - 1 K-tiles. We always commit a group, even
    # an empty one, so that the number of committed groups is the same for every thread
    # and iteration, which keeps the wait_group arithmetic below simple.
    @loopinfo unroll for kt = 0 : STAGES - 2
        if kt < NUM_K_TILES
            copy_tile(kt, kt + 1)
        end
        AsyncCopy.commit()
    end

    # The fragments of A and B are double-buffered in registers, as in matmul_pipelined:
    # while the tensor cores work on one compute_op_shape.K step, the fragments of the next
    # one are loaded from shared memory, also across K-tiles.
    a_frags = LocalArray{Tuple{2, num_fragments_m}, Operator.fragtype_a(conf.operator, conf.shared_a_layout)}(undef)
    b_frags = LocalArray{Tuple{2, num_fragments_n}, Operator.fragtype_b(conf.operator, conf.shared_b_layout)}(undef)
    warp_tile_mn = subdivide(block_tile, Tile(conf.compute_warp), warpId, conf.warps_per_block)

    # (it returns the updated fragment arrays, and names its tile step_tile: a closure must
    # not assign to variables of the kernel, which would box them)
    @inline function load_frags(a_frags, b_frags, buf, stage, warp_k)
        shmem_a_stage = view(shmem_a, :, :, stage)
        shmem_b_stage = view(shmem_b, :, :, stage)
        step_tile = translate_offset(warp_tile_mn, (M = 0, N = 0, K = warp_k))
        @loopinfo unrollfull for i = 1 : num_fragments_m
            a_tile = translate_offset(step_tile.MK, (M = (i-1)*conf.compute_op_shape.M, K = 0))
            @inbounds @immutable a_frags[buf, i] = transf_sh2rf_a(Operator.load_a(conf.operator, conf.shared_a_layout, shmem_a_stage, a_tile), a_tile)
        end
        if Operator.has_b_pair(conf.operator, conf.shared_b_layout) && num_fragments_n % 2 == 0
            # two fragments per load (see Operator.has_b_pair)
            @loopinfo unroll for jj = 1 : num_fragments_n ÷ 2
                j = 2 * jj - 1
                b_tile = translate_offset(step_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                b_tile2 = translate_offset(step_tile.KN, (K = 0, N = j*conf.compute_op_shape.N))
                b1, b2 = Operator.load_b_pair(conf.operator, conf.shared_b_layout, shmem_b_stage, b_tile)
                @inbounds @immutable b_frags[buf, j] = transf_sh2rf_b(b1, b_tile)
                @inbounds @immutable b_frags[buf, j + 1] = transf_sh2rf_b(b2, b_tile2)
            end
        else
            @loopinfo unrollfull for j = 1 : num_fragments_n
                b_tile = translate_offset(step_tile.KN, (K = 0, N = (j-1)*conf.compute_op_shape.N))
                @inbounds @immutable b_frags[buf, j] = transf_sh2rf_b(Operator.load_b(conf.operator, conf.shared_b_layout, shmem_b_stage, b_tile), b_tile)
            end
        end
        return a_frags, b_frags
    end

    if NUM_K_TILES > 0
        # K-tile 0 is in group 0, which has arrived once at most STAGES - 2 groups are still
        # pending; the barrier makes the copies of all threads visible.
        AsyncCopy.wait(Val(STAGES - 2))
        sync_threads()

        # start copying K-tile STAGES - 1, into the one buffer that is not in use yet
        kt_next = STAGES - 1
        if kt_next < NUM_K_TILES
            copy_tile(kt_next, kt_next % STAGES + 1)
        end
        AsyncCopy.commit()

        a_frags, b_frags = load_frags(a_frags, b_frags, 1, 1, 0)
    end

    # One K-tile on stage buffer s, one compute_op_shape.K step at a time, the fragments of the
    # next step loaded while the tensor cores work on the current one. Its last step moves on to
    # K-tile kt + 1: also after the last K-tile, when it copies nothing and loads fragments that
    # are not used, so that every K-tile runs the same code (16 December 2026: a test there, and
    # the test per K-tile of the loop below, made the compiler move the fragments between
    # registers, 0.8-0.9 moves per tensor-core instruction in p127). (Its names must not be the
    # kernel's: a closure that assigns to a variable of the kernel boxes it, e.g. kt_next above.)
    @inline function k_step(kt, s, a_frags, b_frags, c_frags)
        @loopinfo unrollfull for step = 1 : block_tile.size.K ÷ conf.compute_op_shape.K
            local warp_k = (step - 1) * conf.compute_op_shape.K
            cur_buf = mod1(step, 2)
            nxt_buf = mod1(step + 1, 2)

            if step < block_tile.size.K ÷ conf.compute_op_shape.K
                # the fragments of the next step of this K-tile
                a_frags, b_frags = load_frags(a_frags, b_frags, nxt_buf, s, warp_k + conf.compute_op_shape.K)
            else
                # The last step: move on to K-tile kt + 1. Before this point, STAGES + kt
                # groups were committed, and K-tile kt + 1 is in group kt + 1, so it has
                # arrived once at most STAGES - 2 groups are still pending. The barrier makes
                # the copies of all threads visible, and guarantees that every warp has loaded
                # all its fragments of K-tile kt, whose buffer is refilled below.
                AsyncCopy.wait(Val(STAGES - 2))
                sync_threads()

                kt_copy = kt + STAGES
                if kt_copy < NUM_K_TILES
                    copy_tile(kt_copy, s)
                end
                AsyncCopy.commit()

                a_frags, b_frags = load_frags(a_frags, b_frags, nxt_buf, mod1(s + 1, STAGES), 0)
            end

            # (3.3.3) Compute a compute_warp.M x compute_warp.N x compute_op_shape.K matrix
            #         product within one warp
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @loopinfo unrollfull for j = 1 : num_fragments_n
                    @inbounds @immutable c_frags[i, j] = Operator.mma(conf.operator, a_frags[cur_buf, i], b_frags[cur_buf, j], c_frags[i, j])
                end
            end
        end

        # Every K-tile starts with buffer 1, and its last step loaded the next K-tile's
        # first fragments into buffer mod1(STEPS + 1, 2): buffer 1 when a K-tile has an
        # even number of steps, buffer 2 when it has an odd number, i.e. one step
        # (BLOCK_K = OP_K). Then move them into buffer 1 (register moves the compiler
        # can rename away), or that K-tile would compute with the previous one's.
        if isodd(block_tile.size.K ÷ conf.compute_op_shape.K)
            @loopinfo unrollfull for i = 1 : num_fragments_m
                @inbounds @immutable a_frags[1, i] = a_frags[2, i]
            end
            @loopinfo unrollfull for j = 1 : num_fragments_n
                @inbounds @immutable b_frags[1, j] = b_frags[2, j]
            end
        end
        return a_frags, b_frags, c_frags
    end

    # The K-tile loop is unrolled by STAGES: K-tile kt uses stage buffer s = kt % STAGES + 1,
    # which in the unrolled body is a compile-time constant, so the addresses of the copies
    # and the fragment loads need no division and can be computed once instead of per K-tile.
    # It runs over whole groups of STAGES K-tiles, the rest after it (as the kernel above).
    NUM_FULL_K_TILES = NUM_K_TILES - NUM_K_TILES % STAGES
    for kt0 = 0 : STAGES : NUM_FULL_K_TILES - 1
        @loopinfo unroll for s = 1 : STAGES
            a_frags, b_frags, c_frags = k_step(kt0 + s - 1, s, a_frags, b_frags, c_frags)
        end
    end
    @loopinfo unroll for s = 1 : STAGES - 1
        kt = NUM_FULL_K_TILES + s - 1
        if kt < NUM_K_TILES
            a_frags, b_frags, c_frags = k_step(kt, s, a_frags, b_frags, c_frags)
        end
    end

    # Shared memory for D aliases the A and B buffers: make sure that no copies are still in
    # flight (only empty groups should remain), and that all warps are done computing.
    AsyncCopy.wait_all()
    sync_threads()

    if SLICES == 1
    # (4) Store the compute_warp.M x compute_warp.N tile of D from registers to shared memory
    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, block_tile.MN.size))

    warp_tile = @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), tile)
        end
    end

    sync_threads()

    # (5) Run the epilogue
    epilogue(conf, d, shmem_d, transf_sh2gl_d)
    elseif SLICES == 0
        # (4, 5) D from the registers straight to global memory (see matmul_direct)
        store_d_direct(conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d, block_i, block_j,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    else
        # (4, 5) D, slice by slice (see matmul_sliced)
        store_d_sliced(Val(SLICES), Val(COPIES), conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d,
                       block_i, block_j, warpId, laneId,
                       @inbounds subdivide(block_tile.MN, Tile(conf.compute_warp).MN, warpId, conf.warps_per_block))
    end

    return
end

function shmem_size(@nospecialize(conf::GemmKernels.Config), ::MatmulPipelinedAsync{STAGES}) where {STAGES}
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    size_c = sizeof(Layout.eltype(conf.shared_c_layout)) *
             prod(Layout.physical_size(conf.shared_c_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    size_d = sizeof(Layout.eltype(conf.shared_d_layout)) *
             prod(Layout.physical_size(conf.shared_d_layout,
                  (; conf.block_shape.M, conf.block_shape.N)))
    max(size_c, STAGES * (size_a + size_b), size_d)
end

# --------------------------------------------------------------------
# The other kernels with C and D sliced through shared memory
# --------------------------------------------------------------------

# matmul_pipelined, matmul_pipelined_ng and matmul_pipelined_async pass C and D through shared
# memory whole too, in the accumulator type: so large tiles fit only with few stages, or not at
# all. matmul_sliced(kernel, slices) is such a kernel with C and D passed in `slices` slices
# along N, as matmul_singlestage_sliced does for the single-stage kernel (and
# matmul_sliced(matmul_singlestage, slices) returns that one). The main loop is the kernel's
# own. Requirements (checked by `check_kernel`): those of the kernel, those of
# matmul_singlestage_sliced (block_shape.N / slices a multiple of the operator's N and of the
# copies of C and D, the default epilogue, no split-K).
struct MatmulSliced{Kernel, Slices, Copies} end

function matmul_sliced(kernel, slices::Integer; copies::Symbol = SLICE_COPIES[])
    copies in (:block, :slice, :interleaved) ||
        throw(ArgumentError("copies must be :block, :slice or :interleaved, not $(repr(copies))"))
    1 ≤ slices ≤ 64 && ispow2(slices) ||
        throw(ArgumentError("The number of slices must be a power of 2 between 1 and 64, not $slices"))
    kernel === matmul_singlestage && return matmul_singlestage_sliced(slices; copies)
    (kernel === matmul_pipelined || kernel === matmul_pipelined_ng || kernel isa MatmulPipelinedAsync) ||
        throw(ArgumentError("No sliced variant of $kernel"))
    return MatmulSliced{typeof(kernel), Int(slices), copies}()
end

slice_count(::MatmulSliced{K, SLICES}) where {K, SLICES} = SLICES
slice_count(kernel) = 1
# the kernel whose main loop a kernel runs
base_kernel(::MatmulSliced{K}) where {K} = K.instance
base_kernel(kernel) = kernel

(::MatmulSliced{K, SLICES, COPIES})(conf::GemmKernels.Config, a, b, c, d,
                            transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                            transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                            epilogue) where {K, SLICES, COPIES} =
    run_kernel(K.instance, Val(SLICES), Val(COPIES), conf, a, b, c, d,
               transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
               transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
               epilogue)

# (1, 2) C into registers, slice by slice: cooperatively from global to shared memory, then each
# warp loads the fragments of its tile that lie in the slice (as matmul_singlestage_sliced)
@inline function load_c_sliced(::Val{SLICES}, ::Val{COPIES}, conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue,
                               block_i, block_j, warpId, laneId, warp_tile) where {SLICES, COPIES}
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N
    block_tile = Tile(conf.block_shape)
    W = conf.block_shape.N ÷ SLICES
    scheme = slice_scheme(conf, Val(SLICES), Val(COPIES))

    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)
    shmem_c = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_c_layout), Layout.physical_size(conf.shared_c_layout, (M = conf.block_shape.M, N = W)))

    @loopinfo unroll for s = 0 : SLICES - 1
        mem_tiles, skip = slice_copy_tiles(scheme, conf, Val(SLICES), s, warpId)
        @tileloop conf for mem_tile = mem_tiles
            @tileloop conf for copy_tile = parallelise(mem_tile, Tile(conf.mem_cd_thread), laneId, 32, conf.is_cd_col_major)
                if !skip || s * W <= tile_n(copy_tile) < (s + 1) * W
                    thread_tile = copy_block_tile(scheme, conf, Val(SLICES), s, copy_tile)
                    x = @inbounds Layout.load(conf.global_c_layout, c, translate_base(thread_tile, (M = block_i, N = block_j)))
                    x = transf_gl2sh_c(x, thread_tile)
                    @inbounds Layout.store!(conf.shared_c_layout, shmem_c, x, copy_shared_tile(scheme, conf, Val(SLICES), s, copy_tile))
                end
            end
        end

        sync_c(conf.shared_c_layout)

        @loopinfo unrollfull for i = 1 : num_fragments_m
            @loopinfo unrollfull for j = 1 : num_fragments_n
                tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
                if fragment_in_slice(scheme, conf, Val(SLICES), s, j, tile)
                    in_slice = fragment_to_slice(scheme, conf, Val(SLICES), s, tile)
                    @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(Operator.load_c(conf.operator, conf.shared_c_layout, shmem_c, in_slice), tile), tile, epilogue, conf.operator)
                end
            end
        end

        sync_c(conf.shared_c_layout)
    end

    return c_frags
end

# (4, 5) D from registers to global memory, slice by slice: each warp stores the fragments of
# its tile that lie in the slice to shared memory, then the threads cooperatively copy the slice
# to global memory (as matmul_singlestage_sliced). Shared memory may alias the buffers of A
# and B: the caller makes sure that all warps are done with those.
@inline function store_d_sliced(::Val{SLICES}, ::Val{COPIES}, conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d,
                                block_i, block_j, warpId, laneId, warp_tile) where {SLICES, COPIES}
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N
    block_tile = Tile(conf.block_shape)
    W = conf.block_shape.N ÷ SLICES
    scheme = slice_scheme(conf, Val(SLICES), Val(COPIES))

    shmem_d = @inbounds CuDynamicSharedArray(Layout.eltype(conf.shared_d_layout), Layout.physical_size(conf.shared_d_layout, (M = conf.block_shape.M, N = W)))

    @loopinfo unroll for s = 0 : SLICES - 1
        @loopinfo unrollfull for i = 1 : num_fragments_m
            @loopinfo unrollfull for j = 1 : num_fragments_n
                tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
                if fragment_in_slice(scheme, conf, Val(SLICES), s, j, tile)
                    in_slice = fragment_to_slice(scheme, conf, Val(SLICES), s, tile)
                    @inbounds Operator.store_d(conf.operator, conf.shared_d_layout, shmem_d, transf_rf2sh_d(c_frags[i, j], tile), in_slice)
                end
            end
        end

        sync_threads()

        mem_tiles, skip = slice_copy_tiles(scheme, conf, Val(SLICES), s, warpId)
        @tileloop conf for mem_tile = mem_tiles
            @tileloop conf for copy_tile = parallelise(mem_tile, Tile(conf.mem_cd_thread), laneId, 32, conf.is_cd_col_major)
                if !skip || s * W <= tile_n(copy_tile) < (s + 1) * W
                    thread_tile = copy_block_tile(scheme, conf, Val(SLICES), s, copy_tile)
                    x = @inbounds Layout.load(conf.shared_d_layout, shmem_d, copy_shared_tile(scheme, conf, Val(SLICES), s, copy_tile))
                    x = transf_sh2gl_d(x, thread_tile)
                    @inbounds Layout.store!(conf.global_d_layout, d, x, translate_base(thread_tile, (M = block_i, N = block_j)))
                end
            end
        end

        sync_threads()
    end

    return
end

# the shared memory buffers of A and B a kernel uses
ab_buffers(::typeof(matmul_pipelined)) = 1
ab_buffers(::typeof(matmul_pipelined_ng)) = 2
ab_buffers(::MatmulPipelinedAsync{STAGES}) where {STAGES} = STAGES

function shmem_size(@nospecialize(conf::GemmKernels.Config), kernel::MatmulSliced{K, SLICES}) where {K, SLICES}
    W = conf.block_shape.N ÷ SLICES
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    size_c = sizeof(Layout.eltype(conf.shared_c_layout)) *
             prod(Layout.physical_size(conf.shared_c_layout, (; conf.block_shape.M, N = W)))
    size_d = sizeof(Layout.eltype(conf.shared_d_layout)) *
             prod(Layout.physical_size(conf.shared_d_layout, (; conf.block_shape.M, N = W)))
    max(size_c, ab_buffers(K.instance) * (size_a + size_b), size_d)
end

# --------------------------------------------------------------------
# The kernels with C and D straight between registers and global memory
# --------------------------------------------------------------------

# The other kernels pass C and D through shared memory: all threads copy the block's tile of C
# from global to shared memory, a barrier, each warp loads its fragments, a barrier; at the end
# each warp stores its fragments, a barrier, and the epilogue copies the tile to global memory
# in wide, coalesced accesses. matmul_direct(kernel) is the kernel with each thread loading the
# elements of its fragments of C from global memory and storing those of D to global memory
# itself, where they lie in the operator's fragments (Operator.load_c_direct and store_d_direct,
# for operators with Operator.has_direct_cd: MMAOp, whose accumulator layout is known). It
# needs no shared memory for C and D and none of those barriers, but its accesses are of single
# elements, strided as the fragments are (a warp's store covers 8 rows × 8 columns of a
# 16 × 8 fragment: 8 segments of 32 bytes if D is column-major, 8 of 32 bytes half used if
# row-major). The main loop is the kernel's own. The transforms apply where the other kernels
# apply them: transf_gl2sh_c and transf_sh2gl_d per element (with its 1 × 1 tile),
# transf_sh2rf_c and transf_rf2sh_d per fragment. Requirements (checked by `check_kernel` and
# plan_matmul): an operator with Operator.has_direct_cd, the default epilogue (which is what
# the kernel does in its place), no split-K.
struct MatmulDirect{Kernel} end

function matmul_direct(kernel)
    (kernel === matmul_singlestage || kernel === matmul_pipelined || kernel === matmul_pipelined_ng ||
     kernel isa MatmulPipelinedAsync) ||
        throw(ArgumentError("No direct variant of $kernel"))
    return MatmulDirect{typeof(kernel)}()
end

base_kernel(::MatmulDirect{K}) where {K} = K.instance
is_direct(::MatmulDirect) = true
is_direct(kernel) = false

(::MatmulDirect{K})(conf::GemmKernels.Config, a, b, c, d,
                    transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
                    transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
                    epilogue) where {K} =
    run_kernel(K.instance, Val(0), Val(:slice), conf, a, b, c, d,
               transf_gl2sh_a, transf_gl2sh_b, transf_gl2sh_c, transf_sh2gl_d,
               transf_sh2rf_a, transf_sh2rf_b, transf_sh2rf_c, transf_rf2sh_d,
               epilogue)

# (1, 2) each warp loads its fragments of C from global memory
@inline function load_c_direct(conf, c, transf_gl2sh_c, transf_sh2rf_c, epilogue, block_i, block_j, warp_tile)
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N
    c_frags = LocalArray{Tuple{num_fragments_m, num_fragments_n}, Operator.fragtype_accum(conf.operator, conf.shared_c_layout)}(undef)

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            frag = Operator.load_c_direct(conf.operator, conf.global_c_layout, c, tile, (M = block_i, N = block_j), transf_gl2sh_c)
            @inbounds @immutable c_frags[i, j] = c_for_this_part(transf_sh2rf_c(frag, tile), tile, epilogue, conf.operator)
        end
    end

    return c_frags
end

# (4, 5) each warp stores its fragments of D to global memory
@inline function store_d_direct(conf, d, c_frags, transf_rf2sh_d, transf_sh2gl_d, block_i, block_j, warp_tile)
    num_fragments_m = conf.compute_warp.M ÷ conf.compute_op_shape.M
    num_fragments_n = conf.compute_warp.N ÷ conf.compute_op_shape.N

    @loopinfo unrollfull for i = 1 : num_fragments_m
        @loopinfo unrollfull for j = 1 : num_fragments_n
            tile = translate_offset(warp_tile, (M = (i-1)*conf.compute_op_shape.M, N = (j-1)*conf.compute_op_shape.N))
            Operator.store_d_direct(conf.operator, conf.global_d_layout, d, transf_rf2sh_d(@inbounds(c_frags[i, j]), tile), tile,
                                    (M = block_i, N = block_j), transf_sh2gl_d)
        end
    end

    return
end

ab_buffers(::typeof(matmul_singlestage)) = 1

# only A and B in shared memory
function shmem_size(@nospecialize(conf::GemmKernels.Config), ::MatmulDirect{K}) where {K}
    size_a = sizeof(Layout.eltype(conf.shared_a_layout)) *
             prod(Layout.physical_size(conf.shared_a_layout,
                  (; conf.block_shape.M, conf.block_shape.K)))
    size_b = sizeof(Layout.eltype(conf.shared_b_layout)) *
             prod(Layout.physical_size(conf.shared_b_layout,
                  (; conf.block_shape.K, conf.block_shape.N)))
    ab_buffers(K.instance) * (size_a + size_b)
end

end
