using GemmKernels
using GemmKernels.Layout
using GemmKernels.Tensors.GETTLayout

OVERRIDE_do_override = false
OVERRIDE_is_A_col_major = nothing
OVERRIDE_is_B_col_major = nothing
OVERRIDE_is_D_col_major = nothing
OVERRIDE_perm_M = nothing
OVERRIDE_perm_N = nothing
OVERRIDE_perm_K = nothing
OVERRIDE_cta_swizzle = nothing
# counted tile loops (GemmKernels.Config's counted_tile_loops, which Tiling.@tileloop follows
# when Tiling.tile_loop_mode() is :tunable)
OVERRIDE_counted_tile_loops = false

# the masked layouts handle dimensions that are not multiples of the block shape
GemmKernels.require_tile_sized_global(::Type{<:GETTLayout.GETTLayoutMasked}) = false
GemmKernels.require_tile_sized_global(::Type{<:GETTLayout.GETTLayoutKMasked}) = false

struct GETTPlan <: AbstractAlgorithmPlan
    gemmConf
end

export createGETTContractionPlan
function createGETTContractionPlan(desc::ContractionDescriptor; indexing::Symbol=:default,
                                   edge::Symbol=:pad, fuseModes::Bool=GETTLayout.FUSE_MODES[],
                                   directPointers::Bool=Layout.direct_pointers())
    # Get the modes from the contraction descriptor.
    modeA, modeB, modeC, modeD = desc.modeA, desc.modeB, desc.modeC, desc.modeD

    # These are the modes over which the contraction will take place.
    # They will take up the K dimension of the GEMM.
    modesToContract = intersect(modeB, modeA)

    # The modes that are not shared between A and B will be the M and N dimensions of the
    # GEMM, respectively.
    modesAM = setdiff(modeA, modesToContract)
    modesBN = setdiff(modeB, modesToContract)

    modesDM = setdiff(modeD, modesBN)
    modesDN = setdiff(modeD, modesAM)

    # If you want to prioritise vectorised loads and stores of D, you can set this to true.
    prioritiseD = true
    if !(modeD[1] in modesAM)
        prioritiseD = false
    end

    # If the first M mode of A is equal to the first M mode of D,
    # or if the first mode of A is not part of the M modes,
    # we want to inherit the order of modes of D for optimal unit-stride
    # loads ands stores of D.
    if (modesAM[1] == modesDM[1] || findall(x -> x == modesAM[1], modeA)[1] != 1 || prioritiseD) && length(modesAM) != 1
        modesAM = modesDM
    end

    # The same goes for B.
    if (modesBN[1] == modesDN[1] || findall(x -> x == modesBN[1], modeB)[1] != 1) && length(modesBN) != 1
        modesBN = modesDN
    end

    # The mode identifiers are either Char or Int. They do not correspond to the actual
    # dimensions of the tensors. We now find the number of the dimension in the tensor that
    # corresponds to each mode identifier.

    dimensionsAM = Vector{Int}(undef, 0)
    for mode in modesAM
        append!(dimensionsAM, findall(x -> x == mode, modeA))
    end

    dimensionsBN = Vector{Int}(undef, 0)
    for mode in modesBN
        append!(dimensionsBN, findall(x -> x == mode, modeB))
    end

    dimensionsAK = Vector{Int}(undef, 0)
    dimensionsBK = Vector{Int}(undef, 0)
    for mode in modesToContract
        append!(dimensionsAK, findall(x -> x == mode, modeA))
        append!(dimensionsBK, findall(x -> x == mode, modeB))
    end

    # In what follows, we deterimine whether the loading of the A and B matrices will be
    # strided. If the loading is strided, we also determine over which dimensions of the
    # tensors the loading will be strided.

    isLoadStridedA = false
    strideOverA = Vector{Int}(undef, 0)

    isLoadStridedB = false
    strideOverB = Vector{Int}(undef, 0)

    # If the first dimension of tensor A does not belong to the M modes, then it belongs to
    # the K modes. This means we can transpose the matrix to maximize the number of
    # vectorised loads.
    if (1 in dimensionsAM)
        isColMajorA = true
    else
        isColMajorA = false
    end

    if (1 in dimensionsBN)
        isColMajorB = false
    else
        isColMajorB = true
    end

    # Here the order of loading the K dimensions is determined. This must be consistent
    # across the A and B tensors.

    # If the load is vectorised over K in A and not in B, we use the order of the K
    # dimensions in A.
    if (isColMajorA == false && isColMajorB == false)
        newPerm = sortperm(dimensionsAK)
        dimensionsAK = dimensionsAK[newPerm]
        dimensionsBK = dimensionsBK[newPerm]
    end

    # If the load is vectorised over K in B and not in A, we use the order of the K
    # dimensions in B.
    if (isColMajorA == true && isColMajorB == true)
        newPerm = sortperm(dimensionsBK)
        dimensionsAK = dimensionsAK[newPerm]
        dimensionsBK = dimensionsBK[newPerm]
    end

    # If both loads over K could be vectorised, we choose the order of dimensions of the
    # tensor with the largest extent of the first dimension. Unless the dimensions orders
    # are identical, in which case the orders should not change and both loads can be
    # vectorised.
    if (isColMajorA == false && isColMajorB == true)
        if (sortperm(dimensionsAK) == sortperm(dimensionsBK))
            nothing
        elseif (desc.descA.extent[1] > desc.descB.extent[1])
            newPerm = sortperm(dimensionsAK)
            dimensionsAK = dimensionsAK[newPerm]
            dimensionsBK = dimensionsBK[newPerm]

            isLoadStridedB = true
            isColMajorB = false
            append!(strideOverB, 1 : dimensionsBK[1] - 1)
        else
            newPerm = sortperm(dimensionsBK)
            dimensionsAK = dimensionsAK[newPerm]
            dimensionsBK = dimensionsBK[newPerm]

            isLoadStridedA = true
            isColMajorA = true
            append!(strideOverA, 1 : dimensionsAM[1] - 1)
        end
    end

    # We find the dimensions of the C and D tensors that correspond to the M and N modes.
    dimensionsDM = Vector{Int}(undef, 0)
    for dimension in dimensionsAM
        append!(dimensionsDM, findall(x -> x == modeA[dimension], modeD))
    end

    dimensionsDN = Vector{Int}(undef, 0)
    for dimension in dimensionsBN
        append!(dimensionsDN, findall(x -> x == modeB[dimension], modeD))
    end

    # We potentially turn the loads of A and B into strided loads if we want to prioritise
    # vectorised loads and stores of D.
    if (prioritiseD)
        if isLoadStridedA == false
            if isColMajorA == true
                append!(strideOverA, 1 : dimensionsAM[1] - 1)
            else
                append!(strideOverA, 1 : dimensionsAK[1] - 1)
            end

            if length(strideOverA) > 0
                isLoadStridedA = true
                isColMajorA = true
            end
        end

        if isLoadStridedB == false
            if isColMajorB == true
                append!(strideOverB, 1 : dimensionsBK[1] - 1)
            else
                append!(strideOverB, 1 : dimensionsBN[1] - 1)
            end

            if length(strideOverB) > 0
                isLoadStridedB = true
                isColMajorB = false
            end
        end
    end


    # There currently is no support for transposing the D tensor. This could be interesting if the
    # first mode of D would be part of the N modes.
    isColMajorD = true

    # D is only vectorised if the first mode of DM is the first mode of D.
    strideOverD = Vector{Int}(undef, 0)
    append!(strideOverD, 1 : dimensionsDM[1] - 1)
    if length(strideOverD) > 0
        isStoreStridedD = true
    else
        isStoreStridedD = false
    end

    # ===============================================================
    # OVERRIDES

    if OVERRIDE_do_override
        # Col major?
        isColMajorA = OVERRIDE_is_A_col_major
        isColMajorB = OVERRIDE_is_B_col_major
        isColMajorD = OVERRIDE_is_D_col_major

        # perm_M, perm_N, perm_K contains the permutations of the modes,
        # i.e. the order the modes are accessed in.
        perm_M = OVERRIDE_perm_M
        perm_N = OVERRIDE_perm_N
        perm_K = OVERRIDE_perm_K

        dimensionsAM = Int64[]
        dimensionsDM = Int64[]

        dimensionsBN = Int64[]
        dimensionsDN = Int64[]

        dimensionsAK = Int64[]
        dimensionsBK = Int64[]

        for mode in perm_M
            append!(dimensionsAM, findfirst(x -> x == mode, modeA))
            append!(dimensionsDM, findfirst(x -> x == mode, modeD))
        end

        for mode in perm_N
            append!(dimensionsBN, findfirst(x -> x == mode, modeB))
            append!(dimensionsDN, findfirst(x -> x == mode, modeD))
        end

        for mode in perm_K
            append!(dimensionsAK, findfirst(x -> x == mode, modeA))
            append!(dimensionsBK, findfirst(x -> x == mode, modeB))
        end

        if isColMajorA # first access M
            strideOverA = collect(1:dimensionsAM[1]-1)
        else           # first access K
            strideOverA = collect(1:dimensionsAK[1]-1)
        end

        isLoadStridedA = !isempty(strideOverA)

        if isColMajorB # first access K
            strideOverB = collect(1:dimensionsBK[1]-1)
        else           # first access N
            strideOverB = collect(1:dimensionsBN[1]-1)
        end

        isLoadStridedB = !isempty(strideOverB)

        if isColMajorD # first access M
            strideOverD = collect(1:dimensionsDM[1]-1)
        else           # first access N
            strideOverD = collect(1:dimensionsDN[1]-1)
        end

        isStoreStridedD = !isempty(strideOverD)
    end

    # ===============================================================

    # Finally, the GEMM shape is determined.
    gemmShape = (
        M = prod(desc.descA.extent[dimensionsAM]),
        N = prod(desc.descB.extent[dimensionsBN]),
        K = prod(desc.descA.extent[dimensionsAK]),
    )

    # Partial edge tiles (edge = :partial): the M and N dimensions need not be multiples of the
    # block shape; the layouts skip the stores of the tiles beyond them, and clamp their loads
    # (see GETTLayout.GETTLayoutMasked).
    # Partial K tiles too (edge = :partialk): K need not be a multiple of BLOCK_K; A and B load
    # zeros beyond it (see GETTLayout.GETTLayoutKMasked).
    edge in (:pad, :partial, :partialk) ||
        throw(ArgumentError("edge must be :pad, :partial or :partialk, but is :$edge"))
    boundsA, boundsB, boundsD = edge in (:partial, :partialk) ?
        ((gemmShape.M, 0), (0, gemmShape.N), (gemmShape.M, gemmShape.N)) : ((0, 0), (0, 0), (0, 0))
    kmaskA, kmaskB = edge == :partialk ? ((2, gemmShape.K), (1, gemmShape.K)) : ((0, 0), (0, 0))

    # 32-bit address arithmetic only works if every offset fits
    if indexing == :lean32
        for (name, tdesc) in (("A", desc.descA), ("B", desc.descB), ("D", desc.descD))
            prod(tdesc.extent) <= typemax(Int32) ||
                throw(GemmKernels.ConfigError("indexing = :lean32 needs tensors with fewer than 2^31 elements, but $name has $(prod(tdesc.extent))"))
        end
    end

    TensorLayoutA =
        GETTLayout.createGETTLayout(desc.descA.dataType, desc.descA.extent,
                                    (dimensionsAM, dimensionsAK),
                                    isColMajorA, isLoadStridedA, strideOverA; indexing,
                                    bounds = boundsA, kmask = kmaskA, fuse = fuseModes,
                                    direct = directPointers)
    TensorLayoutB =
        GETTLayout.createGETTLayout(desc.descB.dataType, desc.descB.extent,
                                    (dimensionsBK, dimensionsBN),
                                    isColMajorB, isLoadStridedB, strideOverB; indexing,
                                    bounds = boundsB, kmask = kmaskB, fuse = fuseModes,
                                    direct = directPointers)
    TensorLayoutD =
        GETTLayout.createGETTLayout(desc.descD.dataType, desc.descD.extent,
                                    (dimensionsDM, dimensionsDN),
                                    isColMajorD, isStoreStridedD, strideOverD; indexing,
                                    bounds = boundsD, fuse = fuseModes, direct = directPointers)

    return (
        gemmShape,
        TensorLayoutA, isColMajorA,
        TensorLayoutB, isColMajorB,
        TensorLayoutD,
        TensorLayoutD, isColMajorD
    )
end

is_packed_colmajor(desc::TensorDescriptor) =
    desc.stride == cumprod([1; desc.extent[1:end-1]])

# Reject contractions the GETT kernels would silently compute incorrectly.
function check_gett_support(desc::ContractionDescriptor, β)
    # The GETT layouts compute addresses from the extents only, assuming a dense
    # column-major tensor.
    for (name, tdesc) in (("A", desc.descA), ("B", desc.descB), ("C", desc.descC), ("D", desc.descD))
        is_packed_colmajor(tdesc) ||
            throw(ArgumentError("GETT contractions only support dense column-major tensors, but $name has extents $(tdesc.extent) and strides $(tdesc.stride)."))
    end

    # C is loaded using the layout of D (as in cuTENSOR, C and D must have identical
    # modes, extents and data types).
    if !iszero(β)
        desc.modeC == desc.modeD ||
            throw(ArgumentError("The modes of C ($(desc.modeC)) and D ($(desc.modeD)) must be identical."))
        desc.descC.extent == desc.descD.extent ||
            throw(ArgumentError("The extents of C ($(desc.descC.extent)) and D ($(desc.descD.extent)) must be identical."))
        desc.descC.dataType == desc.descD.dataType ||
            throw(ArgumentError("The data types of C ($(desc.descC.dataType)) and D ($(desc.descD.dataType)) must be identical."))
    end
end

export setUpGETTKernel
# The padding of the shared tiles of A and B, per column of their contiguous dimension (`dim`
# of the block shape). With SHARED_PADDING[] = :default, 16 bytes, as get_config pads: then a
# column of 128 bytes or a multiple of them does not start in the same bank as the next one.
# But a column of 16, 32 or 64 bytes (e.g. BLOCK_K = 16 or 32 along K in Float16) then makes the
# next columns start in the middle of a 128-byte line, and the copies into the tile and the
# WMMA loads from it conflict on banks (8.1 times as many store conflicts as cuBLAS on TCCG TC20
# on an RTX 2080 Ti, with B (16 x 64, K contiguous) padded to 48 bytes per column; 3 December
# 2026). :auto leaves such columns unpadded, packing them into 128-byte lines, and pads the others
# as :default does; without a given block shape, :default. setUpGETTKernel's (and ContractionPlan's)
# sharedPadding chooses; SHARED_PADDING[] is its default.
#
# :swizzle (11 December 2026) leaves the tiles of A and B that are contiguous along K (A
# row-major, B column-major) unpadded and permutes the 16-byte chunks of each 128-byte line
# instead (Layout.Swizzled), so that neither the copies into them nor the ldmatrix loads from
# them conflict on banks; the other tiles are padded as :default pads them, which does not
# conflict for their long columns. With BLOCK_K = 16 halves along K, the padded 48-byte columns
# conflicted (p52, RTX 2080 Ti: 20 million store conflicts instead of 2.6 million); swizzled,
# the fragments' offsets along K are constants, so their addresses cost no registers (p53).
# :swizzle_all swizzles the tiles contiguous along M or N too: their fragments' offsets along M
# or N include the warp's, so each fragment's swizzled address is a register (p53, RTX 4070:
# TCCG TC20's best kernel 128 -> 150 registers, 27% slower; yet the async kernels 2-12% faster).
# Both only with Operator.MMAOp and columns of a power of two of 16-byte chunks; otherwise the
# :default padding.
const SHARED_PADDING = Ref(:default)
const SHARED_PADDINGS = (:default, :auto, :swizzle, :swizzle_all)
function shared_padding(blockShape, dim::Symbol, T, mode::Symbol = SHARED_PADDING[])
    mode in SHARED_PADDINGS || throw(ArgumentError("sharedPadding must be :default, :auto, :swizzle or :swizzle_all, not :$mode"))
    mode in (:swizzle, :swizzle_all) && (mode = :default)
    default = 16 ÷ sizeof(T)
    (mode == :auto && blockShape !== nothing) || return default
    bytes = getproperty(blockShape, dim) * sizeof(T)
    return (bytes <= 64 && 128 % bytes == 0) ? 0 : default
end

# The shared layout of A or B: `L` (UnsafeAlignedColMajor or UnsafeAlignedRowMajor) with the
# contiguous dimension `dim` of the block shape, padded or swizzled as `mode` asks (see above)
function shared_layout(L, blockShape, dim::Symbol, T, mode::Symbol, operator)
    if (mode == :swizzle_all || (mode == :swizzle && dim == :K)) && blockShape !== nothing && operator <: Operator.MMAOp &&
       GemmKernels.MMA.swizzle_ok(T, getproperty(blockShape, dim))
        return Layout.Swizzled{L{T}}
    end
    return Layout.Padded{L{T}, shared_padding(blockShape, dim, T, mode)}
end

function setUpGETTKernel(desc::ContractionDescriptor, operator,
                         blockShape, warpsPerBlock, computeWarp,
                         α, β; indexing::Symbol=:default, edge::Symbol=:pad,
                         sharedPadding::Symbol=SHARED_PADDING[], fuseModes::Bool=GETTLayout.FUSE_MODES[],
                         directPointers::Bool=Layout.direct_pointers())
    check_gett_support(desc, β)

    (
        gemmShape,
        TensorLayoutA, isColMajorA,
        TensorLayoutB, isColMajorB,
        TensorLayoutC,
        TensorLayoutD, isColMajorD
    ) = createGETTContractionPlan(desc; indexing, edge, fuseModes, directPointers)

    SharedLayoutA = shared_layout(isColMajorA ? Layout.UnsafeAlignedColMajor : Layout.UnsafeAlignedRowMajor,
                                  blockShape, isColMajorA ? :M : :K, desc.descA.dataType, sharedPadding, operator)
    SharedLayoutB = shared_layout(isColMajorB ? Layout.UnsafeAlignedColMajor : Layout.UnsafeAlignedRowMajor,
                                  blockShape, isColMajorB ? :K : :N, desc.descB.dataType, sharedPadding, operator)

    if (operator == Operator.WMMAOp)
        operator = Operator.WMMAOp{16, 16, 16, desc.computeType, desc.accumulateType}
    elseif (operator <: Operator.GeneralFPUOp)
        operator = operator{8, 8, 1, 4, 8, 1, desc.computeType, desc.accumulateType}
    end

    global_c_layout = if iszero(β)
                        Layout.Zero{desc.descC.dataType}
                    else
                        TensorLayoutC
                    end

    # C and D in shared memory, padded as the operator's accesses want (Operator.shared_cd_padding:
    # none for WMMA)
    cd_padding = Operator.shared_cd_padding(operator, isColMajorD)
    padded_cd(L) = cd_padding == 0 ? L : Layout.Padded{L, cd_padding}
    shared_d_layout = padded_cd(isColMajorD ? Layout.UnsafeAlignedColMajor{desc.accumulateType} :
                                              Layout.UnsafeAlignedRowMajor{desc.accumulateType})
    shared_c_layout = iszero(β) ? Layout.Zero{desc.accumulateType} : shared_d_layout

    # Only pass the parameters the user specified, so that get_config() falls back to its
    # heuristics for the others (passing `nothing` would override those defaults).
    user_params = (; block_shape = blockShape, warps_per_block = warpsPerBlock,
                     compute_warp = computeWarp)
    user_params = NamedTuple(k => v for (k, v) in pairs(user_params) if v !== nothing)

    gemmConf = GemmKernels.get_config(;
        user_params...,

        gemm_shape = gemmShape,

        operator = operator,

        global_a_layout = TensorLayoutA,
        global_b_layout = TensorLayoutB,
        global_c_layout = global_c_layout,
        global_d_layout = TensorLayoutD,

        shared_a_layout = SharedLayoutA,
        shared_b_layout = SharedLayoutB,
        shared_c_layout = shared_c_layout,
        shared_d_layout = shared_d_layout,

        is_a_col_major = isColMajorA,
        is_b_col_major = isColMajorB,
        is_cd_col_major = isColMajorD,

        cta_swizzle = OVERRIDE_do_override ? OVERRIDE_cta_swizzle : CTASwizzle.Identity,

        counted_tile_loops = OVERRIDE_do_override ? OVERRIDE_counted_tile_loops : false
    )

    # Partial edge tiles: get_config does not check the masked layouts' dimensions. With
    # edge = :partial, K must still be a multiple of the block shape; with :partialk it need not
    # (the kernels run cld(K, BLOCK_K) K-tiles). No thread's copy tile may straddle the edge of
    # M or N, or with :partialk of K (the layouts mask whole tiles).
    if edge in (:partial, :partialk)
        (; M, N, K) = gemmConf.matmul_shape
        if edge == :partial
            K % gemmConf.block_shape.K == 0 ||
                throw(GemmKernels.ConfigError("With edge = :partial, K ($K) must still be a multiple of BLOCK_K ($(gemmConf.block_shape.K))"))
        else
            (K % gemmConf.mem_a_thread.K == 0 && K % gemmConf.mem_b_thread.K == 0) ||
                throw(GemmKernels.ConfigError("With edge = :partialk, K ($K) must be a multiple of the copy tiles along K ($(gemmConf.mem_a_thread), $(gemmConf.mem_b_thread))"))
        end
        (M % gemmConf.mem_a_thread.M == 0 && M % gemmConf.mem_cd_thread.M == 0 &&
         N % gemmConf.mem_b_thread.N == 0 && N % gemmConf.mem_cd_thread.N == 0) ||
            throw(GemmKernels.ConfigError("With edge = :partial, M ($M) and N ($N) must be multiples of the copy tiles ($(gemmConf.mem_a_thread), $(gemmConf.mem_b_thread), $(gemmConf.mem_cd_thread))"))
    end

    # The copies of the GETT layouts must not cross from one tensor mode into the next (see
    # GETTLayout.copy_tile_crossing): reject such configurations instead of computing wrong
    # results.
    for (name, layout, tile) in (("A", gemmConf.global_a_layout, gemmConf.mem_a_thread),
                                 ("B", gemmConf.global_b_layout, gemmConf.mem_b_thread),
                                 ("C", gemmConf.global_c_layout, gemmConf.mem_cd_thread),
                                 ("D", gemmConf.global_d_layout, gemmConf.mem_cd_thread))
        crossing = GETTLayout.copy_tile_crossing(layout, tile)
        crossing === nothing && continue
        d, n, run = crossing
        throw(GemmKernels.ConfigError("The copies of $name ($n consecutive elements along $(keys(tile)[d])) would cross a tensor mode boundary: the leading mode(s) of $(keys(tile)[d]) in $name span $run elements, which is not a multiple of $n."))
    end

    return GETTPlan(gemmConf)
end
