using GemmKernels.Tensors
using GemmKernels.Operator

# ALGO_TGETT (transpose, then GETT): permuting an operand first can pay off where the GETT
# kernel's copies of it cannot be contiguous, e.g. when both operands have a different contracted
# mode as their stride-1 mode (TCCG TC14, TC28 and TC30: no order of K suits both). In GEMM order,
# A is stored as (M modes, K modes) and B as (K modes, N modes), M and N in the order of C's
# modes and K in A's order, so that the GETT layouts copy both contiguously.
# With transposeA (transposeB), A (B) is stored as (K modes, M modes) ((N modes, K modes)) instead:
# B's tiles are then read in rows of BLOCK_N elements, not of BLOCK_K, in fewer and longer pieces.
export gemm_order
function gemm_order(modeA, modeB, modeC; transposeA=false, transposeB=false)
    M = filter(in(modeA), modeC)
    N = filter(in(modeB), modeC)
    K = filter(in(modeB), modeA)
    return transposeA ? vcat(K, M) : vcat(M, K), transposeB ? vcat(N, K) : vcat(K, N)
end
# the operands to permute (ContractionPlan's permute): :A, :B or :AB, a transposed one followed by t
const PERMUTES = (:A, :B, :AB, :At, :Bt, :AtB, :ABt, :AtBt)
permutes_operand(permute::Symbol, op::Char) = permute != :none && occursin(op, String(permute))
transposes_operand(permute::Symbol, op::Char) = permute != :none && occursin(op * 't', String(permute))

permuted_size(x, perm) = ntuple(i -> size(x, perm[i]), length(perm))

# a stand-in for an array that is allocated later (as CuArray{T}(undef, dims)): the right type
# and size. Planning only uses its type and size, never its memory. Where the operand itself is
# such an array with as many elements, a reshape of it: that needs no CUDA context, which the
# tuner's compilation workers do not have while planning (unsafe_wrap would create one).
function placeholder(x, dims)
    T = eltype(x)
    x isa CuArray{T, length(dims), CUDA.DeviceMemory} && length(x) == prod(dims) &&
        return reshape(x, Tuple(dims))
    unsafe_wrap(CuArray{T, length(dims), CUDA.DeviceMemory}, convert(CuPtr{T}, CU_NULL), Tuple(dims))
end

# the descriptor of the contraction with A and/or B in GEMM order, the permutations of their
# modes, and stand-ins for the permuted operands
function permuted_operands(desc::ContractionDescriptor, permute::Symbol, a, b)
    targetA, targetB = gemm_order(desc.modeA, desc.modeB, desc.modeC; transposeA = transposes_operand(permute, 'A'),
                                  transposeB = transposes_operand(permute, 'B'))
    function permuted(tdesc, modes, target, x)
        perm = [findfirst(==(m), modes) for m in target]
        extent = tdesc.extent[perm]
        stride = collect(Int, cumprod([1; extent[1:end-1]]))
        TensorDescriptor(tdesc.numModes, extent, stride, tdesc.dataType, tdesc.unaryOp),
            Tuple(perm), placeholder(x, extent)
    end
    descA, modeA, permA = desc.descA, desc.modeA, nothing
    descB, modeB, permB = desc.descB, desc.modeB, nothing
    if permutes_operand(permute, 'A')
        descA, permA, a = permuted(desc.descA, desc.modeA, targetA, a)
        modeA = targetA
    end
    if permutes_operand(permute, 'B')
        descB, permB, b = permuted(desc.descB, desc.modeB, targetB, b)
        modeB = targetB
    end
    newdesc = ContractionDescriptor(descA, modeA, descB, modeB, desc.descC, desc.modeC,
                                    desc.descD, desc.modeD, desc.computeType, desc.accumulateType)
    return newdesc, permA, permB, a, b
end

export ContractionPlan
# Where a GETT plan applies α by default (ContractionPlan's alphaPlacement): :fragments (A's, as
# they are loaded) or :accumulators (where β = 0 and without split-K).
const ALPHA_PLACEMENT = Ref(:fragments)

mutable struct ContractionPlan
    desc::ContractionDescriptor
    algo::ALGO
    algorithmPlan::AbstractAlgorithmPlan
    operator

    # XXX: this should be done in setUpGETTKernel and stored in the GETT algorithm plan,
    #      but the inputs are currently not known there, so this is a quick fix.
    matmulPlan::Union{Nothing, GemmKernels.MatmulPlan}    # (nothing: ALGO_TTGT)
    alpha
    beta

    # ALGO_TGETT: A and/or B are first permuted into GEMM order (see gemm_order), into these
    # buffers (allocated when the plan is first executed, so that a plan can be made without a
    # CUDA context, e.g. on the tuner's compilation workers); `nothing` for an operand that is
    # used as it is
    permA       # the permutation of A's modes (for permute_tensor!), or nothing
    permB
    bufA
    bufB

    # Where the unary operations of A and B are applied (elementwisePlacement):
    # - :fragments (the default): by the kernel, to every fragment as a warp loads it from shared
    #   memory, so every element is transformed once for every warp that loads it;
    # - :shared: by the kernel, to every element on its way from global into shared memory, once
    #   per block; such an operand is copied through registers instead of with cp.async. For an
    #   expensive operation (GELU, SiLU, exp) this does less work, and it keeps the operation out
    #   of the loops over fragments, which with the operation applied to every fragment can grow
    #   too large for LLVM to unroll fully, leaving the fragments in local memory;
    # - :pass: in a separate element-wise pass over each operand before the contraction, into a
    #   buffer of the plan (allocated when it is first executed), or in place in the buffer of an
    #   operand that ALGO_TGETT permutes; the kernel is then the one without the operations. This
    #   costs a read and a write of the operand, and wins for expensive operations on an operand
    #   that is small relative to the work.
    placement::Symbol
    passA
    passB

    # The rest of the output in a second launch, with a block shape of its own, or nothing. With one
    # block per SM (or a few), every round of tiles takes as long however few tiles the last one has:
    # TCCG TC12 in tiles of 256 x 128 is 820 tiles, 7.6 rounds on an A100's 108 SMs, in 8 rounds. This plan's
    # tile order is then a CTASwizzle.Region with whole rounds, `tail` another plan for the same contraction whose Region
    # is the rest. Only its kernel runs, on the operands this plan has permuted (and transformed), so the two must agree on
    # those: set_tail! checks it.
    tail::Union{Nothing, ContractionPlan}

    function ContractionPlan(desc::ContractionDescriptor, α, a, b, β, c, d;
                             algo::ALGO=ALGO_GETT, operator=Operator.WMMAOp,
                             blockShape=nothing, warpsPerBlock=nothing, computeWarp=nothing,
                             kernel=Kernel.matmul_singlestage, splitK=1, splitReduce::Symbol=GemmKernels.SPLIT_REDUCE[],
                             indexing=:default,
                             edge=:pad, permute::Symbol=(algo == ALGO_TGETT ? :AB : :none),
                             alphaPlacement::Symbol=ALPHA_PLACEMENT[],
                             sharedPadding::Symbol=SHARED_PADDING[], fuseModes::Bool=GETTLayout.FUSE_MODES[],
                             directPointers::Bool=Layout.direct_pointers(),
                             elementwisePlacement::Symbol=:fragments,
                             layout::Symbol=:keep, hopperConfig=(;))
        alphaPlacement in (:fragments, :accumulators) ||
            throw(ArgumentError("alphaPlacement must be :fragments or :accumulators, not :$alphaPlacement"))
        elementwisePlacement in (:fragments, :shared, :pass) ||
            throw(ArgumentError("elementwisePlacement must be :fragments, :shared or :pass, not :$elementwisePlacement"))
        permA, permB = nothing, nothing
        if algo == ALGO_TGETT
            permute in PERMUTES ||
                throw(ArgumentError("ALGO_TGETT permutes A, B or both (permute = :A, :B or :AB, a t after an operand to transpose it), not permute = :$permute"))
            desc, permA, permB, a, b = permuted_operands(desc, permute, a, b)
        elseif permute != :none
            throw(ArgumentError("permute = :$permute needs algo = ALGO_TGETT"))
        end

        if algo == ALGO_TTGT
            # (GemmKernels.Hopper's GEMM kernel, see ttgt.jl)
            operator === Operator.WMMAOp ||
                throw(ArgumentError("ALGO_TTGT: Hopper's wgmma kernel only (operator = Operator.WMMAOp, not $operator)"))
            algorithmPlan = setUpTTGT(desc, α, β; layout, hopperConfig)
            return new(desc, algo, algorithmPlan, operator, nothing, desc.computeType(α), desc.computeType(β),
                       nothing, nothing, nothing, nothing, elementwisePlacement, nothing, nothing, nothing)
        elseif algo == ALGO_GETT || algo == ALGO_TGETT
            algorithmPlan =
                setUpGETTKernel(desc, operator, blockShape, warpsPerBlock, computeWarp, α, β;
                                indexing, edge, sharedPadding, fuseModes, directPointers)

            # The operations of A and B on the fragments, or on the way into shared memory (see
            # elementwisePlacement); with :pass, in neither. (Each variable that a transform's
            # closure captures is assigned only once: one assigned twice would be kept in a
            # Core.Box, which GPU code cannot use.)
            onFragments = elementwisePlacement == :fragments
            inShared = elementwisePlacement == :shared
            unaryOpA = onFragments ? desc.descA.unaryOp : identity
            unaryOpB = onFragments ? desc.descB.unaryOp : identity
            sharedOpA = inShared ? desc.descA.unaryOp : identity
            sharedOpB = inShared ? desc.descB.unaryOp : identity
            # (no operation: the default transform, so that the kernel is the one without operations)
            transf_gl2sh(op) = op === identity ? Transform.Elementwise() : Transform.Elementwise(x -> op(x))
            unaryOpC = desc.descC.unaryOp
            unaryOpD = desc.descD.unaryOp

            α = desc.computeType(α)
            β = desc.computeType(β)

            # D = α ⋅ opA(A) ⋅ opB(B) + β ⋅ opC(C), as in cuTENSOR: α scales the result of the
            # elementwise operation, not its input. By default (alphaPlacement = :fragments)
            # every fragment of A is scaled as it is loaded from shared memory: 4 HMUL2 per
            # fragment, 22% of the instructions of the tuner's best kernel for TCCG TC12 on the
            # RTX 4070 (α = 2), where cuTENSOR scales its accumulators once. With
            # alphaPlacement = :accumulators and β = 0 (C adds nothing), the accumulators are
            # scaled before they are stored instead, in their own type; with split-K (whose parts
            # store their partial tiles unchanged), once their sum is stored (16 December 2026). That
            # is not faster everywhere:
            # re-timing p5's best configurations (3 December 2026), it made TC20 6% faster on
            # the RTX 2080 Ti, but TC12 3-4% slower on both GPUs, and LLVM unrolled the main
            # loop of TC20's best kernel on the RTX 4070 three times, which made it 28% slower.
            # For α = 1, no scaling either way.
            transf_a, transf_d, transf_out = if isone(α)
                Transform.Elementwise(x -> unaryOpA(x)), Transform.Elementwise(), Transform.Elementwise(x -> unaryOpD(x))
            elseif alphaPlacement == :accumulators && iszero(β) && splitK == 1
                Transform.Elementwise(x -> unaryOpA(x)), Transform.Elementwise(x -> oftype(x, α) * x),
                Transform.Elementwise(x -> unaryOpD(x))
            elseif alphaPlacement == :accumulators && iszero(β)
                Transform.Elementwise(x -> unaryOpA(x)), Transform.Elementwise(),
                Transform.Elementwise(x -> unaryOpD(oftype(x, α) * x))
            else
                Transform.Elementwise(x -> α * unaryOpA(x)), Transform.Elementwise(), Transform.Elementwise(x -> unaryOpD(x))
            end
            matmulPlan = GemmKernels.plan_matmul(
                algorithmPlan.gemmConf, a, b, c, d;
                transform_shared_to_regs_a = transf_a,
                transform_shared_to_regs_b = Transform.Elementwise(x -> unaryOpB(x)),
                transform_global_to_shared_a = transf_gl2sh(sharedOpA),
                transform_global_to_shared_b = transf_gl2sh(sharedOpB),
                transform_global_to_shared_c = Transform.Elementwise(x -> β * unaryOpC(x)),
                transform_regs_to_shared_d = transf_d,
                transform_shared_to_global_d = transf_out,
                kernel, split_k = splitK, split_reduce = splitReduce)

        else
            throw(ArgumentError("Unsupported algorithm $algo: only ALGO_GETT, ALGO_TGETT and ALGO_TTGT are implemented"))
        end

        return new(desc, algo, algorithmPlan, operator, matmulPlan, α, β, permA, permB, nothing, nothing,
                   elementwisePlacement, nothing, nothing, nothing)
    end

    function ContractionPlan(
        α,
        a, descA, modeA::ModeType,
        b, descB, modeB::ModeType,
        β,
        c, descC, modeC::ModeType,
        d, descD, modeD::ModeType;
        algo::ALGO=ALGO_GETT,
        computeType=eltype(a),
        accumulateType=eltype(c),
        operator=Operator.WMMAOp,
        blockShape=nothing,
        warpsPerBlock=nothing,
        computeWarp=nothing,
        kernel=Kernel.matmul_singlestage,
        splitK=1,
        splitReduce::Symbol=GemmKernels.SPLIT_REDUCE[],
        indexing=:default,
        edge=:pad,
        permute::Symbol=(algo == ALGO_TGETT ? :AB : :none),
        alphaPlacement::Symbol=ALPHA_PLACEMENT[],
        sharedPadding::Symbol=SHARED_PADDING[],
        fuseModes::Bool=GETTLayout.FUSE_MODES[],
        directPointers::Bool=Layout.direct_pointers(),
        elementwisePlacement::Symbol=:fragments,
        layout::Symbol=:keep,
        hopperConfig=(;)
    )
        desc = ContractionDescriptor(
            descA, modeA,
            descB, modeB,
            descC, modeC,
            descD, modeD,
            computeType,
            accumulateType
        )
        return ContractionPlan(desc, α, a, b, β, c, d; algo, operator, kernel,
                               blockShape, warpsPerBlock, computeWarp, splitK, splitReduce, indexing, edge,
                               permute, alphaPlacement, sharedPadding, fuseModes, directPointers,
                               elementwisePlacement, layout, hopperConfig)
    end
end

"""
    set_tail!(plan::ContractionPlan, tail::ContractionPlan)

Runs `tail`'s kernel after `plan`'s in `contraction!(plan, ...)`: two plans for the same contraction whose tile orders are
`CTASwizzle.Region`s that together cover the output once. Returns `plan`.
"""
function set_tail!(plan::ContractionPlan, tail::ContractionPlan)
    plan.algo in (ALGO_GETT, ALGO_TGETT) && tail.algo == plan.algo ||
        throw(ArgumentError("set_tail!: ALGO_GETT or ALGO_TGETT for both plans, not $(plan.algo) and $(tail.algo)"))
    (plan.permA, plan.permB, plan.placement, plan.alpha, plan.beta) == (tail.permA, tail.permB, tail.placement, tail.alpha, tail.beta) ||
        throw(ArgumentError("set_tail!: the plans permute or transform the operands differently"))
    p, t = plan.matmulPlan.conf, tail.matmulPlan.conf
    p.matmul_shape == t.matmul_shape || throw(GemmKernels.ConfigError("set_tail!: the plans pad the tensors differently ($(p.matmul_shape), $(t.matmul_shape))"))
    p.cta_swizzle <: CTASwizzle.Region && t.cta_swizzle <: CTASwizzle.Region ||
        throw(ArgumentError("set_tail!: both plans need a CTASwizzle.Region as their tile order"))
    (; M, N) = p.matmul_shape
    (m0, n0, m1, n1), (a0, b0, a1, b1) = p.cta_swizzle.parameters[2:5], t.cta_swizzle.parameters[2:5]
    rows = (m0, n0, m1, n1) == (0, 0, a0, N) && (b0, a1, b1) == (0, M, N)
    cols = (m0, n0, m1, n1) == (0, 0, M, b0) && (a0, a1, b1) == (0, M, N)
    rows || cols || throw(ArgumentError("set_tail!: the plans' parts do not cover the $M x $N output once"))
    plan.tail = tail
    return plan
end

# the kernel, and that of the rest of the output (tail) if there is one
function run_kernels(plan::ContractionPlan, a, b, c, d)
    GemmKernels.matmul(plan.matmulPlan, a, b, c, d)
    plan.tail === nothing || GemmKernels.matmul(plan.tail.matmulPlan, a, b, c, d)
    return
end

# ALGO_TGETT: permute the operands the plan permutes into its buffers (allocated on first use);
# returns the arrays to run the GETT kernel on
function permuted_operands!(plan::ContractionPlan, a, b)
    if plan.permA !== nothing
        a = permute_tensor!(operand_buffer!(plan, :A, a, plan.permA), a, plan.permA)
    end
    if plan.permB !== nothing
        b = permute_tensor!(operand_buffer!(plan, :B, b, plan.permB), b, plan.permB)
    end
    return a, b
end

# With elementwisePlacement = :pass, the unary operations of A and B in separate passes: into the
# plan's buffers, or in place in the buffers of the operands that ALGO_TGETT permuted. Returns the
# arrays to run the kernel on. Each pass is a broadcast over the whole (padded) array as a vector:
# over an N-dimensional array, every thread would compute N-dimensional indices, which makes the
# pass several times slower.
function elementwise_passes!(plan::ContractionPlan, a, b)
    plan.placement == :pass || return a, b
    a = elementwise_pass!(plan, :A, a, plan.desc.descA.unaryOp, plan.permA !== nothing)
    b = elementwise_pass!(plan, :B, b, plan.desc.descB.unaryOp, plan.permB !== nothing)
    return a, b
end
function elementwise_pass!(plan::ContractionPlan, operand::Symbol, x, f, in_place::Bool)
    f === identity && return x
    if in_place
        # (one view on both sides: two views of the same memory make the broadcast copy its input first)
        v = vec(x)
        v .= f.(v)
        return x
    end
    buf = pass_buffer!(plan, operand, x)
    vec(buf) .= f.(vec(x))
    return buf
end
function pass_buffer!(plan::ContractionPlan, operand::Symbol, x)
    SHARE_PERMUTE_BUFFERS[] && return shared_permute_buffer(Symbol(:pass, operand), eltype(x), size(x))
    if operand == :A
        plan.passA === nothing && (plan.passA = CuArray{eltype(x)}(undef, size(x)))
        return plan.passA
    else
        plan.passB === nothing && (plan.passB = CuArray{eltype(x)}(undef, size(x)))
        return plan.passB
    end
end

function operand_buffer!(plan::ContractionPlan, operand::Symbol, x, perm)
    dims = permuted_size(x, perm)
    # (shared buffers are looked up every time: one that grows for another plan is a new one)
    SHARE_PERMUTE_BUFFERS[] && return shared_permute_buffer(operand, eltype(x), dims)
    if operand == :A
        plan.bufA === nothing && (plan.bufA = CuArray{eltype(x)}(undef, dims))
        return plan.bufA
    else
        plan.bufB === nothing && (plan.bufB = CuArray{eltype(x)}(undef, dims))
        return plan.bufB
    end
end

# With SHARE_PERMUTE_BUFFERS[] (off by default), all plans share one buffer per operand (and
# element type), as large as the largest so far: for a process that runs many plans one after
# the other on one stream, as the tuner's phase 3 does (11 December 2026: with all of its
# options, hundreds of plans of one TC, each with 2 × 51 MB of buffers, ran an 11 GiB GPU out of
# memory). Not for plans that run concurrently (on different streams or tasks), which would
# overwrite each other's permuted operands.
const SHARE_PERMUTE_BUFFERS = Ref(false)
const PERMUTE_BUFFERS = Dict{Tuple{Symbol, DataType}, CuVector}()
function shared_permute_buffer(operand::Symbol, ::Type{T}, dims) where T
    n = prod(dims)
    buf = get(PERMUTE_BUFFERS, (operand, T), nothing)
    if buf === nothing || length(buf) < n
        # (the smaller one is left to the garbage collector)
        buf = PERMUTE_BUFFERS[(operand, T)] = CuVector{T}(undef, n)
    end
    return reshape(view(buf, 1:n), dims)
end

export contraction!
function contraction!(plan::ContractionPlan, α, a, b, β, c, d;
                      kernel=Kernel.matmul_singlestage)
    unaryOpA = plan.desc.descA.unaryOp
    unaryOpB = plan.desc.descB.unaryOp
    unaryOpC = plan.desc.descC.unaryOp
    unaryOpD = plan.desc.descD.unaryOp

    α = plan.desc.computeType(α)
    @assert α == plan.alpha "α must match the one in the plan"
    β = plan.desc.computeType(β)
    @assert β == plan.beta "β must match the one in the plan"

    if plan.algo == ALGO_GETT
        a, b = elementwise_passes!(plan, a, b)
        run_kernels(plan, a, b, c, d)
    elseif plan.algo == ALGO_TGETT
        a, b = permuted_operands!(plan, a, b)
        a, b = elementwise_passes!(plan, a, b)
        run_kernels(plan, a, b, c, d)
    elseif plan.algo == ALGO_TTGT
        ttgt_contraction!(plan.algorithmPlan, α, a, b, d)
    else
        throw(ArgumentError("Unsupported algorithm!"))
    end
end

export contraction!
function contraction!(plan::ContractionPlan, α, a, b, β, c, d, opAB, opABC)
    if (opAB == *) && (opABC == +)
        contraction!(plan, α, a, b, β, c, d)
    elseif (opAB == +) && (opABC == max)
        if plan.algo == ALGO_TGETT
            # plan.desc has the operands in GEMM order: permute them, and plan a GETT on that
            a, b = permuted_operands!(plan, a, b)
            plan = ContractionPlan(plan.desc, α, a, b, β, c, d;
                                   algo=ALGO_GETT, operator=Operator.TropicalFPUOp)
        else
            plan = ContractionPlan(plan.desc, α, a, b, β, c, d;
                                   plan.algo, operator=Operator.TropicalFPUOp)
        end
        contraction!(plan, α, a, b, β, c, d)
    else
        error("Unsupported operator combination!")
    end
end

export elementwiseTrinary!
function elementwiseTrinary!(plan::ContractionPlan, α, a, b, β, c, d, opAB, opABC)
    # Future work: reuse GemmKernels building blocks
    error("Not implemented yet!")
end

export elementwiseBinary!
function elementwiseBinary!(plan::ContractionPlan, α, a, β, c, d, opAB)
    # Future work: reuse GemmKernels building blocks
    error("Not implemented yet!")
end


export reduction!
function reduction!(α, a, β, c, d, opReduce)
    # Future work: reuse GemmKernels building blocks
    error("Not implemented yet!")
end

export permutation!
function permutation!(plan::ContractionPlan, α, a, d)
    # Future work: reuse GemmKernels building blocks
    error("Not implemented yet!")
end
