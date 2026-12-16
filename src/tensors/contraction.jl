using GemmKernels.Tensors
using GemmKernels.Operator

# ALGO_TGETT (transpose, then GETT): permuting an operand first can pay off where the GETT
# kernel's copies of it cannot be contiguous, e.g. when both operands have a different contracted
# mode as their stride-1 mode (TCCG TC14, TC28 and TC30: no order of K suits both). In GEMM order,
# A is stored as (M modes, K modes) and B as (K modes, N modes), M and N in the order of C's
# modes and K in A's order, so that the GETT layouts copy both contiguously.
export gemm_order
function gemm_order(modeA, modeB, modeC)
    M = filter(in(modeA), modeC)
    N = filter(in(modeB), modeC)
    K = filter(in(modeB), modeA)
    return vcat(M, K), vcat(K, N)
end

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
    targetA, targetB = gemm_order(desc.modeA, desc.modeB, desc.modeC)
    function permuted(tdesc, modes, target, x)
        perm = [findfirst(==(m), modes) for m in target]
        extent = tdesc.extent[perm]
        stride = collect(Int, cumprod([1; extent[1:end-1]]))
        TensorDescriptor(tdesc.numModes, extent, stride, tdesc.dataType, tdesc.unaryOp),
            Tuple(perm), placeholder(x, extent)
    end
    descA, modeA, permA = desc.descA, desc.modeA, nothing
    descB, modeB, permB = desc.descB, desc.modeB, nothing
    if permute in (:A, :AB)
        descA, permA, a = permuted(desc.descA, desc.modeA, targetA, a)
        modeA = targetA
    end
    if permute in (:B, :AB)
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
    matmulPlan::GemmKernels.MatmulPlan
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

    function ContractionPlan(desc::ContractionDescriptor, α, a, b, β, c, d;
                             algo::ALGO=ALGO_GETT, operator=Operator.WMMAOp,
                             blockShape=nothing, warpsPerBlock=nothing, computeWarp=nothing,
                             kernel=Kernel.matmul_singlestage, splitK=1, indexing=:default,
                             edge=:pad, permute::Symbol=(algo == ALGO_TGETT ? :AB : :none),
                             alphaPlacement::Symbol=ALPHA_PLACEMENT[],
                             sharedPadding::Symbol=SHARED_PADDING[], fuseModes::Bool=GETTLayout.FUSE_MODES[],
                             directPointers::Bool=Layout.direct_pointers())
        alphaPlacement in (:fragments, :accumulators) ||
            throw(ArgumentError("alphaPlacement must be :fragments or :accumulators, not :$alphaPlacement"))
        permA, permB = nothing, nothing
        if algo == ALGO_TGETT
            permute in (:A, :B, :AB) ||
                throw(ArgumentError("ALGO_TGETT permutes A, B or both (permute = :A, :B or :AB), not permute = :$permute"))
            desc, permA, permB, a, b = permuted_operands(desc, permute, a, b)
        elseif permute != :none
            throw(ArgumentError("permute = :$permute needs algo = ALGO_TGETT"))
        end

        if algo == ALGO_GETT || algo == ALGO_TGETT
            algorithmPlan =
                setUpGETTKernel(desc, operator, blockShape, warpsPerBlock, computeWarp, α, β;
                                indexing, edge, sharedPadding, fuseModes, directPointers)

            unaryOpA = desc.descA.unaryOp
            unaryOpB = desc.descB.unaryOp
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
                transform_global_to_shared_c = Transform.Elementwise(x -> β * unaryOpC(x)),
                transform_regs_to_shared_d = transf_d,
                transform_shared_to_global_d = transf_out,
                kernel, split_k = splitK)

        else
            throw(ArgumentError("Unsupported algorithm $algo: only ALGO_GETT and ALGO_TGETT are implemented"))
        end

        return new(desc, algo, algorithmPlan, operator, matmulPlan, α, β, permA, permB, nothing, nothing)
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
        indexing=:default,
        edge=:pad,
        permute::Symbol=(algo == ALGO_TGETT ? :AB : :none),
        alphaPlacement::Symbol=ALPHA_PLACEMENT[],
        sharedPadding::Symbol=SHARED_PADDING[],
        fuseModes::Bool=GETTLayout.FUSE_MODES[],
        directPointers::Bool=Layout.direct_pointers()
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
                               blockShape, warpsPerBlock, computeWarp, splitK, indexing, edge,
                               permute, alphaPlacement, sharedPadding, fuseModes, directPointers)
    end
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
        GemmKernels.matmul(plan.matmulPlan, a, b, c, d)
    elseif plan.algo == ALGO_TGETT
        a, b = permuted_operands!(plan, a, b)
        GemmKernels.matmul(plan.matmulPlan, a, b, c, d)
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
