# ALGO_TTGT (transpose, transpose, GEMM, transpose; 21 December 2026): on Hopper GPUs, the
# operands permuted (permute_tensor!) into matrices for GemmKernels.Hopper's GEMM kernel (TMA,
# wgmma), which writes D straight into the contraction's layout through a table of offsets per
# row and per column, so that D is never permuted. On an H100 NVL its GEMMs of TCCG TC20-30 ran at
# 106-118% of cuTENSOR's whole contractions; with the permutations, the contractions at 84-98% of
# cuTENSOR's own choice (and 3-23 times as fast as its GETT, whose GEMM is no Hopper kernel).
#
# The GEMM: rows from one operand, columns from the other, so that the columns run along D's
# stride-1 mode (16-byte stores where its runs allow). Each operand is a matrix of its free modes
# and the contracted ones, either K-major (K's modes first) or MN-major (its free modes first;
# wgmma's transpose flags), as `layout` says:
#   :keep    (the default) each operand keeps its stride-1 mode contiguous where it can: K-major
#            with K's order starting with that mode if it is a contracted one, MN-major with that
#            mode first if it is a free one (where the free modes' product is a multiple of 8, as
#            TMA's 16-byte rows need). A permutation that keeps the stride-1 mode moves whole runs
#            of it (permute_rows_vec_kernel) instead of transposing; where an operand already is
#            such a matrix, none (TCCG TC12). The faster layout on 10 of TC12 and TC20-30 on the
#            H100 (hopper-ttgt job 43140241), as fast on the 11th.
#   :kmajor  both K-major, K's modes in A's order.
#   :auto    of all orders of K's modes (if it has at most 4) and each operand K- or MN-major (its
#            free modes in its own order), the one whose permutations move the fewest weighted
#            bytes (permute_weight), :keep's unless another is at least 1% lighter. On the H100
#            (p206, 22 December 2026): TCCG TC13's A kept as it is and only B permuted (48 us
#            against 94 for both), TC14's A MN-major (52 us against 75 for a K-major transpose).
#            D's stride-1 mode stays the columns' first wherever :keep's plan has it there.
#   :swap    (24 December 2026) as :auto, but the rows along D's stride-1 mode (the kernel's DROWS): for a
#            contraction whose other operand has few free elements, so that the tile's width (any multiple of 8,
#            the rows only multiples of 64) can fit those (TCCG TC9, TC11, TC15). An operand of the
#            rows with free modes on both sides of the contracted ones needs no permutation where the ones
#            before them make a multiple of 64: the kernel reads it in slices (TC11).
# Restrictions (ArgumentError otherwise): FP16 A, B and D, β = 0, no unary operations, every mode
# either free (in D and one operand) or contracted (in A and B, not in D), A and B dense, a GPU
# where GemmKernels.Hopper.available().

using GemmKernels: Hopper

mutable struct TTGTPlan <: AbstractAlgorithmPlan
    rows_from::Symbol           # :A or :B: the operand that gives the GEMM's rows
    rowperm                     # the permutation of that operand's modes (permute_tensor!), or nothing
    colperm
    rowdims::Vector{Int}        # the permuted operands' extents
    coldims::Vector{Int}
    TA::Bool                    # the rows' operand MN-major (else K-major)
    TB::Bool
    K::Int
    MR::Int
    NR::Int
    rowoff::Vector{Int32}       # D's offset of each row and column (host; on the device on first use)
    coloff::Vector{Int32}
    vec8::Bool                  # D's columns in runs of 8 contiguous elements (16-byte stores)
    config::NamedTuple          # Hopper.plan_gemm's configuration
    layout::Symbol
    slices::Union{Nothing,NTuple{2,Int}}      # plan_gemm's
    # (made on first use: no CUDA context needed to plan)
    rowbuf
    colbuf
    devtables
    gemm                        # the last Hopper.GemmPlan, for the operands' and D's addresses in `key`
    key
end

function Base.show(io::IO, p::TTGTPlan)
    print(io, "TTGTPlan($(p.layout): rows $(p.MR) from $(p.rows_from) ($(p.TA ? "MN" : "K")-major, ",
          p.rowperm === nothing ? "not permuted" : "permuted $(p.rowperm)", "), columns $(p.NR) (",
          p.TB ? "MN" : "K", "-major, ", p.colperm === nothing ? "not permuted" : "permuted $(p.colperm)",
          "), K $(p.K); $(p.config))")
end

# a dense column-major descriptor
is_dense(desc::TensorDescriptor) = desc.stride == cumprod([1; desc.extent[1:end-1]])

# The cost of permute_tensor! from `src`'s order of modes to `target`'s, per element, relative to
# a plain copy, as measured on the H100 (p206): none if nothing moves; about 1.2 if the stride-1
# mode stays first (whole runs of it moved, permute_rows_vec_kernel); about 1.25 if the second
# mode becomes the first (a transpose of the two leading modes); up to 1.75 otherwise.
function permute_weight(src, target)
    target == src && return 0.0
    target[1] == src[1] && return 1.2
    length(src) > 1 && target[1] == src[2] && return 1.25
    return 1.75
end
# every order of `v` (v itself for more than 4 modes)
mode_orders(v) = length(v) > 4 ? [collect(v)] : length(v) <= 1 ? [collect(v)] :
                 [vcat([v[i]], o) for i in eachindex(v) for o in mode_orders(deleteat!(collect(v), i))]

function setUpTTGT(desc::ContractionDescriptor, α, β; layout::Symbol = :keep, hopperConfig = (;))
    layout in (:keep, :kmajor, :auto, :swap, :slices) || throw(ArgumentError("ALGO_TTGT: layout must be :keep, :kmajor, :auto, :swap or :slices, not :$layout"))
    for (name, d) in (("A", desc.descA), ("B", desc.descB), ("D", desc.descD))
        d.dataType == Float16 || throw(ArgumentError("ALGO_TTGT: $name is $(d.dataType), not Float16"))
    end
    for (name, d) in (("A", desc.descA), ("B", desc.descB), ("C", desc.descC), ("D", desc.descD))
        d.unaryOp === identity || throw(ArgumentError("ALGO_TTGT: no unary operations ($name has $(d.unaryOp))"))
    end
    iszero(β) || throw(ArgumentError("ALGO_TTGT: β must be 0 (the GEMM kernel computes α ⋅ A ⋅ B)"))
    is_dense(desc.descA) && is_dense(desc.descB) || throw(ArgumentError("ALGO_TTGT: A and B must be dense"))
    modeA, modeB, modeD = collect(desc.modeA), collect(desc.modeB), collect(desc.modeD)
    ext = Dict{eltype(modeA),Int}()
    for (modes, d) in ((modeA, desc.descA), (modeB, desc.descB), (modeD, desc.descD)), (i, m) in enumerate(modes)
        e = d.extent[i]
        get!(ext, m, e) == e || throw(DimensionMismatch("ALGO_TTGT: mode $m has extents $(ext[m]) and $e"))
    end
    dstride = Dict(m => desc.descD.stride[i] for (i, m) in enumerate(modeD))
    Mm = [m for m in modeD if m in modeA]
    Nm = [m for m in modeD if m in modeB]
    Km = [m for m in modeA if m in modeB]
    isempty(intersect(Mm, Nm)) && isempty(intersect(Km, modeD)) ||
        throw(ArgumentError("ALGO_TTGT: no batch modes (in A, B and D)"))
    sort([Mm; Km]) == sort(modeA) && sort([Nm; Km]) == sort(modeB) ||
        throw(ArgumentError("ALGO_TTGT: every mode of A and B must be free (in D) or contracted (in both)"))
    sort([Mm; Nm]) == sort(modeD) || throw(ArgumentError("ALGO_TTGT: D's modes must be A's and B's free modes"))
    E(modes) = prod((ext[m] for m in modes); init = 1)
    # the columns run along D's stride-1 mode
    d1 = modeD[argmin(desc.descD.stride)]
    swap = layout == :swap
    cols_from_A = (d1 in Mm) != swap
    rowfree, colfree = cols_from_A ? (Nm, Mm) : (Mm, Nm)
    rowmodes, colmodes = cols_from_A ? (modeB, modeA) : (modeA, modeB)
    K, MR, NR = E(Km), E(rowfree), E(colfree)
    Kord, rmodes, cmodes, TA, TB = Km, rowfree, colfree, false, false
    slices = nothing
    if layout in (:keep, :auto, :swap, :slices)
        r1, c1 = rowmodes[1], colmodes[1]
        Kord = r1 in Km ? [r1; filter(!=(r1), Km)] : c1 in Km ? [c1; filter(!=(c1), Km)] : Km
        TA = !(r1 in Km) && MR % 8 == 0
        TA && (rmodes = [r1; filter(!=(r1), rowfree)])
        TB = !(c1 in Km) && NR % 8 == 0
        TB && (cmodes = [c1; filter(!=(c1), colfree)])
    end
    if swap || layout == :slices         # free modes, all contracted ones, free modes?
        ks = findall(in(Km), rowmodes)
        before, after = rowmodes[1:ks[1]-1], rowmodes[ks[end]+1:end]
        if !isempty(before) && !isempty(after) && length(ks) == ks[end] - ks[1] + 1 && (!swap || before[1] == d1) && E(before) % 8 == 0 && E(before) >= 64
            slices = (E(before), E(before) * K)
            Kord, rmodes, TA = rowmodes[ks], [before; after], true
        end
    end
    layout == :slices && slices === nothing && throw(ArgumentError("ALGO_TTGT: the rows' operand is not made of slices"))
    if layout in (:auto, :swap, :slices)
        tma_ok(ta, tb) = (ta ? MR : K) % 8 == 0 && (tb ? NR : K) % 8 == 0
        weight(kord, rm, cm, ta, tb) = (slices === nothing ? permute_weight(rowmodes, ta ? [rm; kord] : [kord; rm]) * E(rowmodes) : 0.0) +
                                       permute_weight(colmodes, tb ? [cm; kord] : [kord; cm]) * E(colmodes)
        best = tma_ok(TA, TB) ? weight(Kord, rmodes, cmodes, TA, TB) : Inf
        rm = [m for m in rowmodes if m in rowfree]
        cm = [m for m in colmodes if m in colfree]
        # D's stride-1 mode first among the columns keeps D's stores vectorised (vec8 below): a
        # candidate may not give that up where :keep's plan has it (TCCG TC2 and TC5 on the H100,
        # p208: 7 and 12% slower without it, the permutation saved notwithstanding)
        cms = cmodes[1] == d1 ? unique([[d1; filter(!=(d1), cm)]]) : unique([cm, [d1; filter(!=(d1), cm)]])
        # (:swap: the same for the rows)
        swap && rowmodes[1] != d1 && (rm = [d1; filter(!=(d1), rm)])
        for kord in mode_orders(Km), cmc in cms, ta in (false, true), tb in (false, true)
            tma_ok(ta, tb) || continue
            slices === nothing || (ta && kord == Kord) || continue
            w = weight(kord, rm, cmc, ta, tb)
            if w < 0.99best
                best, Kord, cmodes, TA, TB = w, kord, cmc, ta, tb
                slices === nothing && (rmodes = rm)
            end
        end
    end
    # TMA's rows: multiples of 16 bytes
    (TA ? MR : K) % 8 == 0 && (TB ? NR : K) % 8 == 0 ||
        throw(ArgumentError("ALGO_TTGT: the GEMM's leading dimensions ($(TA ? "MR = $MR" : "K = $K"), " *
                            "$(TB ? "NR = $NR" : "K = $K")) must be multiples of 8"))
    rtarget = TA ? [rmodes; Kord] : [Kord; rmodes]
    ctarget = TB ? [cmodes; Kord] : [Kord; cmodes]
    perm_of(srcmodes, target) = (p = Tuple(findfirst(==(m), srcmodes) for m in target); p == Tuple(1:length(p)) ? nothing : p)
    function offsets(modes)
        off = Vector{Int32}(undef, E(modes))
        for i in 0:length(off)-1
            r, o = i, 0
            for m in modes
                o += (r % ext[m]) * dstride[m]
                r ÷= ext[m]
            end
            o < typemax(Int32) || throw(ArgumentError("ALGO_TTGT: D's offsets need more than 32 bits"))
            off[i+1] = o
        end
        return off
    end
    rowoff, coloff = offsets(rmodes), offsets(cmodes)
    runs, others = swap ? (rowoff, coloff) : (coloff, rowoff)
    vec8 = length(runs) % 8 == 0 && all(x -> x % 8 == 0, others) &&
           all(i -> runs[i] == runs[8 * ((i - 1) ÷ 8) + 1] + (i - 1) % 8 && runs[8 * ((i - 1) ÷ 8) + 1] % 8 == 0, eachindex(runs))
    return TTGTPlan(cols_from_A ? :B : :A, slices === nothing ? perm_of(rowmodes, rtarget) : nothing, perm_of(colmodes, ctarget),
                    [ext[m] for m in rtarget], [ext[m] for m in ctarget], TA, TB, K, MR, NR, rowoff, coloff,
                    vec8, merge(Hopper.DEFAULT_CONFIG, hopperConfig, (; DROWS = swap)), layout, slices, nothing, nothing, nothing, nothing, nothing)
end

# D = α ⋅ A ⋅ B: the permutations into the plan's buffers, then the GEMM (planned again when an
# operand's or D's address changed)
function ttgt_contraction!(p::TTGTPlan, α, a, b, d)
    rsrc, csrc = p.rows_from == :A ? (a, b) : (b, a)
    if p.rowperm !== nothing
        p.rowbuf === nothing && (p.rowbuf = CuArray{Float16}(undef, Tuple(p.rowdims)))
        rsrc = permute_tensor!(p.rowbuf, rsrc, p.rowperm)
    end
    if p.colperm !== nothing
        p.colbuf === nothing && (p.colbuf = CuArray{Float16}(undef, Tuple(p.coldims)))
        csrc = permute_tensor!(p.colbuf, csrc, p.colperm)
    end
    p.devtables === nothing && (p.devtables = (CuArray(p.rowoff), CuArray(p.coloff)))
    d isa CuArray{Float16} || throw(ArgumentError("ALGO_TTGT: D must be a CuArray{Float16}, not $(typeof(d))"))
    key = (pointer(rsrc), pointer(csrc), pointer(d), α)
    if p.key != key
        vec8 = p.vec8 && reinterpret(UInt, pointer(d)) % 16 == 0
        lda = p.slices !== nothing ? p.slices[1] : p.TA ? p.MR : p.K
        p.gemm = Hopper.plan_gemm(d, p.devtables..., α, rsrc, lda, csrc, p.TB ? p.NR : p.K,
                                  p.K, p.MR, p.NR; TA = p.TA, TB = p.TB, VEC8 = vec8, (p.slices === nothing ? (;) : (; slices = p.slices))..., p.config...)
        p.key = key
    end
    p.gemm()
    return d
end
