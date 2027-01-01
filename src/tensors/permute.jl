using CUDA

# 32-bit integer literals in the kernels (1I32 == Int32(1)), so that index arithmetic stays 32-bit
struct Int32Literal end
const I32 = Int32Literal()
Base.:(*)(x::Integer, ::Int32Literal) = Int32(x)

# Permuting dense column-major tensors on the GPU: dst = permutedims(src, perm), as the
# transposition step of ALGO_TGETT (see contraction.jl). CUDA.jl's generic permutedims! reads
# or writes with a stride and runs 3.5-38 times slower than a plain copy of the tensor on the
# TCCG operands (RTX 2080 Ti and RTX 4070, 2 December 2026); these kernels read and write
# contiguously:
# - when the stride-1 mode stays first (perm[1] == 1), a warp copies whole rows of that mode, in
#   both tensors contiguous;
# - otherwise, a thread block transposes a tile of src's stride-1 mode and the mode that becomes
#   dst's stride-1 mode through shared memory, as in a matrix transpose, for one combination
#   of the other modes.
# Modes that stay next to each other, in the same order, are merged first (fewer, longer modes).
#
# A first version computed every block's position with 64-bit divisions in every thread, and
# copied one element per thread in the first case: 2-9 times slower than a copy on the RTX 2080
# Ti, 2-3 times on the RTX 4070 (3 December 2026), where 64-bit division is emulated and slow.
# Now the indices are 32-bit, the other modes' offsets are computed once per block (tiles) or
# per warp and row (rows), and a thread copies 4-16 elements; and the tiles' blocks run in the
# order of memory (see permute_tiled_kernel).

const PERMUTE_ROWS = 8          # warps per block (threads: 32 x PERMUTE_ROWS)
const PERMUTE_ROWS_PER_WARP = 4 # rows a warp copies in the first case
const PERMUTE_SEGMENT = 1024    # elements of a row per block in the first case
# permute_rows_vec_kernel: steps a warp copies at once, warps per block
const PERMUTE_VEC_STEPS = Ref(4)
const PERMUTE_VEC_WARPS = Ref(16)

# the offsets in src and dst of the element whose indices in the modes `skip` does not mark are
# given by `rest` (0-based, counted over those modes in src order). Unrolled at compile time, so
# that the tuples are indexed by constants only: indexed by a value (a mode number), they were
# kept in local memory, and the kernels loaded them from there in every block (3.9-5.2 million
# local loads, 8-11% of the instructions, for TCCG TC14's and TC28's permutations on the RTX
# 4070, 3 December 2026; cuTENSOR's permutations executed 4-14 times fewer instructions).
# Inlined: as a call of its own (a generated function is not inlined by default), with its
# tuples passed through the stack, it made the row kernel 1.3-2.4 times slower and the tiled
# ones up to 2.2 times (p7, 3 December).
@generated function permute_base_masked(rest::Int32, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                                        dstride::NTuple{N,Int32}, skip::NTuple{N,Bool}) where N
    body = Expr(:block, Expr(:meta, :inline), :(src_off = Int32(0)), :(dst_off = Int32(0)))
    for i in 1:N
        push!(body.args, quote
            if !(@inbounds skip[$i])
                e = @inbounds ext[$i]
                idx = rest % e
                rest = rest ÷ e
                src_off += idx * @inbounds sstride[$i]
                dst_off += idx * @inbounds dstride[$i]
            end
        end)
    end
    push!(body.args, :(return src_off, dst_off))
    return body
end

# the offset of index r (0-based) of the modes with extents `qext` and strides `qstride`, taken
# together (the first fastest), unrolled at compile time and inlined (see permute_base_masked)
@generated function permute_offset(r::Int32, qext::NTuple{K,Int32}, qstride::NTuple{K,Int32}) where K
    body = Expr(:block, Expr(:meta, :inline), :(off = Int32(0)))
    for k in 1:K
        push!(body.args, quote
            e = @inbounds qext[$k]
            off += (r % e) * @inbounds qstride[$k]
            r = r ÷ e
        end)
    end
    push!(body.args, :(return off))
    return body
end

# grid: one block per TX x TQ tile (TX along src's mode 1, TQ along mode q, dst's mode 1, of
# extent `eq` and src stride `sq`; both multiples of 32), numbered with the tile along src's
# mode 1 fastest, then the tile along mode q, then the combination of the other modes (those
# `skip` does not mark), in src's order. So the blocks that run at the same time cover one
# stretch of both tensors: numbered the other way round (the other modes fastest), each 32-byte sector of dst
# was written in parts by blocks that ran far apart, and evicted from L2 in between, which
# wrote 4.6 times the tensor to DRAM for TCCG TC28 on an RTX 2080 Ti (3 December 2026).
# Visiting the other modes in dst's order instead made the permutations of TC14, TC20 and TC28
# 1.2-1.8 times slower on both GPUs (3 December), so src's order it is.
function permute_tiled_kernel(dst, src, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                              dstride::NTuple{N,Int32}, eq::Int32, sq::Int32, skip::NTuple{N,Bool},
                              tiles1::Int32, tilesq::Int32, ::Val{TX}, ::Val{TQ}) where {N, TX, TQ}
    T = eltype(dst)
    # pad the tile's columns by 4 bytes, so that reading a row of it is free of bank conflicts
    tile = CuStaticSharedArray(T, (TX + max(1, 4 ÷ sizeof(T)), TQ))
    b = blockIdx().x - 1I32
    t1 = (b % tiles1) * Int32(TX)
    b ÷= tiles1
    tq = (b % tilesq) * Int32(TQ)
    rest = b ÷ tilesq
    src_base, dst_base = permute_base_masked(rest, ext, sstride, dstride, skip)
    tx = threadIdx().x          # 1:32
    ty = threadIdx().y          # 1:PERMUTE_ROWS
    e1 = @inbounds ext[1]
    d1 = @inbounds dstride[1]

    # read: consecutive threads along src's stride-1 mode
    for c in 0I32:Int32(TX ÷ 32 - 1)
        x = c * 32I32 + tx                      # 1:TX
        i1 = t1 + x
        for k in 0I32:Int32(TQ ÷ PERMUTE_ROWS - 1)
            y = k * Int32(PERMUTE_ROWS) + ty    # 1:TQ
            iq = tq + y
            if i1 <= e1 && iq <= eq
                @inbounds tile[x, y] = src[src_base + i1 + (iq - 1I32) * sq]
            end
        end
    end
    sync_threads()

    # write: consecutive threads along mode q, dst's stride-1 mode
    for c in 0I32:Int32(TQ ÷ 32 - 1)
        y = c * 32I32 + tx
        iq = tq + y
        for k in 0I32:Int32(TX ÷ PERMUTE_ROWS - 1)
            x = k * Int32(PERMUTE_ROWS) + ty
            i1 = t1 + x
            if i1 <= e1 && iq <= eq
                @inbounds dst[dst_base + iq + (i1 - 1I32) * d1] = tile[x, y]
            end
        end
    end
    return
end

# The tiled transpose with dst's leading modes, the modes before src's stride-1 mode in dst
# (in dst order, more than one; their extents `qexts` and src strides `qstrides`), taken
# together as one mode Q of extent `qext`, which
# is contiguous in dst: a block writes whole runs of TQ elements of dst, and the blocks that
# run at the same time write neighbouring runs. With Q only dst's stride-1 mode, as in
# permute_tiled_kernel, TCCG TC28's A (e, a, f, b -> a, b, e, f; all extents 72) was written as
# separate rows of 144 bytes, each sharing its first and last 32-byte sector with a row that a
# block far apart wrote: 3.4 times the tensor went to DRAM on an RTX 2080 Ti, and the
# permutation took 3.4-5.5 times as long as a copy (3 December 2026). Each block first works out
# src's offsets of its TQ indices along Q (in shared memory); the other modes are as in
# permute_tiled_kernel, in src order.
function permute_tiled_q_kernel(dst, src, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                                dstride::NTuple{N,Int32}, qexts::NTuple{QM,Int32},
                                qstrides::NTuple{QM,Int32}, qext::Int32,
                                skip::NTuple{N,Bool}, tiles1::Int32, tilesq::Int32,
                                ::Val{TX}, ::Val{TQ}) where {N, QM, TX, TQ}
    T = eltype(dst)
    tile = CuStaticSharedArray(T, (TX + max(1, 4 ÷ sizeof(T)), TQ))
    qoff = CuStaticSharedArray(Int32, TQ)
    b = blockIdx().x - 1I32
    t1 = (b % tiles1) * Int32(TX)
    b ÷= tiles1
    tq = (b % tilesq) * Int32(TQ)
    rest = b ÷ tilesq
    src_base, dst_base = permute_base_masked(rest, ext, sstride, dstride, skip)
    tx = threadIdx().x          # 1:32
    ty = threadIdx().y          # 1:PERMUTE_ROWS
    e1 = @inbounds ext[1]
    d1 = @inbounds dstride[1]

    # src's offset of each of the tile's indices along Q
    lid = tx + (ty - 1I32) * 32I32
    if lid <= Int32(TQ)
        r = tq + lid - 1I32
        @inbounds qoff[lid] = r < qext ? permute_offset(r, qexts, qstrides) : 0I32
    end
    sync_threads()

    # read: consecutive threads along src's stride-1 mode
    for c in 0I32:Int32(TX ÷ 32 - 1)
        x = c * 32I32 + tx
        i1 = t1 + x
        for k in 0I32:Int32(TQ ÷ PERMUTE_ROWS - 1)
            y = k * Int32(PERMUTE_ROWS) + ty
            if i1 <= e1 && tq + y <= qext
                @inbounds tile[x, y] = src[src_base + i1 + qoff[y]]
            end
        end
    end
    sync_threads()

    # write: consecutive threads along Q, contiguous in dst
    for c in 0I32:Int32(TQ ÷ 32 - 1)
        y = c * 32I32 + tx
        iq = tq + y
        for k in 0I32:Int32(TX ÷ PERMUTE_ROWS - 1)
            x = k * Int32(PERMUTE_ROWS) + ty
            i1 = t1 + x
            if i1 <= e1 && iq <= qext
                @inbounds dst[dst_base + iq + (i1 - 1I32) * d1] = tile[x, y]
            end
        end
    end
    return
end

# The tiled transpose (as permute_tiled_q_kernel, any number of Q modes) for 2-byte elements,
# two per thread: 4-byte loads along src's stride-1 mode and 4-byte stores along Q, through
# `srcp` and `dstp`, the tensors' pointers as 32-bit words. Needs both extents even and both
# tensors 4-byte aligned (permute_pairs_eligible). On the RTX 2080 Ti, the kernels with one
# 2-byte element per thread took twice as long as a copy even where the tiles fit (TCCG TC14,
# extents 312; on the RTX 4070, as long as a copy; 3 December 2026), so this is one of the
# variants choose_permute_variant! measures (PERMUTE_VARIANT).
function permute_tiled_pairs_kernel(srcp::Core.LLVMPtr{UInt32}, dstp::Core.LLVMPtr{UInt32}, ::Type{T},
                                    ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                                    dstride::NTuple{N,Int32}, qexts::NTuple{QM,Int32},
                                    qstrides::NTuple{QM,Int32}, qext::Int32,
                                    skip::NTuple{N,Bool}, tiles1::Int32, tilesq::Int32,
                                    ::Val{TX}, ::Val{TQ}) where {T, N, QM, TX, TQ}
    # padded by one element: TX + 1 is odd, so the 4-byte steps of the reads along Q below
    # land in different banks
    tile = CuStaticSharedArray(T, (TX + 1, TQ))
    qoff = CuStaticSharedArray(Int32, TQ)
    b = blockIdx().x - 1I32
    t1 = (b % tiles1) * Int32(TX)
    b ÷= tiles1
    tq = (b % tilesq) * Int32(TQ)
    rest = b ÷ tilesq
    src_base, dst_base = permute_base_masked(rest, ext, sstride, dstride, skip)
    tx = threadIdx().x          # 1:32
    ty = threadIdx().y          # 1:PERMUTE_ROWS
    e1 = @inbounds ext[1]
    d1 = @inbounds dstride[1]

    lid = tx + (ty - 1I32) * 32I32
    if lid <= Int32(TQ)
        r = tq + lid - 1I32
        @inbounds qoff[lid] = r < qext ? permute_offset(r, qexts, qstrides) : 0I32
    end
    sync_threads()

    # read: a pair of elements along src's stride-1 mode per thread (x odd; all offsets even,
    # as e1 is: src's other strides are multiples of it)
    for c in 0I32:Int32(cld(TX, 64) - 1)
        x = (c * 32I32 + tx - 1I32) * 2I32 + 1I32
        i1 = t1 + x
        x < Int32(TX) || continue
        for k in 0I32:Int32(TQ ÷ PERMUTE_ROWS - 1)
            y = k * Int32(PERMUTE_ROWS) + ty
            if i1 < e1 && tq + y <= qext
                o = src_base + i1 - 1I32 + @inbounds qoff[y]
                v = unsafe_load(srcp, o ÷ 2I32 + 1I32, Val(4))
                @inbounds tile[x, y] = reinterpret(T, v % UInt16)
                @inbounds tile[x + 1I32, y] = reinterpret(T, (v >> 16) % UInt16)
            end
        end
    end
    sync_threads()

    # write: a pair along Q per thread (contiguous in dst; qext even, and so dst's strides)
    for c in 0I32:Int32(cld(TQ, 64) - 1)
        y = (c * 32I32 + tx - 1I32) * 2I32 + 1I32
        iq = tq + y
        y < Int32(TQ) || continue
        for k in 0I32:Int32(TX ÷ PERMUTE_ROWS - 1)
            x = k * Int32(PERMUTE_ROWS) + ty
            i1 = t1 + x
            if i1 <= e1 && iq < qext
                lo = reinterpret(UInt16, @inbounds tile[x, y])
                hi = reinterpret(UInt16, @inbounds tile[x, y + 1I32])
                o = dst_base + iq - 1I32 + (i1 - 1I32) * d1
                unsafe_store!(dstp, UInt32(lo) | (UInt32(hi) << 16), o ÷ 2I32 + 1I32, Val(4))
            end
        end
    end
    return
end

# grid: x groups of PERMUTE_ROWS * PERMUTE_ROWS_PER_WARP rows (combinations of modes 2:N), y
# segments of PERMUTE_SEGMENT elements of mode 1; a warp copies PERMUTE_ROWS_PER_WARP rows
function permute_rows_kernel(dst, src, ext::NTuple{N,Int32}, sstride::NTuple{N,Int32},
                             dstride::NTuple{N,Int32}, rows::Int32) where N
    lane = threadIdx().x        # 1:32
    warp = threadIdx().y - 1I32
    e1 = @inbounds ext[1]
    e2 = @inbounds ext[2]
    d2 = @inbounds dstride[2]
    first_i = (blockIdx().y - 1I32) * Int32(PERMUTE_SEGMENT)
    last_i = min(e1, first_i + Int32(PERMUTE_SEGMENT))
    r = ((blockIdx().x - 1I32) * Int32(PERMUTE_ROWS) + warp) * Int32(PERMUTE_ROWS_PER_WARP)
    r < rows || return
    # rows are consecutive in src (mode 1 first, then modes 2:N in order): row r starts at r * e1
    src_off = r * e1
    skip1 = ntuple(i -> i == 1, Val(N))
    _, dst_off = permute_base_masked(r, ext, sstride, dstride, skip1)
    i2 = r % e2                 # the row's index in mode 2, to step to the next row
    for _ in 1:PERMUTE_ROWS_PER_WARP
        i = first_i + lane
        while i <= last_i
            @inbounds dst[dst_off + i] = src[src_off + i]
            i += 32I32
        end
        r += 1I32
        r < rows || break
        src_off += e1
        i2 += 1I32
        if i2 < e2
            dst_off += d2
        else
            # a carry into the next modes: recompute
            i2 = 0I32
            _, dst_off = permute_base_masked(r, ext, sstride, dstride, skip1)
        end
    end
    return
end

# The first case in words of WS bytes (16, 8 or 4) instead of elements (21 December 2026): when
# a row of mode 1 is a whole number of words (and both tensors so aligned), a thread copies a
# word at a time, and a warp copies 32 ÷ W rows of W words at once (W ≤ 32: lane k ÷ W ... of
# rows r, r + 1, ...; each row's offset in dst worked out by one lane and shared through shared
# memory), or loops over a longer row 32 words at a time. permute_rows_kernel copies one
# element per thread and a row per warp: for rows of 72 FP16 elements (144 bytes; the
# permutations of TCCG TC20-30 that keep src's stride-1 mode first, as the H100's GEMM with
# MN-major operands takes them), 2-byte accesses with 32 - 8 lanes idle in every third step:
# 164 us for the two operands of TC20 on an H100 NVL, against 93 for cuTENSOR's and 71 for a
# plain copy (hopper-ttgt job 43140108).
# A warp works out the dst offsets of U x 32 ÷ W rows at once, then issues U loads before U
# stores (PERMUTE_VEC_STEPS), in blocks of PERMUTE_VEC_WARPS warps: on the H100 NVL, for five
# permutations of a 72^4 FP16 tensor that keep mode 1 first, U = 4 and 16 warps took 40.6 us
# per permutation (geometric mean; 95% of a plain copy's speed), U = 1 and 8 warps 54.8 us
# (p176, job 43140269; 1, 2, 4, 8 and 10 steps, 8 and 16 warps, and a persistent grid tried).
function permute_rows_vec_kernel(dstp::Core.LLVMPtr{V}, srcp::Core.LLVMPtr{V}, ext::NTuple{N,Int32},
                                 sstride::NTuple{N,Int32}, dstride::NTuple{N,Int32}, rows::Int32,
                                 W::Int32, epw::Int32, ::Val{U}, ::Val{NW}) where {V,N,U,NW}
    lane = threadIdx().x - 1I32           # 0:31
    wy = threadIdx().y                    # 1:NW
    warp = (blockIdx().x - 1I32) * Int32(NW) + wy - 1I32
    nwarps = gridDim().x * Int32(NW)
    skip1 = ntuple(i -> i == 1, Val(N))
    if W <= 32I32
        offs = CuStaticSharedArray(Int32, (32 * U, NW))
        R = 32I32 ÷ W                     # rows per warp and copy
        RU = R * Int32(U)                 # rows per warp and step
        k = lane ÷ W
        w = lane - k * W                  # (lanes with k >= R idle: 32 is not a multiple of W)
        r = warp * RU
        while r < rows                    # (the same for the whole warp)
            j = lane
            while j < RU
                if r + j < rows
                    _, o = permute_base_masked(r + j, ext, sstride, dstride, skip1)
                    @inbounds offs[j + 1I32, wy] = o ÷ epw
                end
                j += 32I32
            end
            sync_warp()
            # U loads, then U stores: more loads in flight (an idle or out-of-range lane loads
            # row 0's word w instead, which exists, and stores nothing)
            # (in a let: the closures must not capture r and w, which are assigned more than
            # once in this function: Julia would box them, which GPU code cannot have)
            let r = r, w = w, k = k, R = R
                xs = ntuple(Val(U)) do u
                    row = r + Int32(u - 1) * R + k
                    unsafe_load(srcp, (k < R && row < rows ? row : 0I32) * W + w + 1I32, Val(sizeof(V)))
                end
                ntuple(Val(U)) do u
                    row = r + Int32(u - 1) * R + k
                    if k < R && row < rows
                        unsafe_store!(dstp, xs[u], @inbounds(offs[Int32(u - 1) * R + k + 1I32, wy]) + w + 1I32, Val(sizeof(V)))
                    end
                    nothing
                end
            end
            sync_warp()
            r += nwarps * RU
        end
    else
        r = warp
        while r < rows
            _, o = permute_base_masked(r, ext, sstride, dstride, skip1)
            dw = o ÷ epw
            w = lane
            while w < W
                x = unsafe_load(srcp, r * W + w + 1I32, Val(sizeof(V)))
                unsafe_store!(dstp, x, dw + w + 1I32, Val(sizeof(V)))
                w += 32I32
            end
            r += nwarps
        end
    end
    return
end

# the word size (bytes) permute_rows_vec_kernel can use for rows of e1 elements, or 0
function permute_word_bytes(dst, src, e1)
    bytes = e1 * sizeof(eltype(src))
    a = try
        gcd(reinterpret(UInt, pointer(src)) % 16, reinterpret(UInt, pointer(dst)) % 16, 16)
    catch
        return 0
    end
    a = a == 0 ? 16 : a
    for ws in (16, 8, 4)
        ws <= a && bytes % ws == 0 && return ws
    end
    return 0
end
const PERMUTE_WORD_TYPES = Dict(16 => NTuple{4,VecElement{UInt32}}, 8 => NTuple{2,VecElement{UInt32}}, 4 => UInt32)
# (off: permute_rows_kernel as before; GemmKernels.Tensors.PERMUTE_ROWS_VECTOR[] = false)
const PERMUTE_ROWS_VECTOR = Ref(true)

# the number of elements in a word of 16 bytes where both stride-1 modes are whole numbers of such words, aligned; or 0
function permute_square_elements(dst, src, e1, eq)
    sizeof(eltype(src)) in (2, 4) || return 0
    E = 16 ÷ sizeof(eltype(src))
    e1 % E == 0 && eq % E == 0 || return 0
    try
        reinterpret(UInt, pointer(src)) % 16 == 0 && reinterpret(UInt, pointer(dst)) % 16 == 0 ? E : 0
    catch
        0
    end
end
# The transpose in boxes (25 December 2026, p289 and p292): a permutation whose reads and writes are long contiguous runs. For FP16 tensors of 72^4, src's and dst's
# stride-1 modes are only 144 bytes long. The kernels so far take a tile of those two modes, and so read and write pieces of at most 144
# bytes: 122-148 us on an A100, against 73 us for a transpose with long runs (TC12's 5136 x 5136) and 66 for a copy.
# Here a block takes a box: a tile of src's mode 1 and of mode q (dst's mode 1), and a few indices of src's and of dst's second modes, so that
# it reads and writes runs of 288, 576 or 1152 bytes. A thread loads a square of 8 x 8 elements as 8 words of 16 bytes, transposes it in its
# registers and puts it in shared memory in dst's order (words of 16 bytes again); after a barrier the box is stored word by word in dst's order.
# Each row of the box in shared memory (dst's mode 1) is rotated, by a number of words that depends on the square: without, a warp's words
# land in the same few banks, and its stores to shared memory take 9-24 cycles instead of about 5 (p289's first version: 100-113 us).
# One barrier; all accesses to global and shared memory are 16 bytes per thread, neighbouring lanes at neighbouring words.

# the coordinates of item i in a box of C[1] x C[2] x ... (constants), the modes taken in the order O (the first fastest)
@inline @generated function box_coordinates(i::Int32, ::Val{C}, ::Val{O}) where {C, O}
    N = length(C); ex = Expr(:block, Expr(:meta, :inline), :(r = reinterpret(UInt32, i)))
    for (n, m) in enumerate(O)
        if n == N
            push!(ex.args, :($(Symbol(:c, m)) = r % Int32))
        else
            push!(ex.args, :($(Symbol(:s, n)) = r ÷ $(UInt32(C[m]))), :($(Symbol(:c, m)) = (r - $(Symbol(:s, n)) * $(UInt32(C[m]))) % Int32), :(r = $(Symbol(:s, n))))
        end
    end
    push!(ex.args, Expr(:return, Expr(:tuple, (Symbol(:c, m) for m in 1:N)...)))
    ex
end
@inline @generated dots(a::NTuple{N,Int32}, b::NTuple{N,Int32}) where N = Expr(:block, Expr(:meta, :inline), foldl((x, y) -> :($x + $y), [:(@inbounds(a[$i]) * @inbounds(b[$i])) for i in 1:N]))
@inline @generated within(a::NTuple{N,Int32}, b::NTuple{N,Int32}) where N = Expr(:block, Expr(:meta, :inline), foldl((x, y) -> :($x & $y), [:(@inbounds(a[$i]) < @inbounds(b[$i])) for i in 1:N]))
# the box's strides in shared memory: per mode, in elements, mode q (dst's mode 1) first
box_strides(B, DO) = ntuple(m -> prod((B[DO[j]] for j in 1:findfirst(==(m), DO)-1); init = 1), length(B))

# B: the box's extents in elements (B[1] and B[q] multiples of 8). ext, ss, ds: the tensor's (merged) modes in src's order: extents, and strides in
# src and in dst, in elements. SO, DO: the modes in src's order and in dst's. TO: the order in which the blocks are numbered. NT: threads.
# first the block: the box's first element per mode
@inline @generated function box_base(block::Int32, tiles::NTuple{N,Int32}, ::Val{B}, ::Val{TO}) where {N, B, TO}
    ex = Expr(:block, Expr(:meta, :inline), :(r = reinterpret(UInt32, block)))
    for m in TO
        push!(ex.args, :(e = @inbounds(tiles[$m]) % UInt32), :(d = r ÷ e), :($(Symbol(:t, m)) = ((r - d * e) * $(UInt32(B[m]))) % Int32), :(r = d))
    end
    push!(ex.args, Expr(:return, Expr(:tuple, (Symbol(:t, m) for m in 1:N)...)))
    ex
end
# the word of a row where word c is kept: W words, rotated by the square's position along the other modes
rotation(N, Q, index) = foldl((x, y) -> :($x + $y), [index(m) for m in 1:N if m != Q])
@inline function rotated(c::Int32, by::Int32, ::Val{W}) where W
    x = c + ((by % UInt32) % UInt32(W)) % Int32
    return x >= Int32(W) ? x - Int32(W) : x
end
# a thread's item: the square's first word in src and in the box, and whether it is inside the tensor
@inline @generated function permute_boxes_load(it::Int32, base::NTuple{N,Int32}, ext, ss, ::Val{B}, ::Val{Q}, ::Val{SO}, ::Val{BS}) where {N, B, Q, SO, BS}
    C = ntuple(m -> m == 1 || m == Q ? B[m] ÷ 8 : B[m], N)
    e = [m == 1 || m == Q ? :(c[$m] * Int32(8)) : :(c[$m]) for m in 1:N]
    box = foldl((x, y) -> :($x + $y), [m == Q ? :(rotated(c[$Q], $(rotation(N, Q, m -> :(c[$m]))), $(Val(B[Q] ÷ 8)))) : m == 1 ? :(c[$m] * $(Int32(BS[m]))) : :(c[$m] * $(Int32(BS[m] ÷ 8))) for m in 1:N])
    quote
        Base.@_inline_meta
        c = box_coordinates(it, $(Val(C)), $(Val(SO)))
        at = $(Expr(:tuple, (:(@inbounds(base[$m]) + $(e[m])) for m in 1:N)...))
        return dots(at, ss) >> Int32(3), $box, within(at, ext)
    end
end
@inline @generated function permute_boxes_store(w::Int32, base::NTuple{N,Int32}, ext, ds, ::Val{B}, ::Val{Q}, ::Val{DO}) where {N, B, Q, DO}
    C = ntuple(m -> m == Q ? B[m] ÷ 8 : B[m], N)
    quote
        Base.@_inline_meta
        c = box_coordinates(w, $(Val(C)), $(Val(DO)))
        at = $(Expr(:tuple, (:(@inbounds(base[$m]) + $(m == Q ? :(c[$m] * Int32(8)) : :(c[$m]))) for m in 1:N)...))
        return dots(at, ds) >> Int32(3), within(at, ext), w - c[$Q] + rotated(c[$Q], $(rotation(N, Q, m -> m == 1 ? :(c[1] >> Int32(3)) : :(c[$m]))), $(Val(B[Q] ÷ 8)))
    end
end
# the transpose of a square of 8 x 8 elements of 2 bytes: word x of the result has element x of each of the 8 words
@inline @generated function transpose_square(w::NTuple{8,NTuple{4,VecElement{UInt32}}})
    word(x) = Expr(:tuple, (begin
        c = (x + 1) ÷ 2; a = :(@inbounds(w[$(2i-1)][$c]).value); b = :(@inbounds(w[$(2i)][$c]).value)
        isodd(x) ? :(VecElement(($a & 0x0000ffff) | ($b << 0x10))) : :(VecElement(($a >> 0x10) | ($b & 0xffff0000)))
    end for i in 1:4)...)
    Expr(:block, Expr(:meta, :inline), Expr(:return, Expr(:tuple, (word(x) for x in 1:8)...)))
end
# (no closures below: the compiler left those as calls, with their arguments in local memory: 1.1-1.6 times slower, p289 and p292)
function permute_boxes_kernel(dstp::Core.LLVMPtr{NTuple{4,VecElement{UInt32}}}, srcp::Core.LLVMPtr{NTuple{4,VecElement{UInt32}}}, ext::NTuple{N,Int32}, ss::NTuple{N,Int32}, ds::NTuple{N,Int32},
                              tiles::NTuple{N,Int32}, vB::Val{B}, vQ::Val{Q}, vSO::Val, vDO::Val, vTO::Val, vBS::Val{BS}, ::Val{NT}) where {N, B, Q, BS, NT}
    box = pointer(CuDynamicSharedArray(NTuple{4,VecElement{UInt32}}, prod(B) ÷ 8))
    base = box_base(blockIdx().x - Int32(1), tiles, vB, vTO)
    t = threadIdx().x - Int32(1)
    sq = @inbounds(ss[Q]) >> Int32(3)
    it = t
    while it < Int32(prod(B) ÷ 64)
        from, to, inside = permute_boxes_load(it, base, ext, ss, vB, vQ, vSO, vBS)
        if inside
            Base.Cartesian.@nexprs 8 k -> w_k = unsafe_load(srcp, from + Int32(k - 1) * sq + Int32(1), Val(16))
            out = transpose_square((w_1, w_2, w_3, w_4, w_5, w_6, w_7, w_8))
            Base.Cartesian.@nexprs 8 k -> unsafe_store!(box, @inbounds(out[k]), to + Int32((k - 1) * (BS[1] ÷ 8) + 1), Val(16))
        end
        it += Int32(NT)
    end
    sync_threads()
    last = Int32(prod(B) ÷ 8 - 1)
    w = t
    while w <= last
        Base.Cartesian.@nexprs 4 j -> begin
            a_j = w + Int32((j - 1) * NT)
            (d_j, in_j, at_j) = permute_boxes_store(ifelse(a_j > last, last, a_j), base, ext, ds, vB, vQ, vDO)
            v_j = unsafe_load(box, at_j + Int32(1), Val(16))
        end
        Base.Cartesian.@nexprs 4 j -> begin
            (a_j <= last) & in_j && unsafe_store!(dstp, v_j, d_j + Int32(1), Val(16))
        end
        w += Int32(4NT)
    end
    return
end

# the merged modes' extents and strides (in src's order), and dst's order of them
function box_modes(sz, perm)
    mext, mperm = merge_permuted_modes(sz, Tuple(perm)); M = length(mext); im = invperm(collect(mperm)); dext = mext[mperm]
    ss = ntuple(i -> prod(mext[1:i-1]; init = 1), M); dsd = ntuple(j -> prod(dext[1:j-1]; init = 1), M)
    return Tuple(mext), ss, ntuple(i -> dsd[im[i]], M), Tuple(mperm)
end
# a tile of about t elements that fits extent e a whole number of times or nearly so, a multiple of 8; or all of e
box_tile(e, t) = e <= t + t ÷ 2 ? e : 8cld(cld(e, round(Int, e / t)), 8)
"""
    box_candidates(size(src), perm; max_shmem)

The boxes worth timing for a permutation of 2-byte elements that moves the stride-1 mode: tiles of src's mode 1 and of dst's, and if those
modes are taken whole, a few indices of the modes that follow them in src and in dst. Empty where permute_boxes_kernel does not apply.
"""
function box_candidates(sz, perm; max_shmem = 160 * 1024)
    ext, ss, ds, DO = box_modes(sz, perm); N = length(ext); q = DO[1]
    R = NTuple{N,Int}[]
    (q == 1 || ext[1] % 8 != 0 || ext[q] % 8 != 0) && return R
    for t1 in (64, 128), tq in (64, 128), S in (1, 2, 4, 8), D in (1, 2, 4, 8)
        B = ones(Int, N); B[1] = box_tile(ext[1], t1); B[q] = box_tile(ext[q], tq)
        S > 1 && (B[1] < ext[1] || N < 2 || q == 2 || S > ext[2]) && continue
        S > 1 && (B[2] = S)
        d = DO[2]
        D > 1 && (B[q] < ext[q] || d == 1 || D > ext[d]) && continue
        D > 1 && (B[d] = max(B[d], D))
        2prod(B) <= max_shmem && 2prod(B) >= 4096 && push!(R, Tuple(B))
    end
    return unique(R)
end
function permute_boxes!(dst, src, perm, B; order = :src, threads = 256)
    ext, ss, ds, DO = box_modes(size(src), perm); N = length(ext); SO = ntuple(identity, N)
    tiles = ntuple(m -> cld(ext[m], B[m]), N); i32(t) = map(Int32, t)
    args = (i32(ext), i32(ss), i32(ds), i32(tiles), Val(B), Val(DO[1]), Val(SO), Val(DO), Val(order == :src ? SO : DO), Val(box_strides(B, DO)), Val(threads))
    V = PERMUTE_WORD_TYPES[16]
    dstp, srcp = reinterpret(CuPtr{V}, pointer(dst)), reinterpret(CuPtr{V}, pointer(src))
    k = @cuda launch = false permute_boxes_kernel(dstp, srcp, args...)
    # (more than 48 KB of shared memory has to be allowed per kernel)
    attributes(k.fun)[GemmKernels.CUDA_INTERNALS.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = 2prod(B)
    k(dstp, srcp, args...; threads, blocks = prod(tiles), shmem = 2prod(B))
    return dst
end
# the variants with boxes: (qmerge = false, shape = :boxes, pairs = false, box, order, threads)
box_variant(box, order = :src, threads = 256) = (; qmerge = false, shape = :boxes, pairs = false, box, order, threads)

# the permutation with modes merged that stay next to each other, in the same order, in dst:
# the merged extents in src order, and the merged permutation
function merge_permuted_modes(ext::NTuple{N,Int}, perm::NTuple{N,Int}) where N
    groups = Vector{Vector{Int}}()          # runs of consecutive src modes, in dst order
    for p in perm
        if !isempty(groups) && last(groups[end]) + 1 == p
            push!(groups[end], p)
        else
            push!(groups, [p])
        end
    end
    order = sortperm(first.(groups))        # the groups in src order
    mext = [prod(ext[g]; init = 1) for g in groups[order]]
    mperm = invperm(order)                  # dst's merged modes, as positions in src order
    return mext, mperm
end

# The tile shape (TX along src's stride-1 mode, TQ along dst's) for extents e1 and eq of the
# :cost rule (see PERMUTE_VARIANT): of 32, 64, 96 and 128 each, the one with the fewest thread
# slots over the whole tensor, counting 1024 more per block for what every block does besides
# copying (working out its offsets, the barriers). With square tiles of 32 or 64, an extent of
# 72 (TCCG TC20 and TC28, unpadded) left 44-68% of the threads idle and made the blocks small:
# their permutations took 2.2-5.5 times as long as a copy (3 December 2026). Its large tiles
# also leave few blocks per SM, which made other permutations slower (see PERMUTE_VARIANT).
# The tile, padded, and the Q offsets stay within the 48 KiB of static shared memory a block
# can have.
function permute_tile_shape(e1, eq, elsize)
    best = (32, 32); cost = typemax(Int)
    for tx in (64, 32, 96, 128), tq in (64, 32, 96, 128)
        (tx + max(1, 4 ÷ elsize)) * tq * elsize + 4 * tq <= 48 * 1024 || continue
        c = cld(e1, tx) * cld(eq, tq) * (tx * tq + 1024)
        c < cost && ((best, cost) = ((tx, tq), c))
    end
    best
end

# The variant of the tiled transpose per permutation (element type, permutation as given to
# permute_tensor!, and src's size), as choose_permute_variant! measured fastest: whether to take dst's leading
# modes together (qmerge, permute_tiled_q_kernel), the rule for the tile shape (:square, 64 x 64
# unless 32 x 32 wastes clearly fewer threads; :cost, permute_tile_shape), and whether to copy two
# elements per thread (pairs, permute_tiled_pairs_kernel). A permutation not in it gets the
# variant of a44d2c9 (no merging, square tiles, one element per thread). In the sweep of 3
# December 2026, with every permutation merged and tiled by permute_tile_shape, the tuner's
# permutations of TC28's A became faster, but TC14's A (padded, 384 x 512: 128 x 128 tiles, one
# block per SM) took 1.4 times as long on both GPUs, and TC20's and TC30's B 1.1-1.2 times: no
# one variant is best everywhere. Per process: the tuner's measurement worker chooses before
# it times a problem's permutations (tuning/wmma-contraction.jl).
# Per size too: the tuner chose on its padded data (TCCG TC14's B 320 x 320 x 512 instead of
# 312 x 312 x 296, 411 instead of 252 μs on the RTX 2080 Ti), and a configuration permutes the
# tensor at its own padding (none for EDGE = partial), for which another variant can be
# fastest (TC28's A: 465 μs with square tiles, 319 μs with cost-chosen ones; p8, 3 December
# 2026). With PERMUTE_CHOOSE[] (off by default; the tuner turns it on), permute_tensor! chooses
# the first time it permutes a size without a variant (choose_permute_variant!: about 10
# permutations, so not in a timed run: the tuner warms up every configuration first).
const PERMUTE_VARIANT_DEFAULT = (qmerge = false, shape = :square, pairs = false)
# (the variants with boxes, box_variant, have three more fields)
const PERMUTE_VARIANT = Dict{Tuple{DataType, Tuple, Tuple}, NamedTuple}()
# held to read or change PERMUTE_VARIANT: tasks may permute on several GPUs at once
const PERMUTE_VARIANT_LOCK = ReentrantLock()
# whether choose_permute_variant! times them too (off: the variants before 25 December 2026)
const PERMUTE_BOXES = Ref(true)
const PERMUTE_CHOOSE = Ref(false)

# the square tiles' rule (64 x 64, unless 32 x 32 ones waste clearly fewer threads on partial
# tiles: extents such as 72, 56% of a 32 x 32 tile's threads busy, 32% of a 64 x 64 one's)
function permute_square_tile(e1, eq)
    used(t) = e1 / (cld(e1, t) * t) * eq / (cld(eq, t) * t)
    t = used(64) >= used(32) - 0.05 ? 64 : 32
    (t, t)
end

# where permute_tiled_pairs_kernel applies: 2-byte elements, the extents of src's and dst's
# stride-1 modes (Q merged or not) even, both tensors 4-byte aligned
function permute_pairs_eligible(dst, src, e1, qext)
    sizeof(eltype(src)) == 2 && iseven(e1) && iseven(qext) || return false
    try
        reinterpret(UInt, pointer(src)) % 4 == 0 && reinterpret(UInt, pointer(dst)) % 4 == 0
    catch
        false
    end
end

# where permute_boxes_kernel applies: 2-byte elements, the stride-1 modes of src and dst whole numbers of 16-byte words, both tensors so aligned
permute_boxes_eligible(dst, src, perm) = sizeof(eltype(src)) == 2 && !isempty(src) &&
    let (ext, _, _, DO) = box_modes(size(src), perm); length(ext) > 1 && DO[1] != 1 && permute_square_elements(dst, src, ext[1], ext[DO[1]]) == 8; end

export choose_permute_variant!
"""
    choose_permute_variant!(dst, src, perm; runs = 5)

Times `permute_tensor!(dst, src, perm)` with each variant of the tiled transpose that applies
(dst's leading modes merged or not, square or cost-chosen tiles, one or two elements per
thread), the fastest ones twice, and keeps the fastest for this element type, permutation and size of `src`
(PERMUTE_VARIANT), which permute_tensor! then uses by default. Leaves `dst` permuted. Returns the variants and their times in seconds, fastest
first (only the default for permutations without the tiled transpose).
"""
function choose_permute_variant!(dst::AbstractArray{T}, src::AbstractArray{T}, perm; runs = 5) where T
    key = (T, Tuple(Int.(perm)), size(src))
    timed = Tuple{NamedTuple, Float64}[]
    time!(v) = (permute_tensor!(dst, src, perm; variant = v); CUDA.synchronize();
                push!(timed, (v, minimum(CUDA.@elapsed(permute_tensor!(dst, src, perm; variant = v)) for _ in 1:runs))))
    seen = Set{Any}()
    for qmerge in (false, true), shape in (:square, :cost), pairs in (false, true)
        v = (; qmerge, shape, pairs)
        # what the variant launches (nothing: no tiled transpose); variants that launch the
        # same kernel with the same tiles are timed once
        launch = permute_tensor!(dst, src, perm; variant = v, dry = true)
        launch === nothing && v != PERMUTE_VARIANT_DEFAULT && continue
        launch in seen && continue
        push!(seen, launch)
        time!(v)
    end
    # boxes: every one with 256 threads, then the two fastest with other numbers of threads and the blocks in dst's order
    if PERMUTE_BOXES[] && permute_boxes_eligible(dst, src, perm)
        most = Int(attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN))
        # (a variant that the GPU refuses, e.g. for its registers with 1024 threads, is left out)
        first_box = length(timed) + 1; box!(v) = try time!(v) catch err; @debug "permute_boxes: left out" v err end
        foreach(B -> box!(box_variant(B)), box_candidates(size(src), perm; max_shmem = most))
        for v in first.(first(sort(timed[first_box:end]; by = last), 2)), (order, threads) in ((:src, 128), (:src, 512), (:src, 1024), (:dst, v.threads))
            box!(box_variant(v.box, order, threads))
        end
    end
    sort!(timed; by = last)
    # The fastest variants are often closer to each other than one launch's time varies. Those within
    # 15% of the fastest (6 at most) are timed again, in turns: the mean of the faster half of their
    # runs. Where the L2 cannot hold both arrays, every run is several launches, as the first one
    # after another variant finds other data in the L2.
    near = [v for (v, t) in first(timed, 6) if t <= 1.15 * timed[1][2]]
    if length(near) > 1
        l2 = attribute(device(), GemmKernels.CUDA_INTERNALS.DEVICE_ATTRIBUTE_L2_CACHE_SIZE)
        launches, rounds = 2 * sizeof(T) * length(src) > l2 ? (8, 8) : (1, 24)
        again = [CUDA.@elapsed(foreach(_ -> permute_tensor!(dst, src, perm; variant = v), 1:launches)) / launches
                 for v in near, _ in 1:rounds]
        half = rounds ÷ 2
        timed[eachindex(near)] = [(v, sum(sort(again[i, :])[1:half]) / half) for (i, v) in enumerate(near)]
        sort!(timed; by = last)
    end
    @lock PERMUTE_VARIANT_LOCK PERMUTE_VARIANT[key] = first(first(timed))
    return timed
end

export permute_tensor!
"""
    permute_tensor!(dst::AbstractArray{T,N}, src::AbstractArray{T,N}, perm)

`dst = permutedims(src, perm)` for dense column-major arrays on the GPU (CuArrays, or contiguous
views and reshapes of them), reading and writing contiguously (see above). `perm` is a
permutation of `1:N`, as for `permutedims`. `variant`: of the tiled transpose (see
PERMUTE_VARIANT; by default, as choose_permute_variant! chose for this element type,
permutation and size, and with PERMUTE_CHOOSE[], chosen now if it has not been). With `dry = true`, launches nothing and returns what it would launch for the
tiled transpose (kernel, tile shape), or `nothing`.
"""
function permute_tensor!(dst::AbstractArray{T,N}, src::AbstractArray{T,N}, perm;
                         variant = nothing, dry::Bool = false) where {T,N}
    perm = Tuple(Int.(perm))
    if variant === nothing
        key = (T, perm, size(src))
        chosen = @lock PERMUTE_VARIANT_LOCK get(PERMUTE_VARIANT, key, nothing)
        if !dry && PERMUTE_CHOOSE[] && chosen === nothing && size(dst) == ntuple(i -> size(src, perm[i]), N)
            choose_permute_variant!(dst, src, perm)   # leaves dst permuted
            return dst
        end
        variant = something(chosen, PERMUTE_VARIANT_DEFAULT)
    end
    length(perm) == N && isperm(perm) || throw(ArgumentError("$perm is not a permutation of 1:$N"))
    size(dst) == ntuple(i -> size(src, perm[i]), N) ||
        throw(DimensionMismatch("dst has size $(size(dst)), not $(ntuple(i -> size(src, perm[i]), N)) = permutedims(src, $perm)"))
    isempty(src) && return dry ? nothing : dst
    mext, mperm = merge_permuted_modes(size(src), perm)
    M = length(mext)
    # one mode left: the permutation keeps the order, a copy
    M == 1 && return dry ? nothing : copyto!(dst, src)
    # 32-bit indices (and the grid's y and z dimensions) suffice for the TCCG operands; larger
    # tensors use CUDA.jl's permutedims!
    length(src) < typemax(Int32) || return dry ? nothing : permutedims!(dst, src, perm)
    sstride = ntuple(i -> prod(mext[1:i-1]; init = 1), M)
    dext = mext[mperm]
    dstride_dst = ntuple(j -> prod(dext[1:j-1]; init = 1), M)
    # dst's stride of every merged mode, in src's order of the modes
    imperm = invperm(mperm)
    dstride = ntuple(i -> dstride_dst[imperm[i]], M)
    ext32 = ntuple(i -> Int32(mext[i]), M)
    sstride32 = ntuple(i -> Int32(sstride[i]), M)
    dstride32 = ntuple(i -> Int32(dstride[i]), M)
    q = mperm[1]
    if q == 1
        dry && return nothing
        rows = prod(mext[2:end]; init = 1)
        ws = PERMUTE_ROWS_VECTOR[] ? permute_word_bytes(dst, src, mext[1]) : 0
        if ws > 0
            V = PERMUTE_WORD_TYPES[ws]
            W = mext[1] * sizeof(T) ÷ ws
            U, NW = PERMUTE_VEC_STEPS[], PERMUTE_VEC_WARPS[]
            units = W <= 32 ? cld(rows, (32 ÷ W) * U) : rows  # warp steps
            blocks = clamp(cld(units, NW), 1, 65535)
            @cuda threads = (32, NW) blocks = blocks permute_rows_vec_kernel(
                reinterpret(CuPtr{V}, pointer(dst)), reinterpret(CuPtr{V}, pointer(src)),
                ext32, sstride32, dstride32, Int32(rows), Int32(W), Int32(ws ÷ sizeof(T)), Val(U), Val(NW))
            return dst
        end
        per_block = PERMUTE_ROWS * PERMUTE_ROWS_PER_WARP
        segments = cld(mext[1], PERMUTE_SEGMENT)
        segments <= 65535 || return permutedims!(dst, src, perm)
        @cuda threads = (32, PERMUTE_ROWS) blocks = (cld(rows, per_block), segments) permute_rows_kernel(
            dst, src, ext32, sstride32, dstride32, Int32(rows))
    else
        if variant.shape == :boxes
            dry && return (:boxes, variant.box, variant.order, variant.threads)
            return permute_boxes!(dst, src, perm, variant.box; variant.order, variant.threads)
        end
        # dst's modes before src's stride-1 mode, taken together (permute_tiled_q_kernel), or
        # only dst's stride-1 mode
        qmodes = variant.qmerge ? Tuple(mperm[1:findfirst(==(1), mperm) - 1]) : (q,)
        qext = prod(mext[m] for m in qmodes)
        rest = prod(mext[i] for i in 1:M if i != 1 && !(i in qmodes); init = 1)
        tx, tq = variant.shape == :square ? permute_square_tile(mext[1], qext) :
                                            permute_tile_shape(mext[1], qext, sizeof(T))
        tiles1 = cld(mext[1], tx)
        tilesq = cld(qext, tq)
        blocks = tiles1 * tilesq * rest
        blocks < typemax(Int32) || return dry ? nothing : permutedims!(dst, src, perm)
        two = variant.pairs && permute_pairs_eligible(dst, src, mext[1], qext)
        kernel = two ? :pairs : length(qmodes) == 1 ? :tiled : :q
        dry && return (kernel, qmodes, tx, tq)
        # the modes the blocks enumerate (rest) are those `skip` does not mark; Q's extents and
        # src strides as tuples of their own (see permute_base_masked)
        skip = ntuple(i -> i == 1 || i in qmodes, M)
        qexts = ntuple(k -> Int32(mext[qmodes[k]]), length(qmodes))
        qstrides = ntuple(k -> Int32(sstride[qmodes[k]]), length(qmodes))
        if kernel == :pairs
            @cuda threads = (32, PERMUTE_ROWS) blocks = blocks permute_tiled_pairs_kernel(
                reinterpret(CuPtr{UInt32}, pointer(src)), reinterpret(CuPtr{UInt32}, pointer(dst)), T,
                ext32, sstride32, dstride32, qexts, qstrides, Int32(qext), skip,
                Int32(tiles1), Int32(tilesq), Val(tx), Val(tq))
        elseif kernel == :tiled
            @cuda threads = (32, PERMUTE_ROWS) blocks = blocks permute_tiled_kernel(
                dst, src, ext32, sstride32, dstride32, Int32(mext[q]), Int32(sstride[q]), skip,
                Int32(tiles1), Int32(tilesq), Val(tx), Val(tq))
        else
            @cuda threads = (32, PERMUTE_ROWS) blocks = blocks permute_tiled_q_kernel(
                dst, src, ext32, sstride32, dstride32, qexts, qstrides, Int32(qext), skip,
                Int32(tiles1), Int32(tilesq), Val(tx), Val(tq))
        end
    end
    return dst
end
