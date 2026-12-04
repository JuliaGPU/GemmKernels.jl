"""A Python port of tuning/model-order.jl, for calibrating and replaying the model offline.
`REV1` and `REV2` reproduce its two revisions; other `Params` were candidates for revision 2.
(ordered_candidates implements revision 1's linear penalty only; calib.order implements both.)

Differences from the Julia code that cannot matter for the estimates: the diversification heap
breaks ties between equal estimates by insertion order (Julia's by its Dict's hash order), so
ranks of tied candidates can differ.
"""
from dataclasses import dataclass, field, replace
from functools import lru_cache
import itertools, math, heapq

# ------------------------------------------------------------------------------------------
# The GPU (RTX 6000 Ada, as tune.jl's model_gpu() reads it)

@dataclass(frozen=True)
class GPU:
    sms: int = 142
    smem_per_sm: int = 102400
    smem_per_block: int = 101376
    regs_per_sm: int = 65536
    max_threads_per_sm: int = 1536
    max_blocks_per_sm: int = 24
    async_: bool = True
    max_tuple_splat: int = 32
    tensor_macs: float = 256.0
    global_bytes: float = 14.0
    shared_bytes: float = 128.0

# ------------------------------------------------------------------------------------------
# Model parameters (revision 1's values by default)

@dataclass(frozen=True)
class Params:
    kernel_factor: tuple = ()          # ((kernel, factor), ...): time multiplier per kernel
    indexing_overhead: float = 1.10    # default indexing's factor over lean32
    strided: str = "flat"              # "flat" (revision 1: 0.25) or "sectors"
    strided_eff: float = 0.25
    strided_cap: float = 1.0           # "sectors": at most this efficiency for a strided copy
    pad_weight: float = 0.0            # extra factor (padded / unpadded M*N*K) ** pad_weight
    partial_factor: float = 1.0        # factor for partial edge tiles
    layouts_per_structure: int = 4
    layout_mode: str = "best"          # "best" (revision 1) or "per_colmajor"
    soft_validity: bool = False        # rank structures over the register/smem estimates last
    soft_factor: float = 1.5           # their estimate's factor when soft
    repeat_penalty: float = 0.03
    penalty_mode: str = "linear"       # "linear" (revision 1: 1 + rate * count) or "log" (1 + rate * log2(1 + count))

    def kfactor(self, k):
        for kk, f in self.kernel_factor:
            if kk == k:
                return f
        return 1.0

REV1 = Params()
# revision 2 (tuning/model-order.jl's default): factors fitted by regress.py on the TCs that
# were not held out, and the logarithmic diversification penalty
REV2 = Params(kernel_factor=(('pipelined', 1.938), ('pipelined_ng', 2.223),
                             ('pipelined_async_2', 1.788), ('pipelined_async_3', 1.788), ('pipelined_async_4', 1.788),
                             ('pipelined_async_db_2', 2.370), ('pipelined_async_db_3', 2.370), ('pipelined_async_db_4', 2.370)),
              indexing_overhead=1.0, partial_factor=0.868, repeat_penalty=0.2, penalty_mode="log")
# revision 3: as revision 2, with the register estimate soft (structures over it 20% slower,
# one block per SM); its random slots (every 3rd, from the configurations estimated within 3
# times the best estimate) are calib.replay_filtered(k = 3, every = 3)
REV3 = replace(REV2, soft_validity=True, soft_factor=1.2)
# revision 3 with the sector-counting estimate of strided copies
REV3S = replace(REV3, strided="sectors", strided_eff=0.125, strided_cap=0.25)

# ------------------------------------------------------------------------------------------
# Padding (as configs/configs.jl's pad_extents)

def cld(a, b):
    return -(-a // b)

def two_factors(n):
    r = 0
    while n % 2 == 0:
        r += 1; n //= 2
    return r

def increase_two_factor(n):
    m = 2 ** (two_factors(n) + 1)
    return -(-n // m) * m

def power_two_sequence(start, multiple):
    s = [start]
    while s[-1] % multiple != 0:
        s.append(increase_two_factor(s[-1]))
    return s

@lru_cache(maxsize=None)
def minimal_padding(extents, multiple):
    best = None
    # Julia's Iterators.product varies the first index fastest: the first minimum in that order
    for rx in itertools.product(*[power_two_sequence(e, multiple) for e in reversed(extents)]):
        x = tuple(reversed(rx))
        p = math.prod(x)
        if p % multiple == 0 and (best is None or p < best[0]):   # findmin: first minimum
            best = (p, x)
    return best[1]

def intersect(a, b):
    return [x for x in a if x in b]       # Julia's intersect keeps a's order

@lru_cache(maxsize=None)
def _pad(extents, modes, mM, mN, mK):
    padded = list(extents)
    for i1, i2, multiple in ((0, 1, mM), (2, 1, mK), (0, 2, mN)):
        sel = intersect(modes[i1], modes[i2])
        if not sel:
            continue
        vals = minimal_padding(tuple(padded[m - 1] for m in sel), multiple)
        for m, v in zip(sel, vals):
            padded[m - 1] = v
    return tuple(padded)

def pad_extents(p, M, N, K):
    return _pad(p.extents, p.modes, M, N, K)

# ------------------------------------------------------------------------------------------
# The contraction

class Problem:
    def __init__(self, name, extents):
        self.name = name
        self.extents = tuple(int(e) for e in extents)
        self.modes = tuple(tuple(int(x) for x in m.split('.')) for m in name.split('-'))
        D, A, B = self.modes
        self.Mmodes = tuple(intersect(D, A)); self.Nmodes = tuple(intersect(D, B)); self.Kmodes = tuple(intersect(A, B))

def positions(tensor_modes, ordered):
    return tuple(tensor_modes.index(m) + 1 for m in ordered)

def leading_run(pos, ext):
    def stride(q):
        return math.prod(ext[:q - 1])
    run = ext[pos[0] - 1]
    for j in range(1, len(pos)):
        if stride(pos[j]) != stride(pos[j - 1]) * ext[pos[j - 1] - 1]:
            break
        run *= ext[pos[j] - 1]
    return run

@lru_cache(maxsize=None)
def copy_efficiency(dims, ext, unpadded, n, wv, partial, strided_mode, strided_eff, elsize=2):
    run = leading_run(dims, ext)
    if n > 1 and run % n != 0:
        return (0.0, False)
    if dims[0] != 1:
        if strided_mode == "flat":
            return (strided_eff, True)
        return (strided_eff, True)   # "sectors": refined in layout_effs
    seg = min(run, wv) * elsize
    misaligned = (run * elsize) % 32 != 0
    eff = seg / (32 * -(-seg // 32) + (16 if misaligned else 0))
    if partial and (unpadded[dims[0] - 1] * elsize) % 32 != 0:
        eff *= 0.9
    return (min(eff, 1.0), True)

@lru_cache(maxsize=None)
def sector_efficiency(vec_dims, other_dims, ext, wv, wo, elsize=2):
    """bytes used / bytes of the 32-byte sectors a warp's copy tile touches: wv elements along
    the copied (vector) dimension, whose modes are at tensor positions vec_dims (first mode
    fastest), times wo along the other dimension (positions other_dims)"""
    def offsets(dims, count):
        strides = [math.prod(ext[:q - 1]) for q in dims]
        exts = [ext[q - 1] for q in dims]
        out = []
        for v in range(count):
            off, rest = 0, v
            for e, st in zip(exts, strides):
                off += (rest % e) * st; rest //= e
            out.append(off)
        return out
    ov, oo = offsets(vec_dims, wv), offsets(other_dims, wo)
    sectors = {((a + b) * elsize) // 32 for a in ov for b in oo}
    return wv * wo * elsize / (32 * len(sectors))

def adjacent(num, d1, d2, col_major):
    if col_major:
        a = min(num, d1); return (a, num // a)
    b = min(num, d2); return (num // b, b)

# ------------------------------------------------------------------------------------------
# Kernels

def kernel_stages(k):
    if k == "pipelined_ng":
        return 2
    if k.startswith("pipelined_async_"):
        return int(k.split('_')[-1])
    return 1

def is_async(k): return k.startswith("pipelined_async_")
def double_buffered(k): return k in ("pipelined", "pipelined_ng") or k.startswith("pipelined_async_db_")
def overlaps(k): return k != "singlestage"
def needed_warps(k): return 16 if k == "singlestage" else (4 if k.startswith("pipelined_async_db_") else 8)
def prefetch_depth(k): return 1 if k == "singlestage" else (kernel_stages(k) - 1 if is_async(k) else 2)
def barriers(k): return 2 if k == "singlestage" else 3 if k == "pipelined" else 2 if k == "pipelined_ng" else 1
GLOBAL_LATENCY = 600.0
BARRIER_CYCLES = 40.0

@dataclass(frozen=True)
class Structure:
    BM: int; BN: int; BK: int; WM: int; WN: int
    OPM: int; OPN: int; OPK: int
    kernel: str; split_k: int; indexing: str; edge: str

def shared_bytes(s):
    return max(4 * s.BM * s.BN, kernel_stages(s.kernel) * 2 * ((s.BM + 8) * s.BK + s.BK * (s.BN + 8)))

def registers(s):
    warps = s.WM * s.WN
    wm, wn = s.BM // s.WM, s.BN // s.WN
    acc = wm * wn // 32
    frags = (wm * s.OPK + wn * s.OPK) // 64
    if double_buffered(s.kernel):
        frags *= 2
    staging = (s.BM * s.BK + s.BK * s.BN) // (2 * 32 * warps) if s.kernel in ("pipelined", "pipelined_ng") else 0
    r = acc + frags + staging + 40
    return 8 * -(-r // 8)

def structure_valid(s, p, gpu, padded, soft=False):
    """True, False, or "soft" (valid only if the register/shared-memory estimates are relaxed)"""
    warps = s.WM * s.WN
    if s.BM * s.BK < 128 or s.BK * s.BN < 128 or s.BK < 8: return False
    if s.BM < 2 * s.OPM or s.BN < 2 * s.OPN or s.BK < s.OPK: return False
    if s.BM * s.BK < 32 * warps or s.BK * s.BN < 32 * warps or s.BM * s.BN < 32 * warps: return False
    wm, wn = s.BM // s.WM, s.BN // s.WN
    if wm == 0 or wn == 0 or wm % s.OPM != 0 or wn % s.OPN != 0: return False
    if s.kernel == "pipelined" and s.BK < 2 * s.OPK: return False
    if is_async(s.kernel) and not gpu.async_: return False
    if s.split_k != 1:
        if s.kernel in ("pipelined", "pipelined_ng"): return False
        k_tiles = math.prod(padded[m - 1] for m in p.Kmodes) // s.BK
        if s.split_k > k_tiles: return False
    if s.indexing == "lean32" and any(math.prod(padded[m - 1] for m in mm) > 2**31 - 1 for mm in p.modes): return False
    if shared_bytes(s) > gpu.smem_per_block: return False
    if (wm // s.OPM) * (wn // s.OPN) > gpu.max_tuple_splat: return False
    r = registers(s)
    if r > 255 or r * 32 * warps > gpu.regs_per_sm:
        return "soft" if soft else False
    return True

def resident_blocks(s, gpu, soft=False):
    threads = 32 * s.WM * s.WN
    by_smem = gpu.smem_per_sm // (shared_bytes(s) + 1024)
    by_regs = gpu.regs_per_sm // (registers(s) * threads)
    if soft:   # over the register estimate: assume one block still fits
        by_regs = max(1, gpu.regs_per_sm // (min(registers(s), 255) * threads))
    by_threads = gpu.max_threads_per_sm // threads
    return max(0, min(by_smem, by_regs, by_threads, gpu.max_blocks_per_sm))

def estimate(s, p, gpu, padded, effA, effB, effD, P=REV1):
    warps = s.WM * s.WN
    M = math.prod(padded[m - 1] for m in p.Mmodes); N = math.prod(padded[m - 1] for m in p.Nmodes); K = math.prod(padded[m - 1] for m in p.Kmodes)
    tiles = -(-M // s.BM) * -(-N // s.BN) * s.split_k
    per_sm = -(-tiles // gpu.sms)
    k_part = cld(cld(K, s.split_k), s.BK) * s.BK
    compute = s.BM * s.BN / gpu.tensor_macs
    shared = warps * 2 * (s.BM // s.WM + s.BN // s.WN) / gpu.shared_bytes
    globl = (2 * s.BM / effA + 2 * s.BN / effB) / gpu.global_bytes
    core = max(compute, shared)
    r = resident_blocks(s, gpu, P.soft_validity)
    if r == 0:
        return math.inf
    r_eff = min(r, per_sm)
    work = s.BK * max(core, globl)
    if not overlaps(s.kernel):
        work += s.BK * min(core, globl) / r_eff
    tile = max(work, GLOBAL_LATENCY / (prefetch_depth(s.kernel) * r_eff)) + barriers(s.kernel) * BARRIER_CYCLES
    block = (k_part // s.BK) * tile
    block += s.BK * globl + GLOBAL_LATENCY
    block += 2 * s.BM * s.BN / effD / gpu.global_bytes
    if s.split_k > 1:
        block += 8 * s.BM * s.BN / gpu.global_bytes
    hiding = min(1.0, r_eff * warps / needed_warps(s.kernel))
    overhead = P.indexing_overhead if s.indexing == "default" else 1.0
    t = per_sm * block / hiding * overhead * P.kfactor(s.kernel)
    if s.edge == "partial":
        t *= P.partial_factor
    if P.pad_weight:
        unpadded = math.prod(p.extents[m - 1] for m in p.Mmodes + p.Nmodes + p.Kmodes)
        t *= (M * N * K / unpadded) ** P.pad_weight
    return t

def swizzle_factor(sw):
    return 1 + 0.005 * math.log2(int(sw.split('-')[-1]))

def layout_effs(s, p, padded, a_col, b_col, d_col, pM, pN, pK, P=REV1):
    """the copy efficiencies (A, B, D) of a layout, or None if it is invalid"""
    D, A, B = p.modes
    BM, BN, BK = s.BM, s.BN, s.BK
    warps = s.WM * s.WN
    nA = min(8, BM * BK // (32 * warps)); nB = min(8, BK * BN // (32 * warps)); nC = min(8, BM * BN // (32 * warps))
    partial = s.edge == "partial"
    sm, se = P.strided, P.strided_eff
    tA = adjacent(nA, BM, BK, a_col); wA = adjacent(32 * nA, BM, BK, a_col)
    effA, ok = (copy_efficiency(positions(A, pM), padded, p.extents, tA[0], wA[0], partial, sm, se) if a_col else
                copy_efficiency(positions(A, pK), padded, p.extents, tA[1], wA[1], partial, sm, se))
    if not ok: return None
    if P.strided == "sectors" and (positions(A, pM) if a_col else positions(A, pK))[0] != 1:
        effA = P.strided_eff * sector_efficiency(positions(A, pM) if a_col else positions(A, pK),
                                                 positions(A, pK) if a_col else positions(A, pM), padded,
                                                 wA[0] if a_col else wA[1], wA[1] if a_col else wA[0]) / (2 / 32)
        effA = min(effA, P.strided_cap)
    tB = adjacent(nB, BK, BN, b_col); wB = adjacent(32 * nB, BK, BN, b_col)
    effB, ok = (copy_efficiency(positions(B, pK), padded, p.extents, tB[0], wB[0], partial, sm, se) if b_col else
                copy_efficiency(positions(B, pN), padded, p.extents, tB[1], wB[1], partial, sm, se))
    if not ok: return None
    if P.strided == "sectors" and (positions(B, pK) if b_col else positions(B, pN))[0] != 1:
        effB = P.strided_eff * sector_efficiency(positions(B, pK) if b_col else positions(B, pN),
                                                 positions(B, pN) if b_col else positions(B, pK), padded,
                                                 wB[0] if b_col else wB[1], wB[1] if b_col else wB[0]) / (2 / 32)
        effB = min(effB, P.strided_cap)
    tD = adjacent(nC, BM, BN, d_col); wD = adjacent(32 * nC, BM, BN, d_col)
    effD, ok = (copy_efficiency(positions(D, pM), padded, p.extents, tD[0], wD[0], partial, sm, se) if d_col else
                copy_efficiency(positions(D, pN), padded, p.extents, tD[1], wD[1], partial, sm, se))
    if not ok: return None
    if P.strided == "sectors" and (positions(D, pM) if d_col else positions(D, pN))[0] != 1:
        effD = P.strided_eff * sector_efficiency(positions(D, pM) if d_col else positions(D, pN),
                                                 positions(D, pN) if d_col else positions(D, pM), padded,
                                                 wD[0] if d_col else wD[1], wD[1] if d_col else wD[0]) / (2 / 32)
        effD = min(effD, P.strided_cap)
    if partial:
        Mtot = math.prod(padded[m - 1] for m in p.Mmodes); Ntot = math.prod(padded[m - 1] for m in p.Nmodes)
        if not (Mtot % tA[0] == 0 and Ntot % tB[1] == 0 and Mtot % tD[0] == 0 and Ntot % tD[1] == 0):
            return None
    return (effA, effB, effD)

def structure_padded(s, p):
    return pad_extents(p, 1, 1, s.BK) if s.edge == "partial" else pad_extents(p, s.BM, s.BN, s.BK)

def score(c, p, gpu, P=REV1):
    """the model's estimate of a configuration (a dict with the tuner's fields), inf if invalid"""
    s = Structure(c['BLOCK_M'], c['BLOCK_N'], c['BLOCK_K'], c['WARPS_M'], c['WARPS_N'], c['OP_M'], c['OP_N'], c['OP_K'],
                  c['kernel_str'], c.get('SPLIT_K', 1), c.get('INDEXING', 'default'), c.get('EDGE', 'pad'))
    padded = structure_padded(s, p)
    v = structure_valid(s, p, gpu, padded, P.soft_validity)
    if not v:
        return math.inf
    e = layout_effs(s, p, padded, c['is_A_col_major'], c['is_B_col_major'], c['is_D_col_major'],
                    tuple(c['PERM_M']), tuple(c['PERM_N']), tuple(c['PERM_K']), P)
    if e is None:
        return math.inf
    t = estimate(s, p, gpu, padded, *e, P) * swizzle_factor(c['cta_swizzle_str'])
    return t * P.soft_factor if v == "soft" else t

# ------------------------------------------------------------------------------------------
# The tuner's pre-check (tuning/wmma-contraction.jl's precheck_config), as the order's `valid`

SPLIT_K_VALUES = (1, 2, 4, 8, 16)

def split_k_values(p):
    D, A, B = p.modes
    ext = lambda ms: math.prod(p.extents[m - 1] for m in ms)
    M, N, K = ext(p.Mmodes), ext(p.Nmodes), ext(p.Kmodes)
    return SPLIT_K_VALUES if (-(-M // 128) * -(-N // 128) < 256 and K >= 1024) else (1,)

def precheck_ok(s, p, a_col, b_col, pM, pN, pK, max_shmem, max_tuple_splat):
    warps = s.WM * s.WN
    if s.split_k != 1:
        padded = structure_padded(s, p)
        k_tiles = math.prod(padded[m - 1] for m in p.Kmodes) // s.BK
        per_part = -(-k_tiles // s.split_k)
        if any(1 <= x < s.split_k and -(-k_tiles // x) == per_part for x in SPLIT_K_VALUES):
            return False   # "duplicate"
    stages = kernel_stages(s.kernel)
    pad_a = 8 * (s.BK if a_col else s.BM)
    pad_b = 8 * (s.BN if b_col else s.BK)
    shmem = max(4 * s.BM * s.BN, stages * 2 * (s.BM * s.BK + pad_a + s.BK * s.BN + pad_b))
    if shmem > max_shmem:
        return False
    if is_async(s.kernel):
        _, A, B = p.modes
        nA = min(8, s.BM * s.BK // (32 * warps)); nB = min(8, s.BK * s.BN // (32 * warps))
        dA = positions(A, pM) if a_col else positions(A, pK)
        dB = positions(B, pK) if b_col else positions(B, pN)
        if not ((dA[0] == 1 and nA in (2, 4, 8)) or (dB[0] == 1 and nB in (2, 4, 8))):
            return False
    wm, wn = s.BM // s.WM, s.BN // s.WN
    if (wm // s.OPM) * (wn // s.OPN) > max_tuple_splat:
        return False
    return True

# ------------------------------------------------------------------------------------------
# The order

KERNELS = ("singlestage", "pipelined", "pipelined_ng", "pipelined_async_2", "pipelined_async_3", "pipelined_async_4",
           "pipelined_async_db_2", "pipelined_async_db_3", "pipelined_async_db_4")
SWIZZLES = ("horizontal-1", "horizontal-2", "horizontal-4", "horizontal-8", "horizontal-16",
            "vertical-1", "vertical-2", "vertical-4", "vertical-8", "vertical-16")

def permutations_of(v):
    return [tuple(x) for x in itertools.permutations(v)]

def ordered_candidates(p, gpu, P=REV1, kernels=KERNELS, indexing_values=("default", "lean32"),
                       edge_values=("pad", "partial"), swizzles=SWIZZLES, limit=200_000,
                       max_tuple_splat=None):
    """[(estimate, key)] in the model's order; key = the tuner's configuration fields as a tuple
    (BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, OP_M, OP_N, OP_K, kernel, SPLIT_K, INDEXING,
    EDGE, A_col, B_col, D_col, PERM_M, PERM_N, PERM_K, swizzle)"""
    mts = gpu.max_tuple_splat if max_tuple_splat is None else max_tuple_splat
    perms = list(itertools.product(permutations_of(p.Mmodes), permutations_of(p.Nmodes), permutations_of(p.Kmodes)))
    sks = split_k_values(p)
    candidates = []
    for BM, BN, BK, WM, WN, (OPM, OPN, OPK) in itertools.product(
            [2**i for i in range(3, 10)], [2**i for i in range(3, 10)], [2**i for i in range(3, 8)],
            [1, 2, 4, 8], [1, 2, 4, 8], ((16, 16, 16), (8, 32, 16), (32, 8, 16))):
        for kernel, split_k, indexing, edge in itertools.product(kernels, sks, indexing_values, edge_values):
            s = Structure(BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge)
            padded = structure_padded(s, p)
            v = structure_valid(s, p, gpu, padded, P.soft_validity)
            if not v:
                continue
            soft = P.soft_factor if v == "soft" else 1.0
            # estimates depend on the layout only through the copy efficiencies: one estimate
            # per distinct triple
            est_cache = {}
            best = []
            for a_col, b_col, d_col in itertools.product((False, True), repeat=3):
                for pM, pN, pK in perms:
                    e = layout_effs(s, p, padded, a_col, b_col, d_col, pM, pN, pK, P)
                    if e is None:
                        continue
                    t = est_cache.get(e)
                    if t is None:
                        t = est_cache[e] = estimate(s, p, gpu, padded, *e, P) * soft
                    if math.isfinite(t):
                        best.append((t, (a_col, b_col, d_col, pM, pN, pK)))
            if not best:
                continue
            best.sort(key=lambda x: x[0])
            kept = 0
            kept_per = {}
            for t, (a_col, b_col, d_col, pM, pN, pK) in best:
                if P.layout_mode == "best":
                    if kept == P.layouts_per_structure:
                        break
                else:   # per_colmajor: the best layouts_per_structure of each column-major choice
                    if kept_per.get((a_col, b_col, d_col), 0) == P.layouts_per_structure:
                        continue
                if not precheck_ok(s, p, a_col, b_col, pM, pN, pK, gpu.smem_per_block, mts):
                    continue
                kept += 1
                kept_per[(a_col, b_col, d_col)] = kept_per.get((a_col, b_col, d_col), 0) + 1
                for sw in swizzles:
                    candidates.append((t * swizzle_factor(sw),
                                       (BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge,
                                        a_col, b_col, d_col, pM, pN, pK, sw)))
    return diversify(candidates, limit, P.repeat_penalty)

def diversify(candidates, limit, penalty_rate=0.03):
    candidates.sort(key=lambda x: x[0])
    groups = {}
    for i, (_, k) in enumerate(candidates):
        groups.setdefault(k[:9], []).append(i)
    taken = {}
    def pen(k):
        return taken.get(k[:3], 0) + taken.get(k[:8], 0) + taken.get(k[:9], 0)
    heap = [(candidates[idx[0]][0], n, g, 0, 0) for n, (g, idx) in enumerate(groups.items())]
    heapq.heapify(heap)
    seq = len(heap)
    out = []
    while heap and len(out) < limit:
        _, _, g, j, used = heapq.heappop(heap)
        idx = groups[g]
        t, k = candidates[idx[j]]
        pn = pen(k)
        if pn != used:
            seq += 1
            heapq.heappush(heap, (t * (1 + penalty_rate * pn), seq, g, j, pn))
            continue
        out.append(candidates[idx[j]])
        for kk in (k[:3], k[:8], k[:9]):
            taken[kk] = taken.get(kk, 0) + 1
        if j + 1 < len(idx):
            t2, k2 = candidates[idx[j + 1]]
            seq += 1
            heapq.heappush(heap, (t2 * (1 + penalty_rate * pen(k2)), seq, g, j + 1, pen(k2)))
    return out
