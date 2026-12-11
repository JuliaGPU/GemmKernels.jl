# Fast re-ordering for calibration: the per-structure parameters (kernel factors, indexing
# overhead, padding weight, soft validity) multiply all layouts of a structure alike, so a
# structure's best layouts do not depend on them. build_base() computes, once per TC, every
# valid (or soft-valid) structure with its best layouts under neutral parameters; order()
# then applies a parameter set and diversifies.
import sys, json, pickle, math, os, random, statistics, itertools, heapq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_order as mo

SUITE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'test', 'benchmark-suite.json')))
CACHE = os.environ.get('GK_CALIB_CACHE', 'model-calibration-cache')
os.makedirs(CACHE, exist_ok=True)
NEUTRAL = mo.Params(indexing_overhead=1.0, soft_validity=True, soft_factor=1.0)
KEEP_BEST, KEEP_PER_COLMAJOR = 8, 4

def problem(tc):
    e = SUITE[tc - 1]
    return mo.Problem(e['parseableName'], e['extents'])

STRIDED = {'flat': dict(strided='flat'),
           'sectors': dict(strided='sectors', strided_eff=0.125, strided_cap=0.25)}

def build_base(tc, strided='flat', gpu=mo.GPU()):
    """strided: a key of STRIDED, the copy-efficiency model of strided copies"""
    path = os.path.join(CACHE, f'base-{strided}-tc{tc}.pkl')
    if os.path.exists(path):
        return pickle.load(open(path, 'rb'))
    p = problem(tc)
    P = mo.replace(NEUTRAL, **STRIDED[strided])
    perms = list(itertools.product(mo.permutations_of(p.Mmodes), mo.permutations_of(p.Nmodes), mo.permutations_of(p.Kmodes)))
    unpadded = math.prod(p.extents[m - 1] for m in p.Mmodes + p.Nmodes + p.Kmodes)
    base = []
    for BM, BN, BK, WM, WN, (OPM, OPN, OPK) in itertools.product(
            [2**i for i in range(3, 10)], [2**i for i in range(3, 10)], [2**i for i in range(3, 8)],
            [1, 2, 4, 8], [1, 2, 4, 8], ((16, 16, 16), (8, 32, 16), (32, 8, 16))):
        for kernel, split_k, indexing, edge in itertools.product(mo.KERNELS, mo.split_k_values(p), ("default", "lean32"), ("pad", "partial")):
            s = mo.Structure(BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge)
            padded = mo.structure_padded(s, p)
            v = mo.structure_valid(s, p, gpu, padded, soft=True)
            if not v:
                continue
            cache, lay = {}, []
            for a, b, d in itertools.product((False, True), repeat=3):
                for pM, pN, pK in perms:
                    e = mo.layout_effs(s, p, padded, a, b, d, pM, pN, pK, P)
                    if e is None:
                        continue
                    t = cache.get(e)
                    if t is None:
                        t = cache[e] = mo.estimate(s, p, gpu, padded, *e, P)
                    if math.isfinite(t):
                        lay.append((t, (a, b, d, pM, pN, pK)))
            if not lay:
                continue
            lay.sort(key=lambda x: x[0])
            kept, n_best, per = [], 0, {}
            for i, (t, L) in enumerate(lay):
                if not mo.precheck_ok(s, p, L[0], L[1], L[3], L[4], L[5], gpu.smem_per_block, gpu.max_tuple_splat):
                    continue
                c = L[:3]
                take_best = n_best < KEEP_BEST
                take_per = per.get(c, 0) < KEEP_PER_COLMAJOR
                if take_best or take_per:
                    # rank among the precheck-passing layouts overall, and within its column-major choice
                    kept.append((t, L, n_best, per.get(c, 0)))
                n_best += 1
                per[c] = per.get(c, 0) + 1
                if n_best >= KEEP_BEST and all(per.get(cc, 0) >= KEEP_PER_COLMAJOR for cc in itertools.product((False, True), repeat=3)):
                    break
            if not kept:
                continue
            M = math.prod(padded[m - 1] for m in p.Mmodes); N = math.prod(padded[m - 1] for m in p.Nmodes); K = math.prod(padded[m - 1] for m in p.Kmodes)
            base.append(((BM, BN, BK, WM, WN, OPM, OPN, OPK, kernel, split_k, indexing, edge), v == "soft", M * N * K / unpadded, kept))
    pickle.dump(base, open(path, 'wb'))
    return base

def order(base, P, limit=200_000):
    """the model order under parameters P, as [(estimate, key)] (the same as
    model_order.ordered_candidates, up to ties), built with numpy to keep memory low"""
    import numpy as np
    swf = np.array([mo.swizzle_factor(sw) for sw in mo.SWIZZLES])
    ts, sidx, lidx = [], [], []
    for si, (sk, soft, padr, kept) in enumerate(base):
        if soft and not P.soft_validity:
            continue
        mult = P.kfactor(sk[8]) * (P.indexing_overhead if sk[10] == "default" else 1.0)
        if P.pad_weight:
            mult *= padr ** P.pad_weight
        if soft:
            mult *= P.soft_factor
        if sk[11] == "partial":
            mult *= P.partial_factor
        for li, (t, L, rb, rc) in enumerate(kept):
            if (rb if P.layout_mode == "best" else rc) >= P.layouts_per_structure:
                continue
            ts.append(t * mult); sidx.append(si); lidx.append(li)
    ts = np.array(ts); sidx = np.array(sidx, dtype=np.int32); lidx = np.array(lidx, dtype=np.int16)
    n0 = len(ts)
    # expand by swizzle
    T = (ts[:, None] * swf[None, :]).ravel()
    S = np.repeat(sidx, len(swf)); Li = np.repeat(lidx, len(swf)); W = np.tile(np.arange(len(swf), dtype=np.int8), n0)
    # group ids per structure: block, tile (block+warps+op), kernel group (tile+kernel)
    ids = {}
    def gid(key):
        return ids.setdefault(key, len(ids))
    blk = np.array([gid(('b',) + sk[:3]) for sk, *_ in base], dtype=np.int32)
    til = np.array([gid(('t',) + sk[:8]) for sk, *_ in base], dtype=np.int32)
    kgr = np.array([gid(('k',) + sk[:9]) for sk, *_ in base], dtype=np.int32)
    G = kgr[S]
    o = np.lexsort((T, G))          # by group, then estimate (stable: insertion order on ties)
    T, S, Li, W, G = T[o], S[o], Li[o], W[o], G[o]
    starts = np.flatnonzero(np.r_[True, G[1:] != G[:-1]])
    ends = np.r_[starts[1:], len(G)]
    taken = [0] * len(ids)
    rate = P.repeat_penalty
    fac = (lambda c: 1 + rate * c) if P.penalty_mode == 'linear' else (lambda c: 1 + rate * math.log2(1 + c))
    T, S = T.tolist(), S.tolist(); blk, til, kgr = blk.tolist(), til.tolist(), kgr.tolist()
    def pen(j):
        s_ = S[j]
        return taken[blk[s_]] + taken[til[s_]] + taken[kgr[s_]]
    heap = [(T[a], n, a, b, 0) for n, (a, b) in enumerate(zip(starts.tolist(), ends.tolist()))]
    heapq.heapify(heap)
    seq = len(heap); out = []
    while heap and len(out) < limit:
        _, _, j, b, used = heapq.heappop(heap)
        pn = pen(j)
        if pn != used:
            seq += 1; heapq.heappush(heap, (T[j] * fac(pn), seq, j, b, pn)); continue
        out.append(j)
        s_ = S[j]; taken[blk[s_]] += 1; taken[til[s_]] += 1; taken[kgr[s_]] += 1
        if j + 1 < b:
            seq += 1; p2 = pen(j + 1); heapq.heappush(heap, (T[j + 1] * fac(p2), seq, j + 1, b, p2))
    res = []
    for j in out:
        sk = base[S[j]][0]; L = base[S[j]][3][int(Li[j])][1]
        res.append((T[j], sk + L + (mo.SWIZZLES[int(W[j])],)))
    return res

# ------------------------------------------------------------------------------------------
# The replay: how soon the order finds a configuration within 5% of the sweep's best, among
# the sweep's measured configurations (a uniform random sample of the space), with every 10th
# slot from a random order of that sample, as the tuner does.

BUDGETS = (10, 25, 50, 100, 200)

def replay(rank_of, sample, trials=50, every=10, seed=0):
    """sample: [(key, time)] of the sweep's timed configurations. Returns, for the model order
    (every `every`-th slot from a random order of the sample, as in the tuner) and for random
    orders, the mean best time found within each budget of BUDGETS configurations, relative to
    the sample's best, and the mean position of the first configuration within 10%."""
    best = min(t for _, t in sample)
    rel = [t / best for _, t in sample]
    seq_model = [i for _, i in sorted((rank_of[k], i) for i, (k, _) in enumerate(sample) if k in rank_of)]
    rng = random.Random(seed)
    n = len(sample); B = max(BUDGETS)
    acc = {'model': [0.0] * len(BUDGETS), 'random': [0.0] * len(BUDGETS)}
    first10 = {'model': 0.0, 'random': 0.0}
    for _ in range(trials):
        perm = list(range(n)); rng.shuffle(perm)
        seqs = {'random': perm}
        seen, mseq, mi, ri = set(), [], 0, 0
        while len(mseq) < n:
            if (len(mseq) + 1) % every == 0 or mi >= len(seq_model):
                while perm[ri] in seen: ri += 1
                i = perm[ri]
            else:
                i = seq_model[mi]; mi += 1
                if i in seen: continue
            seen.add(i); mseq.append(i)
        seqs['model'] = mseq
        for name, sq in seqs.items():
            cur = math.inf; bi = 0
            for j, i in enumerate(sq[:max(B, n)]):
                cur = min(cur, rel[i])
                while bi < len(BUDGETS) and j + 1 == BUDGETS[bi]:
                    acc[name][bi] += cur; bi += 1
            while bi < len(BUDGETS):
                acc[name][bi] += cur; bi += 1
            first10[name] += next(j + 1 for j, i in enumerate(sq) if rel[i] <= 1.1)
    return ({k: [x / trials for x in v] for k, v in acc.items()}, {k: v / trials for k, v in first10.items()})

TRAIN = [9,10,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30]

def evaluate(tc, P, trials=50):
    import analyse as an
    base = build_base(tc)
    o = order(base, P)
    rank_of = {k: i + 1 for i, (_, k) in enumerate(o)}
    sample = [(an.key_of(r), r['time']) for r in an.timed(an.sweep_rows()[tc])]
    bud, f10 = replay(rank_of, sample, trials)
    best = min(t for _, t in sample)
    in10 = sum(1 for k, t in sample if t <= 1.1 * best and k in rank_of)
    n10 = sum(1 for k, t in sample if t <= 1.1 * best)
    return dict(tc=tc, budgets=bud, first10=f10, n=len(sample), in_order=sum(k in rank_of for k, _ in sample), in10=in10, n10=n10)

# ------------------------------------------------------------------------------------------
# Revision 3 candidates: the random slots draw from the configurations the model does not
# consider very poor (estimated within `k` times its best estimate), instead of from the whole
# space; the order itself is unchanged.

def replay_filtered(rank_of, sample, ests, emin, k=None, trials=50, every=10, seed=0):
    """As replay, but the random slots (and the fallback) first draw from the sample's
    configurations with estimate <= k * emin (all of them if k is None), then from the rest."""
    best = min(t for _, t in sample)
    rel = [t / best for _, t in sample]
    seq_model = [i for _, i in sorted((rank_of[kk], i) for i, (kk, _) in enumerate(sample) if kk in rank_of)]
    rng = random.Random(seed)
    n = len(sample)
    inside = [i for i in range(n) if k is None or ests[i] <= k * emin]
    outside = [i for i in range(n) if not (k is None or ests[i] <= k * emin)]
    acc = [0.0] * len(BUDGETS); first10 = 0.0
    for _ in range(trials):
        a = inside[:]; rng.shuffle(a); b = outside[:]; rng.shuffle(b)
        perm = a + b
        seen, mseq, mi, ri = set(), [], 0, 0
        while len(mseq) < n:
            if (len(mseq) + 1) % every == 0 or mi >= len(seq_model):
                while perm[ri] in seen: ri += 1
                i = perm[ri]
            else:
                i = seq_model[mi]; mi += 1
                if i in seen: continue
            seen.add(i); mseq.append(i)
        cur = math.inf; bi = 0
        for j, i in enumerate(mseq):
            cur = min(cur, rel[i])
            while bi < len(BUDGETS) and j + 1 == BUDGETS[bi]:
                acc[bi] += cur; bi += 1
        while bi < len(BUDGETS):
            acc[bi] += cur; bi += 1
        first10 += next(j + 1 for j, i in enumerate(mseq) if rel[i] <= 1.1)
    return [x / trials for x in acc], first10 / trials

def evaluate_filtered(tc, P, variants, sample=None, trials=50):
    """variants: [(name, k, every)]; returns {name: (budgets, first10)} for one TC"""
    import analyse as an
    base = build_base(tc, P.strided)
    o = order(base, P)
    rank_of = {kk: i + 1 for i, (_, kk) in enumerate(o)}
    p = problem(tc); gpu = mo.GPU()
    rows = sample if sample is not None else an.timed(an.sweep_rows()[tc])
    smp = [(an.key_of(r), r['time']) for r in rows]
    ests = [mo.score(r, p, gpu, P) for r in rows]
    emin = o[0][0] if o else min(ests)
    out = {}
    for name, k, every in variants:
        out[name] = replay_filtered(rank_of, smp, ests, emin, k, trials, every)
    out['random'] = replay(rank_of, smp, trials)[0]['random'], None
    out['_share'] = {str(k): sum(1 for e in ests if e <= k * emin) / len(ests) for _, k, _ in variants if k}
    return out
