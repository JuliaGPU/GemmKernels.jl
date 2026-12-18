import sys, gzip, csv, math, pickle, os, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_order as mo, analyse as an
import pyarrow.ipc as ipc
rows = ipc.open_file(os.environ.get('GK_CALIB_SWEEP', 'tuning/verify/configs.arrow')).read_all().to_pylist()
jl = list(csv.DictReader(gzip.open(os.environ.get('GK_CALIB_JULIA_SCORES', 'model-scores-rows.csv.gz'),'rt')))
probs = {}
gpu = mo.GPU()
mism = collections.Counter(); n = 0; worst = (0, None)
rank_j = collections.defaultdict(dict)
for j in jl:
    r = rows[int(j['row']) - 1]
    assert r['name'] == j['name']
    p = probs.setdefault(r['name'], mo.Problem(r['name'], r['extents']))
    s = mo.score(r, p, gpu)
    e = float(j['estimate'])
    n += 1
    if math.isinf(e) or math.isinf(s):
        if math.isinf(e) != math.isinf(s): mism['inf'] += 1
    else:
        d = abs(s - e) / e
        if d > 1e-9: mism['value'] += 1
        if d > worst[0]: worst = (d, r)
    rank_j[an.NAMES[r['name']]][an.key_of(r)] = int(j['rank'])
print(f"scores: {n} rows, mismatches {dict(mism)}, worst relative difference {worst[0]:.2e}")
# ranks against the cached Python orders
for tc in sorted(rank_j):
    f = os.path.join(CACHE, f'rev1-tc{tc}.pkl')
    if not os.path.exists(f): continue
    o = pickle.load(open(f, 'rb')); rp = {k: i + 1 for i, (_, k) in enumerate(o)}
    keys = rank_j[tc]
    inj = {k for k, v in keys.items() if v > 0}; inp = {k for k in keys if k in rp}
    both = sorted(inj & inp)
    rho = an.spearman([keys[k] for k in both], [rp[k] for k in both]) if len(both) > 2 else float('nan')
    rel = statistics.median(abs(keys[k] - rp[k]) / keys[k] for k in both) if both else float('nan')
    print(f"TC{tc}: in order Julia {len(inj)}, Python {len(inp)}, both {len(both)}; rank correlation {rho:.4f}, median relative rank difference {rel:.3f}")
