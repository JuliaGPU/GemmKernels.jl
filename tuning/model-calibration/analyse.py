# The model's errors per TC against a sweep's measurements (like model-miss.jl), for a given
# parameter set. Usage: python3 analyse.py [rev1|<params name>] [TCs]
import os, sys, json, pickle, math, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_order as mo
import pyarrow.ipc as ipc
from calib import CACHE

SUITE = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'test', 'benchmark-suite.json')))
HELD_OUT = set(range(1, 9)) | set(range(15, 19)) | set(range(31, 49))
NAMES = {e['parseableName']: i + 1 for i, e in enumerate(SUITE)}

def key_of(r):
    return (r['BLOCK_M'], r['BLOCK_N'], r['BLOCK_K'], r['WARPS_M'], r['WARPS_N'], r['OP_M'], r['OP_N'], r['OP_K'],
            r['kernel_str'], r['SPLIT_K'], r['INDEXING'], r['EDGE'], r['is_A_col_major'], r['is_B_col_major'],
            r['is_D_col_major'], tuple(r['PERM_M']), tuple(r['PERM_N']), tuple(r['PERM_K']), r['cta_swizzle_str'])

_sweep = {}
def sweep_rows(path=os.environ.get('GK_CALIB_SWEEP', 'tuning/verify/configs.arrow')):
    if path not in _sweep:
        by = collections.defaultdict(list)
        for r in ipc.open_file(path).read_all().to_pylist():
            by[NAMES[r['name']]].append(r)
        _sweep[path] = by
    return _sweep[path]

def timed(rows):
    return [r for r in rows if r['status'] in ('success', 'slow') and math.isfinite(r['time']) and r['time'] > 0]

def spearman(x, y):
    def rank(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
        for k, i in enumerate(o): r[i] = k + 1
        return r
    return statistics.correlation(rank(x), rank(y))

def analyse(tc, order, P=mo.REV1, rows=None, top=15):
    e = SUITE[tc - 1]; p = mo.Problem(e['parseableName'], e['extents'])
    rows = timed(rows if rows is not None else sweep_rows()[tc])
    rank_of = {k: i + 1 for i, (_, k) in enumerate(order)}
    gpu = mo.GPU()
    est = [mo.score(r, p, gpu, P) for r in rows]
    fin = [(r, s) for r, s in zip(rows, est) if math.isfinite(s)]
    best = min(r['time'] for r in rows)
    srt = sorted(zip(rows, est), key=lambda x: x[0]['time'])[:top]
    ino = sum(key_of(r) in rank_of for r, _ in srt)
    inv = sum(not math.isfinite(s) for _, s in srt)
    res = dict(tc=tc, n=len(rows), invalid=len(rows) - len(fin), best_us=best * 1e6,
               spearman=spearman([s for _, s in fin], [r['time'] for r, _ in fin]) if len(fin) > 2 else float('nan'),
               top_in=ino, top_invalid=inv, top_dropped=len(srt) - ino - inv,
               within10=sum(r['time'] <= 1.1 * best for r in rows),
               within10_in=sum(r['time'] <= 1.1 * best and key_of(r) in rank_of for r in rows))
    def med_ratio(sel):
        v = [r['time'] / s for r, s in fin if sel(r)]
        return statistics.median(v) if v else float('nan')
    ss = med_ratio(lambda r: r['kernel_str'] == 'singlestage')
    res['kernel'] = {k: med_ratio(lambda r, k=k: r['kernel_str'] == k) / ss for k in mo.KERNELS}
    res['partial_pad'] = med_ratio(lambda r: r['EDGE'] == 'partial') / med_ratio(lambda r: r['EDGE'] == 'pad')
    res['default_lean'] = med_ratio(lambda r: r['INDEXING'] == 'default') / med_ratio(lambda r: r['INDEXING'] == 'lean32')
    return res

def table(results):
    ks = mo.KERNELS[1:]
    print('TC   held  n     rho   top15 in/drop/inv  w10 in   ' + ' '.join(k.replace('pipelined_', 'p').replace('async_', 'a')[:6].rjust(6) for k in ks) + '  part/pad def/lean')
    for r in results:
        print(f"{r['tc']:<4} {'yes' if r['tc'] in HELD_OUT else 'no ':4} {r['n']:5d} {r['spearman']:5.2f}   {r['top_in']:2d}/{r['top_dropped']:2d}/{r['top_invalid']:2d}          {r['within10']:3d} {r['within10_in']:3d}   "
              + ' '.join(f"{r['kernel'][k]:6.2f}" for k in ks) + f"  {r['partial_pad']:8.2f} {r['default_lean']:8.2f}")
    def geo(sel, f):
        v = [math.log(f(r)) for r in results if sel(r) and math.isfinite(f(r)) and f(r) > 0]
        return math.exp(statistics.mean(v)) if v else float('nan')
    for label, sel in (('non-held-out', lambda r: r['tc'] not in HELD_OUT), ('held-out', lambda r: r['tc'] in HELD_OUT)):
        print(f"geo {label:13s}" + ' ' * 41 + ' '.join(f"{geo(sel, lambda r, k=k: r['kernel'][k]):6.2f}" for k in ks)
              + f"  {geo(sel, lambda r: r['partial_pad']):8.2f} {geo(sel, lambda r: r['default_lean']):8.2f}")

if __name__ == '__main__':
    tcs = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else range(1, 49)
    out = []
    for tc in tcs:
        o = pickle.load(open(os.path.join(CACHE, f'rev1-tc{tc}.pkl'), 'rb'))
        out.append(analyse(tc, o))
    table(out)
    json.dump(out, open('rev1-analysis.json', 'w'), indent=1)
