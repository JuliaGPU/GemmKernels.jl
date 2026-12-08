# Robust regression of log(measured / revision-1 estimate) on the model's per-structure terms,
# over the non-held-out TCs of the 28 November sweep, with a free offset per TC.
import os, sys, math, json, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_order as mo, analyse as an
TRAIN = [9,10,11,12,13,14,19,20,21,22,23,24,25,26,27,28,29,30]
gpu = mo.GPU()
X, y, g = [], [], []
feats = ['pipelined', 'pipelined_ng', 'async', 'async_db', 'default_indexing', 'log_pad', 'partial']
for tc in TRAIN:
    p = an.problem(tc) if hasattr(an, 'problem') else mo.Problem(an.SUITE[tc-1]['parseableName'], an.SUITE[tc-1]['extents'])
    unp = math.prod(p.extents[m - 1] for m in p.Mmodes + p.Nmodes + p.Kmodes)
    for r in an.timed(an.sweep_rows()[tc]):
        e = mo.score(r, p, gpu)
        if not math.isfinite(e): continue
        k = r['kernel_str']
        s = mo.Structure(r['BLOCK_M'], r['BLOCK_N'], r['BLOCK_K'], r['WARPS_M'], r['WARPS_N'], r['OP_M'], r['OP_N'], r['OP_K'], k, r['SPLIT_K'], r['INDEXING'], r['EDGE'])
        pd = mo.structure_padded(s, p)
        padr = math.prod(pd[m - 1] for m in p.Mmodes + p.Nmodes + p.Kmodes) / unp
        X.append([k == 'pipelined', k == 'pipelined_ng', k.startswith('pipelined_async_') and not k.startswith('pipelined_async_db_'),
                  k.startswith('pipelined_async_db_'), r['INDEXING'] == 'default', math.log(padr), r['EDGE'] == 'partial'])
        y.append(math.log(r['time'] / e)); g.append(tc)
X = np.array(X, float); y = np.array(y); g = np.array(g)
# per-TC offsets: center y and X within each TC
for tc in TRAIN:
    m = g == tc
    y[m] -= np.median(y[m]); X[m] -= X[m].mean(axis=0)
w = np.ones(len(y))
for it in range(20):   # iteratively reweighted least squares, Huber weights (delta 0.5 in log)
    W = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    res = y - X @ beta
    w = np.minimum(1.0, 0.5 / np.maximum(np.abs(res), 1e-9))
print(len(y), 'configurations from', len(TRAIN), 'TCs')
for f, b in zip(feats, beta):
    print(f"  {f:18s} {'factor' if f != 'log_pad' else 'exponent'} {math.exp(b) if f != 'log_pad' else b:.3f}")
json.dump(dict(zip(feats, beta.tolist())), open('regress.json', 'w'))
