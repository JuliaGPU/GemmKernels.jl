import os, sys, json, glob, math, statistics
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import calib
def load(name):
    out = []
    for f in sorted(glob.glob(f'eval-{name}-*.json')): out += json.load(open(f))
    return sorted(out, key=lambda o: o['tc'])
for name in sys.argv[1:]:
    res = load(name)
    if not res: continue
    gm = lambda xs: math.exp(statistics.mean(math.log(x) for x in xs))
    mod = [gm([r['budgets']['model'][b] for r in res]) for b in range(len(calib.BUDGETS))]
    rnd = [gm([r['budgets']['random'][b] for r in res]) for b in range(len(calib.BUDGETS))]
    f10m = gm([r['first10']['model'] for r in res]); f10r = gm([r['first10']['random'] for r in res])
    print(f"{name:8s} {len(res):2d} TCs  best after {calib.BUDGETS}: model " + ' '.join(f'{x:.3f}' for x in mod)
          + "  random " + ' '.join(f'{x:.3f}' for x in rnd) + f"  | first within 10%: model {f10m:.0f}, random {f10r:.0f}"
          + f" | good in order {sum(r['in10'] for r in res)}/{sum(r['n10'] for r in res)}")
