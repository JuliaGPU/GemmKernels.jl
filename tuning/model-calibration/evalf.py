# usage: python3 evalf.py <TCs> [soft]: filtered random slots, revision 2's order (with soft register rule if 'soft')
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, model_order as mo
import pyarrow.ipc as ipc, analyse as an
mode = sys.argv[2] if len(sys.argv) > 2 else 'hard'
P = {'hard': mo.REV2, 'soft': mo.REV3, 'sectors': mo.REV3S}[mode]
soft = mode != 'hard'
V = [('rev2', None, 10), ('k3', 3, 10), ('k5', 5, 10), ('k8', 8, 10), ('k5e5', 5, 5), ('k5e3', 5, 3), ('k3e3', 3, 3)]
TC8_RUNS = os.environ.get('GK_TC8_RUNS', '').split(',')
out = {}
for tc in [int(x) for x in sys.argv[1].split(',')]:
    sample = None
    if tc == 8 and TC8_RUNS[0]:
        sample = []
        for f in TC8_RUNS: sample += an.timed(ipc.open_file(f).read_all().to_pylist())
    r = calib.evaluate_filtered(tc, P, V, sample)
    out[tc] = r
    print(tc, {k: ([round(x, 3) for x in v[0]], round(v[1]) if v[1] else None) if k != '_share' else {a: round(b, 3) for a, b in v.items()} for k, v in r.items()}, flush=True)
json.dump(out, open(f"evalf-{mode}-{sys.argv[1].replace(',', '_')}.json", 'w'))
