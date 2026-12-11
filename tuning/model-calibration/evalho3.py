# The held-out replay of revision 3 against revision 2 (run once, after freezing revision 3).
import os, sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, model_order as mo
HO = [1,2,3,4,5,6,7,15,16,17,18] + list(range(31, 49))   # TC8 is in revision 3's design set
out = {}
for tc in HO:
    r2 = calib.evaluate_filtered(tc, mo.REV2, [('rev2', None, 10)])
    r3 = calib.evaluate_filtered(tc, mo.REV3S, [('rev3', 3, 3)])
    out[tc] = {'rev2': r2['rev2'], 'rev3': r3['rev3'], 'random': r2['random']}
    print(tc, {k: [round(x, 3) for x in v[0]] for k, v in out[tc].items()}, flush=True)
json.dump(out, open('evalho3.json', 'w'))
