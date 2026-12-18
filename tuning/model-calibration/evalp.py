# usage: python3 evalp.py <name> <TCs>  (parameter sets defined below); writes eval-<name>-<TCs>.json
import sys, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, model_order as mo
K = (('pipelined', 1.938), ('pipelined_ng', 2.223), ('pipelined_async_2', 1.788), ('pipelined_async_3', 1.788), ('pipelined_async_4', 1.788),
     ('pipelined_async_db_2', 2.370), ('pipelined_async_db_3', 2.370), ('pipelined_async_db_4', 2.370))
B = mo.Params(kernel_factor=K, indexing_overhead=1.0, partial_factor=0.868)
SETS = {
 'rev1': mo.REV1,
 'rev2': mo.REV2,
 'B': B,
 'C1': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=1),
 'C2': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2),
 'E2': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, soft_validity=True, soft_factor=1.5),
 'F8': mo.replace(B, layouts_per_structure=8),
 'C2p01': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, repeat_penalty=0.01),
 'C2p003': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, repeat_penalty=0.003),
 'C2p0': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, repeat_penalty=0.0),
 'C2log05': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, repeat_penalty=0.05, penalty_mode='log'),
 'C2log2': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, repeat_penalty=0.2, penalty_mode='log'),
 'E2log2': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=2, repeat_penalty=0.2, penalty_mode='log', soft_validity=True, soft_factor=1.5),
 'C1log2': mo.replace(B, layout_mode='per_colmajor', layouts_per_structure=1, repeat_penalty=0.2, penalty_mode='log'),
 'Blog2': mo.replace(B, repeat_penalty=0.2, penalty_mode='log'),
 'rev1C2': mo.replace(mo.REV1, layout_mode='per_colmajor', layouts_per_structure=2),
}
if __name__ == '__main__':
    name = sys.argv[1]; tcs = [int(x) for x in sys.argv[2].split(',')]
    out = []
    for tc in tcs:
        out.append(calib.evaluate(tc, SETS[name])); print(name, out[-1], flush=True)
    json.dump(out, open(f'eval-{name}-{sys.argv[2].replace(",", "_")}.json', 'w'))
