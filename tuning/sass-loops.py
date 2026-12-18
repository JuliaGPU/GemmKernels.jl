#!/usr/bin/env python3
"""Where a kernel's instructions are: inside its main loop (the K loop) or outside it, by kind.

For SASS files written by tuning/dump-sass.jl (CUDA.code_sass, with "; Location" lines). A loop
is a label and a later branch back to it; the main loop is the one with the most tensor-core
instructions (HMMA). Prints, per file, the instruction counts inside the main loop and outside
it by kind (tensor core, global/shared memory, integer, floating point, control, other), and the
source files the main loop's integer instructions come from.

  python3 tuning/sass-loops.py FILE.sass [FILE.sass ...] [--csv out.csv]
"""
import argparse
import collections
import csv
import os
import re

KINDS = [
    ("hmma", re.compile(r"^(HMMA|IMMA|HGMMA)")),
    ("global", re.compile(r"^(LDG|STG|LDGSTS|LDGDEPBAR|RED|ATOM)")),
    ("shared", re.compile(r"^(LDS|STS|LDSM|ATOMS)")),
    ("integer", re.compile(r"^(IMAD|IADD3|IADD|LEA|ISETP|LOP3|LOP|SHF|SHL|SHR|SEL|IABS|IMNMX|"
                           r"IMUL|POPC|FLO|BFE|BFI|PRMT|I2F|F2I|ISCADD|XMAD|VIADD|IDP|UIADD3|"
                           r"UIMAD|ULEA|USHF|ULOP3|UISETP|USEL|UMOV|UPRMT|MOV|S2R|S2UR|CS2R|R2UR|P2R|R2P|PLOP3)")),
    ("float", re.compile(r"^(HFMA2|HMUL2|HADD2|FFMA|FMUL|FADD|F2F|FSETP|FSEL|FMNMX|HSETP2|MUFU)")),
    ("control", re.compile(r"^(BRA|BAR|EXIT|BSYNC|BSSY|WARPSYNC|DEPBAR|NOP|YIELD|CALL|RET|BMOV|VOTE|SHFL)")),
]
INSN = re.compile(r"^\s+(?:/\*[0-9a-f]+\*/\s+)?(?:@!?U?P[T0-9]\s+)?([A-Z][A-Z0-9_.]*)")
LABEL = re.compile(r"^(\.L_x_\d+):")
BRANCH = re.compile(r"BRA\s+`?\(?(\.L_x_\d+)")
LOCATION = re.compile(r"^; Location (\S+?):(\d+)")


def kind(op):
    base = op.split(".")[0]
    for name, rx in KINDS:
        if rx.match(base):
            return name
    return "other"


def parse(path):
    insns, labels, loc = [], {}, "?"
    for line in open(path, errors="replace"):
        m = LOCATION.match(line)
        if m:
            loc = os.path.basename(m.group(1))
            continue
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = len(insns)
            continue
        m = INSN.match(line)
        if m and not line.lstrip().startswith("."):
            b = BRANCH.search(line)
            insns.append((m.group(1), loc, b.group(1) if b else None))
    loops = []
    for i, (op, _, target) in enumerate(insns):
        if target is not None and target in labels and labels[target] <= i:
            loops.append((labels[target], i))
    return insns, loops


def analyse(path):
    insns, loops = parse(path)
    def hmma(lo, hi):
        return sum(1 for op, _, _ in insns[lo:hi + 1] if kind(op) == "hmma")
    main = max(loops, key=lambda l: (hmma(*l), l[1] - l[0]), default=None)
    inside, outside, sources = collections.Counter(), collections.Counter(), collections.Counter()
    for i, (op, loc, _) in enumerate(insns):
        k = kind(op)
        if main and main[0] <= i <= main[1]:
            inside[k] += 1
            if k == "integer":
                sources[loc] += 1
        else:
            outside[k] += 1
    return dict(file=os.path.basename(path), total=len(insns), loops=len(loops),
                main=(main[1] - main[0] + 1) if main else 0, inside=inside, outside=outside,
                sources=sources)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv")
    args = ap.parse_args()
    kinds = [k for k, _ in KINDS] + ["other"]
    rows = []
    for f in args.files:
        r = analyse(f)
        rows.append(r)
        ins, out = r["inside"], r["outside"]
        print(f"{r['file']}: {r['total']} instructions, {r['loops']} loops, main loop {r['main']}")
        print("   " + " ".join(f"{k:>8}" for k in ["", *kinds]))
        print("   " + " ".join(f"{v:>8}" for v in ["in loop", *(ins[k] for k in kinds)]))
        print("   " + " ".join(f"{v:>8}" for v in ["outside", *(out[k] for k in kinds)]))
        if ins["hmma"]:
            print(f"   in the loop per HMMA: {ins['integer'] / ins['hmma']:.2f} integer, "
                  f"{sum(ins.values()) / ins['hmma']:.2f} in all")
        top = ", ".join(f"{s} {n}" for s, n in r["sources"].most_common(6))
        print(f"   the loop's integer instructions from: {top}")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "total", "loops", "main_loop", *(f"in_{k}" for k in kinds), *(f"out_{k}" for k in kinds)])
            for r in rows:
                w.writerow([r["file"], r["total"], r["loops"], r["main"], *(r["inside"][k] for k in kinds),
                            *(r["outside"][k] for k in kinds)])


if __name__ == "__main__":
    main()
