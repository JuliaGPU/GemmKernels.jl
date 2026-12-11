#!/usr/bin/env python3
"""Figure 1 of the TPDS paper for new sweep results: a swarm plot, per GPU, of the performance
of our best kernel relative to cuTENSOR for the 48 TCCG contractions, on a log axis, with the
geometric means GM1 = geomean(rel perf) (grey) and GM2 = geomean(max(1, rel perf)) (red), and
the TCs the paper discusses in their own colours.

Each GPU is given as LABEL=PATH, where PATH is either
  - the CSV that tune.jl's phase 3 writes next to tune.jl ("<device>.csv"),
  - the CSV that thesis-vs-cutensor.jl writes (the thesis's, i.e. the paper's, configurations
    timed today next to cuTENSOR), for a paper column next to the new results, or
  - a sweep directory that has a tuning.log and a configs.arrow but no phase-3 results yet
    (a partial sweep): then our time is the sweep's best time per TC and cuTENSOR's times
    are the phase-1 baselines from tuning.log. Only the TCs swept so far are plotted.
In a label, "\\n" starts a new line.

  python3 tuning/figure1.py \\
      "RTX 2080 Ti\\n(Turing)=hydor/NVIDIA GeForce RTX 2080 Ti.csv" \\
      "RTX 4070\\n(Ada Lovelace)=ripper/NVIDIA GeForce RTX 4070.csv" \\
      --baseline gett --out figure1-gett

--baseline gett (the default, as in the paper) compares with cuTENSOR with its GETT algorithm
forced, own with cuTENSOR's own choice of algorithm. --subject own (default: ours) plots
cuTENSOR's own choice instead of our kernels, e.g. relative to GETT forced, to show how much
forcing GETT costs cuTENSOR. Writes OUT.pdf and OUT.png, and prints
the relative performances and both geometric means per GPU.

Needs: pandas, matplotlib, seaborn, and pyarrow for partial sweeps.
"""
import argparse
import json
import math
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE = os.path.join(HERE, "..", "test", "benchmark-suite.json")

# the TCs Figure 1 of the paper shows in their own colours (as there), the others in blue
GROUPS = [
    ("TC13", {13}, "tab:orange"),
    ("TC14", {14}, "tab:green"),
    ("TC20, TC22, TC24", {20, 22, 24}, "tab:red"),
    ("TC28, TC30, TC41", {28, 30, 41}, "tab:purple"),
]
OTHER = ("other TCs", "tab:blue")


def tc_numbers():
    with open(SUITE) as f:
        return {el["parseableName"]: i + 1 for i, el in enumerate(json.load(f))}


def seconds(value, unit):
    return float(value) * {"s": 1.0, "ms": 1e-3, "μs": 1e-6, "us": 1e-6, "ns": 1e-9}[unit]


def from_csv(path):
    df = pd.read_csv(path)
    # phase 3's CSV, or thesis-vs-cutensor.jl's (the thesis's configurations timed today)
    gett = df.cutensor_gett_us if "cutensor_gett_us" in df else df.cutensor_us
    own = df.cutensor_own_us if "cutensor_own_us" in df else np.nan
    return pd.DataFrame({"tc": df.tc, "ours": df.ours_us * 1e-6, "gett": gett * 1e-6, "own": own * 1e-6})


def from_partial(path):
    import pyarrow.ipc as ipc
    numbers = tc_numbers()
    pattern = re.compile(r"cuTENSOR on TC (\S+): ([\d.]+) (\S+) with GETT forced.*?, "
                         r"([\d.]+) (\S+) with its own choice")
    baselines = {}
    with open(os.path.join(path, "tuning.log"), encoding="utf-8") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                baselines[m[1]] = (seconds(m[2], m[3]), seconds(m[4], m[5]))
    configs = ipc.open_file(os.path.join(path, "configs.arrow")).read_all()
    configs = configs.select(["name", "status", "time"]).to_pandas()
    best = configs[configs.status == "success"].groupby("name").time.min()
    rows = [(numbers[name], t, *baselines[name]) for name, t in best.items() if name in baselines]
    return pd.DataFrame(rows, columns=["tc", "ours", "gett", "own"]).sort_values("tc")


def load(path):
    return from_partial(path) if os.path.isdir(path) else from_csv(path)


def group_of(tc):
    for label, tcs, _ in GROUPS:
        if tc in tcs:
            return label
    return OTHER[0]


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gpus", nargs="+", metavar="LABEL=PATH")
    ap.add_argument("--baseline", choices=["gett", "own"], default="gett")
    ap.add_argument("--subject", choices=["ours", "own", "gett"], default="ours")
    ap.add_argument("--out", default="figure1")
    ap.add_argument("--width", type=float, default=None, help="figure width in inches")
    ap.add_argument("--height", type=float, default=3.0, help="figure height in inches")
    ap.add_argument("--ylim", type=float, nargs=2, metavar=("LOW", "HIGH"), default=None,
                    help="y-axis range in %% (default: fitted to the data; the paper used about 9 1500)")
    args = ap.parse_args()

    frames, labels = [], []
    for spec in args.gpus:
        label, sep, path = spec.partition("=")
        if not sep:
            sys.exit(f"expected LABEL=PATH, got {spec!r}")
        label = label.replace("\\n", "\n")
        df = load(path)
        df = df[np.isfinite(df[args.subject]) & np.isfinite(df[args.baseline])]
        df["rel"] = df[args.baseline] / df[args.subject]
        df["gpu"] = label
        df["group"] = df.tc.map(group_of)
        frames.append(df)
        labels.append(label)
    data = pd.concat(frames, ignore_index=True)

    palette = {label: colour for label, _, colour in GROUPS}
    palette[OTHER[0]] = OTHER[1]
    hue_order = [OTHER[0]] + [label for label, _, _ in GROUPS]

    width = args.width or 1.2 + 1.75 * len(labels)
    fig, ax = plt.subplots(figsize=(width, args.height))
    ax.set_yscale("log")
    # draw the highlighted groups last, on top of the others
    data = data.assign(_order=data.group.map(hue_order.index)).sort_values(["_order", "tc"])
    sns.swarmplot(data=data, x="gpu", y="rel", hue="group", order=labels, hue_order=hue_order,
                  palette=palette, size=3.2, ax=ax, legend=False, warn_thresh=1)

    what = {"ours": "our kernels", "own": "cuTENSOR (own choice)", "gett": "cuTENSOR (GETT forced)"}
    print(f"performance of {what[args.subject]} relative to {what[args.baseline]}")
    for i, label in enumerate(labels):
        rel = data[data.gpu == label].rel
        gm1, gm2 = geomean(rel), geomean(np.maximum(1.0, rel))
        ax.hlines(gm1, i - 0.42, i + 0.42, colors="grey", linestyles=(0, (2, 2)), linewidth=1, zorder=0)
        ax.hlines(gm2, i - 0.42, i + 0.42, colors="tab:red", linestyles=(0, (1, 1.5)), linewidth=1,
                  alpha=0.7, zorder=0)
        ax.text(i - 0.44, gm1, f"{100 * gm1:.0f}%", ha="right", va="center", fontsize=6, color="grey")
        ax.text(i + 0.44, gm2, f"{100 * gm2:.0f}%", ha="left", va="center", fontsize=6, color="tab:red")
        name = label.replace("\n", " ")
        print(f"  {name}: {len(rel)} TCs, GM1 = {100 * gm1:.1f}%, GM2 = {100 * gm2:.1f}%, "
              f"min {100 * rel.min():.1f}%, max {100 * rel.max():.1f}%")

    ax.set_xlabel("")
    ax.set_ylabel("Performance relative to cuTENSOR" if args.subject == "ours" else
                  f"Performance of {what[args.subject]}\nrelative to {what[args.baseline]}", fontsize=7)
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    low, high = data.rel.min(), data.rel.max()
    if args.ylim:
        ax.set_ylim(args.ylim[0] / 100, args.ylim[1] / 100)
    else:
        ax.set_ylim(min(0.45, low / 1.3), max(5.5, high * 1.3))
    ax.set_xlim(-0.75, len(labels) - 0.25)
    ax.tick_params(labelsize=6)
    ax.grid(axis="y", color="white", linewidth=0.8)
    ax.set_facecolor("#eaeaf2")
    for spine in ax.spines.values():
        spine.set_visible(False)

    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=3, label=l)
               for l, _, c in GROUPS]
    handles += [plt.Line2D([], [], color="grey", linestyle=(0, (2, 2)), linewidth=1, label="Geom. mean GM$_1$"),
                plt.Line2D([], [], color="tab:red", linestyle=(0, (1, 1.5)), linewidth=1, alpha=0.7,
                           label="Geom. mean GM$_2$")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=6, frameon=False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {args.out}.pdf and {args.out}.png")


if __name__ == "__main__":
    main()
