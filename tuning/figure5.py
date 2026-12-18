#!/usr/bin/env python3
"""Figure 5 of the TPDS paper for a sweep's results, for all 48 TCs: cumulative distributions of
the relative performance of the configurations a sweep measured, per TC, relative to cuTENSOR
(left; with GETT forced as in the paper, or its own choice with --baseline own) and relative
to the sweep's best configuration (right). One row per group of 8 TCs (--per-row).

Unlike the paper's figure, whose configurations were sampled at random (about 1% of each TC's
search space), a sweep with GK_STRATEGY=model measures the configurations the cost model ranks
highest, plus refinement's neighbours: the distributions show what the tuner tried, which is
better than a random sample of the search space. The legend gives the number of measured
configurations per TC (n), not an estimate of all valid ones.

Measured configurations are those with status success (times from the profiler, the minimum
over the runs) or slow (one event time, including launch overhead: these were stopped early
because they were much slower than the best so far or than cuTENSOR).

  python3 tuning/figure5.py SWEEP_DIR [--baseline gett|own] [--per-row 8] [--title TEXT] [--out figure5]

SWEEP_DIR holds the sweep's configs.arrow and the CSV of its phase 3 ("<device>.csv", for
cuTENSOR's times). Writes OUT.pdf and OUT.png. Needs pandas, matplotlib and pyarrow.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.feather as feather

HERE = os.path.dirname(os.path.abspath(__file__))


def tc_numbers():
    with open(os.path.join(HERE, "..", "benchmarks", "tensor-contractions", "benchmark-suite.json")) as f:
        suite = json.load(f)
    return {el["parseableName"]: i + 1 for i, el in enumerate(suite)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep")
    ap.add_argument("--baseline", choices=["gett", "own"], default="gett")
    ap.add_argument("--per-row", type=int, default=8)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", default="figure5")
    args = ap.parse_args()

    configs = feather.read_table(os.path.join(args.sweep, "configs.arrow")).to_pandas()
    csvs = [p for p in glob.glob(os.path.join(args.sweep, "*.csv")) if os.path.basename(p) != "configs-tc-times.csv"]
    phase3 = pd.read_csv(next(p for p in csvs if "tc" in pd.read_csv(p, nrows=0).columns))
    base_col = "cutensor_gett_us" if args.baseline == "gett" else "cutensor_own_us"
    base = dict(zip(phase3["name"], phase3[base_col] * 1e-6))
    number = tc_numbers()

    measured = configs[configs.status.isin(["success", "slow"]) & np.isfinite(configs.time) & (configs.time > 0)]
    tcs = sorted((n for n in measured.name.unique() if n in base), key=lambda n: number[n])
    rows = (len(tcs) + args.per_row - 1) // args.per_row

    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.15 * rows), squeeze=False)
    colors = plt.get_cmap("tab10").colors
    for r in range(rows):
        group = tcs[r * args.per_row:(r + 1) * args.per_row]
        ax_base, ax_best = axes[r]
        xmax = 200
        for i, name in enumerate(group):
            g = measured[measured.name == name]
            times = g.time.values
            best = g[g.status == "success"].time.min()
            if not np.isfinite(best):
                best = times.min()
            rel_base = np.sort(100 * base[name] / times)
            rel_best = np.sort(100 * best / times)
            p = np.arange(1, len(times) + 1) / len(times)
            label = f"TC{number[name]} (n={len(times):,})"
            ax_base.step(rel_base, p, where="post", color=colors[i % 10], linewidth=1.1, label=label)
            ax_best.step(rel_best, p, where="post", color=colors[i % 10], linewidth=1.1, label=label)
            xmax = max(xmax, rel_base.max())
        # round the left panel's range up to a multiple of 50%, at least the paper's 200%
        ax_base.set_xlim(0, 50 * np.ceil(xmax * 1.02 / 50))
        ax_best.set_xlim(0, 100)
        for ax in (ax_base, ax_best):
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.grid(True, linewidth=0.4, alpha=0.4)
            ax.tick_params(labelsize=7)
            ax.set_ylabel("Proportion", fontsize=7)
        ax_base.axvline(100, color="grey", linewidth=0.7, linestyle=":")
        ax_best.legend(fontsize=6, ncol=2, loc="upper left", frameon=True)
        if r == rows - 1:
            ax_base.set_xlabel("Relative performance to cuTENSOR" +
                               (" (GETT forced)" if args.baseline == "gett" else " (own choice)") + " [%]", fontsize=8)
            ax_best.set_xlabel("Relative performance to our best configuration [%]", fontsize=8)
    if args.title:
        fig.suptitle(args.title, fontsize=9)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{args.out}.{ext}", dpi=150)
    print(f"{args.out}.pdf/png: {len(tcs)} TCs, {len(measured):,} measured configurations")
    for name in tcs:
        g = measured[measured.name == name]
        f100 = (100 * base[name] / g.time.values <= 100).mean()
        print(f"  TC{number[name]}: n={len(g)}, share not faster than cuTENSOR ({args.baseline}): {f100:.2f}")


if __name__ == "__main__":
    main()
