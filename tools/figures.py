"""Render the three public figures from measured development tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from replay import SRC, table

BLUE, ORANGE, GRAY = "#155477", "#a64b22", "#586269"


def save(fig, folder, name):
    for fmt in ["png", "svg"]:
        metadata = {"Date": None} if fmt == "svg" else {}
        fig.savefig(folder / f"{name}.{fmt}", dpi=220, bbox_inches="tight", facecolor="white",
                    metadata=metadata)
    plt.close(fig)


def coverage(folder):
    rows = table(SRC / "phase8a-results/metrics.csv")
    arms = ["vendor", "union_native", "union_D", "union_prior", "union_full"]
    labels = ["Exact vendor", "Native order · 5", "Ranker D · 5", "Tuple prior · 5", "Full union"]
    fig, ax = plt.subplots(figsize=(8, 4.3), layout="constrained")
    for session, offset, color in [("A", -.18, BLUE), ("B", .18, ORANGE)]:
        counts = [int(next(r["within5_n"] for r in rows if r["arm"] == arm and
                           r["session"] == session and r["k"] in ("", "5"))) for arm in arms]
        bars = ax.barh([i + offset for i in range(5)], counts, height=.32, label=f"Session {session}", color=color)
        ax.bar_label(bars, padding=3, fontsize=9)
    ax.set(yticks=range(5), yticklabels=labels, xlim=(0, 12.6), xticks=range(0, 13, 2),
           xlabel="Development shapes within 5% of the strict minimum (out of 12)")
    ax.invert_yaxis()
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2)
    save(fig, folder, "development-coverage")


def intervals(folder):
    rows = [r for r in table(SRC / "phase8a-results/paired-bootstrap.csv")
            if r["metric"] == "kernel_speedup" and r["k"] == "5"]
    labels = {"native_only": "Native proposals", "union_native": "Native + peer, native order",
              "union_prior": "Native + peer, prior", "union_full": "Full union"}
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.axvline(1, color=GRAY, linestyle="--", linewidth=1)
    for i, r in enumerate(rows):
        lo, hi, mid = [float(r[k]) for k in ("low", "high", "estimate")]
        ax.errorbar(mid, i, xerr=[[mid-lo], [hi-mid]], color=BLUE, capsize=4, fmt="o")
    ax.set(yticks=range(len(rows)), yticklabels=[labels[r["comparator"]] for r in rows],
           xlabel="Comparator / ranker D kernel latency (×); 95% paired bootstrap interval")
    ax.invert_yaxis()
    save(fig, folder, "paired-uncertainty")


def power(folder):
    rows = [r for r in table(SRC / "llt-results/rankings.csv") if r["rank"] == "1"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.4), sharex=True, layout="constrained")
    for ax, (label, prefix) in zip(axes, [("Decode · M=32", "decode32"), ("Intermediate · M=128", "mid128"),
                                          ("Square · 1536³", "square")]):
        for dtype, color, marker in [("fp16", BLUE, "o"), ("bf16", ORANGE, "s")]:
            name = "decode32" if prefix == "decode32" and dtype == "fp16" else f"{prefix}_{dtype}"
            points = sorted((int(r["limit_w"]), float(r["holdout_us"])) for r in rows if r["case"] == name)
            if len(points) != 5:
                raise ValueError(name)
            x, y = zip(*points)
            ax.plot(x, y, color=color, marker=marker, label=dtype.upper())
        ax.set(title=label, xlabel="Reported ceiling (W)", xticks=[55, 85, 105])
        ax.yaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("Held-out latency (µs)")
    axes[-1].legend()
    save(fig, folder, "power-and-latency")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.spines.right":False,
                         "axes.spines.top":False, "axes.axisbelow":True, "axes.grid":True,
                         "grid.alpha":.16, "legend.frameon":False, "svg.fonttype":"none",
                         "svg.hashsalt":"blackwell-gemm-research"})
    for plot in [coverage, intervals, power]:
        plot(args.output)


if __name__ == "__main__":
    main()
