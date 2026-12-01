"""
2026-11-27: chart (user request) for the RHO comparison ILP step optimizer vs LKH-3 step optimizer on 12 Li&Lim instances x 5 windows.
Source: "figures_export/LKH RHO/12inst_lkh_vs_ilp_mc2.csv" (scripts/rho_lkh/collect_12inst.py; runs: outputs/rho_lkh/run_12instances.sh). One run per cell.
Service rate = sum served / sum requests over the instances of a window (dots = single instances). Runtime = runtime_s column summed over the instances.
A window uses only instances for which BOTH solvers finished (batch_interval=40/step_size=10: lrc207 excluded, LKH exceeded 7200 s).
Run: ./venv/bin/python3 scripts/analysis/make_lkh_vs_ilp_12inst_charts.py
Output: "figures_export/LKH RHO/12inst_lkh_vs_ilp_mc2_overview.{png,pdf}"
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 2026-11-30: display labels "ILP" -> "RHO" (user request); the "ILP" key stays because it is the CSV column prefix.
OUT = Path("figures_export/LKH RHO")
WIN = [(40, 10), (100, 25), (120, 30), (200, 50), (400, 100)]
SOLVERS = [("ILP", "RHO (max_cardinality 2)", "#2a78d6"), ("LKH", "LKH-3", "#eb6834")]  # categorical slots 1 and 2 of the reference palette
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"

d = pd.read_csv(OUT / "12inst_lkh_vs_ilp_mc2.csv")
d["LKH_runtime_s"] = pd.to_numeric(d.LKH_runtime_s, errors="coerce")  # ">7200" (timeout) -> NaN
d = d.dropna(subset=["LKH_served", "LKH_runtime_s"])
groups = [d[(d.batch_interval == bi) & (d.step_size == ss)] for bi, ss in WIN]
labels = [f"batch_interval={bi}\nstep_size={ss}\n({len(g)} instances)" for (bi, ss), g in zip(WIN, groups)]

fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(15.5, 6.6), facecolor=SURFACE)
x, w = np.arange(len(WIN)), 0.38
for k, (key, name, color) in enumerate(SOLVERS):
    xs = x + (k - 0.5) * (w + 0.02)
    rate = [100 * g[f"{key}_served"].sum() / g.requests.sum() for g in groups]
    runtime = [g[f"{key}_runtime_s"].sum() for g in groups]
    ax_s.bar(xs, rate, w, color=color, alpha=0.85, label=name)
    for xi, g in zip(xs, groups):
        ax_s.scatter(np.full(len(g), xi), 100 * g[f"{key}_served"] / g.requests, s=10, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
    for xi, v in zip(xs, rate):
        ax_s.text(xi, 103, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
    ax_t.bar(xs, runtime, w, color=color, alpha=0.85, label=name)
    for xi, v in zip(xs, runtime):
        ax_t.text(xi, v + 50, f"{v:.0f}", ha="center", va="bottom", fontsize=9, color=INK)

ax_s.set_ylim(0, 118)
ax_s.set_yticks(range(0, 101, 20))
ax_s.set_ylabel("Served requests in % (bar and number = pooled, dots = single instances)", color=MUTED, fontsize=9)
ax_s.set_title("Service rate", color=INK, fontsize=11)
ax_t.set_ylabel("Runtime in s, summed over the instances", color=MUTED, fontsize=9)
ax_t.set_title("Runtime", color=INK, fontsize=11)
for ax in (ax_s, ax_t):
    ax.set_facecolor(SURFACE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5, color=MUTED)
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(True, axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
ax_t.legend(frameon=False, fontsize=9, loc="upper right")
ax_s.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)

fig.suptitle("12 Li&Lim instances: RHO vs LKH-3 as per-step optimizer in the rolling horizon (one run per instance and window)", color=INK, fontsize=12)
FOOT = ("Instances: lc108, lc109, lc207, lc208, lr111, lr112, lr210, lr211, lrc107, lrc108, lrc207, lrc208 (original Li&Lim capacities and demands), local runs, 2 h cap per run.\n"
        "RHO: main.py --mode offline --max_cardinality 2.  LKH-3: --lkh_runs 1 --lkh_time_limit 10 --lkh_max_trials 10000 --lkh_special, --max_cardinality 2 for the RHO fallback "
        "(11 earlier LKH runs used the default 3; none of them used the fallback).\n"
        "RHO only builds trips of up to 2 requests, LKH-3 plans whole routes, so the difference is not due to the solver alone.  batch_interval=40/step_size=10: lrc207 left out (LKH > 7200 s).  "
        "lr210 at 200/50: LKH runtime corrected for machine sleep.\nSource: figures_export/LKH RHO/12inst_lkh_vs_ilp_mc2.csv")
fig.text(0.5, 0.012, FOOT, ha="center", fontsize=7.2, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.1, 1, 0.95))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"12inst_lkh_vs_ilp_mc2_overview.{ext}", dpi=200, facecolor=SURFACE)
print("written")
