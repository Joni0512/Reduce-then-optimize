"""2026-12-01: ILP vs. LKH-3 (warm start) as RHO step solver on the NYC val day 2016-01-13, one run each (n=1).
Values from outputs/rho_lkh_nyc/lkh_ws_val0113_bi900_ss450.log (+ lkh_step_stats.json) and
outputs/rho_lkh_nyc/ilp_val0113_mc3_bi900_ss450.log. PNG + PDF in figures_export/LKH RHO/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parents[2] / "figures_export" / "LKH RHO" / "nyc_val0113_lkh_vs_ilp"
names, served, runtime = ["ILP", "LKH-3 (warm start)"], [1000, 829], [89, 2571]
total = 1047

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, vals, labels, title in (
        (axes[0], [100 * s / total for s in served], [f"{100 * s / total:.1f} %\n{s}/{total}" for s in served], "Served requests (%)"),
        (axes[1], runtime, [f"{r} s" for r in runtime], "Runtime (s)")):
    bars = ax.bar(names, vals, color=["#2a78d6", "#1baf7a"], width=0.55)
    ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
    ax.set_title(title, fontsize=10)
    ax.set_ylim(0, max(vals) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("NYC 2016-01-13, 50 vehicles, batch_interval=900, step_size=450, seed 1, one run each\n"
             "ILP: max_cardinality=3 | LKH-3: 10 s per call, MAX_TRIALS=10000, SPECIAL, time scale 10, ILP fallback (1 of 65 steps)", fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT.with_suffix(".png"), dpi=150)
fig.savefig(OUT.with_suffix(".pdf"))
