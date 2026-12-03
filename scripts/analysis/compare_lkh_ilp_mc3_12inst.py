"""
2026-12-03: does the LKH-3 service-rate advantage on Li&Lim survive when the ILP step may build trips of up to 3 requests?
(user request "ja mach das" after the remark that the 12-instance comparison used ILP max_cardinality 2.)
Compares, per instance x window (12 Li&Lim instances x 5 windows), RHO with
  ILP mc2   outputs/rho_ilp/12inst/<inst>_bi<BI>_ss<SS>_mc2      (2026-11-24/25, local)
  ILP mc3   outputs/rho_ilp/12inst/<inst>_bi<BI>_ss<SS>_mc3      (2026-12-02: lc108 lc109 lc207 lc208 lr111 lr112 local; lr210 lr211 lrc107 lrc108 lrc207 lrc208 cluster job 5769979,
                                                                  copied here by the user - a cell without final/results.json is "missing" = stopped / TIMEOUT 2 h, NOT 0 %)
  LKH-3     outputs/rho_lkh/12inst/<inst>_bi<BI>_ss<SS>_mt10000_special (R1 rejection + ILP fallback mc2, no warm start, 2026-11-24/25, local)
Served = stats.serviced of final/results.json. Runtime = stats.total_time (local runs: this Mac; mc3 cluster runs: LRZ serial_std node, 16 CPUs, so runtimes of the
two machines are NOT comparable and are only shown per cell, never pooled across machines).
A window is pooled (sum served / sum requests) only over instances where ALL THREE runs exist; the instance count is printed in the chart.
Run: ./venv/bin/python3 scripts/analysis/compare_lkh_ilp_mc3_12inst.py
Output: figures_export/LKH RHO/12inst_ilp_mc3_vs_lkh.{png,pdf,csv,md}
"""
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(".")
OUT = ROOT / "figures_export/LKH RHO"
INST = "lc108 lc109 lc207 lc208 lr111 lr112 lr210 lr211 lrc107 lrc108 lrc207 lrc208".split()
WIN = [(40, 10), (100, 25), (120, 30), (200, 50), (400, 100)]
LOCAL_MC3 = set("lc108 lc109 lc207 lc208 lr111 lr112".split())  # run on this Mac; the rest on the cluster
COL = {"ILP mc2": "#2a78d6", "ILP mc3": "#1b3f7a", "LKH-3": "#eb6834"}
INK, MUTED = "#0b0b0b", "#52514e"


def load(d):
    fs = sorted(glob.glob(f"{d}/run_*/*/final/results.json"))
    if not fs:
        return None
    s = json.load(open(fs[-1]))["stats"]
    rt = s["total_time"]
    # 2026-12-03: the LKH run lr210 batch_interval=200/step_size=50 overlapped the Mac sleep 2026-11-25 03:08-12:43 (raw 34632 s); same correction as scripts/rho_lkh/collect_12inst.py (minus 34526 s)
    if "lr210_bi200_ss50_mt10000_special" in d:
        rt -= 34526
    return dict(served=s["serviced"], total=s["total_requests"], runtime=rt, vmt=s["vmt"], src=fs[-1])


rows = []
for i in INST:
    for bi, ss in WIN:
        r = dict(instance=i, batch_interval=bi, step_size=ss)
        for key, d in (("ILP mc2", f"outputs/rho_ilp/12inst/{i}_bi{bi}_ss{ss}_mc2"), ("ILP mc3", f"outputs/rho_ilp/12inst/{i}_bi{bi}_ss{ss}_mc3"),
                       ("LKH-3", f"outputs/rho_lkh/12inst/{i}_bi{bi}_ss{ss}_mt10000_special")):
            x = load(d)
            r[f"{key}_served"] = None if x is None else x["served"]
            r[f"{key}_runtime_s"] = None if x is None else round(x["runtime"], 1)
            if x is not None:
                r["requests"] = x["total"]
        r["mc3_machine"] = "local" if i in LOCAL_MC3 else "cluster"
        rows.append(r)
T = pd.DataFrame(rows)
T.to_csv(OUT / "12inst_ilp_mc3_vs_lkh.csv", index=False)

KEYS = list(COL)
have = T.dropna(subset=[f"{k}_served" for k in KEYS])
missing_mc3 = T[T["ILP mc3_served"].isna()]
print(f"cells with all three runs: {len(have)} of {len(T)}; instances with mc3: {sorted(T.dropna(subset=['ILP mc3_served']).instance.unique())}")
print("cells without mc3 result:", len(missing_mc3), "(" + ", ".join(sorted(set(missing_mc3.instance))) + ")")

pooled = []
for bi, ss in WIN:
    g = have[(have.batch_interval == bi) & (have.step_size == ss)]
    if len(g):
        pooled.append(dict(window=f"{bi}/{ss}", instances=len(g), requests=int(g.requests.sum()),
                           **{k: 100 * g[f"{k}_served"].sum() / g.requests.sum() for k in KEYS},
                           better_than_mc3=int((g["LKH-3_served"] > g["ILP mc3_served"]).sum()), worse_than_mc3=int((g["LKH-3_served"] < g["ILP mc3_served"]).sum())))
P = pd.DataFrame(pooled)
print(P.round(1).to_string(index=False))


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join("" if pd.isna(v) else (f"{v:.1f}" if isinstance(v, float) else str(v)) for v in r) + " |" for r in df.itertuples(index=False)])


cell_cols = ["instance", "batch_interval", "step_size", "requests", "ILP mc2_served", "ILP mc3_served", "LKH-3_served", "ILP mc2_runtime_s", "ILP mc3_runtime_s", "LKH-3_runtime_s", "mc3_machine"]
(OUT / "12inst_ilp_mc3_vs_lkh.md").write_text(
    "## Pooled service rate in % over the instances where all three runs exist (served / requests)\n" + md(P.round(1)) + "\n\n"
    "## Per cell (empty = run missing: stopped / TIMEOUT 2 h / not yet copied, NOT 0 %)\n" + md(T[cell_cols]) + "\n\n"
    "Sources: outputs/rho_ilp/12inst/*_mc2, *_mc3, outputs/rho_lkh/12inst/*_mt10000_special (final/results.json, stats.serviced / total_time); script scripts/analysis/compare_lkh_ilp_mc3_12inst.py\n")

if len(P):
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    x, w = np.arange(len(P)), 0.26
    for k_i, k in enumerate(KEYS):
        xs = x + (k_i - 1) * (w + 0.015)
        ax.bar(xs, P[k], w, color=COL[k], label=k)
        for xi, v in zip(xs, P[k]):
            ax.text(xi, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"batch_interval={w_.split('/')[0]}\nstep_size={w_.split('/')[1]}\n({n} instances)" for w_, n in zip(P.window, P.instances)], fontsize=8.5, color=MUTED)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Served requests in % (pooled over the instances shown)", fontsize=9, color=MUTED)
    ax.grid(True, axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    insts = sorted(set(have.instance))
    ax.set_title("Li&Lim RHO: ILP with max_cardinality 2 / 3 vs LKH-3 as step optimizer (one local or cluster run per cell)", fontsize=11, color=INK)
    foot = (f"Instances in the chart ({len(insts)} of 12, only those with all three runs): {', '.join(insts)}. A window pools only instances where all three runs finished (2 h cap; a missing run is not 0 %).\n"
            "ILP: main.py --mode offline --max_cardinality 2 / 3. LKH-3: --lkh_runs 1 --lkh_time_limit 10 --lkh_max_trials 10000 --lkh_special, R1 rejection, ILP fallback mc2, no warm start. Original Li&Lim capacities and demands.\n"
            "mc3 runs of lc108 lc109 lc207 lc208 lr111 lr112 local (2026-12-02), lr210 lr211 lrc107 lrc108 lrc207 lrc208 on the LRZ cluster (job 5769979); mc2 and LKH runs local (2026-11-24/25).\n"
            "Source: outputs/rho_ilp/12inst/*_mc2|*_mc3, outputs/rho_lkh/12inst/*; script scripts/analysis/compare_lkh_ilp_mc3_12inst.py; table: figures_export/LKH RHO/12inst_ilp_mc3_vs_lkh.{csv,md}")
    fig.text(0.5, 0.01, foot, ha="center", fontsize=6.8, color=MUTED, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"12inst_ilp_mc3_vs_lkh.{ext}", dpi=190)
    print("written")
