"""
2026-12-03: read-only analysis (user request "ja mach das") WHY LKH-3 as RHO step is worse than the ILP step on NYC and SF.
Uses only existing outputs, no solver code is touched, nothing is re-run.

Runs (n=1 each, local, batch_interval=900/step_size=450):
  SF  seed 42  (150 veh, mc2): ILP, LKH warm start (ws), LKH ws + drop_uninsertable (wsdu)   -> outputs/rho_lkh_sf/*
  NYC val 2016-01-13 (50 veh, mc3): ILP, ws, wsdu                                              -> outputs/outputs/rho_lkh_nyc/ilp_*, outputs/rho_lkh_nyc/*

What is computed (all numbers printed and written to the csv/md):
  A  event-level cause split from lkh_step_stats.json: "offers" = new-request offers handed to LKH over all steps
     (a request that is rejected is offered again in the next step, so an offer is NOT a distinct request);
     appended = offers the greedy insertion of the warm start could not place; dropped = offers removed after a violating LKH call
     (R1 rule, or the appended ones with drop_uninsertable); LKH calls and seconds per call.
  B  per step: requests alive after the step that are in no plan ("unserved" in the Status record of assignment_data.jsonl), ILP vs LKH.
  C  per request: final outcome ILP vs LKH (served = booking id in stats.pickup_times of final/results.json); for requests the ILP serves and LKH does not:
     was the request unserved already in the first step it appeared in (-> lost at insertion/drop) or only later (-> expired while waiting).
  D  per step wall-clock from the "=== Iteration" lines of main.log.
NOT available: which request was lost by insertion vs by the R1 drop in which step (not logged per step; only the run totals in A).

Run: ./venv/bin/python3 scripts/analysis/analyze_lkh_vs_ilp_sf_nyc.py
Output: figures_export/LKH RHO/lkh_vs_ilp_sf_nyc_cause_analysis.{png,pdf,csv,md}
"""
import glob
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("figures_export/LKH RHO")
RUNS = {  # (dataset, variant) -> run dir (parent of run_offline_*)
    ("SF seed 42", "ILP"): "outputs/rho_lkh_sf/ilp_local_seed42_bi900_ss450",
    ("SF seed 42", "LKH ws"): "outputs/rho_lkh_sf/lkh_ws_seed42_bi900_ss450",
    ("SF seed 42", "LKH ws+du"): "outputs/rho_lkh_sf/lkh_wsdu_seed42_bi900_ss450",
    ("NYC val 2016-01-13", "ILP"): "outputs/outputs/rho_lkh_nyc/ilp_val0113_mc3_bi900_ss450",
    ("NYC val 2016-01-13", "LKH ws"): "outputs/rho_lkh_nyc/lkh_ws_val0113_bi900_ss450",
    ("NYC val 2016-01-13", "LKH ws+du"): "outputs/rho_lkh_nyc/lkh_wsdu_val0113_bi900_ss450",
}
COL = {"ILP": "#2a78d6", "LKH ws": "#eb6834", "LKH ws+du": "#8a5fc7"}
INK, MUTED = "#0b0b0b", "#52514e"


def run_files(d):
    sub = glob.glob(f"{d}/run_offline_*/*/")
    assert len(sub) == 1, (d, sub)
    return Path(sub[0])


def load(d):
    p = run_files(d)
    rows = [json.loads(l) for l in open(p / "assignment_data.jsonl")]
    status = [(r["extra"]["timestamp"], r["extra"]["status"]) for r in rows if r["message"] == "Status"]
    # 2026-12-03: served = keys of stats.pickup_times in final/results.json (matches the known totals 882/642/826 and 1000/829/973);
    # the TripMetrics records of assignment_data.jsonl do NOT (ILP SF gave 941 instead of 882), so they are not used.
    res = json.load(open(p / "final" / "results.json"))["stats"]
    served = {int(b) for b in res["pickup_times"]}
    assert len(served) == res["serviced"], (p, len(served), res["serviced"])
    it = []  # (iteration, time, wall timestamp) from main.log
    for line in open(p / "main.log"):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) \[INFO\] === Iteration (\d+) offline RTV Solver at time (\d+)", line)
        if m:
            it.append((int(m.group(2)), int(m.group(3)), datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")))
    end = None
    for line in open(p / "main.log"):
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) ", line)
        if m:
            end = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
    stats_f = p / "lkh_step_stats.json"
    stats = json.load(open(stats_f)) if stats_f.exists() else None
    return dict(path=p, status=status, served=served, iters=it, end=end, stats=stats)


D = {k: load(v) for k, v in RUNS.items()}

# ---------------------------------------------------------------- A: cause split and sanity check of the served counts
rows = []
for (ds, var), r in D.items():
    s = r["stats"]
    first_status = r["status"]
    all_ids = set()
    for _, st in first_status:
        all_ids |= {int(i) for i in st["assigned_requests"]} | {int(i) for i in st["unserved_requests"]}
    row = dict(dataset=ds, variant=var, requests=len(all_ids), served=len(r["served"]), rate_pct=100 * len(r["served"]) / len(all_ids))
    if s:
        offers = s["ws_new_inserted"] + s["ws_new_appended"]
        row.update(offers=offers, appended=s["ws_new_appended"], appended_pct=100 * s["ws_new_appended"] / offers,
                   dropped_total=s["dropped_requests"], dropped_uninsertable=s.get("dropped_uninsertable", 0),
                   dropped_R1=s["dropped_requests"] - s.get("dropped_uninsertable", 0), dropped_pct=100 * s["dropped_requests"] / offers,
                   lkh_calls=s["lkh_calls"], lkh_s=s["lkh_time_s"], s_per_call=s["lkh_time_s"] / s["lkh_calls"],
                   steps=s["steps"], fallback_steps=s["steps_fallback_ilp"], wall_s=s["wall_clock_total_s"])
    rows.append(row)
A = pd.DataFrame(rows)

# ---------------------------------------------------------------- B: unserved per step
step_tab = {}
for k, r in D.items():
    step_tab[k] = pd.DataFrame([dict(t=t, alive=len(st["assigned_requests"]) + len(st["unserved_requests"]), unserved=len(st["unserved_requests"]))
                                for t, st in r["status"] if len(st["assigned_requests"]) + len(st["unserved_requests"]) > 0]).set_index("t")

# ---------------------------------------------------------------- C: per request outcome ILP vs LKH
outcome_rows = []
for ds in ("SF seed 42", "NYC val 2016-01-13"):
    ilp = D[(ds, "ILP")]
    for var in ("LKH ws", "LKH ws+du"):
        lk = D[(ds, var)]
        first_seen, first_unserved = {}, {}
        for t, st in lk["status"]:
            for i in st["assigned_requests"]:
                first_seen.setdefault(int(i), t)
            for i in st["unserved_requests"]:
                first_seen.setdefault(int(i), t)
                first_unserved.setdefault(int(i), t)
        ids = set(first_seen)
        both = len(ilp["served"] & lk["served"])
        ilp_only = ilp["served"] - lk["served"]
        lk_only = lk["served"] - ilp["served"]
        neither = len(ids - ilp["served"] - lk["served"])
        # lost at its first step = in the unserved list of the very first Status record it appears in
        lost_first = sum(1 for i in ilp_only if first_unserved.get(i) == first_seen.get(i))
        outcome_rows.append(dict(dataset=ds, variant=var, both_served=both, ilp_only=len(ilp_only), lkh_only=len(lk_only), neither=neither,
                                 ilp_only_unserved_in_first_step=lost_first, ilp_only_lost_later=len(ilp_only) - lost_first))
C = pd.DataFrame(outcome_rows)

# ---------------------------------------------------------------- D: wall-clock per step
step_time = {}
for k, r in D.items():
    its = r["iters"]
    ts = [(its[j][1], (its[j + 1][2] if j + 1 < len(its) else r["end"]) - its[j][2]) for j in range(len(its))]
    step_time[k] = pd.Series({t: d.total_seconds() for t, d in ts})

# ---------------------------------------------------------------- tables
def md_table(df):  # 2026-12-03: pandas.to_markdown needs the missing package tabulate
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


A.round(2).to_csv(OUT / "lkh_vs_ilp_sf_nyc_cause_analysis.csv", index=False)
md = ["## A: run totals and event-level cause split (offer = request handed to LKH in one step; rejected requests are offered again)",
      md_table(A.round(1)), "",
      "## C: per-request outcome ILP vs LKH (final served = booking id in stats.pickup_times of final/results.json)", md_table(C), "",
      "Sources: lkh_step_stats.json, assignment_data.jsonl, main.log in the run directories listed in the script header (scripts/analysis/analyze_lkh_vs_ilp_sf_nyc.py)."]
(OUT / "lkh_vs_ilp_sf_nyc_cause_analysis.md").write_text("\n".join(md))
print("\n".join(md))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(2, 3, figsize=(17, 9.4))
for row_i, ds in enumerate(("SF seed 42", "NYC val 2016-01-13")):
    ax = axes[row_i, 0]  # causes per run (LKH only), share of offers
    sub = A[(A.dataset == ds) & (A.variant != "ILP")].set_index("variant")
    labels = list(sub.index)
    kept = sub.offers - sub.dropped_total
    ax.bar(labels, 100 * kept / sub.offers, color="#c9d3df", label="kept in the plan")
    ax.bar(labels, 100 * sub.dropped_R1 / sub.offers, bottom=100 * kept / sub.offers, color="#eb6834", label="dropped by R1 (violating tour)")
    ax.bar(labels, 100 * sub.dropped_uninsertable / sub.offers, bottom=100 * (kept + sub.dropped_R1) / sub.offers, color="#8a5fc7", label="dropped: uninsertable (greedy insertion)")
    for x, (v, r_) in enumerate(sub.iterrows()):
        ax.text(x, 101, f"{r_.dropped_pct:.0f} % dropped\n{r_.appended_pct:.0f} % appended", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(0, 118)
    ax.set_ylabel("% of new-request offers over all steps", fontsize=9, color=MUTED)
    ax.set_title(f"{ds}: what happens to the offers", fontsize=10, color=INK)
    ax.legend(fontsize=7.5, loc="lower left", frameon=True, facecolor="white", framealpha=0.95, edgecolor="none")  # 2026-12-03: legend was drawn over the bars

    ax = axes[row_i, 1]  # unserved per step
    for var in ("ILP", "LKH ws", "LKH ws+du"):
        t = step_tab[(ds, var)]
        ax.plot(t.index, t.unserved, marker="o", ms=3, color=COL[var], label=var)
    ax.set_xlabel("simulation time in s", fontsize=9, color=MUTED)
    ax.set_ylabel("alive requests in no plan after the step", fontsize=9, color=MUTED)
    ax.set_title(f"{ds}: unserved per step", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[row_i, 2]  # wall-clock per step
    for var in ("ILP", "LKH ws", "LKH ws+du"):
        s = step_time[(ds, var)]
        ax.plot(s.index, s.values, marker="o", ms=3, color=COL[var], label=f"{var} (sum {s.sum():.0f} s)")
    ax.set_xlabel("simulation time in s", fontsize=9, color=MUTED)
    ax.set_ylabel("wall-clock of the step in s", fontsize=9, color=MUTED)
    ax.set_title(f"{ds}: runtime per step", fontsize=10, color=INK)
    ax.legend(fontsize=8, frameon=False)
for ax in axes.flat:
    ax.grid(True, axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
fig.suptitle("Why LKH-3 as RHO step loses against the ILP step (batch_interval=900/step_size=450, one local run per cell)", fontsize=12, color=INK)
fig.text(0.5, 0.008, "Offer = new request handed to LKH in one step (rejected requests come back next step, so offers are not distinct requests). Dropped = removed after a violating LKH call.\n"
         "ws = warm start from the current plan + greedy insertion of new requests; ws+du = additionally drop only the uninsertable ones. SF: 150 vehicles, mc2; NYC: 50 vehicles, mc3.\n"
         "Source: lkh_step_stats.json, assignment_data.jsonl, main.log of outputs/rho_lkh_sf/*, outputs/rho_lkh_nyc/*, outputs/outputs/rho_lkh_nyc/ilp_*; script scripts/analysis/analyze_lkh_vs_ilp_sf_nyc.py",
         ha="center", fontsize=7, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.06, 1, 0.96))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"lkh_vs_ilp_sf_nyc_cause_analysis.{ext}", dpi=170)
print("written")
