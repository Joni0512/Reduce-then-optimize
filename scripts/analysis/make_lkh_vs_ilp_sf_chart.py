"""2026-12-01: ILP vs. LKH-3 as RHO step solver on the SF LODES test instance seed 42 (150 vehicles, uniform road starts,
batch_interval=900, step_size=450, max_cardinality=2, rtv_timeout=1800, no depot return, keep_active=False, time-rule
filter off, seed 42), one run each (n=1). All values are read from the run folders (no hard-coded numbers):
  * outputs/rho_lkh_sf/ilp_local_seed42_bi900_ss450/       local ILP  (outputs/rho_lkh_sf/run_ilp_after.sh)
  * outputs/rho_lkh_sf/lkh_ws_seed42_bi900_ss450/          LKH-3 warm start                      (run_both.sh)
  * outputs/rho_lkh_sf/lkh_wsdu_seed42_bi900_ss450/        LKH-3 warm start + drop_uninsertable  (run_both.sh)
  * outputs/new_tests/sf_lodes_nodepot/bi900_ss450_mc2_v150_notimerule_noreturn_uniformroad_s42/  cluster ILP (table only)
Output: figures_export/LKH RHO/sf_seed42_lkh_vs_ilp.{png,pdf,csv,md}"""
import csv
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures_export" / "LKH RHO" / "sf_seed42_lkh_vs_ilp"
RUNS = [  # (label, run folder glob, where)
    ("ILP (local)", "outputs/rho_lkh_sf/ilp_local_seed42_bi900_ss450/*/*/", "local"),
    ("LKH-3 warm start", "outputs/rho_lkh_sf/lkh_ws_seed42_bi900_ss450/*/*/", "local"),
    ("LKH-3 warm start + drop_uninsertable", "outputs/rho_lkh_sf/lkh_wsdu_seed42_bi900_ss450/*/*/", "local"),
    ("ILP (cluster, 2026-11-14)",
     "outputs/new_tests/sf_lodes_nodepot/bi900_ss450_mc2_v150_notimerule_noreturn_uniformroad_s42/*/*/", "cluster"),
]


def load():
    rows = []
    for label, pattern, where in RUNS:
        (d,) = [Path(p) for p in glob.glob(str(ROOT / pattern))]
        s = json.loads((d / "final" / "results.json").read_text())["stats"]
        lkh = json.loads((d / "lkh_step_stats.json").read_text()) if (d / "lkh_step_stats.json").exists() else {}
        rows.append({
            "run": label, "where": where, "served": s["serviced"], "requests": s["total_requests"],
            "service_rate_pct": round(100 * s["serviced"] / s["total_requests"], 1),
            "solver_time_s": round(s["total_time"]), "avg_wait_s": round(s["average_wait_time"], 1),
            "avg_detour_s": round(s["average_detour"], 1), "vmt_over_pmt": round(s["vmt_over_pmt"], 3),
            "steps": lkh.get("steps", ""), "ilp_fallback_steps": lkh.get("steps_fallback_ilp", ""),
            "lkh_calls": lkh.get("lkh_calls", ""), "lkh_dropped_requests": lkh.get("dropped_requests", ""),
            "source": str((d / "final" / "results.json").relative_to(ROOT)),
        })
    return rows


def main():
    rows = load()
    with open(OUT.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if k != "source"]
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join(str(r[k]) for k in keys) + " |" for r in rows]
    md += ["", "Sources:"] + [f"- {r['run']}: `{r['source']}`" for r in rows]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n")

    local = [r for r in rows if r["where"] == "local"]  # runtime only comparable on the same machine
    names = ["ILP", "LKH-3\nwarm start", "LKH-3 warm start\n+ drop_uninsertable"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, vals, labels, title in (
            (axes[0], [r["service_rate_pct"] for r in local],
             [f"{r['service_rate_pct']:.1f} %\n{r['served']}/{r['requests']}" for r in local], "Served requests (%)"),
            (axes[1], [r["solver_time_s"] for r in local], [f"{r['solver_time_s']} s" for r in local], "Solver time (s)")):
        bars = ax.bar(names, vals, color=["#2a78d6", "#1baf7a", "#eb6834"], width=0.55)
        ax.bar_label(bars, labels=labels, padding=3, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SF LODES test seed 42, 1000 requests, 150 vehicles (uniform road starts), batch_interval=900, step_size=450, "
                 "seed 42, local, one run each\nILP: max_cardinality=2, rtv_timeout=1800 | LKH-3: 10 s per call, MAX_TRIALS=10000, "
                 "SPECIAL, time scale 10, ILP fallback", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=150)
    fig.savefig(OUT.with_suffix(".pdf"))
    print(OUT.with_suffix(".md").read_text())


if __name__ == "__main__":
    main()
