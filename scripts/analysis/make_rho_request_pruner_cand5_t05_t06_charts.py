"""
2026-11-24: service-rate and runtime charts + table for the RHO test of the window-specific Request Pruner with 13 (reqbase) / 13+4 (reqplus) / 13+5 (reqplus5) features at FIXED thresholds 0.5 and 0.6,
all four windows. RHO offline, Li&Lim C=2 on board (unit-demand copy), max_cardinality 2, 14 test instances, 2 reps, min_retention_fraction 0.3, active/urgent requests force-kept, local run,
variants run one after another per window, own baseline (no pruner) per window AND per threshold run (the baseline itself varies a little between the two runs).
Service rate = served requests / requests (mean of the 2 reps, dots = single reps). Runtime = wall-clock (time.monotonic) summed over the 14 instances, mean of the 2 reps.
NOT used: the solver-internal "trip cost generation time" column rtv_s (time.time(), corrupted by a clock jump in the t=0.6 run of window 100/25).
Pruners = sweep winners per window (sweep_request_pruner_cand.py, 432 configs x 5 seeds, winner by mean val ROC-AUC); hyperparameters are read from the sweep summaries and printed in the figure and the table.
Sources: outputs/rho_request_pruner_cand_C2_c2_bi{100_ss25,120_ss30,200_ss50,40_ss10}_t05_cand5.csv and ..._t06_cand5.csv; outputs/request_pruner_mlp_bi*_c2cand_{base,plus,plus5}/sweep_summary_5seed.csv
Run: ./venv/bin/python3 scripts/analysis/make_rho_request_pruner_cand5_t05_t06_charts.py
Output (figures_export/Request Pruner RHO/): rho_request_pruner_cand5_t05_t06_{service_rate,runtime}.{png,pdf}, rho_request_pruner_cand5_t05_t06_table.{csv,tex}
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("figures_export/Request Pruner RHO")
OUT.mkdir(parents=True, exist_ok=True)
WIN = [(100, 25), (120, 30), (200, 50), (40, 10)]
THR = ["0.5", "0.6"]
VAR = ["base", "reqbase", "reqplus", "reqplus5"]
LAB = {"base": "Baseline (no pruner)", "reqbase": "13 request features", "reqplus": "13 + 4 vehicle features", "reqplus5": "13 + 5 vehicle features"}
SWEEP = {"reqbase": "base", "reqplus": "plus", "reqplus5": "plus5"}
COL = {"base": "#8C8C8C", "reqbase": "#1E2761", "reqplus": "#E8A33D", "reqplus5": "#2A9D8F"}


def hp(bi, ss, variant):
    d = pd.read_csv(f"outputs/request_pruner_mlp_bi{bi}_ss{ss}_c2cand_{SWEEP[variant]}/sweep_summary_5seed.csv").sort_values("val_roc_auc_mean", ascending=False).iloc[0]
    return f"h{int(d.hidden_dim)}/L{int(d.num_hidden_layers)}/d{d.dropout:g}/pw{d.pos_weight:g}/lr{d.learning_rate:g}"


rows = []
for bi, ss in WIN:
    for t in THR:
        src = f"outputs/rho_request_pruner_cand_C2_c2_bi{bi}_ss{ss}_t{t.replace('.', '')}_cand5.csv"
        d = pd.read_csv(src)
        assert (d.status == "ok").all() and len(d) == 112, src
        d["v"] = d.variant.str.split("@").str[0]
        n_req = int(d[(d.v == "base") & (d.rep == 0)].requests.sum())
        base_wall = d[d.v == "base"].groupby("rep").wall_s.sum().mean()
        base_rate = 100 * d[d.v == "base"].groupby("rep").served.sum().mean() / n_req
        for v in VAR:
            s = d[d.v == v]
            per = s.groupby("rep").served.sum()
            wall = s.groupby("rep").wall_s.sum()
            kept = 100 * (1 - s.req_kept.sum() / s.req_total.sum()) if s.req_total.sum() > 0 else float("nan")
            rows.append(dict(window=f"{bi}/{ss}", thr=t, variant=v, n_requests=n_req, served=per.mean(), rate=100 * per.mean() / n_req, rate_rep0=100 * per.iloc[0] / n_req, rate_rep1=100 * per.iloc[1] / n_req,
                             d_rate_pp=100 * per.mean() / n_req - base_rate, wall_s=wall.mean(), wall_rep0=wall.iloc[0], wall_rep1=wall.iloc[1], d_wall_pct=100 * (wall.mean() / base_wall - 1),
                             pruned_pct=kept, src=src, hyperparams=("--" if v == "base" else hp(bi, ss, v))))
T = pd.DataFrame(rows)
T.round(3).to_csv(OUT / "rho_request_pruner_cand5_t05_t06_table.csv", index=False)

hp_lines = []
for v in ("reqbase", "reqplus", "reqplus5"):
    hp_lines.append(f"{LAB[v]}: " + "; ".join(f"{bi}/{ss}: {T[(T.window == f'{bi}/{ss}') & (T.variant == v)].hyperparams.iloc[0]}" for bi, ss in WIN))
FOOT = ("Config: RHO --mode offline, max_cardinality 2, C=2 on board (unit-demand copy), 14 Li&Lim test instances, 2 reps, local, variants one after another, own baseline per window and per threshold run, "
        "min_retention_fraction 0.3, active/urgent requests force-kept.\n"
        "Pruners: window-specific MLP (sweep winner by val ROC-AUC, 432 configs x 5 seeds), fixed threshold 0.5 / 0.6. Hyperparameters (hidden/layers/dropout/pos_weight/lr), window = batch_interval/step_size:\n"
        + "\n".join(hp_lines) + "\nSources: outputs/rho_request_pruner_cand_C2_c2_bi*_t05_cand5.csv, ..._t06_cand5.csv; outputs/request_pruner_mlp_bi*_c2cand_{base,plus,plus5}/sweep_summary_5seed.csv")


def chart(kind):
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.2), sharey=True)
    w = 0.2
    x = np.arange(len(WIN))
    for ax, t in zip(axes, THR):
        for k, v in enumerate(VAR):
            t_v = T[(T.thr == t) & (T.variant == v)].set_index("window").loc[[f"{a}/{b}" for a, b in WIN]]
            xs = x + (k - 1.5) * w
            if kind == "service":
                ax.bar(xs, t_v.rate, w, color=COL[v], label=LAB[v])
                ax.scatter(np.r_[xs, xs], np.r_[t_v.rate_rep0, t_v.rate_rep1], color="white", edgecolor="black", s=12, zorder=3)
                for xi, (_, r) in zip(xs, t_v.iterrows()):
                    ax.text(xi, max(r.rate_rep0, r.rate_rep1) + 0.12, f"{r.rate:.1f}" + ("" if v == "base" else f"\n{r.d_rate_pp:+.2f}"), ha="center", va="bottom", fontsize=7)
            else:
                ax.bar(xs, t_v.wall_s, w, color=COL[v], label=LAB[v])
                ax.scatter(np.r_[xs, xs], np.r_[t_v.wall_rep0, t_v.wall_rep1], color="white", edgecolor="black", s=12, zorder=3)
                for xi, (_, r) in zip(xs, t_v.iterrows()):
                    ax.text(xi, max(r.wall_rep0, r.wall_rep1) + 2, f"{r.wall_s:.0f}" + ("" if v == "base" else f"\n{r.d_wall_pct:+.0f} %"), ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([f"batch_interval={a}/\nstep_size={b}" for a, b in WIN], fontsize=8.5)
        ax.grid(True, axis="y", linestyle=":", alpha=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"threshold {t}", fontsize=10.5)
    if kind == "service":
        axes[0].set_ylim(64, 79)
        axes[0].set_ylabel("Service rate in % (mean of 2 reps, dots = single reps;\nsecond number = difference to the own baseline in percentage points)", fontsize=8.5)
        axes[0].legend(fontsize=8, loc="upper left", ncol=2)
        title = "Service rate (y-axis starts at 64 %)"
    else:
        axes[0].set_ylim(0, 1.18 * max(T.wall_rep0.max(), T.wall_rep1.max()))  # 2026-11-24: was fixed 175 and clipped the baseline reps of 40/10 at t=0.6
        axes[0].set_ylabel("Wall-clock in s, summed over 14 instances (mean of 2 reps, dots = single reps;\nsecond number = difference to the own baseline)", fontsize=8.5)
        axes[0].legend(fontsize=8, loc="upper right", ncol=2)
        title = "Runtime"
    fig.suptitle(f"RHO with the Request Pruner, 13 / 13+4 / 13+5 features, fixed thresholds 0.5 and 0.6, four windows, C=2, max_cardinality=2: {title}", fontsize=11)
    fig.text(0.5, 0.01, FOOT, ha="center", fontsize=6.3, color="#555555")
    fig.tight_layout(rect=(0, 0.17, 1, 0.97))
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"rho_request_pruner_cand5_t05_t06_{'service_rate' if kind == 'service' else 'runtime'}.{ext}", dpi=200)
    plt.close(fig)


chart("service")
chart("runtime")

lines = []
for bi, ss in WIN:
    for t in THR:
        for v in VAR:
            r = T[(T.window == f"{bi}/{ss}") & (T.thr == t) & (T.variant == v)].iloc[0]
            lines.append(f"{bi}/{ss} & {t} & {LAB[v]} & {r.rate:.2f} & " + ("--" if v == "base" else f"{r.d_rate_pp:+.2f}") + f" & {r.wall_s:.1f} & " + ("--" if v == "base" else f"{r.d_wall_pct:+.1f}") + " & "
                         + ("--" if v == "base" else f"{r.pruned_pct:.1f}") + " \\\\")
        lines.append("\\midrule")
tex = ("\\begin{table}[h]\n\\centering\n\\scriptsize\n"
       "\\caption{RHO with the window-specific Request Pruner (13 / 13+4 / 13+5 features) at fixed thresholds 0.5 and 0.6 ($C{=}2$, cardinality 2, 14 instances, 2 repetitions, \\texttt{min\\_retention\\_fraction} 0.3). "
       "Window = \\texttt{batch\\_interval}/\\texttt{step\\_size}. Rate = served requests (\\%), runtime = wall-clock summed over the instances (s), differences to the own baseline of the same run.}\n"
       "\\begin{tabular}{llccccc c}\n\\toprule\nWindow & Thr. & Variant & Service rate (\\%) & Diff.\\ (pp) & Runtime (s) & Diff.\\ (\\%) & Pruned (\\%) \\\\\n\\midrule\n"
       + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n").replace("llccccc c", "lllccccc")
(OUT / "rho_request_pruner_cand5_t05_t06_table.tex").write_text(tex)
print(T[["window", "thr", "variant", "rate", "d_rate_pp", "wall_s", "d_wall_pct", "pruned_pct"]].round(2).to_string(index=False))
