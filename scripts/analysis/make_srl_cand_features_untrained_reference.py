"""
2026-12-03: SRL request-vehicle ("cand") features - untrained-actor reference + trained cluster runs (user "ja mach das" -> "Tabelle + Folie").
Untrained: outputs/srl_untrained_actor/<nocand|cand>_s<seed>/result.json (rtv_solver/pipeline/eval_srl_untrained_actor.py, seeds 301-305, 9 val instances, batch_interval=200/step_size=100).
Trained (config D, 20 epochs, val every 5 epochs): values as in scripts/analysis/make_all_finished_runs_table.py (cluster serial jobs 5764116 / 5764117 / 5766549 / 5766550,
result.json / partial_val_curve.json pasted from the cluster 2026-12-01/02). Seeds 302 and 304 only (no run for 301/303/305 with 20 epochs on the cluster).
"best val" = maximum over the 4 validation points (epochs 5/10/15/20) and therefore biased upwards; val@20 = last point, shown next to it.
Writes figures_export/SRL/srl_cand_features_untrained_reference.{png,pdf,csv,tex} and srl_cand_features_slide.{png,pdf}.
Run: ./venv/bin/python3 scripts/analysis/make_srl_cand_features_untrained_reference.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "figures_export" / "SRL"
INK, MUTED = "#2c2c2a", "#6b6b66"
COL = {"without": "#2a78d6", "with": "#eb6834"}
SEEDS = [301, 302, 303, 304, 305]

untr = {}
for v, tag in (("without", "nocand"), ("with", "cand")):
    for s in SEEDS:
        untr[(v, s)] = json.load(open(ROOT / f"outputs/srl_untrained_actor/{tag}_s{s}/result.json"))["val_service_rate"]

# (variant, seed): (job, val@5, val@10, val@15, val@20, test) - same numbers as the rows of make_all_finished_runs_table.py
TRAINED = {
    ("with", 304): ("5764116", 0.5983459340840028, 0.6833283373017003, 0.7220460014355685, 0.6291003664810546, 0.7442415711289802),
    ("without", 302): ("5764117", 0.6766764690072127, 0.6652234775542212, 0.7086387394822466, 0.6203454534531115, 0.7312455577654738),
    ("without", 304): ("5766549", 0.6412534031512943, 0.6979566546825148, 0.6761991266430777, 0.6907402980543935, 0.7524),
    ("with", 302): ("5766550", 0.6654, 0.6441, 0.5983, 0.689530594369662, 0.7338),
}
rows = []
for (v, s), (job, *vals, test) in sorted(TRAINED.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    rows.append(dict(features=v, seed=s, job=job, untrained_val=untr[(v, s)], val_at_20=vals[3], best_val=max(vals), test=test,
                     gain_val20=vals[3] - untr[(v, s)], gain_best=max(vals) - untr[(v, s)]))
T = pd.DataFrame(rows)
T.round(4).to_csv(OUT / "srl_cand_features_untrained_reference.csv", index=False)
mean = T.groupby("features")[["untrained_val", "val_at_20", "best_val", "test"]].mean()
print(T.round(3).to_string(index=False)); print(mean.round(3))
print("untrained mean over 5 seeds:", {v: round(np.mean([untr[(v, s)] for s in SEEDS]), 3) for v in COL})

# ---------------- chart ----------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
x, w = np.arange(len(SEEDS)), 0.36
for i, v in enumerate(COL):
    ys = [untr[(v, s)] for s in SEEDS]
    a1.bar(x + (i - 0.5) * (w + 0.02), ys, w, color=COL[v], label=f"{v} request-vehicle features")
    for xi, y in zip(x + (i - 0.5) * (w + 0.02), ys):
        a1.text(xi, y + 0.012, f"{y:.2f}", ha="center", fontsize=8.5, color=INK)
a1.set_xticks(x); a1.set_xticklabels([f"seed {s}" for s in SEEDS], fontsize=9, color=MUTED)
a1.set_ylim(0, 1.0); a1.set_ylabel("Val service rate (mean of 9 instances)", fontsize=9, color=MUTED)
a1.set_title("Untrained actor (epoch-0 weights of each seed)", fontsize=11, color=INK, loc="left")
a1.legend(frameon=False, fontsize=8.5, loc="upper left")
labels, pos = [], 0
for j, (_, r) in enumerate(T.iterrows()):
    base = j * 4.0
    for k, (val, lab, alpha) in enumerate(((r.untrained_val, "untrained", 0.35), (r.val_at_20, "val at epoch 20", 0.65), (r.best_val, "best val", 1.0))):
        c = "#8a8a85" if k == 0 else COL[r.features]
        a2.bar(base + k, val, 0.85, color=c, alpha=1.0 if k else 0.8, hatch="//" if k == 1 else None, edgecolor="white", linewidth=0.6,
               label=lab if j == 0 else None)
        a2.text(base + k, val + 0.012, f"{val:.2f}", ha="center", fontsize=8, color=INK)
    labels.append((base + 1, f"seed {int(r.seed)}\n{r.features} features"))
a2.set_xticks([l[0] for l in labels]); a2.set_xticklabels([l[1] for l in labels], fontsize=8.5, color=MUTED)
a2.set_ylim(0, 1.0)
a2.set_title("Trained (config D, 20 epochs, cluster): untrained -> val at 20 -> best val", fontsize=11, color=INK, loc="left")
from matplotlib.patches import Patch
a2.legend(handles=[Patch(fc="#8a8a85", label="untrained"), Patch(fc="#9a9a96", hatch="//", ec="white", label="val at epoch 20 (colour = variant)"),
                   Patch(fc="#9a9a96", label="best val (max over epochs 5/10/15/20)")], frameon=False, fontsize=8, loc="upper left", ncol=1, bbox_to_anchor=(0.0, 1.0))
for ax in (a1, a2):
    ax.grid(True, axis="y", color="#e4e3df", linewidth=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
foot = ("Li&Lim, 9 validation instances, batch_interval=200/step_size=100. Config D: actor_lr=0.0031923396291543868, critic_lr=0.002, 20 epochs + 10 critic pretrain epochs, buffered actor update (batch 16), twin critic, "
        "no warm start,\npickup_slack, reward local_positive, gamma=0.99, tau=0.005, sigma=0.2, 20 samples, clip 1.0, MLP actor; with features = 5 extra request-vehicle columns (90 instead of 85 inputs). "
        "Seeds 302/304 only (one run each).\nSources: outputs/srl_untrained_actor/*/result.json (rtv_solver/pipeline/eval_srl_untrained_actor.py); trained values: cluster jobs 5764116/5764117/5766549/5766550 as in "
        "scripts/analysis/make_all_finished_runs_table.py; script scripts/analysis/make_srl_cand_features_untrained_reference.py")
fig.text(0.5, 0.01, foot, ha="center", fontsize=6.8, color=MUTED, linespacing=1.5)
fig.tight_layout(rect=(0, 0.12, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"srl_cand_features_untrained_reference.{ext}", dpi=170)
plt.close(fig)

# ---------------- LaTeX table (English) ----------------
tex = ["% 2026-12-03: generated by scripts/analysis/make_srl_cand_features_untrained_reference.py",
       "\\begin{tabular}{llrrrr}", "\\hline", "Features & Seed & Untrained val & Val at epoch 20 & Best val & Test \\\\", "\\hline"]
for _, r in T.iterrows():
    tex.append(f"{r.features} & {int(r.seed)} & {r.untrained_val:.3f} & {r.val_at_20:.3f} & {r.best_val:.3f} & {r.test:.3f} \\\\")
tex += ["\\hline", "\\end{tabular}",
        "% Li&Lim, 9 val instances, batch_interval=200/step_size=100, config D (see figure footer); best val = max over epochs 5/10/15/20"]
(OUT / "srl_cand_features_untrained_reference.tex").write_text("\n".join(tex) + "\n")

# ---------------- slide graphic ----------------
def wrap(text, n):
    lines, cur = [], ""
    for wd in text.split(" "):
        if len(cur) + len(wd) + 1 > n:
            lines.append(cur); cur = wd
        else:
            cur = (cur + " " + wd).strip()
    lines.append(cur)
    return lines

un_mean = {v: np.mean([untr[(v, s)] for s in SEEDS]) for v in COL}
dead = {v: sum(untr[(v, s)] == 0.0 for s in SEEDS) for v in COL}
boxes = [
    ("Does SRL learn at all?", "#e1f5ee", "#1D9E75", [
        f"Yes: all 4 trained runs end above their untrained actor (best val {T.best_val.min():.2f} to {T.best_val.max():.2f}, untrained {T.untrained_val.min():.2f} to {T.untrained_val.max():.2f})",
        f"Val at epoch 20 is above untrained in all 4 runs (+{T.gain_val20.min():.2f} to +{T.gain_val20.max():.2f})",
        "Best val is a maximum over 4 points and biased upwards, val at epoch 20 is the fairer gain"]),
    ("Do the 5 request-vehicle features help?", "#eeedfe", "#7F77DD", [
        f"Best val (2 seeds each): with {mean.loc['with', 'best_val']:.3f}, without {mean.loc['without', 'best_val']:.3f}; test with {mean.loc['with', 'test']:.3f}, without {mean.loc['without', 'test']:.3f}",
        "Differences of about 0.003 are far below the replicate noise of 0.03 to 0.04",
        "No effect detectable, but only 2 seeds per variant, Li&Lim only"]),
    ("The start is a coin flip", "#fff3d6", "#D4A017", [
        f"Untrained val (5 seeds): without {un_mean['without']:.2f} (range {min(untr[('without', s)] for s in SEEDS):.2f} to {max(untr[('without', s)] for s in SEEDS):.2f}), with {un_mean['with']:.2f} (range 0.00 to {max(untr[('with', s)] for s in SEEDS):.2f})",
        f"{dead['with']} of 5 seeds start at reject-all (val 0.0) with features, {dead['without']} of 5 without",
        "Too few seeds to say whether the features cause the dead starts"]),
]
Wd, GAP, X0, TOP = 49, 3.5, 2, 72
H = max(8.5 + sum(2.7 * len(wrap(b, 47)) + 1.7 for b in bl) + 0.5 for _, _, _, bl in boxes)
fig = plt.figure(figsize=(16, 7.4))
ax = fig.add_axes([0.005, 0.03, 0.99, 0.95]); ax.set_xlim(0, 160); ax.set_ylim(TOP - H - 6, TOP + 8); ax.axis("off")
ax.text(X0, TOP + 5, "SRL request-vehicle features: untrained-actor reference", fontsize=16, weight="bold", color=INK, va="center")
for i, (title, fc, ec, bullets) in enumerate(boxes):
    xb = X0 + i * (Wd + GAP)
    ax.add_patch(FancyBboxPatch((xb, TOP - H), Wd, H, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec=ec, lw=1.8))
    ax.text(xb + 1.8, TOP - 3.5, title, fontsize=12.5, weight="bold", color=INK, va="center")
    y = TOP - 8.5
    for b in bullets:
        ls = wrap(b, 47)
        ax.text(xb + 1.8, y, "•", fontsize=11, color=ec, va="top", weight="bold")
        for k, line in enumerate(ls):
            ax.text(xb + 3.8, y - k * 2.7, line, fontsize=10, color=INK, va="top")
        y -= 2.7 * len(ls) + 1.7
ax.text(X0, TOP - H - 3.2, "Li&Lim, 9 val instances, batch_interval=200/step_size=100, config D (20 epochs, MLP actor, pickup_slack, local_positive reward); trained: cluster jobs 5764116/5764117/5766549/5766550 (seeds 302, 304), "
        "untrained: eval_srl_untrained_actor.py (seeds 301-305). Descriptive only.", fontsize=7.8, color="#444444", va="center")
fig.savefig(OUT / "srl_cand_features_slide.png", dpi=160, bbox_inches="tight"); fig.savefig(OUT / "srl_cand_features_slide.pdf", bbox_inches="tight")
print("saved")
