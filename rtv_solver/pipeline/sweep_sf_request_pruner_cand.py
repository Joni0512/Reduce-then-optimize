"""
2026-11-23: SF Request Pruner sweep WITH vs. WITHOUT the four vehicle-related candidate-insertion features, label "pickup before next re-solve", one pruner per window
(CLAUDE.md 2026-10-20: always window-specific). Goal (user 2026-11-23): test whether the vehicle-aware features help the Request Pruner in RHO alone (no pair pruner).
Procedure = sweep_request_pruner_cand.py (Li&Lim, 13 vs 13+4 on the SAME rows, grid and seeds) combined with sweep_sf_request_pruner_assigned_allwindows.py (SF has no test split in the
pruner dataset -> val is passed as "test" too and the test_* columns are dropped; the real test is the RHO run on SF seed 42).
Data   : dataset/request_pruning_sf_pickup_bi<BI>_ss<SS>_cand/{train,val}/ (build_sf_request_pruner_dataset_cand.py; train = seeds 1,3-11, val = seeds 2,12-14)
Variants (identical rows, grid, seeds):
    base  13 deployable columns (train_request_pruner.NUM_DEPLOYABLE_FEATURES; the 2 idle-proxy columns are dropped, they derive from the ILP result)
    plus  the same 13 + cand_min_veh_to_pickup, cand_min_added_cost, cand_min_cost_ratio, cand_n_feasible_vehicles (17 columns); NaN in the first three cand columns replaced by the
          MEDIAN of the TRAIN split (statistics from train only), cand_n_feasible_vehicles = 0 marks these rows.
Sweep  : sweep_request_pruner.run_sweep UNCHANGED (hidden 16/32/64 x layers 1/2/3 x dropout 0/0.1/0.2 x pos_weight 1/1.5/2/3 x lr 0.001/0.003/0.01/0.03 = 432 configs, seeds 42,1,2,3,4,
         ranked by mean val ROC-AUC, winner retrained with seed 42).
Note   : local_request_count_10min is a constant 0 for SF (geographic=True, see request_graph_feature_builder.py), i.e. 12 informative base columns.
Output : outputs/request_pruner_mlp_sf_pickup_bi<BI>_ss<SS>_cand_{base,plus}/{sweep_detailed_5seed.csv, sweep_summary_5seed.csv, <winner>/ (checkpoint + metadata.json)}
Run    : ./venv/bin/python3 -m rtv_solver.pipeline.sweep_sf_request_pruner_cand --bi 900 --ss 450 [--variants base plus]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rtv_solver.pipeline import sweep_request_pruner as srp
from rtv_solver.pipeline import train_request_pruner as trp
from rtv_solver.pipeline.request_pruner_dataset_builder_cand import CAND5_FEATURE_NAMES, CAND_FEATURE_NAMES
from rtv_solver.pipeline.sweep_request_pruner_cand import _load_split_raw  # reused unchanged: [:13] deployable columns + cand_features per split

BASE_NAMES = list(trp.DEPLOYABLE_FEATURE_NAMES)


def run_variant(variant: str, bi: int, ss: int, output_dir: Path | None = None) -> None:
    # 2026-11-24: variant "plus5" = base 13 + the 4 cand features + cand_min_insertion_ratio (18 columns). It reads the separate dataset folder ..._cand5 (build_sf_request_pruner_dataset_cand.py --cand5),
    # whose rows/labels/13 base columns are identical to ..._cand (same build_instance_arrays call), so base / plus / plus5 are compared on the SAME rows with the same grid and seeds.
    cand_names = CAND5_FEATURE_NAMES if variant == "plus5" else CAND_FEATURE_NAMES
    dataset_dir = Path(f"dataset/request_pruning_sf_pickup_bi{bi}_ss{ss}_cand{'5' if variant == 'plus5' else ''}")
    output_dir = output_dir or Path(f"outputs/request_pruner_mlp_sf_pickup_bi{bi}_ss{ss}_cand_{variant}")
    raw = {s: _load_split_raw(s, dataset_dir) for s in ("train", "val")}
    medians = np.nanmedian(raw["train"]["cand"], axis=0)  # TRAIN statistics only; the n_feasible column has no NaN
    print(f"[{variant}] train medians of the cand columns {dict(zip(cand_names, np.round(medians, 2).tolist()))}")

    def build(split: str) -> dict:
        r = raw[split]
        if variant == "base":
            x = r["features"]
        else:
            c = np.where(np.isnan(r["cand"]), medians[None, :], r["cand"])
            x = np.hstack([r["features"], c]).astype(np.float32)
        return {"features": x, "labels": r["labels"], "instances": r["instances"]}

    train, val = build("train"), build("val")
    print(f"[{variant}] batch_interval={bi}/step_size={ss}: train={len(train['labels'])} val={len(val['labels'])} rows "
          f"(val passed as test, test_* dropped), {train['features'].shape[1]} feature columns")

    old_loader, old_names = srp.load_all_splits, trp.DEPLOYABLE_FEATURE_NAMES
    srp.load_all_splits = lambda _d: (train, val, val)  # feed the variant arrays to the unchanged sweep
    trp.DEPLOYABLE_FEATURE_NAMES = BASE_NAMES if variant == "base" else BASE_NAMES + cand_names  # checkpoint/metadata feature names
    try:
        srp.run_sweep(dataset_dir=dataset_dir, output_dir=output_dir)
    finally:
        srp.load_all_splits, trp.DEPLOYABLE_FEATURE_NAMES = old_loader, old_names
    for name in ("sweep_detailed_5seed.csv", "sweep_summary_5seed.csv"):
        df = pd.read_csv(output_dir / name)
        df.drop(columns=[c for c in df.columns if c.startswith("test_")]).to_csv(output_dir / name, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bi", type=int, required=True)
    ap.add_argument("--ss", type=int, required=True)
    ap.add_argument("--variants", nargs="+", default=["base", "plus"], choices=["base", "plus", "plus5"])
    a = ap.parse_args()
    for v in a.variants:
        run_variant(v, a.bi, a.ss)
