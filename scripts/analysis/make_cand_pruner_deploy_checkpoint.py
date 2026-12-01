"""
2026-11-19: add the imputation values (TRAIN medians of the first three cand_ columns) to the checkpoint of a Request Pruner that was trained with the vehicle-related candidate features
(sweep_request_pruner_cand.py, variant "plus"), so that RequestPruner can impute missing cand values at runtime exactly like the training sweep did. Writes a COPY "<name>_deploy.pt" next to the
original; the original checkpoint is not modified.
2026-11-24: --variant plus5 for the 5-feature checkpoint (cand_min_insertion_ratio, dataset ..._c2cand5). cand_impute_values = TRAIN medians of all cand_ columns EXCEPT cand_n_feasible_vehicles
(column index 3, never NaN), in column order: 3 values for "plus" (identical to before), 4 values for "plus5" (see RequestPruner._cand_row).
Run: ./venv/bin/python3 scripts/analysis/make_cand_pruner_deploy_checkpoint.py --bi 40 --ss 10 [--variant plus5]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--bi", default="40")
ap.add_argument("--ss", default="10")
ap.add_argument("--variant", default="plus", choices=["plus", "plus5"])
a = ap.parse_args()
D = Path(f"dataset/request_pruning_bi{a.bi}_ss{a.ss}_c2cand{'5' if a.variant == 'plus5' else ''}")
cand = np.vstack([np.load(p)["cand_features"] for p in sorted((D / "train").glob("*.npz"))])
med = np.nanmedian(cand, axis=0)
src = glob.glob(f"outputs/request_pruner_mlp_bi{a.bi}_ss{a.ss}_c2cand_{a.variant}/*/*_best_val_f3.pt")[0]
ck = torch.load(src, map_location="cpu", weights_only=False)
assert any(n.startswith("cand_") for n in ck["feature_names"]), "not a cand_ checkpoint"
cand_names = [n for n in ck["feature_names"] if n.startswith("cand_")]
assert cand_names[3] == "cand_n_feasible_vehicles" and len(cand_names) == cand.shape[1], (cand_names, cand.shape)
ck["cand_impute_values"] = [float(med[i]) for i in range(cand.shape[1]) if i != 3]
dst = src.replace("_best_val_f3.pt", "_best_val_f3_deploy.pt")
torch.save(ck, dst)
print("source:", src)
print("deploy:", dst)
print("feature_names:", ck["feature_names"])
print("cand_impute_values:", ck["cand_impute_values"])
