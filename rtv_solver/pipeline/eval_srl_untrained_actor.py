"""
2026-12-03: reference value "untrained actor" for the SRL runs (user "ja untrianeter ector").
Builds the actor EXACTLY like run_srl_training_loop does for a given seed (set_seed(seed) -> CriticGNN x2 -> build_scoring_model,
so the actor weights equal the epoch-0 weights of the training run with that seed, no warm start) and evaluates it on the 9 VAL_INSTANCES with the same
function and Config as the validation of the training run (batch_interval=200, step_size=100, pickup_slack, KEEP_ACTIVE=False). No training, no critic use.
Why: a val of e.g. 0.70 after 20 epochs only shows learning if the untrained actor is clearly lower (init is a coin flip: some seeds start at reject-all, others at ~0.5-0.9).
Usage: ./venv/bin/python3 -m rtv_solver.pipeline.eval_srl_untrained_actor <seed> [cand=0|1]
Output: outputs/srl_untrained_actor/<nocand|cand>_s<seed>/result.json (val_service_rate = mean over the 9 instances, per_instance)
"""
import json
import sys
from pathlib import Path

import torch

from rtv_solver.pipeline.srl_training_loop import _per_instance_service_rates, REPO_ROOT, VAL_INSTANCES, _MAX_THREAD_CNT
from rtv_solver.pipeline.candidate_scoring_gnn import build_scoring_model
from rtv_solver.pipeline.critic_gnn import CriticGNN
from rtv_solver.pipeline import select_feature_builder_class
from rtv_solver.structure.config import Config
from rtv_solver.util.helper import set_seed

# same re-patch as srl_buffered_actor_lr_trial.py (AFTER srl_training_loop's import-time patch which forces False)
from rtv_solver.pipeline import feat_builder as _fb
seed = int(sys.argv[1])
cand = len(sys.argv) > 2 and sys.argv[2] == "1"
_fb.FeatureBuilder.ENABLE_PICKUP_SLACK_FEATURE = True
_fb.FeatureBuilder.ENABLE_CANDIDATE_FEATURES = cand
_fb.FeatureBuilder.FEATURE_SIZE = (
    _fb.FeatureBuilder._BASE_FEATURE_SIZE
    + (_fb.FeatureBuilder._TRIP_COMPOSITION_FEATURE_SIZE if _fb.FeatureBuilder.ENABLE_TRIP_COMPOSITION_FEATURES else 0)
    + (_fb.FeatureBuilder._PICKUP_SLACK_FEATURE_SIZE if _fb.FeatureBuilder.ENABLE_PICKUP_SLACK_FEATURE else 0)
    + (_fb.FeatureBuilder._CANDIDATE_FEATURE_SIZE if cand else 0)
)

BATCH_INTERVAL, STEP_SIZE = 200, 100
tag = f"{'cand' if cand else 'nocand'}_s{seed}"
out = REPO_ROOT / "outputs" / "srl_untrained_actor" / tag
out.mkdir(parents=True, exist_ok=True)

set_seed(seed, debug=False)  # run_srl_training_loop: set_seed(seed, debug=deterministic=False)
# critics are built before the actor in the training loop and consume torch RNG -> built here too (defaults: gat, 4 heads, 2 layers; twin critic)
CriticGNN(aggregator="gat", gat_num_heads=4, num_message_passing_layers=2)
CriticGNN(aggregator="gat", gat_num_heads=4, num_message_passing_layers=2)
config_template = Config(MAX_THREAD_CNT=_MAX_THREAD_CNT, OUTPUT_DIR=out, BATCH_INTERVAL=BATCH_INTERVAL, STEP_SIZE=STEP_SIZE, SEED=seed, KEEP_ACTIVE=False)
fb = select_feature_builder_class(config_template)
model = build_scoring_model("mlp", feature_dim=fb.FEATURE_SIZE, hidden_dim=64, num_message_passing_layers=2, aggregator="gcn")
print(f"=== untrained actor {tag}: feature_size={fb.FEATURE_SIZE} ===")

rates = _per_instance_service_rates(VAL_INSTANCES, model, config_template, out, 0, tag="val")
mean = sum(rates.values()) / max(len(rates), 1)
with open(out / "result.json", "w") as f:
    json.dump({"seed": seed, "cand_features": cand, "feature_size": fb.FEATURE_SIZE, "batch_interval": BATCH_INTERVAL, "step_size": STEP_SIZE,
               "val_service_rate": mean, "per_instance": rates}, f, indent=2)
print(f"=== untrained actor {tag}: val mean over {len(rates)} instances = {mean:.4f} ===")
