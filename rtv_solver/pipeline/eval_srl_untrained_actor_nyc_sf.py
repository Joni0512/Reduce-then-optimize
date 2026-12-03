"""
2026-12-03: untrained-actor reference for the SRL runs on NYC and SF (user "ja", after the Li&Lim version eval_srl_untrained_actor.py).
Same idea: build the actor exactly like run_srl_training_loop does for a given seed (set_seed -> 2x CriticGNN -> actor, no warm start) and evaluate it on the
validation instances of that run line with the loop's own evaluation function; no training.
The run module of the dataset is imported FIRST because importing it patches srl_training_loop's globals (manifest dir, instance lists, Config partial with
max_cardinality / RTV_TIMEOUT / RETURN_DEPOT) - exactly what the cluster runs used, so the evaluation setting cannot drift:
  nyc: rtv_solver/pipeline/run_srl_nyc_bi900_ss450.py (batch_interval=900/step_size=450, mc3, 50 vehicles, val 2016-01-13; cluster bufpre job 5758399 used --feature_fixes)
  sf : rtv_solver/pipeline/run_srl_sf_uniformroad_bi900_ss450.py (batch_interval=900/step_size=450, mc2, 150 vehicles, 4 val instances; feature fixes always on)
Usage: ./venv/bin/python3 -m rtv_solver.pipeline.eval_srl_untrained_actor_nyc_sf <nyc|sf> <seed> [--feature_fixes]   (sf: fixes are always on)
Output: outputs/srl_untrained_actor/<nyc|sf>[_ff][_cand]_s<seed>/result.json (cand: env SRL_CAND_FEATURES=1)
"""
import argparse
import importlib
import json
import time

p = argparse.ArgumentParser()
p.add_argument("dataset", choices=["nyc", "sf"])
p.add_argument("seed", type=int)
p.add_argument("--feature_fixes", action="store_true")
a = p.parse_args()

run_mod = importlib.import_module({"nyc": "rtv_solver.pipeline.run_srl_nyc_bi900_ss450", "sf": "rtv_solver.pipeline.run_srl_sf_uniformroad_bi900_ss450"}[a.dataset])
from rtv_solver.pipeline import srl_training_loop as loop  # noqa: E402  (already patched by the run module import)
from rtv_solver.pipeline import srl_buffered_actor_lr_trial as trial  # noqa: E402
from rtv_solver.pipeline.candidate_scoring_gnn import build_scoring_model  # noqa: E402
from rtv_solver.pipeline.critic_gnn import CriticGNN  # noqa: E402
from rtv_solver.pipeline import select_feature_builder_class  # noqa: E402
from rtv_solver.util.helper import set_seed  # noqa: E402

FB = trial._feat_builder_module.FeatureBuilder
if a.dataset == "nyc" and a.feature_fixes:  # same switches as run_srl_nyc_bi900_ss450.py --feature_fixes
    FB.FIX_CAPACITY_FEATURES = FB.FIX_TIME_NORMALIZATION = FB.FIX_FEATURE_SCALING = True
ff = bool(FB.FIX_CAPACITY_FEATURES)
cand = bool(trial.CAND_FEATURES)  # 2026-12-03: SRL_CAND_FEATURES=1 env switches the 5 request-vehicle features on (read when srl_buffered_actor_lr_trial is imported)
tag = f"{a.dataset}{'_ff' if ff else ''}{'_cand' if cand else ''}_s{a.seed}"
out = loop.REPO_ROOT / "outputs" / "srl_untrained_actor" / tag
out.mkdir(parents=True, exist_ok=True)
BI, SS = run_mod.BATCH_INTERVAL, run_mod.STEP_SIZE

set_seed(a.seed, debug=False)  # run_srl_training_loop: set_seed(seed, debug=deterministic=False)
# critics are built before the actor in the loop and consume torch RNG -> built here too (defaults of the loop: gat, 4 heads, 2 layers; twin critic)
CriticGNN(aggregator="gat", gat_num_heads=4, num_message_passing_layers=2)
CriticGNN(aggregator="gat", gat_num_heads=4, num_message_passing_layers=2)
config_template = loop.Config(MAX_THREAD_CNT=loop._MAX_THREAD_CNT, OUTPUT_DIR=out, BATCH_INTERVAL=BI, STEP_SIZE=SS, SEED=a.seed, KEEP_ACTIVE=False)
fb = select_feature_builder_class(config_template)
model = build_scoring_model("mlp", feature_dim=fb.FEATURE_SIZE, hidden_dim=64, num_message_passing_layers=2, aggregator="gcn")
print(f"=== untrained actor {tag}: feature_size={fb.FEATURE_SIZE} feature_fixes={ff} val={loop.VAL_INSTANCES} ===", flush=True)

t0 = time.time()
rates = loop._per_instance_service_rates(loop.VAL_INSTANCES, model, config_template, out, 0, tag="val")
mean = sum(rates.values()) / max(len(rates), 1)
wall = time.time() - t0
with open(out / "result.json", "w") as f:
    json.dump({"dataset": a.dataset, "seed": a.seed, "feature_fixes": ff, "cand_features": cand, "feature_size": fb.FEATURE_SIZE, "batch_interval": BI, "step_size": SS,
               "val_service_rate": mean, "per_instance": rates, "wall_s": round(wall, 1)}, f, indent=2)
print(f"=== untrained actor {tag}: val mean over {len(rates)} instance(s) = {mean:.4f}, wall {wall:.0f}s ===", flush=True)
