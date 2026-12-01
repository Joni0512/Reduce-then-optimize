"""
2026-10-06: actor_lr scan for the NEW "collect, then update" actor scheme (actor_update_mode=
"buffered", batch size 16, buffer = one epoch; see run_srl_training_loop's docstring and chat).
Same protocol as the old-architecture baseline srl_cluster_twin_critic_no_warmstart_pickupslack_
cm4_trial.py (twin critic, no warmstart, pickup_slack=True, batch_interval=200/step_size=100,
10 critic pretrain epochs, local_positive, gamma 0.99, tau 0.005, critic_lr = baseline
0.0010833586558285635) so results are directly comparable; the ONLY changed variables are the
actor update scheme and actor_lr (the buffered scheme does ~16x fewer actor steps per epoch, so
actor_lr is scanned at 1x/2x/4x/8x the old baseline 0.0031923396291543868).

Writes result.json (incl. val_curve/overfit_curve) like the cm4 trial; run_id encodes
epochs/actor_lr/seed. Usage (local or cluster):
./venv/bin/python3 -m rtv_solver.pipeline.srl_buffered_actor_lr_trial <actor_lr> <seed> [epochs=20] [critic_lr=baseline]
"""
import json
import os
import sys
import traceback
from pathlib import Path

import torch

from rtv_solver.pipeline.srl_training_loop import run_srl_training_loop, REPO_ROOT, _pooled_service_rate
from rtv_solver.pipeline.srl_train_val_test_split import TEST_INSTANCES
from rtv_solver.pipeline.candidate_scoring_gnn import build_scoring_model
from rtv_solver.pipeline import select_feature_builder_class
from rtv_solver.structure.config import Config

# Re-patch AFTER srl_training_loop's own import-time patch (which forces False) - see
# srl_local_twin_critic_no_warmstart_pickupslack_trial.py's docstring for the full rationale.
from rtv_solver.pipeline import feat_builder as _feat_builder_module
_feat_builder_module.FeatureBuilder.ENABLE_PICKUP_SLACK_FEATURE = True
# 2026-11-29: SRL_CAND_FEATURES=1 adds the 5 request-vehicle columns to the actor rows (85 -> 90), default off = unchanged (see FeatureBuilder.ENABLE_CANDIDATE_FEATURES)
CAND_FEATURES = os.environ.get("SRL_CAND_FEATURES", "0") == "1"
_feat_builder_module.FeatureBuilder.ENABLE_CANDIDATE_FEATURES = CAND_FEATURES
_feat_builder_module.FeatureBuilder.FEATURE_SIZE = (
    _feat_builder_module.FeatureBuilder._BASE_FEATURE_SIZE
    + (_feat_builder_module.FeatureBuilder._TRIP_COMPOSITION_FEATURE_SIZE if _feat_builder_module.FeatureBuilder.ENABLE_TRIP_COMPOSITION_FEATURES else 0)
    + (_feat_builder_module.FeatureBuilder._PICKUP_SLACK_FEATURE_SIZE if _feat_builder_module.FeatureBuilder.ENABLE_PICKUP_SLACK_FEATURE else 0)
    + (_feat_builder_module.FeatureBuilder._CANDIDATE_FEATURE_SIZE if CAND_FEATURES else 0)  # 2026-11-29
)

ACTOR_CHECKPOINT = str(list((REPO_ROOT / "outputs/outputs/sil_training_bi200_ss100_mixed_balanced_legacy_mlp_seed1").rglob("coaml_model_weights_best_val.pt"))[0])

VAL_EVERY_N_EPOCHS = 5
CRITIC_PRETRAIN_EPOCHS = 10
# 2026-10-13: ablation sweep - env vars override the fixed values (defaults unchanged): discount gamma, Polyak rate, Perturb-and-MAP sigma, number of candidates.
GAMMA = float(os.environ.get("SRL_GAMMA", "0.99"))
TAU = float(os.environ.get("SRL_POLYAK_TAU", "0.005"))
SIGMA = float(os.environ.get("SRL_SIGMA", "0.2"))
ACTOR_CLIP = float(os.environ.get("SRL_ACTOR_CLIP", "1.0"))  # 2026-10-15: gradient-clipping thresholds (defaults = original 1.0)
CRITIC_CLIP = float(os.environ.get("SRL_CRITIC_CLIP", "1.0"))
NUM_SAMPLES = int(os.environ.get("SRL_NUM_SAMPLES", "20"))
BATCH_INTERVAL = int(os.environ.get("SRL_BATCH_INTERVAL", "200"))  # 2026-10-26: rolling-horizon window / step of the SRL run (defaults 200/100 = all earlier runs)
STEP_SIZE = int(os.environ.get("SRL_STEP_SIZE", "100"))
REWARD_MODE = os.environ.get("SRL_REWARD_MODE", "local_positive")  # 2026-10-17: "local_served" = +1 in the window of the real pickup (default unchanged)
CRITIC_LR = 0.0010833586558285635  # baseline critic_lr of the old-architecture protocol, unchanged
# 2026-10-17: buffer-based critic pretrain + per-episode actor/critic update (user request, see chat); defaults = old behavior (per-episode pretrain, mode "buffered")
PRETRAIN_MODE = os.environ.get("SRL_PRETRAIN_MODE", "per_episode")  # "per_episode" (old) | "buffer"
PRETRAIN_STEPS = int(os.environ.get("SRL_PRETRAIN_STEPS", "150"))
PRETRAIN_BATCH = int(os.environ.get("SRL_PRETRAIN_BATCH", "20"))
PRETRAIN_COLLECT_EPOCHS = int(os.environ.get("SRL_PRETRAIN_COLLECT_EPOCHS", "1"))  # 2026-10-26: passes over the pretrain instances while collecting
_sig = os.environ.get("SRL_PRETRAIN_SIGMA", "")
PRETRAIN_SIGMA = float(_sig) if _sig else None  # exploration noise std while collecting (None = deterministic)
PRETRAIN_INSTANCES = os.environ.get("SRL_PRETRAIN_INSTANCES", "lc101,lc105,lc201,lr101,lr109,lr201,lr207,lrc101,lrc106,lrc201").split(",")  # every type lc1/lc2/lr1/lr2/lrc1/lrc2 at least once
EPISODIC_BUFFER_EPISODES = int(os.environ.get("SRL_EPISODIC_BUFFER_EPISODES", "10"))
EPISODIC_ACTOR_STEPS = int(os.environ.get("SRL_EPISODIC_ACTOR_STEPS", "1"))
EPISODIC_ACTOR_BATCH = int(os.environ.get("SRL_EPISODIC_ACTOR_BATCH", "20"))
EPISODIC_CRITIC_STEPS = int(os.environ.get("SRL_EPISODIC_CRITIC_STEPS", "1"))
EPISODIC_CRITIC_BATCH = int(os.environ.get("SRL_EPISODIC_CRITIC_BATCH", "20"))
EPISODIC_TAU = float(os.environ.get("SRL_EPISODIC_TAU", "0.005"))
LR_SCHEDULE = os.environ.get("SRL_LR_SCHEDULE", "none")  # 2026-10-20: learning-rate annealing of actor and critics ("none" = constant = default, "cosine", "linear")
LR_FINAL_FACTOR = float(os.environ.get("SRL_LR_FINAL_FACTOR", "0.1"))
TD_STEPS = int(os.environ.get("SRL_TD_STEPS", "1"))  # 2026-10-18: 1 = single-step TD target (default), 2 = two-step target r_t + g*r_{t+1} + g^2*Q'(s_t+2)
ACTOR_UPDATE_MODE = os.environ.get("SRL_ACTOR_UPDATE_MODE", "buffered")  # 2026-10-12: "buffered_joint" = shared multi-epoch buffer (see srl_training_loop.py)
JOINT_BUFFER_EPOCHS = int(os.environ.get("SRL_JOINT_BUFFER_EPOCHS", "10"))
JOINT_CRITIC_STEPS = int(os.environ.get("SRL_JOINT_CRITIC_STEPS", "7"))
JOINT_CRITIC_BATCH = int(os.environ.get("SRL_JOINT_CRITIC_BATCH", "12"))
JOINT_TAU_PER_STEP = float(os.environ.get("SRL_JOINT_TAU", "0.0083"))
ACTOR_BATCH_SIZE = 16
# 2026-10-12: optional GNN actor (env vars, defaults = old MLP behavior unchanged); SIL GNN reference was gcn, 2 layers.
ACTOR_MODEL_TYPE = os.environ.get("SRL_ACTOR_MODEL_TYPE", "mlp")
ACTOR_GNN_LAYERS = int(os.environ.get("SRL_ACTOR_GNN_LAYERS", "2"))
ACTOR_GNN_AGGREGATOR = os.environ.get("SRL_ACTOR_GNN_AGGREGATOR", "gcn")


def main() -> None:
    actor_lr = float(sys.argv[1])
    seed = int(sys.argv[2])
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    # 2026-10-06: optional 4th arg critic_lr (default = baseline CRITIC_LR, run_id unchanged then) -
    # used to rerun the critic_lr=0.001 config that collapsed in the old architecture (see chat).
    critic_lr = float(sys.argv[4]) if len(sys.argv) > 4 else CRITIC_LR
    actor_lr_tag = str(actor_lr).replace(".", "p")
    run_id = f"buf_ep{epochs}_ps_alr{actor_lr_tag}_s{seed}"
    if critic_lr != CRITIC_LR:
        run_id += f"_clr{str(critic_lr).replace('.', 'p')}"
    if CAND_FEATURES:  # 2026-11-29: own output dir, never overwrite a run without the features
        run_id += "_cand"
    # 2026-10-07: SRL_RUN_ID env var (set by the wandb sweep coordinator, see srl_buffered_sweep_coordinator.py)
    # overrides the derived run_id so the coordinator knows the output dir; unset = unchanged behavior.
    run_id = os.environ.get("SRL_RUN_ID") or run_id
    output_dir = REPO_ROOT / "outputs" / "srl_training_sweep" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== srl_buffered_actor_lr_trial {run_id}: actor_lr={actor_lr} critic_lr={critic_lr} gamma={GAMMA} polyak_tau={TAU} actor_clip={ACTOR_CLIP} critic_clip={CRITIC_CLIP} sigma={SIGMA} num_samples={NUM_SAMPLES} reward_mode={REWARD_MODE} td_steps={TD_STEPS} lr_schedule={LR_SCHEDULE}(final x{LR_FINAL_FACTOR}) batch_interval={BATCH_INTERVAL} step_size={STEP_SIZE} collect_epochs={PRETRAIN_COLLECT_EPOCHS} sigma={PRETRAIN_SIGMA} pretrain_mode={PRETRAIN_MODE}({PRETRAIN_STEPS}x{PRETRAIN_BATCH}) episodic(buffer {EPISODIC_BUFFER_EPISODES} ep, actor {EPISODIC_ACTOR_STEPS}x{EPISODIC_ACTOR_BATCH}, critic {EPISODIC_CRITIC_STEPS}x{EPISODIC_CRITIC_BATCH}, tau {EPISODIC_TAU}) actor_model={ACTOR_MODEL_TYPE}/{ACTOR_GNN_LAYERS}L/{ACTOR_GNN_AGGREGATOR} actor_update_mode={ACTOR_UPDATE_MODE} actor_batch_size={ACTOR_BATCH_SIZE} seed={seed} epochs={epochs} (+{CRITIC_PRETRAIN_EPOCHS} critic pretrain) batch_interval={BATCH_INTERVAL} step_size={STEP_SIZE} pickup_slack=True cand_features={CAND_FEATURES} feature_size={_feat_builder_module.FeatureBuilder.FEATURE_SIZE} ===")
    try:
        _run(run_id, actor_lr, critic_lr, seed, epochs, output_dir)
    except Exception:
        crash_path = output_dir / "crash_traceback.txt"
        with open(crash_path, "w") as f:
            traceback.print_exc(file=f)
        print(f"!!! srl_buffered_actor_lr_trial {run_id} FAILED - full traceback written to {crash_path}")
        raise


def _run(run_id: str, actor_lr: float, critic_lr: float, seed: int, epochs: int, output_dir: Path) -> None:
    result = run_srl_training_loop(
        reward_mode=REWARD_MODE, actor_lr=actor_lr, critic_lr=critic_lr,
        output_dir=output_dir, actor_checkpoint=ACTOR_CHECKPOINT,
        gamma=GAMMA, tau=TAU, sigma=SIGMA, num_samples=NUM_SAMPLES, actor_clip_norm=ACTOR_CLIP, critic_clip_norm=CRITIC_CLIP, epochs=epochs, val_every_n_epochs=VAL_EVERY_N_EPOCHS,
        critic_pretrain_epochs=CRITIC_PRETRAIN_EPOCHS,
        batch_interval=BATCH_INTERVAL, step_size=STEP_SIZE, seed=seed,
        use_twin_critic=True, use_actor_warmstart=False,
        actor_update_mode=ACTOR_UPDATE_MODE, actor_batch_size=ACTOR_BATCH_SIZE,
        joint_buffer_epochs=JOINT_BUFFER_EPOCHS, joint_critic_steps_per_actor_step=JOINT_CRITIC_STEPS,
        joint_critic_batch_size=JOINT_CRITIC_BATCH, joint_tau_per_step=JOINT_TAU_PER_STEP,
        actor_model_type=ACTOR_MODEL_TYPE, actor_gnn_layers=ACTOR_GNN_LAYERS, actor_gnn_aggregator=ACTOR_GNN_AGGREGATOR,
        pretrain_mode=PRETRAIN_MODE, pretrain_instances=PRETRAIN_INSTANCES, pretrain_steps=PRETRAIN_STEPS, pretrain_batch=PRETRAIN_BATCH,
        episodic_buffer_episodes=EPISODIC_BUFFER_EPISODES, episodic_actor_steps=EPISODIC_ACTOR_STEPS, episodic_actor_batch=EPISODIC_ACTOR_BATCH,
        episodic_critic_steps=EPISODIC_CRITIC_STEPS, episodic_critic_batch=EPISODIC_CRITIC_BATCH, episodic_tau=EPISODIC_TAU,
        td_steps=TD_STEPS,
        lr_schedule=LR_SCHEDULE, lr_final_factor=LR_FINAL_FACTOR,
        pretrain_collect_epochs=PRETRAIN_COLLECT_EPOCHS, pretrain_exploration_sigma=PRETRAIN_SIGMA,
    )

    config_template = Config(OUTPUT_DIR=output_dir, BATCH_INTERVAL=BATCH_INTERVAL, STEP_SIZE=STEP_SIZE, SEED=seed)
    active_feature_builder = select_feature_builder_class(config_template)
    model = build_scoring_model(ACTOR_MODEL_TYPE, feature_dim=active_feature_builder.FEATURE_SIZE, hidden_dim=64,
                                num_message_passing_layers=ACTOR_GNN_LAYERS, aggregator=ACTOR_GNN_AGGREGATOR)  # 2026-10-12: was hard-coded "mlp"
    checkpoint = torch.load(result.best_checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    test_service_rate = _pooled_service_rate(TEST_INSTANCES, model, config_template, output_dir, epoch_num=result.best_epoch, tag="test")

    result_path = output_dir / "result.json"
    with open(result_path, "w") as f:
        json.dump({
            "run_id": run_id, "actor_lr": actor_lr, "critic_lr": critic_lr, "seed": seed,
            "actor_update_mode": ACTOR_UPDATE_MODE, "actor_batch_size": ACTOR_BATCH_SIZE,
            "joint_buffer_epochs": JOINT_BUFFER_EPOCHS, "joint_critic_steps_per_actor_step": JOINT_CRITIC_STEPS,
            "joint_critic_batch_size": JOINT_CRITIC_BATCH, "joint_tau_per_step": JOINT_TAU_PER_STEP,
            "gamma": GAMMA, "polyak_tau": TAU, "actor_clip": ACTOR_CLIP, "critic_clip": CRITIC_CLIP, "sigma": SIGMA, "num_samples": NUM_SAMPLES, "reward_mode": REWARD_MODE,
            "td_steps": TD_STEPS, "pretrain_collect_epochs": PRETRAIN_COLLECT_EPOCHS, "pretrain_exploration_sigma": PRETRAIN_SIGMA, "lr_schedule": LR_SCHEDULE, "lr_final_factor": LR_FINAL_FACTOR, "pretrain_mode": PRETRAIN_MODE, "pretrain_steps": PRETRAIN_STEPS, "pretrain_batch": PRETRAIN_BATCH, "pretrain_instances": PRETRAIN_INSTANCES,
            "episodic_buffer_episodes": EPISODIC_BUFFER_EPISODES, "episodic_actor_steps": EPISODIC_ACTOR_STEPS, "episodic_actor_batch": EPISODIC_ACTOR_BATCH,
            "episodic_critic_steps": EPISODIC_CRITIC_STEPS, "episodic_critic_batch": EPISODIC_CRITIC_BATCH, "episodic_tau": EPISODIC_TAU,
            "actor_model_type": ACTOR_MODEL_TYPE, "actor_gnn_layers": ACTOR_GNN_LAYERS, "actor_gnn_aggregator": ACTOR_GNN_AGGREGATOR,
            "epochs": epochs, "critic_pretrain_epochs": CRITIC_PRETRAIN_EPOCHS,
            "batch_interval": BATCH_INTERVAL, "step_size": STEP_SIZE, "pickup_slack": True, "cand_features": CAND_FEATURES, "feature_size": _feat_builder_module.FeatureBuilder.FEATURE_SIZE,  # 2026-11-29
            "best_epoch": result.best_epoch,
            "best_val_service_rate": result.best_val_service_rate,
            "test_service_rate": test_service_rate,
            "val_curve": result.val_curve,
            "overfit_curve": result.overfit_curve,
        }, f, indent=2)
    print(f"=== srl_buffered_actor_lr_trial {run_id} DONE: best_epoch={result.best_epoch} best_val_service_rate={result.best_val_service_rate:.4f} test_service_rate={test_service_rate:.4f} - wrote {result_path} ===")


if __name__ == "__main__":
    main()
