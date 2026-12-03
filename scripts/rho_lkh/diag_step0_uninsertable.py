"""
2026-12-02: read-only diagnosis (user request "diagnose-skript") why the LKH warm start leaves requests "uninsertable" in
the FIRST rolling-horizon step of an instance (SF seed 42: ILP rejects 1 of 114, LKH ws+drop_uninsertable 11, LKH ws 45).
Step 0 has no committed requests and no incumbent plan, so every rejection there comes from the insertion heuristic alone.

What it does: runs main.py exactly like outputs/rho_lkh_sf/run_both.sh (same patching as run_rho_lkh_step.py), but wraps
LKHStepSolver._initial_routes. After the first call (before any LKH call) it, for every appended (= not insertable) request:
  1. checks independently, per vehicle, whether the request alone (vehicle -> pickup -> dropoff) meets the time windows and
     the capacity, and which constraint fails (pickup window / dropoff window / capacity);
  2. tries all insertion positions into the routes the greedy insertion built (appended requests removed), using the
     solver's own _check_routes - if some position is feasible there, the insertion loop itself was wrong;
  3. compares with the unserved ids of step 0 in the ILP run and in the LKH run (assignment_data.jsonl, Status @ timestamp 0).
Then writes <out>.json, prints a summary and exits. No solver code is changed.

Run (SF, same inputs as run_both.sh):
  ./venv/bin/python3 scripts/rho_lkh/diag_step0_uninsertable.py --out outputs/rho_lkh_sf/diag_step0.json
"""
import argparse
import glob
import json
import os
import runpy
import sys
from pathlib import Path

from rtv_solver import lkh_step_solver
from rtv_solver.lkh_step_solver import LKHStepSolver, EPS
from rtv_solver.online_rtv_solver import OnlineRTVSolver
from rtv_solver.schema.payload_keys import PayloadKeys as K

ROOT = Path(__file__).resolve().parents[2]
SF_INPUT = "solutions/sf/manifests/sf_lodes1000_0608_seed42_v150_cap2_vstart_uniformroad_s42_road_solve.json"


def step0_unserved(run_dir):
    """Unserved ids of the Status record at timestamp 0 of a finished run (None if the file is missing)."""
    files = glob.glob(str(ROOT / run_dir / "*" / "*" / "assignment_data.jsonl")) + glob.glob(str(ROOT / run_dir / "*" / "assignment_data.jsonl"))
    if not files:
        return None
    for line in open(files[0]):
        d = json.loads(line)
        if d["message"] == "Status" and d["extra"]["timestamp"] == 0:
            return [str(x) for x in d["extra"]["status"]["unserved_requests"]]
    return None


def single_check(tt, v, r):
    """Request alone on vehicle v: returns None if feasible, else the first violated constraint."""
    if int(r[K.REQ_AMBULATORY]) > v["cap"]:
        return "capacity"
    pick, drop = int(r[K.REQ_PICKUP_PT]["node_id"]), int(r[K.REQ_DROPOFF_PT]["node_id"])
    t = max(v["t"] + tt[v["loc"]][pick], r[K.REQ_PICKUP_WINDOW_START])
    if t > r[K.REQ_PICKUP_WINDOW_END] + EPS:
        return "pickup_window"
    t = max(t + r[K.REQ_DWELL_PICKUP] + tt[pick][drop], r[K.REQ_DROPOFF_WINDOW_START])
    if t > r[K.REQ_DROPOFF_WINDOW_END] + EPS:
        return "dropoff_window"
    return None


def diagnose(solver, tt, depot_loc, vehicles, requests, routes, appended, out_path, ilp_dir, lkh_dir):
    clean = {k: [nd for nd in route if nd.get("req") not in appended] for k, route in routes.items()}
    n_dummy = {k: sum(1 for nd in route if nd["kind"] == "dummy") for k, route in clean.items()}
    empty = [k for k, route in clean.items() if len(route) == n_dummy[k]]
    nodes_by_req = {}
    for route in routes.values():
        for nd in route:
            if nd.get("req") in appended:
                nodes_by_req.setdefault(nd["req"], {})[nd["kind"]] = nd
    report = []
    for bid in sorted(appended, key=str):
        r = requests[bid]
        reasons = {}
        for v in vehicles:
            why = single_check(tt, v, r)
            reasons[why or "ok"] = reasons.get(why or "ok", 0) + 1
        ok_vehicles = [k for k, v in enumerate(vehicles) if single_check(tt, v, r) is None]
        ok_and_empty = [k for k in ok_vehicles if k in set(empty)]
        p, d = nodes_by_req[bid]["pick"], nodes_by_req[bid]["del"]
        feasible_positions = 0
        for k, route in clean.items():
            for i in range(n_dummy[k], len(route) + 1):
                for j in range(i, len(route) + 1):
                    cand = route[:i] + [p] + route[i:j] + [d] + route[j:]
                    if not solver._check_routes(tt, depot_loc, vehicles, requests, {k: cand}):
                        feasible_positions += 1
        pick = int(r[K.REQ_PICKUP_PT]["node_id"])
        earliest = min(v["t"] + tt[v["loc"]][pick] for v in vehicles)
        report.append({"req": bid, "single_vehicle_reasons": reasons, "n_single_ok": len(ok_vehicles),
                       "n_single_ok_and_vehicle_still_empty": len(ok_and_empty), "feasible_insert_positions_in_final_routes": feasible_positions,
                       "pickup_window": [r[K.REQ_PICKUP_WINDOW_START], r[K.REQ_PICKUP_WINDOW_END]],
                       "earliest_possible_arrival_at_pickup": earliest, "dropoff_window_end": r[K.REQ_DROPOFF_WINDOW_END]})
    ilp_un, lkh_un = step0_unserved(ilp_dir) if ilp_dir else None, step0_unserved(lkh_dir) if lkh_dir else None
    app_s = {str(b) for b in appended}
    summary = {"n_requests_step0": len(requests), "n_vehicles": len(vehicles), "n_appended": len(appended),
               "vehicles_with_empty_route_after_insertion": len(empty),
               "appended_with_no_single_feasible_vehicle": sum(1 for x in report if x["n_single_ok"] == 0),
               "appended_single_feasible_but_no_position_in_final_routes": sum(1 for x in report if x["n_single_ok"] > 0 and x["feasible_insert_positions_in_final_routes"] == 0),
               "appended_with_a_feasible_position_in_final_routes": sum(1 for x in report if x["feasible_insert_positions_in_final_routes"] > 0),
               "ilp_unserved_step0": ilp_un, "lkh_unserved_step0": lkh_un,
               "appended_that_ilp_leaves_unserved": sorted(app_s & set(ilp_un)) if ilp_un is not None else None,
               "lkh_unserved_not_appended": sorted(set(lkh_un) - app_s) if lkh_un is not None else None}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "per_request": report}, open(out_path, "w"), indent=2, default=str)
    print("\n=== step-0 diagnosis ===", flush=True)
    for k, val in summary.items():
        print(f"{k}: {val}", flush=True)
    print("\nper appended request (reasons per vehicle, #single-feasible, #feasible positions in final routes):", flush=True)
    for x in report:
        print(f"  req {x['req']}: {x['single_vehicle_reasons']} single_ok={x['n_single_ok']} positions={x['feasible_insert_positions_in_final_routes']} "
              f"pickup_window={x['pickup_window']} earliest_arrival={x['earliest_possible_arrival_at_pickup']:.0f}", flush=True)
    print(f"written {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/rho_lkh_sf/diag_step0.json")
    ap.add_argument("--input_file", default=SF_INPUT)
    ap.add_argument("--time_scale", type=int, default=10)
    ap.add_argument("--ilp_dir", default="outputs/rho_lkh_sf/ilp_local_seed42_bi900_ss450")
    ap.add_argument("--lkh_dir", default="outputs/rho_lkh_sf/lkh_wsdu_seed42_bi900_ss450")
    ap.add_argument("--max_cardinality", default="2")
    ap.add_argument("--ws_regret", action="store_true", help="2026-12-03: diagnose the regret insertion (LKHStepSolver ws_regret) instead of the sequential one")
    ap.add_argument("--rest", nargs=argparse.REMAINDER, default=[])
    a = ap.parse_args()
    lkh_step_solver.TIME_SCALE = a.time_scale

    orig_init = LKHStepSolver._initial_routes
    state = {"done": False}

    def wrapped(self, tt, depot_loc, vehicles, requests, nodes, pick_idx, del_idx, incumbent, kept_new):
        routes = orig_init(self, tt, depot_loc, vehicles, requests, nodes, pick_idx, del_idx, incumbent, kept_new)
        if not state["done"]:
            state["done"] = True
            diagnose(self, tt, depot_loc, vehicles, requests, routes, set(self._last_appended), a.out, a.ilp_dir, a.lkh_dir)
            os._exit(0)  # only step 0 is of interest; no LKH call, no further steps
        return routes

    LKHStepSolver._initial_routes = wrapped
    original = OnlineRTVSolver.solve_pdptw_rtv
    holder = {}

    def patched(self, payload, iteration=0, current_time=None):
        if "solver" not in holder:
            holder["solver"] = LKHStepSolver(self.config, ilp_step_fn=lambda p, it, current_time=None: original(self, p, it, current_time=current_time),
                                             runs=1, time_limit_s=10, max_drop_iters=10, seed=1, max_trials=10000, special=True,
                                             warm_start=True, drop_uninsertable=True, ws_regret=a.ws_regret)
        return holder["solver"].solve_pdptw_rtv(payload, iteration, current_time=current_time)

    OnlineRTVSolver.solve_pdptw_rtv = patched
    main_args = ["--mode", "offline", "--input_file", a.input_file, "--batch_interval", "900", "--step_size", "450",
                 "--max_cardinality", a.max_cardinality, "--rtv_timeout", "1800", "--seed", "42", "--return_depot", "False",
                 "--keep_active", "False", "--use_request_time_rule_filter", "False", "--output_dir", "rho_lkh_sf/diag_step0"]
    sys.argv = ["rtv_solver/main.py"] + (a.rest or main_args)
    runpy.run_module("rtv_solver.main", run_name="__main__")


if __name__ == "__main__":
    main()
