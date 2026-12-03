"""
2026-11-24: LKH-3 as the per-step optimizer inside RHO (user request "LKH im RHO-Schritt", rejection variant R1).

Replaces OnlineRTVSolver.solve_pdptw_rtv (RTV trips + Gurobi ILP) by one static PDPTW per rolling-horizon step,
solved with the LKH-3 binary (c4v4 fork, LKH-3.0.6 base, external_repos/LKH3). Same inputs/outputs as
solve_pdptw_rtv, so OfflineRTVSolver's loop, simulate_manifest and StatsParser are unchanged.

Mapping of the RHO step onto LKH's PDPTW (verified in LKH3/SRC/Penalty_PDPTW.c + ReadProblem.c: one depot, every
route starts at time 0 at the depot, every node must be visited, one capacity, one asymmetric cost matrix = travel time):
- vehicle k at (state.loc, state.location_dt_seconds): start node s_k, arc depot->s_k = 0, every other arc into s_k
  = BIG, time window [t_k, t_k]  -> each of the K routes starts with exactly one s_k.
- request already on board of vehicle k: dummy pickup at k's location (only reachable from s_k or another dummy of
  k, arc cost 0) paired with the real delivery -> load, precedence and vehicle are kept.
- active (accepted, not picked up) and new requests: normal pickup/delivery pairs.
- route end: arc to depot = travel time if RETURN_DEPOT (depot latest = state.end_time), else 0.
- integer costs: times scaled by TIME_SCALE; travel/service/earliest rounded UP, latest rounded DOWN, so an
  LKH-feasible plan is also feasible in real-valued time (checked again in Python anyway).

Rejection (LKH has none, every node must be visited) = R1 "iterativ streichen": solve with all requests, check the
plan in real time, drop the NEW requests involved in violations, re-solve; at most MAX_DROP_ITERS rounds. If only
active/boarded requests are violated, LKH fails, or the rounds run out -> fallback to the normal RTV-ILP step
(user decision 2026-11-24), counted in LKHStepStats.
"""
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field

from rtv_solver.handlers.network_handler import NetworkHandler
from rtv_solver.handlers.payload_parser import PayloadParser
from rtv_solver.schema.payload_keys import PayloadKeys
from rtv_solver.structure.vehicle_stop import VehicleStop

import logging
from rtv_solver.util.logger import BASIC_LOGGER

console_logger = logging.getLogger(BASIC_LOGGER)

# 2026-11-24: default binary built by the user from github.com/c4v4/LKH3 (make with -DCAVA_CUSTOM); override via env LKH_BIN
DEFAULT_LKH_BIN = "/Users/joni/Desktop/Masterarbeit/external_repos/LKH3/LKH"
TIME_SCALE = 100          # 0.01 time-unit resolution; C = cost * PRECISION(100) must stay < 2^31 in LKH
BIG = 1_000_000           # forbidden arc (scaled); > any Li&Lim horizon (<= ~3400 * 100) -> always a time-window violation
NO_LATEST = 1_000_000_000
EPS = 1e-6


@dataclass
class LKHStepStats:
    """2026-11-24: per-run counters for the LKH step (written by the driver script)."""
    steps: int = 0
    steps_lkh_ok: int = 0
    steps_fallback_ilp: int = 0
    fallback_reasons: dict = field(default_factory=dict)
    lkh_calls: int = 0
    lkh_time_s: float = 0.0
    dropped_requests: int = 0
    drop_iters_hist: dict = field(default_factory=dict)
    ws_new_inserted: int = 0     # 2026-11-30: warm start, new requests inserted feasibly into the initial tour (per LKH call)
    ws_new_appended: int = 0     # 2026-11-30: warm start, new requests without feasible position, appended at a route end
    dropped_uninsertable: int = 0  # 2026-12-01: part of dropped_requests that was removed by the drop_uninsertable rule
    # 2026-12-03: ilp_start diagnostic (user go): the ILP plan of the step is LKH's initial tour, LKH only re-routes. steps_fallback_ilp
    # then counts steps where the stored ILP plan was returned instead (LKH failed or its tour violated a constraint).
    ilp_start_steps: int = 0
    ilp_start_ilp_time_s: float = 0.0       # wall-clock of the ILP step calls (the LKH time is lkh_time_s)
    ilp_start_travel_ilp: float = 0.0       # sum over LKH steps of the route travel time of the ILP plan (time units, from vehicle position)
    ilp_start_travel_lkh: float = 0.0       # same for the LKH tour of those steps
    ilp_start_lkh_shorter_steps: int = 0    # steps where LKH's tour is shorter than the ILP plan by more than 1e-6


class LKHFailure(Exception):
    pass


def _ceil(x):
    return int(math.ceil(x * TIME_SCALE - 1e-9))


def _floor(x):
    return int(math.floor(x * TIME_SCALE + 1e-9))


class LKHStepSolver:
    def __init__(self, config, ilp_step_fn, runs=1, time_limit_s=10, max_drop_iters=10, seed=1, lkh_bin=None, keep_files_dir=None,
                 max_trials=None, special=False, warm_start=False, drop_uninsertable=False, ilp_start=False, ws_regret=False):
        self.config = config
        # 2026-12-03: ws_regret (user go after the cause analysis scripts/analysis/analyze_lkh_vs_ilp_sf_nyc.py): the greedy insertion of the warm start
        # (new requests in order of earliest pickup, cheapest feasible position) fills the few vehicles that can reach a request before that request is
        # placed (SF step 0: 11 of 114 uninsertable although each is feasible for 25-32 vehicles, scripts/rho_lkh/diag_step0_uninsertable.py).
        # True = regret insertion (Potvin & Rousseau 1993, Ropke & Pisinger 2006): per round insert the request with the largest difference between its
        # second-best and best vehicle (infinite if only one vehicle is feasible), so requests with few options go first. Default False = unchanged.
        if ws_regret and not warm_start:
            raise ValueError("ws_regret needs warm_start (it changes the insertion of the warm start)")
        self.ws_regret = ws_regret        # 2026-12-03: ilp_start (user go after the cause analysis scripts/analysis/analyze_lkh_vs_ilp_sf_nyc.py): with ws+drop_uninsertable
        # every LKH rejection comes from the greedy insertion of the warm start, so this diagnostic hands LKH the ILP plan of the step as
        # initial tour. The ILP decides which new requests are served, LKH only re-routes (cannot reject). Not a competitive solver (the ILP
        # runs every step); it answers whether the start or the LKH search is the problem. Default off.
        if ilp_start and (warm_start or drop_uninsertable):
            raise ValueError("ilp_start cannot be combined with warm_start / drop_uninsertable")
        self.ilp_start = ilp_start
        self._ilp_plan = None   # (driver_runs, status) of the ILP call of the current step, returned if LKH fails
        # 2026-12-01: after a violating LKH call drop only the new requests the warm start could not insert (user go).
        # Reason (NYC smoke diagnosis 2026-11-30): with appended requests LKH spreads the penalty over several requests and
        # R1 then also removes feasible ones. Note: the insertion heuristic then co-decides the rejections. Default off.
        if drop_uninsertable and not warm_start:
            raise ValueError("drop_uninsertable needs warm_start (the uninsertable requests come from its insertion)")
        self.drop_uninsertable = drop_uninsertable
        self._last_appended = set()
        # 2026-11-30: warm start (user go "als Flag testen"). LKH rebuilt every step from scratch and on NYC mostly did not
        # find a feasible plan for the committed requests although the current manifest plan was feasible. True = that plan
        # (+ cheapest feasible insertion of the new requests) is passed as INITIAL_TOUR_FILE. Default False = unchanged.
        self.warm_start = warm_start
        # 2026-11-24: LKH "SPECIAL" (ReadParameters.c: GAIN23=NO, KICKS=1, KICK_TYPE=4, MAX_SWAPS=0, MOVE_TYPE=5 SPECIAL,
        # POPULATION_SIZE=10). Without it lr208 steps kept split pickup/delivery pairs (penalty 2-5) even with 60 s;
        # with it all 5 failing steps were feasible in 10 s (outputs/rho_lkh/diag93_files). User go 2026-11-24.
        self.special = special
        # 2026-11-24: LKH default MAX_TRIALS = #nodes stopped before TIME_LIMIT and left precedence penalties
        # (lc101 smoke test, 7/34 steps fallback); user go for MAX_TRIALS=10000 so TIME_LIMIT binds. None = LKH default.
        self.max_trials = max_trials
        self.ilp_step_fn = ilp_step_fn          # original OnlineRTVSolver.solve_pdptw_rtv (bound), used as fallback
        self.runs = runs
        self.time_limit_s = time_limit_s
        self.max_drop_iters = max_drop_iters
        self.seed = seed
        self.lkh_bin = lkh_bin or os.environ.get("LKH_BIN", DEFAULT_LKH_BIN)
        self.keep_files_dir = keep_files_dir
        self.stats = LKHStepStats()
        if not os.path.isfile(self.lkh_bin):
            raise FileNotFoundError(f"LKH binary not found: {self.lkh_bin}")

    # ------------------------------------------------------------------ public
    def solve_pdptw_rtv(self, payload, iteration=0, current_time=None):
        self.stats.steps += 1
        self._ilp_plan = None
        try:
            result = self._solve_with_lkh(payload, iteration, current_time)
        except LKHFailure as e:
            reason = str(e).split(":")[0]
            self.stats.fallback_reasons[reason] = self.stats.fallback_reasons.get(reason, 0) + 1
            self.stats.steps_fallback_ilp += 1
            if self.ilp_start and self._ilp_plan is not None:  # 2026-12-03: the ILP already ran in this step, do not solve it a second time
                console_logger.warning(f"[LKH step] it={iteration} t={current_time}: stored ILP plan used ({e})")
                return self._ilp_plan
            console_logger.warning(f"[LKH step] it={iteration} t={current_time}: fallback to ILP ({e})")
            return self.ilp_step_fn(payload, iteration, current_time=current_time)
        self.stats.steps_lkh_ok += 1
        return result

    # ------------------------------------------------------------------ core
    def _solve_with_lkh(self, payload, iteration, current_time=None):
        tt = payload.get(PayloadKeys.TIME_MATRIX)
        if tt is None:
            raise LKHFailure("no_time_matrix: LKH step needs a precomputed travel_time_matrix")
        cfg = self.config
        # 2026-11-24: get_payload_object needs an initialized NetworkHandler (same call as solve_pdptw_rtv)
        NetworkHandler.init_from_payload(payload=payload, server_url=cfg.SERVER_URL)
        pobj =PayloadParser.get_payload_object(payload, dwell_pickup_default=cfg.DWELL_PICKUP,
                                                dwell_alight_default=cfg.DWELL_ALIGHT, online=True)
        boarded_ids = set(pobj.boarded_requests_keys)
        active_ids = set(pobj.active_requests_keys)
        requests = {r[PayloadKeys.REQ_BOOKING_ID]: r for r in pobj.requests}
        new_ids = [rid for rid in requests if rid not in boarded_ids and rid not in active_ids]

        vehicles = self._vehicle_states(pobj.driver_runs, requests, boarded_ids)
        depot_loc = int(payload[PayloadKeys.DEPOT]["node_id"])

        if self.ilp_start:  # 2026-12-03
            return self._solve_ilp_start(payload, iteration, current_time, pobj, tt, depot_loc, vehicles, requests, new_ids, active_ids)

        incumbent = self._incumbent_stops(pobj.driver_runs, requests) if self.warm_start else None  # 2026-11-30

        kept_new = list(new_ids)
        for drop_iter in range(self.max_drop_iters + 1):
            routes = self._run_lkh(tt, depot_loc, vehicles, requests, active_ids, kept_new, incumbent)
            violated = self._check_routes(tt, depot_loc, vehicles, requests, routes)
            if not violated:
                self.stats.drop_iters_hist[drop_iter] = self.stats.drop_iters_hist.get(drop_iter, 0) + 1
                break
            # 2026-12-01: drop_uninsertable first; without appended requests (or flag off) the R1 rule as before
            to_drop = self._last_appended & set(kept_new) if self.drop_uninsertable else set()
            if to_drop:
                self.stats.dropped_uninsertable += len(to_drop)
            else:
                to_drop = self._requests_to_drop(violated, routes, set(kept_new))
            if not to_drop:
                raise LKHFailure(f"committed_violation: only active/boarded requests violated ({sorted(violated)[:5]})")
            kept_new = [r for r in kept_new if r not in to_drop]
            self.stats.dropped_requests += len(to_drop)
        else:
            raise LKHFailure(f"drop_iters_exhausted: still infeasible after {self.max_drop_iters} rounds")

        return self._build_result(payload, pobj, tt, vehicles, requests, routes, new_ids, active_ids)

    # ------------------------------------------------------------------ ilp_start diagnostic (2026-12-03)
    def _solve_ilp_start(self, payload, iteration, current_time, pobj, tt, depot_loc, vehicles, requests, new_ids, active_ids):
        """ILP plan of this step = LKH initial tour. Requests the ILP did not plan stay unserved (LKH cannot reject); LKH re-routes
        the planned ones with MAX_TRIALS/TIME_LIMIT as usual. One LKH call, no drop rounds: a feasible start gives a feasible tour,
        otherwise LKHFailure and the stored ILP plan is returned by solve_pdptw_rtv."""
        t0 = time.time()
        self._ilp_plan = self.ilp_step_fn(payload, iteration, current_time=current_time)
        self.stats.ilp_start_ilp_time_s += time.time() - t0
        ilp_driver_runs = self._ilp_plan[0]
        incumbent = self._incumbent_stops(ilp_driver_runs, requests)
        planned = {bid for stops in incumbent for kind, bid in stops if kind == "pick"}
        kept_new = [r for r in new_ids if r in planned]
        active_planned = [r for r in active_ids if r in planned]  # without KEEP_ACTIVE the ILP may unassign an active request
        if not any(incumbent):
            return self._ilp_plan  # nothing to route
        self.stats.ilp_start_steps += 1
        routes = self._run_lkh(tt, depot_loc, vehicles, requests, active_planned, kept_new, incumbent, insert_new=False)
        violated = self._check_routes(tt, depot_loc, vehicles, requests, routes)
        if violated:
            raise LKHFailure(f"ilp_start_violation: LKH tour violates {sorted(violated)[:5]}")
        # route travel time (time units, from the vehicle position, without the depot leg) of the ILP plan vs the LKH tour
        loc_of = lambda kind, bid: int(requests[bid][PayloadKeys.REQ_PICKUP_PT if kind == "pick" else PayloadKeys.REQ_DROPOFF_PT]["node_id"])
        travel_ilp = travel_lkh = 0.0
        for k, v in enumerate(vehicles):
            loc = v["loc"]
            for kind, bid in incumbent[k]:
                travel_ilp += tt[loc][loc_of(kind, bid)]
                loc = loc_of(kind, bid)
            loc = v["loc"]
            for nd in routes[k]:
                if nd["kind"] != "dummy":
                    travel_lkh += tt[loc][nd["loc"]]
                    loc = nd["loc"]
        self.stats.ilp_start_travel_ilp += travel_ilp
        self.stats.ilp_start_travel_lkh += travel_lkh
        self.stats.ilp_start_lkh_shorter_steps += int(travel_lkh < travel_ilp - 1e-6)
        return self._build_result(payload, pobj, tt, vehicles, requests, routes, new_ids, active_ids)

    # ------------------------------------------------------------------ vehicles
    def _vehicle_states(self, driver_runs, requests, boarded_ids):
        vehicles = []
        for dr in driver_runs:
            st = dr[PayloadKeys.DRIVER_STATE]
            serviced = st[PayloadKeys.DRIVER_STATE_LOC_SERV]
            onboard = []
            for stop in dr[PayloadKeys.DRIVER_MANIFEST]:
                bid = stop[PayloadKeys.MANIFEST_BOOKING_ID]
                if stop[PayloadKeys.MANIFEST_ACTION] == VehicleStop.ACT_PICKUP and stop[PayloadKeys.MANIFEST_ORDER] <= serviced and bid in boarded_ids:
                    onboard.append(bid)
            if st.get(PayloadKeys.DRIVER_STATE_WC_CAP, 0):
                raise LKHFailure("wc_capacity: LKH mapping supports one capacity dimension (am) only")
            vehicles.append({
                "run_id": int(st[PayloadKeys.DRIVER_STATE_RUN_ID]),
                "loc": int(st[PayloadKeys.DRIVER_STATE_LOC]["node_id"]),
                "t": float(st[PayloadKeys.DRIVER_STATE_DT_SEC]),
                "cap": int(st[PayloadKeys.DRIVER_STATE_AM_CAP]),
                "end": float(st[PayloadKeys.DRIVER_STATE_END_TIME]),
                "onboard": onboard,
            })
        caps = {v["cap"] for v in vehicles}
        if len(caps) != 1:
            raise LKHFailure(f"heterogeneous_capacity: {caps}")
        for r in requests.values():
            if r.get(PayloadKeys.REQ_WHEELCHAIR, 0):
                raise LKHFailure("wc_demand: wheelchair demand not supported")
        return vehicles

    # ------------------------------------------------------------------ warm start (2026-11-30)
    def _incumbent_stops(self, driver_runs, requests):
        """Per vehicle the not-yet-serviced stops of the current manifest as (kind, booking_id)."""
        incumbent = []
        for dr in driver_runs:
            serviced = dr[PayloadKeys.DRIVER_STATE][PayloadKeys.DRIVER_STATE_LOC_SERV]
            rem = sorted((s for s in dr[PayloadKeys.DRIVER_MANIFEST] if s[PayloadKeys.MANIFEST_ORDER] > serviced),
                         key=lambda s: s[PayloadKeys.MANIFEST_ORDER])
            stops = []
            for s in rem:
                bid = s[PayloadKeys.MANIFEST_BOOKING_ID]
                if bid not in requests:
                    raise LKHFailure(f"warm_start_unknown_request: {bid}")
                stops.append(("pick" if s[PayloadKeys.MANIFEST_ACTION] == VehicleStop.ACT_PICKUP else "del", bid))
            incumbent.append(stops)
        return incumbent

    def _initial_routes(self, tt, depot_loc, vehicles, requests, nodes, pick_idx, del_idx, incumbent, kept_new):
        """Current plan (dummies of boarded requests first) + new requests by cheapest feasible insertion (added travel
        time, order of earliest pickup). A new request without feasible position is appended to the shortest route, LKH
        then has to repair it or the R1 rule drops it."""
        routes, n_dummy = {}, {}
        for k in range(len(vehicles)):
            dummies = [nd for nd in nodes if nd["kind"] == "dummy" and nd["veh"] == k]
            n_dummy[k] = len(dummies)
            routes[k] = dummies + [nodes[(pick_idx if kind == "pick" else del_idx)[bid] - 1] for kind, bid in incumbent[k]]

        def travel(k, route):
            loc, total = vehicles[k]["loc"], 0.0
            for nd in route:
                total += tt[loc][nd["loc"]]
                loc = nd["loc"]
            return total

        appended = []
        order = sorted(kept_new, key=lambda b: (requests[b][PayloadKeys.REQ_PICKUP_WINDOW_START], str(b)))
        if not self.ws_regret:
            for bid in order:
                p, d = nodes[pick_idx[bid] - 1], nodes[del_idx[bid] - 1]
                best = None
                for k, route in routes.items():
                    base = travel(k, route)
                    for i in range(n_dummy[k], len(route) + 1):
                        for j in range(i, len(route) + 1):
                            cand = route[:i] + [p] + route[i:j] + [d] + route[j:]
                            delta = travel(k, cand) - base
                            if (best is None or delta < best[0]) and not self._check_routes(tt, depot_loc, vehicles, requests, {k: cand}):
                                best = (delta, k, cand)
                if best is None:
                    appended.append((p, d))
                else:
                    routes[best[1]] = best[2]
                    self.stats.ws_new_inserted += 1
        else:
            # 2026-12-03: regret insertion, see __init__. best_in(bid, k) = cheapest feasible insertion of bid into vehicle k's current route (or None).
            def best_in(bid, k):
                p, d = nodes[pick_idx[bid] - 1], nodes[del_idx[bid] - 1]
                route, best = routes[k], None
                base = travel(k, route)
                for i in range(n_dummy[k], len(route) + 1):
                    for j in range(i, len(route) + 1):
                        cand = route[:i] + [p] + route[i:j] + [d] + route[j:]
                        delta = travel(k, cand) - base
                        if (best is None or delta < best[0]) and not self._check_routes(tt, depot_loc, vehicles, requests, {k: cand}):
                            best = (delta, cand)
                return best
            pending = list(order)
            options = {bid: {k: best_in(bid, k) for k in routes} for bid in pending}   # bid -> vehicle -> (delta, route) or None
            while pending:
                # a request without any feasible vehicle stays without one (adding stops only delays): append it like the greedy path
                for bid in [b for b in pending if all(v is None for v in options[b].values())]:
                    appended.append((nodes[pick_idx[bid] - 1], nodes[del_idx[bid] - 1]))
                    pending.remove(bid)
                if not pending:
                    break
                choice = None
                for bid in pending:
                    deltas = sorted(v[0] for v in options[bid].values() if v is not None)
                    regret = (deltas[1] - deltas[0]) if len(deltas) > 1 else math.inf
                    key = (regret, -deltas[0])   # largest regret first, ties: cheaper insertion first
                    if choice is None or key > choice[0]:
                        choice = (key, bid)
                bid = choice[1]
                k = min((k for k, v in options[bid].items() if v is not None), key=lambda k: options[bid][k][0])
                routes[k] = options[bid][k][1]
                self.stats.ws_new_inserted += 1
                pending.remove(bid)
                for b in pending:   # only vehicle k changed
                    options[b][k] = best_in(b, k)
        self._last_appended = {p["req"] for p, _ in appended}  # 2026-12-01: for drop_uninsertable
        for p, d in appended:
            k = min(routes, key=lambda k: (len(routes[k]), travel(k, routes[k])))
            routes[k] = routes[k] + [p, d]
            self.stats.ws_new_appended += 1
        return routes

    @staticmethod
    def _write_initial_tour(path, nodes, routes):
        """LKH tour format: ids 1..n plus depot copies n+1..n+K-1 (one per additional route), start node s_k = id 2+k."""
        n, K = len(nodes), len(routes)
        node_id = {id(nd): i for i, nd in enumerate(nodes, start=1)}
        ids = []
        for k in range(K):
            ids += [1 if k == 0 else n + k, 2 + k] + [node_id[id(nd)] for nd in routes[k]]
        if len(ids) != n + K - 1 or len(set(ids)) != len(ids):
            raise LKHFailure(f"warm_start_incomplete: {len(set(ids))} distinct ids for {n + K - 1} tour positions")
        with open(path, "w") as f:
            f.write(f"TYPE : TOUR\nDIMENSION : {n + K - 1}\nTOUR_SECTION\n" + "\n".join(map(str, ids)) + "\n-1\nEOF\n")

    # ------------------------------------------------------------------ LKH I/O
    def _run_lkh(self, tt, depot_loc, vehicles, requests, active_ids, kept_new, incumbent=None, insert_new=True):
        K = len(vehicles)
        nodes = [{"kind": "depot", "loc": depot_loc}]                                   # LKH id 1
        for k, v in enumerate(vehicles):
            nodes.append({"kind": "start", "veh": k, "loc": v["loc"]})
        for k, v in enumerate(vehicles):
            for bid in v["onboard"]:
                r = requests[bid]
                nodes.append({"kind": "dummy", "veh": k, "loc": v["loc"], "req": bid})
                nodes.append({"kind": "del", "req": bid, "loc": int(r[PayloadKeys.REQ_DROPOFF_PT]["node_id"])})
        for bid in list(active_ids) + list(kept_new):
            r = requests[bid]
            nodes.append({"kind": "pick", "req": bid, "loc": int(r[PayloadKeys.REQ_PICKUP_PT]["node_id"])})
            nodes.append({"kind": "del", "req": bid, "loc": int(r[PayloadKeys.REQ_DROPOFF_PT]["node_id"])})
        n = len(nodes)
        pick_idx, del_idx = {}, {}
        for i, nd in enumerate(nodes, start=1):
            if nd["kind"] in ("pick", "dummy"):
                pick_idx[nd["req"]] = i
            elif nd["kind"] == "del":
                del_idx[nd["req"]] = i

        ret = self.config.RETURN_DEPOT
        ends = {v["end"] for v in vehicles}
        depot_latest = _floor(min(ends)) if ret else NO_LATEST

        rows = []
        for i, a in enumerate(nodes):
            row = []
            for j, b in enumerate(nodes):
                if i == j:
                    c = 0
                elif b["kind"] == "depot":
                    c = _ceil(tt[a["loc"]][depot_loc]) if (ret and a["kind"] != "depot") else 0
                elif b["kind"] == "start":
                    c = 0 if a["kind"] == "depot" else BIG
                elif b["kind"] == "dummy":
                    c = 0 if (a["kind"] in ("start", "dummy") and a.get("veh") == b["veh"]) else BIG
                elif a["kind"] == "depot":
                    c = BIG
                else:
                    c = _ceil(tt[a["loc"]][b["loc"]])
                row.append(c)
            rows.append(row)

        pd_lines = []
        for i, nd in enumerate(nodes, start=1):
            kind = nd["kind"]
            if kind == "depot":
                pd_lines.append(f"{i} 0 0 {depot_latest} 0 0 0")
            elif kind == "start":
                t = _ceil(vehicles[nd["veh"]]["t"])
                pd_lines.append(f"{i} 0 {t} {t} 0 0 0")
            elif kind == "dummy":
                r = requests[nd["req"]]
                t = _ceil(vehicles[nd["veh"]]["t"])
                pd_lines.append(f"{i} {int(r[PayloadKeys.REQ_AMBULATORY])} 0 {t} 0 0 {del_idx[nd['req']]}")
            elif kind == "pick":
                r = requests[nd["req"]]
                pd_lines.append(f"{i} {int(r[PayloadKeys.REQ_AMBULATORY])} {_ceil(r[PayloadKeys.REQ_PICKUP_WINDOW_START])} "
                                f"{_floor(r[PayloadKeys.REQ_PICKUP_WINDOW_END])} {_ceil(r[PayloadKeys.REQ_DWELL_PICKUP])} 0 {del_idx[nd['req']]}")
            else:  # del
                r = requests[nd["req"]]
                pd_lines.append(f"{i} {-int(r[PayloadKeys.REQ_AMBULATORY])} {_ceil(r[PayloadKeys.REQ_DROPOFF_WINDOW_START])} "
                                f"{_floor(r[PayloadKeys.REQ_DROPOFF_WINDOW_END])} {_ceil(r[PayloadKeys.REQ_DWELL_ALIGHT])} {pick_idx[nd['req']]} 0")

        workdir = tempfile.mkdtemp(prefix="lkh_step_")
        prob, par, tour = (os.path.join(workdir, f) for f in ("step.pdptw", "step.par", "step.tour"))
        with open(prob, "w") as f:
            f.write(f"NAME : rho_step\nTYPE : PDPTW\nDIMENSION : {n}\nVEHICLES : {K}\nCAPACITY : {vehicles[0]['cap']}\n"
                    "EDGE_WEIGHT_TYPE : EXPLICIT\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\nEDGE_WEIGHT_SECTION\n")
            for row in rows:
                f.write(" ".join(map(str, row)) + "\n")
            f.write("PICKUP_AND_DELIVERY_SECTION\n" + "\n".join(pd_lines) + "\nDEPOT_SECTION\n1\n-1\nEOF\n")
        with open(par, "w") as f:
            f.write(f"PROBLEM_FILE = {prob}\nMTSP_SOLUTION_FILE = {tour}\nRUNS = {self.runs}\nTIME_LIMIT = {self.time_limit_s}\n"
                    f"SEED = {self.seed}\nTRACE_LEVEL = 0\n")
            if self.max_trials is not None:
                f.write(f"MAX_TRIALS = {self.max_trials}\n")
            if self.special:
                f.write("SPECIAL\n")
            if incumbent is not None:  # 2026-11-30: warm start
                init = os.path.join(workdir, "initial.tour")
                # 2026-12-03: insert_new=False (ilp_start) = the incumbent already contains the new requests, nothing to insert
                self._write_initial_tour(init, nodes, self._initial_routes(tt, depot_loc, vehicles, requests, nodes,
                                                                           pick_idx, del_idx, incumbent, kept_new if insert_new else []))
                f.write(f"INITIAL_TOUR_FILE = {init}\n")
        t0 = time.time()
        try:
            proc = subprocess.run([self.lkh_bin, par], capture_output=True, text=True, timeout=self.time_limit_s * 10 + 120)
        except subprocess.TimeoutExpired:
            raise LKHFailure("lkh_timeout: subprocess timeout")
        finally:
            self.stats.lkh_calls += 1
            self.stats.lkh_time_s += time.time() - t0
        if proc.returncode != 0 or not os.path.isfile(tour):
            tail = (proc.stdout + proc.stderr)[-500:]
            if self.keep_files_dir is None:
                shutil.rmtree(workdir, ignore_errors=True)
            raise LKHFailure(f"lkh_error: rc={proc.returncode} {tail}")
        # 2026-11-24: read MTSP_SOLUTION_FILE, not TOUR_FILE - WriteTour.c skips writing when the best tour still has
        # penalty > 0 (and MTSP_OBJECTIVE unset), but R1 needs exactly those infeasible tours to find what to drop.
        # Format (MTSP_WriteSolution.c): header line, salesmen line, then one route per line "1 a b ... 1 (#size) Cost: c".
        ids = []
        with open(tour) as f:
            lines = f.read().splitlines()[2:]
        for line in lines:
            route_part = line.split("(#")[0].split()
            if not route_part:
                continue
            ids.extend(int(x) for x in route_part[:-1])  # drop the closing depot id; next line starts with it
        if self.keep_files_dir:
            os.makedirs(self.keep_files_dir, exist_ok=True)
            dst = os.path.join(self.keep_files_dir, f"step_{self.stats.lkh_calls:04d}")
            shutil.copytree(workdir, dst, dirs_exist_ok=True)
        shutil.rmtree(workdir, ignore_errors=True)
        return self._split_routes(ids, nodes, K)

    @staticmethod
    def _split_routes(ids, nodes, K):
        """Tour over ids 1..n plus depot copies n+1..n+K-1 -> {vehicle k: [node dicts after s_k]}."""
        n = len(nodes)
        is_depot = lambda x: x == 1 or x > n
        if not ids or not any(is_depot(x) for x in ids):
            raise LKHFailure("bad_tour: no depot in tour")
        start = next(i for i, x in enumerate(ids) if is_depot(x))
        seq = ids[start:] + ids[:start]
        raw, cur = [], None
        for x in seq:
            if is_depot(x):
                if cur is not None:
                    raw.append(cur)
                cur = []
            else:
                cur.append(nodes[x - 1])
        raw.append(cur)
        raw = [r for r in raw if r]
        # orientation: every route must start with its start node; if they all end with one, the tour is reversed
        if raw and all(r[-1]["kind"] == "start" for r in raw) and not all(r[0]["kind"] == "start" for r in raw):
            raw = [list(reversed(r)) for r in raw]
        routes = {}
        for r in raw:
            if r[0]["kind"] != "start" or sum(nd["kind"] == "start" for nd in r) != 1:
                raise LKHFailure("bad_tour: route does not start with exactly one vehicle start node")
            routes[r[0]["veh"]] = r[1:]
        if len(routes) != K:
            raise LKHFailure(f"bad_tour: {len(routes)} routes for {K} vehicles")
        return routes

    # ------------------------------------------------------------------ real-time check
    def _check_routes(self, tt, depot_loc, vehicles, requests, routes):
        """Re-evaluate each route in real-valued time. Returns set of request ids involved in a violation."""
        violated = set()
        for k, route in routes.items():
            v = vehicles[k]
            t, loc = v["t"], v["loc"]
            load = sum(int(requests[b][PayloadKeys.REQ_AMBULATORY]) for b in v["onboard"])
            seen_pick = set(v["onboard"])
            for nd in route:
                if nd["kind"] == "dummy":
                    if nd["veh"] != k or loc != v["loc"]:
                        violated.add(nd["req"])
                    continue
                if nd["kind"] == "start" or nd["kind"] == "depot":
                    violated.add(-1)
                    continue
                r = requests[nd["req"]]
                t += tt[loc][nd["loc"]]
                loc = nd["loc"]
                if nd["kind"] == "pick":
                    t = max(t, r[PayloadKeys.REQ_PICKUP_WINDOW_START])
                    if t > r[PayloadKeys.REQ_PICKUP_WINDOW_END] + EPS:
                        violated.add(nd["req"])
                    t += r[PayloadKeys.REQ_DWELL_PICKUP]
                    load += int(r[PayloadKeys.REQ_AMBULATORY])
                    seen_pick.add(nd["req"])
                    if load > v["cap"]:
                        violated.add(nd["req"])
                else:
                    t = max(t, r[PayloadKeys.REQ_DROPOFF_WINDOW_START])
                    if t > r[PayloadKeys.REQ_DROPOFF_WINDOW_END] + EPS or nd["req"] not in seen_pick:
                        violated.add(nd["req"])
                    t += r[PayloadKeys.REQ_DWELL_ALIGHT]
                    load -= int(r[PayloadKeys.REQ_AMBULATORY])
            if self.config.RETURN_DEPOT and route and t + tt[loc][depot_loc] > v["end"] + EPS:
                violated.add(route[-1].get("req", -1))
        return violated

    @staticmethod
    def _requests_to_drop(violated, routes, new_set):
        drop = {r for r in violated if r in new_set}
        if drop:
            return drop
        # only committed requests violated: drop the new requests that share a route with a violation
        for route in routes.values():
            reqs = {nd.get("req") for nd in route}
            if reqs & violated:
                drop |= (reqs & new_set)
        return drop

    # ------------------------------------------------------------------ manifests
    def _build_result(self, payload, pobj, tt, vehicles, requests, routes, new_ids, active_ids):
        from rtv_solver.online_rtv_solver import OnlineRTVSolver
        assignment = {}
        updated = []
        by_run = {v["run_id"]: k for k, v in enumerate(vehicles)}
        for dr in pobj.driver_runs:
            st = dr[PayloadKeys.DRIVER_STATE]
            k = by_run[int(st[PayloadKeys.DRIVER_STATE_RUN_ID])]
            v = vehicles[k]
            serviced = st[PayloadKeys.DRIVER_STATE_LOC_SERV]
            manifest = list(dr[PayloadKeys.DRIVER_MANIFEST][:serviced])
            order = serviced
            t, loc = v["t"], v["loc"]
            for nd in routes[k]:
                if nd["kind"] == "dummy":
                    continue
                r = requests[nd["req"]]
                is_pick = nd["kind"] == "pick"
                tws = r[PayloadKeys.REQ_PICKUP_WINDOW_START] if is_pick else r[PayloadKeys.REQ_DROPOFF_WINDOW_START]
                twe = r[PayloadKeys.REQ_PICKUP_WINDOW_END] if is_pick else r[PayloadKeys.REQ_DROPOFF_WINDOW_END]
                dwell = r[PayloadKeys.REQ_DWELL_PICKUP] if is_pick else r[PayloadKeys.REQ_DWELL_ALIGHT]
                pt = r[PayloadKeys.REQ_PICKUP_PT] if is_pick else r[PayloadKeys.REQ_DROPOFF_PT]
                t = max(t + tt[loc][nd["loc"]], tws)   # same rule as VehicleHandler.get_manifest
                loc = nd["loc"]
                order += 1
                manifest.append({
                    PayloadKeys.MANIFEST_RUN_ID: v["run_id"],
                    PayloadKeys.MANIFEST_BOOKING_ID: nd["req"],
                    PayloadKeys.MANIFEST_ORDER: order,
                    PayloadKeys.MANIFEST_ACTION: VehicleStop.ACT_PICKUP if is_pick else VehicleStop.ACT_DROPOFF,
                    PayloadKeys.MANIFEST_LOC: {"lat": pt["lat"], "lon": pt["lon"], "node_id": pt["node_id"]},
                    PayloadKeys.MANIFEST_SCHED_TIME: t,
                    PayloadKeys.MANIFEST_AMBULATORY: r[PayloadKeys.REQ_AMBULATORY],
                    PayloadKeys.MANIFEST_WHEELCHAIR: r.get(PayloadKeys.REQ_WHEELCHAIR, 0),
                    PayloadKeys.MANIFEST_TIME_WINDOW_START: tws,
                    PayloadKeys.MANIFEST_TIME_WINDOW_END: twe,
                    PayloadKeys.MANIFEST_DWELL: dwell,
                })
                t += dwell
                if is_pick:
                    assignment[nd["req"]] = v["run_id"]
            new_state = dict(st)
            new_state[PayloadKeys.DRIVER_STATE_T_LOCS] = len(manifest)
            updated.append({PayloadKeys.DRIVER_STATE: new_state, PayloadKeys.DRIVER_MANIFEST: manifest})

        unserved = set(new_ids) | set(active_ids)
        unserved -= set(assignment)
        OnlineRTVSolver._check_consistency_of_manifests(payload[PayloadKeys.DRIVERS], updated, unserved,
                                                        payload[PayloadKeys.REQUESTS],
                                                        keep_active=self.config.KEEP_ACTIVE,
                                                        return_depot=self.config.RETURN_DEPOT)
        return updated, {PayloadKeys.STATS_ASSIGNED: assignment, PayloadKeys.STATS_UNSERVED: list(unserved)}
