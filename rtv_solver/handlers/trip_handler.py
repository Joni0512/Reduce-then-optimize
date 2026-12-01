import itertools
import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass

from rtv_solver.structure.trip_insertion_plan import TripInsertionPlan
from rtv_solver.structure.trip import Trip
from rtv_solver.structure.shared_trip import SharedTrip
from rtv_solver.structure.trip_cost import TripCost
from rtv_solver.structure.request import Request
from rtv_solver.structure.config import Config
from rtv_solver.structure.vehicle import Vehicle

from rtv_solver.handlers.vehicle_handler import VehicleHandler
from rtv_solver.handlers.network_handler import NetworkHandler
from rtv_solver.pipeline.request_graph_pruner import RequestGraphPruner
from rtv_solver.pipeline.request_pruner import RequestPruner, time_rule_filter_requests  # 2026-07-14: request-only pruner, runs before RequestGraphPruner; 2026-11-05: + no-learning time-rule filter


from rtv_solver.util.logger import BASIC_LOGGER, DATA_LOGGER
import logging

console_logger = logging.getLogger(BASIC_LOGGER)
data_logger = logging.getLogger(DATA_LOGGER)


class RTVTimeoutError(Exception):
    """Raised when RTV generation exceeds the configured timeout"""
    pass


class TripHandler:
    """"
    TripHandler handles the generation of RTV combinations and eventually solves 

    The following items are tracked under class level to enable multiprocessing.\n
    TripHandler.tripCosts = []\n
    TripHandler.shared_trips_to_create []
    """
    def __init__(self,
                 vehicles: dict[int, Vehicle],
                 requests: list[Request],
                 active_requests: dict[float, Request],
                 iteration: int,
                 config: 'Config',
                 current_time: float = None):  # 2026-07-14: added for RequestPruner, optional/backward-compatible
        self.config = config
        self.vehicles = vehicles
        self.requests = requests
        self.active_requests = active_requests
        self.iteration = iteration
        self.current_time = current_time  # 2026-07-14: needed by RequestPruner's urgency force-keep rule
        # new pruning logic
        self.allowed_request_pairs = None
        self.request_graph_pruning_stats = None
        self.request_pruning_stats = None  # 2026-07-14: request-only pruner stats, see run()
        self._deferred_request_pruner = None  # 2026-11-19: pruner that needs the single-trip costs (cand features), applied inside run() after them

        self.trips: list[Trip] = []     # basically collects all the tripCost objects for the feasible trips that are generated
        self.ondemand_only_trip_map = {}    # {request_id: trip_id}
        self.shared_trips_map = {}          # {cardinality: [shared_trip_id]}
        # vehicle<>trip mapping helper
        self.vehicle_to_trips_cost_map = {} # {vehicle_id: [trip_cost_index]}
        self.trip_to_vehicle_cost_map = {}  # {trip_id: [trip_cost_index]}
        
    def run(self) -> tuple[dict, list[Trip], list[TripCost], dict, dict]:
        """
        Run trip generation: on-demand trips, trip costs, shared trips,
        Logs time spent on RTV generation.
        On timeout, returns whatever partial results were computed rather than raising.
        """
        self.starting_time = time.time()

        # 2026-07-14: Request-only pruning (RequestPruner).
        # Runs BEFORE the request-graph (pair) pruner below, on the full
        # active-request set - reduces self.requests itself, so both
        # generate_ondemand_only_trips and the pair pruner's graph
        # construction downstream work on the smaller set. Requests that
        # aren't kept are NOT rejected - they simply aren't passed to trip
        # generation this iteration; they remain in the caller's request
        # state (see RequestHandler) and can be picked up again next window.
        if self.config.USE_REQUEST_PRUNER:
            if self.current_time is None:
                raise ValueError(
                    "USE_REQUEST_PRUNER is enabled but no current_time was "
                    "provided to TripHandler - RequestPruner needs it for "
                    "its urgency force-keep rule. Pass current_time through "
                    "OnlineRTVSolver.solve_pdptw_rtv(..., current_time=...)."
                )

            request_pruner = RequestPruner(
                model_path=self.config.REQUEST_PRUNER_MODEL_PATH,
                threshold=self.config.REQUEST_PRUNER_THRESHOLD,
                urgent_slack_seconds=self.config.STEP_SIZE,  # see request_pruner.py for why STEP_SIZE, not BATCH_INTERVAL
                min_retention_fraction=self.config.REQUEST_PRUNER_MIN_RETENTION_FRACTION,
                geographic=self.config.REQUEST_PRUNER_GEOGRAPHIC,
            )

            # 2026-07-16: active_requests must be force-kept too, not just
            # urgent ones - see request_pruner.py's module docstring. Found
            # by running USE_REQUEST_PRUNER through the COAML/OPT path on
            # lc208: an already-committed request (id 19) got pruned because
            # it wasn't urgent, and the downstream KEEP_ACTIVE consistency
            # check crashed with ManifestConsistencyError since that request
            # never got a chance to be constrained into the ILP at all.
            # 2026-11-19: a pruner trained WITH the vehicle-related candidate features (checkpoint feature names start with "cand_", see
            # request_pruner_dataset_builder_cand.py) needs the single-request trip costs of this window, which only exist after
            # generate_ondemand_only_trips + generate_trip_costs -> its filtering is deferred to that point (inside the try block below,
            # _apply_deferred_request_pruner). All other pruners keep the old behaviour (filter here, before any trip is built).
            if request_pruner.needs_candidate_features():
                self._deferred_request_pruner = request_pruner
            else:
                self.requests, self.request_pruning_stats = request_pruner.filter_requests(
                    requests=self.requests,
                    current_time=self.current_time,
                    num_vehicles=len(self.vehicles),
                    active_request_ids=set(self.active_requests.keys()),
                )

                console_logger.info(
                    f"Request pruner: kept {self.request_pruning_stats['num_kept_total']}/"
                    f"{self.request_pruning_stats['num_requests_total']} requests "
                    f"({self.request_pruning_stats['num_force_kept_active']} force-kept as active, "
                    f"{self.request_pruning_stats['num_force_kept_urgent']} force-kept as urgent, "
                    f"{self.request_pruning_stats['num_pruned']} pruned)"
                )

        # 2026-11-05: no-learning request filter (request_pruner.time_rule_filter_requests), same place and
        # same deferral semantics as the RequestPruner above (filtered requests stay in the caller's state,
        # they are not rejected). Exclusive with USE_REQUEST_PRUNER so the two never stack.
        if self.config.USE_REQUEST_TIME_RULE_FILTER:
            if self.config.USE_REQUEST_PRUNER:
                raise ValueError("USE_REQUEST_TIME_RULE_FILTER and USE_REQUEST_PRUNER are mutually exclusive.")
            if self.current_time is None:
                raise ValueError(
                    "USE_REQUEST_TIME_RULE_FILTER is enabled but no current_time was provided to TripHandler."
                )
            # 2026-11-18: TIME_RULE_DEFER_ACTIVE only works with KEEP_ACTIVE=False (manifest consistency check, see Config)
            if self.config.TIME_RULE_DEFER_ACTIVE and self.config.KEEP_ACTIVE:
                raise ValueError("TIME_RULE_DEFER_ACTIVE requires KEEP_ACTIVE=False.")
            self.requests, self.request_pruning_stats = time_rule_filter_requests(
                requests=self.requests,
                current_time=self.current_time,
                step_size=self.config.STEP_SIZE,
                active_request_ids=set(self.active_requests.keys()),
                defer_active=self.config.TIME_RULE_DEFER_ACTIVE,
            )
            # 2026-11-18: the log line keeps its format (rho_window_times.py parses "kept a/b requests"); the extra
            # fields only add info for the defer_active variant
            console_logger.info(
                f"Request time-rule filter: kept {self.request_pruning_stats['num_kept_total']}/"
                f"{self.request_pruning_stats['num_requests_total']} requests "
                f"({self.request_pruning_stats['num_force_kept_active']} active, "
                f"{self.request_pruning_stats['num_pruned']} deferred)"
                + (f" [defer_active: {self.request_pruning_stats['num_active_deferred']} of "
                   f"{self.request_pruning_stats['num_active_total']} assigned requests deferred]"
                   if self.config.TIME_RULE_DEFER_ACTIVE else "")
            )

        # Request graph pruning:
        # Use the trained GNN to predict which request-request pairs are likely
        # to appear together in feasible trips. Only these pairs are considered
        # during shared trip generation, reducing the combinatorial search space.
        if self.config.USE_REQUEST_GRAPH_PRUNER:

            pruner = RequestGraphPruner(
                model_path=self.config.REQUEST_GRAPH_MODEL_PATH,
                threshold=self.config.REQUEST_GRAPH_THRESHOLD,
                num_layers=self.config.REQUEST_GRAPH_NUM_LAYERS,
                geographic=self.config.REQUEST_GRAPH_GEOGRAPHIC,
            )

            (
                self.allowed_request_pairs,
                self.request_graph_pruning_stats,
            ) = pruner.build_allowed_pairs(
                self.requests
            )

            console_logger.info(
                f"Allowed request pairs: "
                f"{len(self.allowed_request_pairs)}"
                f" / {self.request_graph_pruning_stats['num_edges_total']} candidate pairs"
                f" (edge_reduction={self.request_graph_pruning_stats['edge_reduction']:.4f})"
            )
                # TODO FIXME this does not count active vehicles # goal: if there is no more active vehicles, one can skip the iteration (major benefit for wilson)
        try:
            self.generate_ondemand_only_trips(self.requests, self.iteration)
            self.generate_trip_costs(self.vehicles, self.config.MAX_THREAD_CNT, 0)
            # 2026-11-19: Request Pruner with vehicle-related candidate features: filter now that the single-trip costs exist, drop the pruned requests' trips/costs
            if self._deferred_request_pruner is not None:
                self._apply_deferred_request_pruner()
            # 2026-11-19: optional no-learning (request, vehicle) edge filter on the single-trip costs, before the shared trips are built (see Config.USE_VEHICLE_COST_RATIO_FILTER)
            if self.config.USE_VEHICLE_COST_RATIO_FILTER:
                self._filter_vehicle_edges_by_cost_ratio(self.config.VEHICLE_COST_RATIO)
            self.generate_shared_trips(
                    self.vehicles,
                    self.config.MAX_CARDINALITY,
                    self.config.MAX_THREAD_CNT,
                    self.config.SHARE_COST_FACTOR,
                )    
        except RTVTimeoutError as e:
            console_logger.warning(
                f"RTV generation timed out after {time.time() - self.starting_time:.3f}s — "
                f"continuing with {len(self.trips)} trips and {len(TripHandler.trip_costs)} trip costs. ({e})"
            )
            self._rebuild_mappings()

        console_logger.info(
            f"{len(self.trips)} RTV combos / "
            f"{len(TripHandler.trip_costs)} feasible trip costs generated: "
            f"{time.time() - self.starting_time:.3f}s"
        )

        return (
            self.ondemand_only_trip_map,
            self.trips,
            TripHandler.trip_costs,
            self.vehicle_to_trips_cost_map,
            self.trip_to_vehicle_cost_map,
        )
    # SINGLE TRIP GENERATION
    def generate_ondemand_only_trips(self, requests: list[Request], iteration: int):
        """generate single trips from individual requests directly"""
        console_logger.info(f'{len(requests)} single trips generated from requests.')
        for request in requests:
            trip = self.create_trip_from_request(request, iteration, allow_walk=False)
            self.trips.append(trip)
            self.ondemand_only_trip_map[request.id] = trip.number

    def create_trip_from_request(self, request: Request, iteration: int, bus_combination=None,  first_last_mile_type=None, allow_walk: bool =True):
        if allow_walk and self._can_walk(request.origin, request.destination):
            return None # request can walk the entire way and does not need to be handled on, # TODO P10 add status that it was walkable and required no changes
        trip_no = self._get_new_trip_no()
        cost = self._get_trip_cost(request.origin, request.destination)
        return Trip.from_request(trip_no, request, iteration, cost, bus_combination, first_last_mile_type)

    @staticmethod
    def create_trip_for_picked_requests(boarded_requests: dict[str, Request], iteration) -> list[Trip]:
        # NOTE why do we not assign the corresponding vehicle here as well?
        trip_no = -1
        boarded_trips = []
        for request in boarded_requests.values():
            boarded_trips.append(Trip.from_request(trip_no, request, iteration))
            trip_no -=1
        return boarded_trips

    # TRIP COST GENERATION
    @staticmethod
    def create_trip_cost(vehicle: Vehicle, trip_no, trips, prev_sequence, config: 'Config'):
        try:
            plan: TripInsertionPlan = VehicleHandler.plan_trip_insertions(vehicle, trips, prev_sequence=prev_sequence)
            feasible = plan.sequence_feasible
            if config.RETURN_DEPOT: # add depot check
                feasible = plan.sequence_feasible and plan.depot_feasible
            if feasible:
                return TripCost(trip_no, vehicle.id, plan.added_cost, plan.sequence, plan)
            return None
        except Exception as e:
            console_logger.error(f"Error in create_trip_cost for trip {trip_no}, vehicle {vehicle.id}: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    @staticmethod
    def _process_trip_cost_result(trip_cost: TripCost):
        if trip_cost != None:
            TripHandler.trip_costs.append(trip_cost)
    
    @staticmethod
    def _on_worker_error(e):
        console_logger.error("Worker crashed: %s", repr(e))
        console_logger.error("Error type: %s", type(e).__name__)
        console_logger.error("Error details: %s", str(e))
        traceback.print_exc()
        raise e

    def generate_trip_costs(self, vehicles, max_num_thread, trip_start):
        """
        generates trip costs for both single-request trips and shared multi-request trips to calculate the cost for each vehicle-trip combination
        
        Method applies mulitprocessing to run the TripCost generation in parallel.
        """
        start_time = time.time()
        if trip_start == 0: 
            TripHandler.trip_costs = []

        last_trip_cost_index = len(TripHandler.trip_costs)
        
        block_size = 1000 # number of trips handled in parallel
        for block_start in range(trip_start, len(self.trips), block_size):
            self._check_rtv_timeout()
            block_end = min(block_start + block_size, len(self.trips))
            # prepare arguments for multiprocessing
            pool = mp.Pool(max_num_thread)
            console_logger.debug(f"Pool spawned with {pool._processes} worker processes (block {block_start}-{block_end})")
            # iterate over all existing trips in blocks
            for trip in self.trips[block_start:block_end]:
                trips = []
                prev_trip_number = None
                if isinstance(trip, Trip):
                    trips = [trip]
                else: # instance - SharedTrip
                    shared_trip = trip
                    prev_trip_number = shared_trip.prev_trip_number
                    for sub_trip_no in shared_trip.trips:
                        sub_trip = self.trips[sub_trip_no] # NOTE what are subtrips?
                        trips.append(sub_trip)
                selected_vehicle_ids = vehicles.keys()
                if trip_start > 0: # only worth it when we have multiple trips to reduce combos TBC
                    selected_vehicle_ids = self._common_vehicles_of_trips(trips)
                # NOTE vehicle-loop seems to be only relevant for SharedTrips

                for vehicle_id in selected_vehicle_ids:
                    # get previous sequence for the vehicle 
                    prev_sequence = []
                    if prev_trip_number is not None:
                        prev_costs = self.trip_to_vehicle_cost_map[prev_trip_number]
                        for prev_cost_index in prev_costs:
                            prev_trip_cost = TripHandler.trip_costs[prev_cost_index]
                            if prev_trip_cost.vehicle_id == vehicle_id:
                                prev_sequence = prev_trip_cost.sequence
                                break
                    pool.apply_async(
                        TripHandler.create_trip_cost, 
                        args=(vehicles[vehicle_id], trip.number, trips, prev_sequence, self.config), 
                        callback=TripHandler._process_trip_cost_result,
                        error_callback=TripHandler._on_worker_error)
            pool.close()
            pool.join()

        # >>> turn results into mappings for tracking 
        # initialize mappings Vehicle<>TripCost
        for vehicle_id in vehicles:
            if vehicle_id not in self.vehicle_to_trips_cost_map:
                self.vehicle_to_trips_cost_map[vehicle_id] = []
        for trip in self.trips[trip_start:]:
            if trip.number not in self.trip_to_vehicle_cost_map:
                self.trip_to_vehicle_cost_map[trip.number] = []

        # update mappings
        trip_cost_index = last_trip_cost_index
        for trip_cost in TripHandler.trip_costs[last_trip_cost_index:]:
            vehicle_id = trip_cost.vehicle_id
            trip_no = trip_cost.trip_no
            self.vehicle_to_trips_cost_map[vehicle_id].append(trip_cost_index)
            trip = self.trips[trip_no]
            if isinstance(trip, Trip):
                self.trip_to_vehicle_cost_map[trip_no].append(trip_cost_index)
            else: # instance: SharedTrip
                self.trip_to_vehicle_cost_map[trip_no].append(trip_cost_index)
                for sub_trip_no in trip.trips:
                    # NOTE check sub-trip generation
                    self.trip_to_vehicle_cost_map[sub_trip_no].append(trip_cost_index)
            trip_cost_index += 1

        console_logger.info(f"{len(TripHandler.trip_costs) - last_trip_cost_index} new trip costs generated in {time.time() - start_time:.3f}s.")

    # SHARED TRIP GENERATION
    @staticmethod
    def can_share_trips(prev_trip_no, trips, trip_nos, new_trip, current_cost, current_sequence, SHAREABLE_COST_FACTOR):
        feasible, cost, sequence = VehicleHandler.can_serve_trips(trips, new_trip, current_sequence)
        console_logger.debug(f"feasible={feasible}, cost={cost}, current_cost={current_cost}, SHAREABLE_COST_FACTOR={SHAREABLE_COST_FACTOR}; trip_nos={trip_nos}")
        if feasible and cost <= SHAREABLE_COST_FACTOR * current_cost:
            return SharedTrip(prev_trip_no, 0, trip_nos, cost, sequence)
        return None
    
    @staticmethod
    def _process_shared_trip_result(shared_trip):
        if shared_trip != None:
            TripHandler.shared_trips_to_create.append(shared_trip)

    def _update_shared_trip_numbers(self, cardinality):
        # TODO add docstring
        for shared_trip in TripHandler.shared_trips_to_create:
            new_shared_trip_no = self._get_new_trip_no()
            shared_trip.number = new_shared_trip_no
            self.trips.append(shared_trip)
            self.shared_trips_map[cardinality].append(new_shared_trip_no)
            self.selected_combinations.append(shared_trip.trips)

    def _check_any_vehicles_available(self, trips: list[Trip]):
        """check whether there is any vehicles available for this set of trips"""
        return len(self._common_vehicles_of_trips(trips)) > 0
    
    def _common_vehicles_of_trips(self, trips):
        """per trip, collect all vehicles that can act on these trips and return that set of vehicle_indices"""
        common_vehicles = []
        for trip in trips:
            vehicles = []
            for trip_cost_index in self.trip_to_vehicle_cost_map[trip.number]:
                trip_cost = TripHandler.trip_costs[trip_cost_index]
                vehicles.append(trip_cost.vehicle_id)
            if len(common_vehicles) == 0:
                common_vehicles = set(vehicles)
            else:
                common_vehicles = common_vehicles.union(set(vehicles))
            if len(common_vehicles) == 0: # NOTE why is this condition here?
                return common_vehicles
        return common_vehicles

    def _create_rr_graph(self):
        """creates a matrix of two single trips (respectively requests) that can be shared"""
        # FIXME where does the KeyError come from in the second full iteration of a RH run?
        try: 
            self.rr_graph = {}
            for trip_no in self.ondemand_only_trip_map.values():
                self.rr_graph[trip_no] = set()
            for shared_trip_index in self.shared_trips_map[2]:
                shared_trip = self.trips[shared_trip_index]
                trip_no1, trip_no2 = shared_trip.trips
                self.rr_graph[trip_no1].add(trip_no2)
                self.rr_graph[trip_no2].add(trip_no1)
        except Exception as e:
            raise e

    def generate_shared_trips(self, vehicles, max_cardinality, max_num_thread, SHAREABLE_COST_FACTOR):
        """
        create all possible shared trips with as many of the initial requests up to max_cardinality.
        """
        cardinality = 2
        self.selected_combinations = []
        while cardinality <= max_cardinality:
            self._check_rtv_timeout()
            trip_start = len(self.trips)
            TripHandler.shared_trips_to_create = []
            # self.shared_trips_to_create = []
            st = time.time()
            self.shared_trips_map[cardinality] = []
            if cardinality == 2:
                if self.config.DEBUG and False:
                    raise ValueError("Debug mode is not activated for shared trip generation")
                    # # non-parallelized version of the shared trip generation, one can debug the entire process with debug mode
                    # no_of_trips = len(self.trips)
                    # # create all possible combinations of trips with cardinality = 2
                    # combinations = itertools.combinations(list(range(no_of_trips)), cardinality)
                    # combinations_list = list(combinations)
                    # console_logger.info(f"Number of combinations: {len(combinations_list)}; combinations: {combinations_list}")
                    # for trip_nos in itertools.combinations(list(range(no_of_trips)), cardinality):
                    #     trip1 = self.trips[trip_nos[0]]
                    #     trip2 = self.trips[trip_nos[1]]
                    #     current_cost = trip1.cost + trip2.cost # get simple cost addition
                    #     trips = {}
                    #     for trip_no in trip_nos:
                    #         trip = self.trips[trip_no]
                    #         trips[trip.id] = trip
                    #     if self._check_any_vehicles_available(trips.values()):
                    #         result =TripHandler.can_share_trips(trip_nos[0], trips, set(trip_nos), trip1, current_cost, [], SHAREABLE_COST_FACTOR,)
                    #         TripHandler._process_shared_trip_result(result)
                else:
                    no_of_trips = len(self.trips)
                    pool = mp.Pool(max_num_thread)
                    # create all possible combinations of trips with cardinality = 2
                    combinations = itertools.combinations(list(range(no_of_trips)), cardinality)
                    combinations_list = list(combinations)
                    console_logger.debug(f"Number of combinations: {len(combinations_list)}; combinations: {combinations_list}")
                    for trip_nos in itertools.combinations(list(range(no_of_trips)), cardinality):
                        trip1 = self.trips[trip_nos[0]]
                        trip2 = self.trips[trip_nos[1]]
                        if not self._trip_pair_allowed_by_pruner(
                            trip1,
                            trip2,
                        ):
                            continue

                        current_cost = trip1.cost + trip2.cost # get simple cost addition
                        trips = {}
                        for trip_no in trip_nos:
                            trip = self.trips[trip_no]
                            trips[trip.id] = trip
                        if self._check_any_vehicles_available(trips.values()):
                            pool.apply_async(
                                TripHandler.can_share_trips,
                                args=(trip_nos[0], trips, set(trip_nos), trip1, current_cost, [], SHAREABLE_COST_FACTOR,), 
                                callback=TripHandler._process_shared_trip_result,
                                error_callback=TripHandler._on_worker_error)
                    pool.close()
                    pool.join()
            else: # cardinality > 2
                tried_combinations = {}
                shared_trips_to_process = []
                prev_shared_trips = self.shared_trips_map[cardinality-1]
                block_size = 500
                console_logger.debug("Starting to process shared trips of cardinality {0}".format(cardinality))
                for shared_trip1_index in prev_shared_trips: # iterate only trips that already work for prior cardinality
                    shared_trip1 = self.trips[shared_trip1_index]
                    for request_id in self.ondemand_only_trip_map:
                        # check for timeout every block_size iterations
                        if len(shared_trips_to_process) % block_size == 0:
                            self._check_rtv_timeout()
                        
                        trip_no = self.ondemand_only_trip_map[request_id]
                        trip = self.trips[trip_no]

                        # Check if the trip is already part of the shared trip
                        if trip_no in shared_trip1.trips:
                            continue
                        # create the new trip_nos by adding the new one
                        trip_nos = shared_trip1.trips.copy()
                        trip_nos.add(trip_no)

                        # Check if this combination of trip numbers has already been tried
                        trips_signature = tuple(sorted(trip_nos))
                        if trips_signature in tried_combinations:
                            continue
                        tried_combinations[trips_signature] = 0

                        # if no cost was created prior, we can skip this particular request? NOTE why is that here? it should fail for all of them right?
                        if len(self.trip_to_vehicle_cost_map[shared_trip1_index]) == 0:
                            console_logger.debug(f"Trip<>Vehicle check {shared_trip1_index} failed with {request_id}")
                            continue

                        # Check if this trip can share a ride with all other trips in shared_trip1
                        rr_check_fail = False
                        for temp_trip_no in shared_trip1.trips:
                            if trip_no not in self.rr_graph[temp_trip_no]:
                                rr_check_fail = True
                                break
                            if temp_trip_no not in self.rr_graph[trip_no]:
                                rr_check_fail = True
                                break
                        if rr_check_fail:
                            continue
                        
                        # if there is an available vehicle, add cost from both trips; collect partial trips and check if vehicle is available
                        if self._check_any_vehicles_available([shared_trip1, trip]): # pre-check
                            current_cost = trip.cost + shared_trip1.cost
                            trips_collection = {}
                            for trip_no in trip_nos:
                                temp_trip = self.trips[trip_no]
                                trips_collection[temp_trip.id] = temp_trip
                            if self._check_any_vehicles_available(trips_collection.values()): # detailed check for specific trips
                                # create args for parallel execution but it is never used
                                args=(shared_trip1_index, trips_collection, trip_nos, trip, current_cost, shared_trip1.sequence, SHAREABLE_COST_FACTOR,)
                                shared_trips_to_process.append(args) 
                                
                                # new_shared_trip = SharedTrip(shared_trip1_index, 0, trip_nos, current_cost, [])
                                # TripHandler._process_shared_trip_result(new_shared_trip)
                # console_logger.info(f"Number of shared trip combinations to process: {0}, time: {1}".format(len(shared_trips_to_process),time.time()-st))
                for block_start in range(0, len(shared_trips_to_process), block_size):
                    self._check_rtv_timeout()
                    block_end = min(block_start + block_size, len(shared_trips_to_process))
                    pool = mp.Pool(max_num_thread)
                    for args in shared_trips_to_process[block_start:block_end]:
                        pool.apply_async(TripHandler.can_share_trips, 
                                         args=args, 
                                         callback=TripHandler._process_shared_trip_result,
                                         error_callback=TripHandler._on_worker_error)
                    pool.close()
                    pool.join()
                console_logger.debug(f"Tried combinations: {tried_combinations.keys()}")
                console_logger.debug("Time to process shared trips of cardinality {0}: {1}".format(cardinality,time.time()-st))
            
            self._update_shared_trip_numbers(cardinality)
            
            if cardinality == 2: 
                self._create_rr_graph()
            console_logger.info(f"{len(self.shared_trips_map[cardinality])} cardinality {cardinality} trips generated in {time.time()-st:.3f}s.")
            if len(self.shared_trips_map[cardinality]) == 0:
                break # no trip_cost generation if no trips exist
            self.generate_trip_costs(vehicles, max_num_thread, trip_start)           
            cardinality += 1

    # INTERNAL HELPERS                         
    def _get_new_trip_no(self):
        return len(self.trips)

    def _check_rtv_timeout(self):
        time_spent = time.time() - self.starting_time
        if time_spent > self.config.RTV_TIMEOUT:
            raise RTVTimeoutError("RTV generation timed out: {0:.3f}s > {1}s".format(time_spent, self.config.RTV_TIMEOUT))

    def _candidate_features_from_single_costs(self) -> dict:
        """
        2026-11-19 (5th value added 2026-11-24): per request {request_id: [min_veh_to_pickup, min_added_cost, min_cost_ratio, n_feasible_vehicles, min_insertion_ratio]} over the feasible single-request trip costs, computed exactly like the
        training data (request_pruner_dataset_builder_cand._candidates_per_window from the "CandidateInsertions" log of co_base._log_candidate_insertions): veh_to_pickup =
        NetworkHandler.travel_time(plan.next_immediate_node, trip.origin), added_cost = TripCost.cost, ratio = added_cost / max(veh_to_pickup, 1.0). Requests without any feasible vehicle are absent.
        """
        single = {trip_no: request_id for request_id, trip_no in self.ondemand_only_trip_map.items()}
        per_req: dict = {}
        for tc in TripHandler.trip_costs:
            request_id = single.get(tc.trip_no)
            if request_id is None or tc.plan is None:
                continue
            try:
                pick = float(NetworkHandler.travel_time(tc.plan.next_immediate_node, self.trips[tc.trip_no].origin))
            except Exception:
                pick = float("nan")
            added = float(tc.cost)
            ratio = added / max(pick, 1.0) if pick == pick else float("nan")
            # 2026-11-24: 5th value cand_min_insertion_ratio = added_cost / max(veh_to_pickup + direct_time, 1.0) (user idea 2026-11-24: marginal insertion cost relative to serving the request
            # alone from the vehicle's position). direct_time as in co_base._log_candidate_insertions (plan.direct_trip_times[0], fallback trip.cost) so training data and deployment agree.
            direct = float(tc.plan.direct_trip_times[0]) if tc.plan.direct_trip_times else float(self.trips[tc.trip_no].cost)
            ins_ratio = added / max(pick + direct, 1.0) if pick == pick else float("nan")
            per_req.setdefault(request_id, []).append((pick, added, ratio, ins_ratio))
        out = {}
        for request_id, vals in per_req.items():
            picks = [v[0] for v in vals if v[0] == v[0]]
            ratios = [v[2] for v in vals if v[2] == v[2]]
            ins_ratios = [v[3] for v in vals if v[3] == v[3]]
            # 2026-11-24: now 5 values (appended; indices 0-3 unchanged, so checkpoints with 4 cand_ features read exactly what they read before, see RequestPruner._cand_row)
            out[request_id] = [min(picks) if picks else float("nan"), min(v[1] for v in vals), min(ratios) if ratios else float("nan"), float(len(vals)),
                               min(ins_ratios) if ins_ratios else float("nan")]
        return out

    def _apply_deferred_request_pruner(self):
        """
        2026-11-19: apply the Request Pruner that was trained with the candidate features. Runs after generate_ondemand_only_trips + generate_trip_costs (single trips only exist at this point):
        score the requests with the candidate features, keep force-kept (active / urgent) + model-kept requests, then remove the pruned requests' trips and costs. Trips are renumbered to
        0..n-1 (self.trips is indexed by Trip.number, see _get_new_trip_no) and the TripCost.trip_no values and the mappings are updated. Pruned requests are NOT rejected (same semantics as before):
        they stay in the caller's request state; the solver passes trip_handler.requests (= the kept ones) to the optimizer.
        """
        pruner = self._deferred_request_pruner
        candidate_features = self._candidate_features_from_single_costs()
        self.requests, self.request_pruning_stats = pruner.filter_requests(
            requests=self.requests,
            current_time=self.current_time,
            num_vehicles=len(self.vehicles),
            active_request_ids=set(self.active_requests.keys()),
            candidate_features=candidate_features,
        )
        console_logger.info(
            f"Request pruner: kept {self.request_pruning_stats['num_kept_total']}/"
            f"{self.request_pruning_stats['num_requests_total']} requests "
            f"({self.request_pruning_stats['num_force_kept_active']} force-kept as active, "
            f"{self.request_pruning_stats['num_force_kept_urgent']} force-kept as urgent, "
            f"{self.request_pruning_stats['num_pruned']} pruned)"
        )
        kept_ids = {req.id for req in self.requests}
        old_to_new = {}
        new_trips = []
        for trip in self.trips:  # at this point only the single-request trips exist
            if trip.request_id in kept_ids:
                old_to_new[trip.number] = len(new_trips)
                new_trips.append(trip)
        for new_no, trip in enumerate(new_trips):
            trip.number = new_no
        self.trips = new_trips
        self.ondemand_only_trip_map = {trip.request_id: trip.number for trip in new_trips}
        new_costs = []
        for tc in TripHandler.trip_costs:
            if tc.trip_no in old_to_new:
                tc.trip_no = old_to_new[tc.trip_no]
                new_costs.append(tc)
        TripHandler.trip_costs = new_costs
        self._rebuild_mappings()

    def _filter_vehicle_edges_by_cost_ratio(self, ratio: float):
        """
        2026-11-19: per (non-active) request keep only the vehicles whose single-trip added cost is <= ratio * added cost of the BEST vehicle for that request.
        The best vehicle is always kept, so no request loses all options; active (already assigned) requests are not touched (KEEP_ACTIVE, infeasible-ILP risk).
        Only the single-request trip costs exist at this point (called before generate_shared_trips); the cost list and the mappings are rebuilt afterwards,
        so the shared trips are only built over the remaining (request, vehicle) pairs. Added cost = TripCost.cost (new route cost - current route cost).
        """
        single_trip_ids = {trip_no: request_id for request_id, trip_no in self.ondemand_only_trip_map.items()}
        best = {}
        for tc in TripHandler.trip_costs:
            if tc.trip_no in single_trip_ids:
                best[tc.trip_no] = min(best.get(tc.trip_no, float("inf")), tc.cost)
        kept = []
        for tc in TripHandler.trip_costs:
            request_id = single_trip_ids.get(tc.trip_no)
            if request_id is None or request_id in self.active_requests or tc.cost <= ratio * best[tc.trip_no] + 1e-9:
                kept.append(tc)
        console_logger.info(
            f"Vehicle cost-ratio filter (rho={ratio}): kept {len(kept)}/{len(TripHandler.trip_costs)} single-trip costs "
            f"({len(TripHandler.trip_costs) - len(kept)} (request, vehicle) pairs removed)"
        )
        TripHandler.trip_costs = kept
        self._rebuild_mappings()

    def _rebuild_mappings(self):
        """Rebuild vehicle/trip cost mappings from whatever trip_costs exist (used after a partial timeout)."""
        self.vehicle_to_trips_cost_map = {vehicle_id: [] for vehicle_id in self.vehicles}
        self.trip_to_vehicle_cost_map = {trip.number: [] for trip in self.trips}
        for trip_cost_index, trip_cost in enumerate(TripHandler.trip_costs):
            vehicle_id = trip_cost.vehicle_id
            trip_no = trip_cost.trip_no
            if vehicle_id in self.vehicle_to_trips_cost_map:
                self.vehicle_to_trips_cost_map[vehicle_id].append(trip_cost_index)
            if trip_no in self.trip_to_vehicle_cost_map:
                trip = self.trips[trip_no]
                self.trip_to_vehicle_cost_map[trip_no].append(trip_cost_index)
                if not isinstance(trip, Trip):
                    for sub_trip_no in trip.trips:
                        if sub_trip_no in self.trip_to_vehicle_cost_map:
                            self.trip_to_vehicle_cost_map[sub_trip_no].append(trip_cost_index)

    def _can_walk(self, origin, destination):
        distance = NetworkHandler.travel_distance(origin, destination)
        return distance <= self.config.WALK_DISTANCE_CUTOFF
    
    @staticmethod
    def _get_trip_cost(origin, destination):
        return NetworkHandler.travel_distance(origin, destination)  
    def _trip_pair_allowed_by_pruner(self, trip1, trip2) -> bool:
        """
        Check whether two single-request trips are allowed by the GNN pruner.

        If pruning is disabled, all request pairs are allowed.
        """

        if self.allowed_request_pairs is None:
            return True

        #request_id_1 = int(trip1.id)
        #request_id_2 = int(trip2.id)
        request_id_1 = int(trip1.request_id)
        request_id_2 = int(trip2.request_id)

        pair = tuple(sorted((request_id_1, request_id_2)))

        return pair in self.allowed_request_pairs
    # BELOW UNUSED METHODS
    def create_trip(self, request, am_capacity, wc_capacity, origin, destination, pick_up_time, latest_pick_up_time, earliest_arrival_time, latest_arrival_time, dwell_pickup, dwell_alight, iteration, bus_combination=None, first_last_mile_type=None, allow_walk=True):
        """create a trip from all the inputs"""
        if allow_walk and self._can_walk(origin, destination):
            return None
        trip_no = self._get_new_trip_no()
        cost = self._get_trip_cost(origin, destination)
        return Trip(
            request.id,
            trip_no,
            am_capacity, 
            wc_capacity, 
            pick_up_time, 
            latest_pick_up_time, 
            earliest_arrival_time,
            latest_arrival_time, 
            origin, 
            destination,
            dwell_pickup, 
            dwell_alight, 
            iteration, 
            cost,
            bus_combination=bus_combination,
            first_last_mile_type=first_last_mile_type)

    def get_first_mile_trip(self, request: Request, bustrip):
        origin = request.origin
        destination = bustrip.pick_up_stop_node
        return self.create_trip(
            request,
            origin,
            destination,
            request.earliest_pickup_time, 
            bustrip.leaving_time,
            bus_combination=bustrip.id,
            first_last_mile_type=0)

    def get_last_mile_trip(self, request: Request, bustrip):
        destination = request.destination
        origin = bustrip.destination_stop_node
        return self.create_trip(
            request,
            origin,
            destination,
            bustrip.arrival_time, 
            request.arrival_time,
            bus_combination=bustrip.id,
            first_last_mile_type=1)