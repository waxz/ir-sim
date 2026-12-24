"""Multi-robot task allocation (the layer above MAPF): which robot visits which pick cells, in what order.
Same instance for OR-Tools routing (CPU) and NVIDIA cuOpt routing (GPU). Cost = grid travel distance (BFS).
usage: python task_alloc.py ortools|cuopt [--robots 8 --tasks 60 --seconds 5]"""

import argparse
import json
import time

import numpy as np
from mapf_core import bfs_dist, warehouse

ap = argparse.ArgumentParser()
ap.add_argument("solver", choices=["ortools", "cuopt"])
ap.add_argument("--robots", type=int, default=8)
ap.add_argument("--tasks", type=int, default=60)
ap.add_argument("--seconds", type=float, default=5.0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument(
    "--cap", type=int, default=0, help="max route cost per robot (0 = none)"
)
a = ap.parse_args()

occ = warehouse().T
rng = np.random.default_rng(a.seed)
free = [tuple(map(int, c)) for c in np.argwhere(~occ)]
depots = [c for c in free if c[1] == 0][: a.robots]  # robots wait on the bottom row
picks = [
    free[i]
    for i in rng.choice(len(free), a.tasks, replace=False)
    if free[i] not in depots
][: a.tasks]
locs = depots + picks
D = np.array([[bfs_dist(occ, p)[q] for q in locs] for p in locs], np.int64)
nr, nt = len(depots), len(picks)
t0 = time.perf_counter()
if a.solver == "ortools":
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    mgr = pywrapcp.RoutingIndexManager(len(locs), nr, list(range(nr)), list(range(nr)))
    rt = pywrapcp.RoutingModel(mgr)
    cb = rt.RegisterTransitCallback(
        lambda i, j: int(D[mgr.IndexToNode(i), mgr.IndexToNode(j)])
    )
    rt.SetArcCostEvaluatorOfAllVehicles(cb)
    if a.cap:
        rt.AddDimension(cb, 0, a.cap, True, "dist")
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    )
    p.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    p.time_limit.FromMilliseconds(int(a.seconds * 1000))
    sol = rt.SolveWithParameters(p)
    status = "ok" if sol else "no solution"
    if not sol:
        print(
            json.dumps(
                {"solver": a.solver, "tasks": nt, "cap": a.cap, "status": status}
            )
        )
        raise SystemExit
    routes = []
    for v in range(nr):
        i, r = rt.Start(v), []
        while not rt.IsEnd(i):
            r.append(mgr.IndexToNode(i))
            i = sol.Value(rt.NextVar(i))
        routes.append([*r, v])
else:
    import cudf
    from cuopt import routing

    dm = routing.DataModel(len(locs), nr, nt)
    dm.add_cost_matrix(cudf.DataFrame(D.astype(np.float32)))
    dm.set_order_locations(cudf.Series(np.arange(nr, len(locs), dtype=np.int32)))
    dm.set_vehicle_locations(
        cudf.Series(np.arange(nr, dtype=np.int32)),
        cudf.Series(np.arange(nr, dtype=np.int32)),
    )
    if a.cap:
        dm.set_vehicle_max_costs(cudf.Series(np.full(nr, a.cap, np.float32)))
    ss = routing.SolverSettings()
    ss.set_time_limit(a.seconds)
    sol = routing.Solve(dm, ss)
    status = str(sol.get_status())
    df = sol.get_route().to_pandas()
    routes = [df[df.truck_id == v].location.tolist() for v in range(nr)]
dt = time.perf_counter() - t0
cost = [
    int(sum(D[r[i], r[i + 1]] for i in range(len(r) - 1))) for r in routes if len(r) > 1
]
visited = sorted({x for r in routes for x in r if x >= nr})
print(
    json.dumps(
        {
            "solver": a.solver,
            "robots": nr,
            "tasks": nt,
            "cap": a.cap,
            "time_s": round(dt, 2),
            "total_cost": sum(cost),
            "max_route": max(cost),
            "all_tasks": len(visited) == nt,
            "status": status,
        }
    )
)
