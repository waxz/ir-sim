# irplan: C++ grid planner for ir-sim

Header-only C++17 core (`include/irplan/`) with a pybind11 module (`irplan`). It holds the single-robot planner and the
multi-robot planners (PIBT, LaCAM) of [../README.md](../README.md). It fixes the problems found in ir-sim's grid planners
([../reproduction.md](../docs/reports/reproduction.md), [../single_robot.md](../docs/reports/single_robot.md)).

| ir-sim A* / JPS | irplan |
|---|---|
| node at a cell corner, so each check straddles 4 cells (false blocking) | one convention: cell *i* covers `[i·res, (i+1)·res)` and its centre is the node |
| robot radius ignored | configuration-space grid: obstacles inflated by radius + margin (exact distance transform, Felzenszwalb–Huttenlocher) |
| diagonal moves past blocked corners | 8-connected, no corner cutting (MovingAI rules); 4-connected option |
| shapely geometry per node check (seconds per query) | flat arrays, reused buffers, generation counter (milliseconds) |
| zig-zag on fine grids | line-of-sight shortcut on the inflated grid (Amanatides–Woo traversal, exact corner crossings checked) |

**Clearance guarantee.** A segment that crosses only free cells of the inflated grid stays at least
`radius + margin − 0.71·res` from obstacles. Use a margin of at least `0.71·res`.

## Build and test

```sh
PY=../../../.venv/bin/python          # ir-sim's venv, with pybind11
cmake -B build -DPython_EXECUTABLE=$PY -Dpybind11_DIR=$($PY -m pybind11 --cmakedir)
make -C build -j6
./build/test_irplan                    # EDT vs brute force, A* vs Dijkstra on random maps, corners, LOS, inflation
```

## Use from Python

```python
import sys

sys.path.insert(0, "cpp/build")
import irplan

pl = irplan.GridPlanner(occ_uint8_xy, res=0.05, ox=0.0, oy=0.0, radius=0.3, margin=0.05)
path, info = pl.plan(
    (x0, y0), (x1, y1), smooth=True
)  # path: (N, 2) world points; info: expanded, search_s, ...
cost, cells, expanded, seconds = pl.plan_cells(
    i0, j0, i1, j1
)  # cell indices, cost in cells (MovingAI style)
```

## Validation

- `movingai_cpp.py`: all 5,140 scenarios of arena, den312d, lak303d, ost003d, brc202d and orz000d (radius 0). The cost
  equals the published optimum within 1e-3 on every scenario; the largest error is 7e-8. Median search times are
  0.01–5 ms; on 194×194 maps they are about 1.2 ms, where ir-sim's A* takes about 8 s.
- `single_bench.py --planners cpp cpp_m15`: the ir-sim benchmark, including execution in the simulator.

## Multi-robot: PIBT and LaCAM (`include/irplan/mapf.hpp`)

MAPF on a 4-connected grid (vertex and swap conflicts forbidden), written from the papers and checked against the
lacam3 binary ([../reproduction.md](../docs/reports/reproduction.md) section 4, [cookbook chapter 15](../docs/cookbook/15-scaling.md)).

| mode | what |
|---|---|
| `pibt` | PIBT rollout alone (incomplete) |
| `lacam` | LaCAM with LaCAM*'s rewiring; stops at the first solution |
| `lacamstar` | anytime: keeps improving until the time limit (eventually optimal for sum of loss) |
| `..._swap` | any of the above with PIBT's swap operation (as in lacam3's `pibt.cpp`) |
| `..._mc<K>` | Monte-Carlo configuration generation: K PIBT runs per successor, keep the best (lacam3's `--pibt-num`) |
| `..._lns` | after the first solution, LNS refinement until the time limit with space-time A* ([`refine.hpp`](include/irplan/refine.hpp)) |
| `..._lnssipp` | the same with SIPP (much faster on large maps), minimising arrival times (sum of costs) |
| `..._lnssipp_sol` | SIPP refinement minimising lacam3's sum of loss |

```sh
./build/irplan_mapf MAP.map SCEN.scen N TIME_S [seed] [mode]     # one JSON line; plan checked by check_plan
```
```python
d = irplan.solve_mapf(
    occ_uint8_xy, starts, goals, time_limit=10.0, seed=0, mode="lacam_swap"
)
# d: solved, valid, sum_of_loss, sum_of_costs, sum_of_loss_lb, makespan, seconds, first_solution_seconds, plan (T+1, n, 2)
```

Both metrics are reported: `sum_of_loss` (lacam3's definition: waits at the goal are free) and `sum_of_costs`
(steps until final arrival).

## Next

- Space-time A* or SIPP with a reservation table, for prioritized planning in C++.
- Refinement in parallel with LaCAM* search: the remaining gap to lacam3 is on dense rooms and mazes.
- SUO (space-utilisation optimisation), the last part of lacam3's engineering.
- PIBT throughput: 1.7× fewer configurations per second than lacam3 on maze-32-32-4.
- Optionally, JPS and Theta* on the same grid.
