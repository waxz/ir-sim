# path-planner-dev: collision-free planning from one robot to many

A C++ planner with Python bindings, benchmarks against published results, and a beginner-to-PhD
[cookbook](cookbook/README.md) that mirrors the experiments. Testbed: the [ir-sim](https://github.com/hanruihua/ir-sim)
robot simulator.

| part | what | where |
|---|---|---|
| single robot | grid A* on an inflated map (exact distance transform), no corner cutting, line-of-sight shortcut | [`cpp/include/irplan/grid.hpp`](cpp/include/irplan/grid.hpp), [`astar.hpp`](cpp/include/irplan/astar.hpp) |
| many robots | PIBT (with swap), LaCAM / LaCAM*, Monte-Carlo generation, LNS refinement with SIPP | [`mapf.hpp`](cpp/include/irplan/mapf.hpp), [`refine.hpp`](cpp/include/irplan/refine.hpp) |
| interfaces | CLI `irplan_mapf` (MovingAI files), Python module `irplan` | [`cpp/README.md`](cpp/README.md) |
| benchmarks | ir-sim maps with execution, MovingAI optima, the lacam3 paper, CP-SAT, OR-Tools/cuOpt allocation, simulator speed | scripts in this folder, results in [`results/`](results/) |
| book | 23 chapters with self-checking demos | [`cookbook/`](cookbook/README.md) |

## Gallery

32 robots in the ir-sim simulator, executing a plan from our planner in a warehouse with 1 m aisles (0 contacts):

![32 robots in ir-sim](media/warehouse/warehouse_32_irsim.gif)

Multi-agent plans on benchmark maps (blue: moving, gray: arrived): 1,000 agents on Berlin_1_256, and a hard maze
where the last few agents queue through one corridor.

<img src="media/mapf/Berlin_1_256.gif" width="48%"> <img src="media/mapf/maze-32-32-4.gif" width="48%">

![quality per map](media/plots/quality_per_map.png)

Every map, every plot, and the single-robot comparisons: **[media/README.md](media/README.md)** (regenerate with
`python make_media.py all`).

## Results in one table

| benchmark | result | source |
|---|---|---|
| MovingAI grid optima (6 maps, 5,140 queries) | all reproduced (max error 7e-8), about 1 ms on 194 × 194 | [reproduction.md](reproduction.md) §1 |
| ir-sim maps, one robot (30 queries, executed) | best safe path on 30/30, 0 contacts with a 0.15 m margin | [single_robot.md](single_robot.md), [reproduction.md](reproduction.md) §3 |
| MAPF, 32 MovingAI maps, up to 1,000 agents, 30 s | 32/32 solved; sum of loss / LB 1.305 (lacam3 full: 1.266) on one core (lacam3: 4.6–7.5) | [gap_report.md](gap_report.md) |
| warehouse with 1 m aisles, 16–48 robots | 0.999 × CP-SAT's sum of costs in 10 s on one core (CP-SAT: 60 s, 8 workers) | [gap_report.md](gap_report.md) |
| where it stands, and the lessons | [cookbook chapter 23](cookbook/23-progress-and-lessons.md) | |

## Setup

```sh
# Python 3.12 environment with the testbed and the tools used by the benchmarks
pip install ir-sim numpy scipy shapely matplotlib pyyaml ortools pyrvo pybind11

# C++ core, tests, CLI and Python module (CMake >= 3.16, C++17)
cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$(which python) -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
make -C cpp/build -j && ./cpp/build/test_irplan

# cookbook demos (each checks its own claims)
python cookbook/code/run_all.py
```

Benchmark data and the reference solver live outside the repository, in `$PLANNING_BENCH` (default
`/mnt/disk-1/dev/planning_bench`):

```sh
mkdir -p $PLANNING_BENCH/data/mapf $PLANNING_BENCH/data/movingai_grid $PLANNING_BENCH/ext
cd $PLANNING_BENCH/data/mapf && curl -LO https://movingai.com/benchmarks/mapf/mapf-map.zip \
  && curl -LO https://movingai.com/benchmarks/mapf/mapf-scen-random.zip \
  && unzip -q mapf-map.zip -d maps && unzip -q mapf-scen-random.zip -d scen
cd $PLANNING_BENCH/data/movingai_grid && curl -LO https://movingai.com/benchmarks/dao/dao-map.zip \
  && curl -LO https://movingai.com/benchmarks/dao/dao-scen.zip && unzip -q dao-map.zip -d maps && unzip -q dao-scen.zip -d scen
cd $PLANNING_BENCH/ext && git clone --recursive https://github.com/Kei18/lacam3.git \
  && cmake -S lacam3 -B lacam3/build -DCMAKE_BUILD_TYPE=Release && make -C lacam3/build -j
```

Scripts read `PLANNING_BENCH`, `MOVINGAI_GRID` and `MAPF_DATA` if set. Tested with Python 3.12, ir-sim 2.11, NumPy 2.3,
OR-Tools 9.15, GCC 16, CMake 4.5. cuOpt (only for `task_alloc.py cuopt`) needs an NVIDIA GPU: `pip install cuopt-cu13
--extra-index-url=https://pypi.nvidia.com`.

## Layout

| file | role |
|---|---|
| `mapf_core.py`, `mapf_eval.py` | Python MAPF baselines (prioritized planning, CP-SAT) and ir-sim execution |
| `single_bench.py`, `movingai_single.py`, `movingai_cpp.py` | single-robot benchmarks |
| `run_lacam3.py`, `mapf_bench_cpp.py`, `mapf_vs_lacam3.py`, `warehouse_vs_cpsat.py`, `scale_plan.py` | multi-robot benchmarks |
| `task_alloc.py`, `sim_speed.py` | task allocation (OR-Tools, cuOpt); simulator speed |
| `make_media.py`, `media/` | images, plots and animations of the results ([gallery](media/README.md)) |
| `README.md` (below), `single_robot.md`, `reproduction.md`, `gap_report.md`, `sim_speed.md` | case files and reports |

## License

MIT, see [LICENSE](LICENSE).

---

# Case file: multi-robot path planning in ir-sim with OR-Tools, cuOpt and MAPF solvers

Started 2026-12-24 as a feasibility study; this section is its original record. What followed (our own C++
planner, reproductions, benchmarks) is in [reproduction.md](reproduction.md), [gap_report.md](gap_report.md) and
[cookbook chapter 23](cookbook/23-progress-and-lessons.md).

**Question.** Can NVIDIA cuOpt, Google OR-Tools or a similar tool be the basis of a multi-robot path planner,
with ir-sim as the testbed? The work starts from ir-sim's single-robot planner and extends it to several robots.

## 0. Frame: what ir-sim has and what it lacks

| | in ir-sim | gap |
|---|---|---|
| single robot, global | `lib/path_planners`: A*, JPS, RRT, RRT*, Informed RRT*, PRM on `env.get_map()` | A* is 8-connected and checks cells **without the robot radius** (stage 1 below) |
| multi robot, local | `rvo` behaviour, `orca` group behaviour (pyrvo), CBF, social force | reactive only: no static obstacles in ORCA, no deadlock resolution, no optimality |
| multi robot, global (MAPF) | none | the thing to add |
| task allocation (which robot goes where) | none | a routing (VRP) problem, the layer above MAPF |

## Where each tool fits

```
 tasks ──► [task allocation: VRP]   ──► goals per robot ──► [MAPF: collision-free paths in space-time] ──► [execution: tracking + local avoidance]
            OR-Tools routing, cuOpt       ▲                     PP / CBS / LaCAM / CP-SAT (OR-Tools)          ADG / TPG, ORCA, CBF, MPC
                                          └─ ir-sim single-robot A* = the low level of PP and CBS
```

- **cuOpt** (NVIDIA, Apache-2.0, open source since 2025): GPU solver for routing (TSP, VRP, pickup and delivery), LP and MILP (beta).
  It has **no notion of time-space conflicts between robots**: it does not plan collision-free paths. Its place is task
  allocation. Its MILP could hold a time-expanded MAPF model, but that is a SAT-like 0-1 problem where GPU primal
  heuristics have no known advantage, and the MILP is beta.
- **OR-Tools** (Google, Apache-2.0, CPU): CP-SAT, the routing library, min-cost flow, assignment. CP-SAT solves MAPF
  exactly through a time-expanded network (the approach of the SAT/ILP MAPF literature: Surynek's MDD-SAT, Yu & LaValle's
  ILP). Its routing library does task allocation, like cuOpt.
- **Dedicated MAPF solvers** (LaCAM*, PIBT, EECBS, MAPF-LNS2) are faster than any general solver by orders of magnitude
  at scale. A general solver is a reference for optimality, not the production planner.

## 6. Proof of concept (level A: synthetic warehouse, exact answers known)

Map: 21 × 13 cells of 1 m, shelf rows one cell high with 1 m aisles and one cross aisle (193 free cells). Omni robots, radius
0.3 m. World `collision_mode: unobstructed`, so collisions are counted, not prevented. Timings on w1 (i7-8700K, 8 CP-SAT workers).

```
python mapf_eval.py single                         # stage 1
python mapf_eval.py multi --n 8 --seeds 0 1 2      # stage 2, in ir-sim
python scale_plan.py 16,24,32,48                   # planning only
python task_alloc.py ortools|cuopt --tasks 60 --cap 60   # cuopt needs ~/.venv-robot
```

### Stage 1: one robot, ir-sim A* (corner to corner, 20 m × 12 m)

| A* moves | path | contacts with shelves | arrived |
|---|---|---|---|
| 8-connected (as shipped) | 28.5 m | **4** (diagonals cut shelf corners) | yes, 33.5 s |
| 4-connected (`AStar4` subclass) | 32.0 m | 0 | yes, 37.6 s |

The grid used by every multi-robot method below is read from this planner (`check_node`), so all methods see the
same free cells.

### Stage 2: 8 robots in ir-sim, 3 random instances

| method | clean runs (all arrive, 0 contacts) | robot–robot contacts | shelf contacts | plan time |
|---|---|---|---|---|
| ir-sim A* per robot, no coordination | 1/3 | 8, 2, 0 | 0 | 0.1–0.3 s |
| ir-sim A* + ORCA (ir-sim's multi-robot method) | 1/3 | 0 | 4, 3, 0 | 0.1–0.3 s |
| prioritized planning (A* + time + reservations) | **3/3** | 0 | 0 | 10–15 ms |
| CP-SAT (OR-Tools), time-expanded | **3/3** | 0 | 0 | 2.7–27 s |

Sum of travel times (s), PP vs CP-SAT: 134 vs 128, 84 vs 85, 96 vs 96. CP-SAT minimises the sum of costs at the smallest
makespan, so it can be one step worse on that sum (seed 1) while finishing 2 s sooner.

### Planning only, more robots (3 instances each, CP-SAT limit 60 s)

| robots | PP solved | PP time | CP-SAT solved | CP-SAT proved optimal | CP-SAT time | sum of costs, PP / CP-SAT |
|---|---|---|---|---|---|---|
| 16 | 3/3 | 0.02–0.03 s | 3/3 | 3/3 | 12–21 s | 296/235, 242/224, 223/194 |
| 24 | 3/3 | 0.03 s | 3/3 | 3/3 | 14–21 s | 357/324, 444/380, 360/341 |
| 32 | **0/3** | 0.04–1.4 s | 3/3 | 1/3 | 38–62 s | –/516, –/498 (bound 493), –/559 (bound 550) |
| 48 | **0/3** | 0.05–1.2 s | 3/3 | 0/3 | 62–63 s (limit) | –/908 (bound 668), –/901 (653), –/951 (798) |

At 48 robots CP-SAT returns a plan with no conflicts at the time limit, but 16–39 % above its lower bound: the general
solver is near its practical limit on this 193-cell map.

PP is fast but incomplete: it fails once the map is crowded (32 robots on 193 cells). CP-SAT always found a plan and
proves optimality up to about 24 robots here, but it is 1000× slower and its model grows with cells × agents × makespan.

### Task allocation: OR-Tools routing vs cuOpt (8 robots on the bottom row, pick cells at random, grid distances)

| tasks | max route per robot | OR-Tools (CPU, GLS, 5 s) | cuOpt (GPU RTX 3070, 5 s) |
|---|---|---|---|
| 57 | none | total 138, but one robot does all | total 134, one robot does all |
| 57 | 60 | total 172 | **total 162** |
| 57 | 40 | no solution | status 1 (fail), and it **returned routes over the cap** |
| 142 | 50 | no solution in 5 s | **total 306**, feasible |

Total distance alone gives everything to one robot: a balancing constraint or objective is required. Always check cuOpt's
status. CP-SAT benchmarks were running at the same time, so the CPU timings are slightly pessimistic. cuOpt's wall time
includes about 3 s of CUDA start-up.

## 4. Survey

### Single-robot planning

| method | idea | ir-sim | project or code |
|---|---|---|---|
| A* (Hart, Nilsson, Raphael 1968) | best-first search with an admissible heuristic | yes | PythonRobotics |
| JPS (Harabor and Grastien, AAAI 2011) | prunes symmetric grid paths | yes | |
| Theta*, Lazy Theta* (Nash et al. 2007/2010) | any-angle paths on grids | no | |
| Hybrid A* (Dolgov et al. 2010) | search over (x, y, θ) with car motion primitives | no | Nav2 Smac Hybrid-A* |
| State lattice (Pivtoraiko and Kelly 2009) | precomputed feasible motion primitives | no | Nav2 Smac Lattice |
| PRM (Kavraki et al. 1996), RRT (LaValle 1998) | sampling-based roadmap or tree | yes | OMPL |
| RRT*, PRM* (Karaman and Frazzoli 2011) | asymptotically optimal sampling | RRT* yes | OMPL |
| Informed RRT* (Gammell et al. 2014), BIT* | sampling focused on an ellipse around the best path | Informed RRT* yes | OMPL |

Projects: OMPL (sampling planners), Nav2 (ROS 2: NavFn, Smac 2D, Hybrid-A* and Lattice planners), PythonRobotics
(the source of ir-sim's grid planners).

### Multi-robot planning (MAPF and around it)

| family | method | complete / optimal | scale (literature) | code |
|---|---|---|---|---|
| decoupled | prioritized planning (Erdmann and Lozano-Pérez 1987; Silver's cooperative A* 2005) | no / no | large, but fails in dense maps | here (`mapf_core.py`) |
| search, optimal | CBS (Sharon et al. 2015), ICBS, CBSH2-RTC | yes / yes | tens to ~100 | Jiaoyang Li's GitHub, libMultiRobotPlanning (Hönig) |
| search, bounded | ECBS (Barer et al. 2014), EECBS (Li et al. AAAI 2021) | yes / bounded | hundreds | EECBS (C++) |
| rule or one-step | PIBT (Okumura et al. 2019/2022) | for some instances / no | thousands, milliseconds | pypibt |
| configuration search | LaCAM (AAAI 2023), LaCAM* (IJCAI 2023), engineered LaCAM* (AAMAS 2024) | yes / eventually optimal | thousands of agents in about a second | lacam3 (C++, Python binding since 2025) |
| large neighbourhood search | MAPF-LNS (Li et al. 2021), MAPF-LNS2 (AAAI 2022) | no / anytime | hundreds to thousands | MAPF-LNS2 (C++) |
| reduction to SAT, ILP or CP | MDD-SAT (Surynek et al. 2016), ILP on multi-commodity flow (Yu and LaValle 2016), BCP (Lam et al.) | yes / yes | tens to ~100 | **here: OR-Tools CP-SAT** |
| task + path | CBS-TA (Hönig et al. 2018), MAPD (Ma et al. 2017) | | | libMultiRobotPlanning |
| continuous time | CCBS (Andreychuk et al. 2019/2022) | yes / yes | tens | CCBS (C++) |
| execution on robots | ADG (Hönig et al. RA-L 2019), switchable ADG (Berndt et al.), TPG; WinkTPG (2025), SMART testbed (2025) | | thousands in simulation | SMART |
| reactive | ORCA (van den Berg et al. 2011), CBF | no / no | | in ir-sim |
| learning | PRIMAL, SCRIMP, MAPF-GPT; POGEMA benchmark (2024) | no / no | thousands | POGEMA |
| GPU | GPU time-space A* inside CBS (GACBS), the `cuplan` package (young) | | | not mature |

Survey: "Where Paths Collide" (arXiv 2505.19219, 2025). Benchmarks: the MovingAI MAPF benchmark and "Tracking Progress in
MAPF" (arXiv 2305.08446).

### Why nobody uses cuOpt for MAPF

cuOpt solves routing on a cost matrix. It has no time-expanded or conflict model, so it cannot express "two robots may not
be in one cell at one time". The GPU work in MAPF is in low-level searches (GACBS) and learned policies, not in general
solvers. Search-based solvers already handle 1000+ agents in seconds on a CPU. The real bottleneck is executing the plan on
real robots, which the ADG/TPG line addresses.

## Recommendation (to be turned into the plan, gate 5)

1. **Path layer:** port or bind a dedicated solver: **LaCAM\*** (lacam3 Python binding) for scale, and **PP/PIBT** in
   Python as the cheap baseline. Keep **CP-SAT** as the optimal reference for small instances (≤ 24 robots here), to measure
   the suboptimality of the others. cuOpt is not a path planner.
2. **Allocation layer:** **cuOpt or OR-Tools routing** for task allocation, with a route-length cap or a balancing
   objective. cuOpt was better on the larger capped case here. OR-Tools needs no GPU.
3. **Execution layer:** an **ADG** between the plan and the controllers, instead of time-indexed tracking. Run ORCA/CBF
   only as a safety layer, with shelves added as ORCA obstacles: ORCA without static obstacles pushed robots into shelves.
4. **ir-sim:** use 4-connected A*, or inflate cells by the robot radius, before using it as the low level.

Next stages: freeze the benchmark (maps from MovingAI plus this warehouse; 8–200 robots; success, sum of costs, makespan,
plan time, contacts in ir-sim; 25 instances per point), then level B/C tests with diff-drive robots and timing noise.
