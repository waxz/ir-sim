# Path-planning benchmark: from one robot to a thousand

<div class="hero" markdown="1">
<p class="lead">A C++ planner for one robot and for many, measured against published optima, the reference MAPF solver
lacam3, CP-SAT, and the planners that ship with the ir-sim robot simulator. Every number here is reproducible from the
repository; every plan of ours was checked by an independent validator.</p>
</div>

<div class="kpis">
<div class="kpi"><div class="v">5,140 / 5,140</div><div class="l">published MovingAI optimal paths reproduced (one robot)</div></div>
<div class="kpi"><div class="v">0 contacts</div><div class="l">ours driven in ir-sim, where every shipped ir-sim planner touched obstacles</div></div>
<div class="kpi"><div class="v">200 / 200</div><div class="l">robots across a 140 m circle in 203 s; ir-sim ORCA: 180 / 200 after 400 s</div></div>
<div class="kpi"><div class="v">+3.4 %</div><div class="l">median gap to lacam3 on 32 maps (up to 1,000 agents), on 1 core instead of 4.6–7.5</div></div>
<div class="kpi"><div class="v">0.999 ×</div><div class="l">CP-SAT's cost on a narrow-aisle warehouse, in 10 s on 1 core (CP-SAT: 60 s, 8 workers)</div></div>
</div>

## 1. ir-sim's own scenes, ir-sim's methods against ours

The three example scenes that ship with ir-sim, unchanged except for counting contacts instead of stopping robots.
ir-sim's methods use the settings of its own example scripts. Full tables: [the ir-sim report](reports/irsim_bench.md).

| scene | ir-sim | ours |
|---|---|---|
| one robot on a Perlin map (`path_planning.yaml`) | 6 planners: none keeps the 0.2 m robot radius except PRM; 1–4 contacts each when driven; 1.3–29 s to plan | keeps 0.36 m clearance, **0 contacts**, 27.8 m (shortest safe), **0.5 s** |
| 10 diff-drive robots swap across a circle (`collision_avoidance.yaml`) | RVO: all arrive, last at **11.9 s**, 0 contacts | LaCAM + LNS on a body-sized grid: all arrive, last at 15.6 s, 0 contacts |
| 200 robots swap across a 140 m circle (`orca_behavior_world.yaml`) | ORCA: **180 / 200** arrived by 400 s; jams in the centre | **200 / 200**, last at **203 s**, 0 contacts, 2 s of planning |

<figure><img src="media/irsim_bench/planning_compare.gif" alt="one robot: ir-sim A*, ir-sim RRT*, ours">
<figcaption>One robot, rendered by ir-sim: ir-sim A* and RRT* cut corners (contacts); ours keeps its margin.</figcaption></figure>

<figure><img src="media/irsim_bench/orca200_compare.gif" alt="200 robots: ir-sim ORCA vs ours">
<figcaption>200 robots: ir-sim's ORCA (left) congests in the centre; our plan (right) moves everyone through.</figcaption></figure>

<figure><img src="media/irsim_bench/circle10_compare.gif" alt="10 robots: ir-sim RVO vs ours">
<figcaption>10 diff-drive robots: RVO (left) is faster on this open scene; ours (right) follows grid cells at 0.8 m/s.</figcaption></figure>

## 2. Many robots on the MAPF benchmark

32 maps of the MovingAI MAPF benchmark, scenario 1, the maximum agent count of each (up to 1,000), 30 s wall time.
Quality is the **sum of loss** (lacam3's metric) divided by the lower bound (sum of shortest paths): 1.0 is the bound.

| solver | solved | sum of loss / LB, median | CPU cores | first plan, median |
|---|---|---|---|---|
| ours: LaCAM + PIBT swap + LNS refinement (SIPP) | 32 / 32 | **1.305** | **1** | **0.10 s** |
| reference LaCAM\* + refiner (lacam3 binary) | 32 / 32 | 1.373 | ~2 | 0.15 s |
| lacam3, full engineering (AAMAS 2024) | 32 / 32 | **1.266** | 4.6–7.5 | 3.1 s |

![quality per map](media/plots/quality_per_map.png)

<div class="grid2">
<figure><img src="media/plots/gap_per_map.png" alt="gap per map"><figcaption>Per-map gap to lacam3: better on 5 maps, within 2 % on 10.</figcaption></figure>
<figure><img src="media/plots/cpu_cost.png" alt="CPU cost"><figcaption>CPU-seconds in a 30 s run: lacam3 buys part of its lead with 5–7× the compute.</figcaption></figure>
</div>

**Is the gap real?** Three seeds per solver on four maps:

| map | ours | lacam3 | gap of medians | verdict |
|---|---|---|---|---|
| Berlin_1_256 (1,000 agents) | 1.010–1.011 | 1.005 | +0.5 % | real, small |
| random-32-32-20 (409) | 2.28–2.36 | 1.95–2.00 | +17.9 % | real |
| maze-32-32-4 (395) | 4.78–5.44 | 3.44–5.44 | −1.2 % | seed noise |
| warehouse-10-20-10-2-1 (1,000) | 1.79–2.17 | 1.31–1.37 | +44 % | real |

**At equal compute** (ours on one thread for as many seconds as lacam3 used CPU-seconds): the gap falls from +0.6 % to
**+0.2 %** on Berlin and from +18 % to **+7 %** on random-32-32-20. Details: [gap report](reports/gap_report.md).

## 3. One robot

| benchmark | result |
|---|---|
| MovingAI grid optima (6 maps, 5,140 queries) | all reproduced, max error 7e-8, about 1 ms per query on 194 × 194 maps |
| ir-sim maps (warehouse, Perlin, cave; 30 queries, each driven in ir-sim) | best safe path on 30 / 30, median 4.5–30 ms; 0 contacts with a 0.15 m margin |
| ir-sim's own A\* / JPS on MovingAI | 11 and 18 of 80 solvable queries unsolved: a half-cell offset in their grid check |

<div class="grid2">
<figure><img src="media/single/cave_paths.png" alt="cave paths"><figcaption>Cave map: every planner's path; the light line is the robot radius from obstacles.</figcaption></figure>
<figure><img src="media/single/cave_ours.gif" alt="ours driven in ir-sim"><figcaption>Our path, driven in ir-sim: 0 contacts.</figcaption></figure>
</div>

## 4. A narrow-aisle warehouse against CP-SAT

![warehouse vs CP-SAT](media/plots/warehouse_vs_cpsat.png)

LaCAM's first plan costs up to 2.4× CP-SAT's; after LNS refinement (10 s, one core) the median is **0.999×**, and on
three instances it is *below* CP-SAT's "proved optimum". There is no contradiction: CP-SAT's model fixes the makespan
to its minimum and is optimal only among those plans.

<figure><img src="media/warehouse/warehouse_32_irsim.gif" alt="32 robots in ir-sim">
<figcaption>32 robots executing the plan in ir-sim (blue: moving, gray: arrived), 0 contacts.</figcaption></figure>

## 5. Every map

The [gallery](media/README.md) has a traffic image and an animated plan for each of the 32 MAPF maps and the warehouse.

<div class="grid2">
<figure><img src="media/mapf/Berlin_1_256.gif" alt="Berlin, 1,000 agents"><figcaption>Berlin_1_256, 1,000 agents.</figcaption></figure>
<figure><img src="media/mapf/maze-32-32-4.gif" alt="maze"><figcaption>maze-32-32-4: the last agents queue through one corridor.</figcaption></figure>
</div>

## 6. How it was measured

- **Machine:** Intel i7-8700K (6 cores), 31 GB, Ubuntu. Wall-time limits; CPU time measured with `/usr/bin/time`.
- **Same instances, same metric, same lower bound** for every solver, computed by the same code. We report both sum of
  loss (lacam3's metric) and sum of costs, which differ by how waits at the goal are counted.
- **Every plan of ours** passes an independent checker (vertex and swap conflicts, valid moves, starts and goals).
- **Reproduced first:** MovingAI's optimal lengths, and the lacam3 paper's main result (28.2 % against about 30 %),
  before comparing anything of ours. See [reproduction](reports/reproduction.md).

**Caveats.** One instance per map and one seed for the 32-map table (seed variance above for four maps). The lacam3
rows on the 32 maps come from earlier runs. The ir-sim scenes were changed only to count contacts (`collision_mode:
unobstructed`) and to stop after one swap (`loop: false`). Our multi-robot plans in ir-sim use a grid sized for the
robots' bodies, which is coarser than the free-space methods they are compared with.

## 7. Reproduce

```sh
git clone https://github.com/waxz/path-planner-dev && cd path-planner-dev
pip install ir-sim numpy scipy shapely matplotlib pyyaml ortools pyrvo pybind11 markdown
cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$(which python) -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
make -C cpp/build -j && ./cpp/build/test_irplan
python irsim_bench.py all          # ir-sim's scenes (section 1)
python mapf_bench_cpp.py report    # MAPF tables (section 2), after downloading the benchmark: see README
python make_media.py all           # every figure and animation
python docs/build_site.py          # this site
```

## Read more

- [Reports](reports/index.md): the ir-sim comparison, the gap report, reproductions, single-robot study, simulator speed.
- [The cookbook](cookbook/README.md): 23 chapters from configuration space to multi-agent path finding, beginner to PhD,
  with self-checking demos. Chapter 23 is the project's progress and lessons.
