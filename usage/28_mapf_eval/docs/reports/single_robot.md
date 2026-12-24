# Single-robot path planning in ir-sim: baseline benchmark (case file)

Stage 1 of the multi-robot work ([README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md)): measure ir-sim's own planners before extending them.

## Plan (frozen 2026-12-24, before results)

**Planners, as shipped, settings from `usage/20path_planning`:** A\* and JPS on `env.get_map(0.1)`; RRT
(`max_iter 5000`); RRT\* (`expand_dis 1.5`, `max_iter 5000`, first solution); Informed RRT\* (`max_iter 1500`,
runs all iterations); PRM (`n_sample 500`, `n_knn 10`, `max_edge_len 5`).

**Maps (robot is a circle):**

| map | source | size | obstacles | robot radius |
|---|---|---|---|---|
| warehouse | `mapf_eval.py` layout | 22 × 14 m | shelf rectangles, 1 m aisles (1.2 m free) | 0.3 m |
| perlin | `usage/20path_planning/path_planning.yaml` | 30 × 20 m | Perlin grid, 0.1 m | 0.2 m |
| cave | `usage/10grid_map` `cave.png` | 50 × 50 m | image grid | 0.5 m |

**Queries:** 10 per map, fixed seed 0. Start and goal are drawn where the clearance is at least radius + 0.1 m, at least
40 % of the map diagonal apart, and connected through cells with that clearance. Sampling planners: 3 seeds per query.

**Metrics per run:** success; planning time; path length; length ratio to the shortest *safe* path any planner found for
that query; minimum clearance along the path (sampled every 0.05 m, Euclidean distance transform on a 0.05 m raster
of the same map); **safe** = minimum clearance ≥ radius − 0.05 m (one raster cell of tolerance); total turning (rad).

**Execution in ir-sim (one seed):** omni robot, carrot follower at 1 m/s, `collision_mode: unobstructed`; obstacle
contacts and arrival time; time-out 3 × (path length / 1 m/s) + 10 s.

**Questions this answers:** which shipped planner is usable as the low level for multi-robot planning (safe, fast,
short), and what must change first. **No thresholds to pass:** this is a baseline, not a test of a new method.

## Audit notes (from reading the code, before running)

1. A\* and JPS check each cell as a square of one cell, **without the robot radius** (`check_node`). On a 1 m grid this
   cut shelf corners (4 contacts, [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md) stage 1). Sampling planners use the robot geometry.
2. A\* is 8-connected; its diagonal moves can pass between two diagonally adjacent occupied cells' corners.
3. RRT samples x and y from one square `[min(xmin, ymin), max(xmax, ymax)]`, so on a non-square map part of the samples
   fall outside the map and are rejected.
4. Every node check builds a shapely geometry: A\* took 22 s and PRM 31 s for the single query of `path_planning.yaml`
   (300 × 200 grid). Precomputing an occupancy array would remove most of that.

## Results (2026-12-24, 420 runs, `results/single_bench.jsonl`)

`python single_bench.py --queries 10 --seeds 3 --workers 6`, then `--report`. Six runs in parallel on the 12-thread
i7-8700K, so absolute times are about 1.5–2× a quiet machine; the ranking holds. "Executed" is seed 0 only.

| map | planner | success | safe | plan time median (max) s | length / best safe | min clearance median m | turning rad | executed: arrived, contacts |
|---|---|---|---|---|---|---|---|---|
| warehouse | astar | 10/10 | 1/10 | 6.01 (16.8) | 0.990 | 0.07 | 11.4 | 10/10, 30 |
| warehouse | jps | 10/10 | 1/10 | 3.37 (5.5) | 1.019 | 0.07 | 2.4 | 10/10, 26 |
| warehouse | rrt | 30/30 | 30/30 | 0.15 (0.5) | 1.202 | 0.33 | 12.6 | 10/10, 2 |
| warehouse | rrtstar | 30/30 | 30/30 | 0.11 (0.3) | 1.179 | 0.33 | 9.5 | 10/10, 0 |
| warehouse | irrtstar | 30/30 | 30/30 | 1.84 (4.7) | 1.008 | 0.29 | 3.5 | 10/10, 9 |
| warehouse | prm | 30/30 | 30/30 | 6.58 (6.8) | 1.039 | 0.31 | 5.1 | 10/10, 5 |
| perlin | astar | 10/10 | 0/10 | 10.97 (28.8) | 0.987 | 0.07 | 21.2 | 10/10, 58 |
| perlin | jps | 10/10 | 0/10 | 5.54 (9.7) | 1.099 | 0.07 | 13.3 | 10/10, 68 |
| perlin | rrt | 30/30 | 30/30 | 0.53 (1.7) | 1.233 | 0.20 | 17.1 | 10/10, 1 |
| perlin | rrtstar | 30/30 | 30/30 | 0.46 (2.0) | 1.313 | 0.20 | 13.2 | 10/10, 3 |
| perlin | irrtstar | 27/30 | 27/27 | 3.83 (9.7) | 1.084 | 0.20 | 8.6 | 9/9, 6 |
| perlin | prm | 29/30 | 29/29 | 30.50 (31.1) | 1.045 | 0.20 | 7.1 | 9/9, 4 |
| cave | astar | 10/10 | 2/10 | 15.08 (31.5) | 0.987 | 0.12 | 16.1 | 10/10, 19 |
| cave | jps | 10/10 | 1/10 | 12.94 (30.5) | 1.008 | 0.12 | 7.9 | 10/10, 25 |
| cave | rrt | 30/30 | 30/30 | 0.43 (1.3) | 1.260 | 0.53 | 35.5 | 10/10, 0 |
| cave | rrtstar | 30/30 | 30/30 | 0.37 (0.9) | 1.205 | 0.58 | 24.0 | 10/10, 1 |
| cave | irrtstar | 30/30 | 30/30 | 3.01 (7.0) | 1.136 | 0.54 | 19.5 | 10/10, 2 |
| cave | prm | 22/30 | 22/22 | 11.29 (11.5) | 1.025 | 0.58 | 6.5 | 2/2, 0 |

Figure: `results/single_paths_q0.png` (query 0 of each map, all planners, with the robot-radius line).

### What the numbers say

1. **A\* and JPS are unsafe as shipped:** 5 of 60 paths keep the robot radius; 226 contacts in 60 executions. Their
   "length / best safe" below 1 is not a better path: they cut through gaps the robot does not fit (figure, cave).
   Cause confirmed by the audit: cells are checked without the robot radius.
2. **A\* and JPS are slow:** 3–15 s median, up to 31 s, on 140 × 220 to 300 × 200 cells. A grid search of that size
   should take milliseconds: the cost is the per-node shapely check (audit note 4), not the search.
3. **RRT\* (first solution) is the best shipped planner today:** 90/90 success, all safe, 0.1–0.5 s median, but 18–31 %
   longer than the best safe path and wiggly (9–24 rad of turning).
4. **Informed RRT\* gives the shortest safe paths** (1–14 % over the best) at 2–4 s; it failed 3/30 on Perlin within
   1500 iterations. **PRM** is short (2–5 % over) but slow (7–31 s, it builds the roadmap per query) and failed 8/30
   in the cave (500 samples are too few for 50 × 50 m).
5. **"Safe" planners still touch in execution** (2–9 contacts per map for Informed RRT\* and PRM): they plan with
   zero margin, so the path passes at exactly the robot radius and any tracking error is a contact. RRT and RRT\*
   (whose paths have a bit of slack) had 0–3.

### Next steps (each is a separate change to be measured with this benchmark; none started)

| # | change | expected effect | cheap? |
|---|---|---|---|
| 1 | grid planners on a **C-space grid**: occupancy dilated by robot radius + margin, read from a precomputed array | A\*/JPS safe; time from seconds to ~10–100 ms | yes |
| 2 | **safety margin** (inflation or a clearance cost, as in Nav2's costmap) for all planners | execution contacts to 0 | yes |
| 3 | **path post-processing**: line-of-sight shortcut, then smoothing | grid paths lose the zig-zag (turning ÷ 3–5); RRT\* length ratio toward 1.05 | yes |
| 4 | any-angle search (Theta\*), or Hybrid A\* for diff/Ackermann robots | shorter grid paths without post-processing; kinematic feasibility | medium |
| 5 | fix RRT square sampling (audit 3) | fewer wasted samples on non-square maps | trivial |

Step 1 is also what the multi-robot work needs: prioritized planning and CBS call a single-robot space-time A\* many
times, so a fast, radius-aware A\* is the base of everything in [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md).
