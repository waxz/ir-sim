# Reproducing published results (single robot and multi robot)

Started 2026-12-24. Data and external code live outside the repos, in `/mnt/disk-1/dev/planning_bench/`:
`data/movingai_grid` (DAO maps and scenarios), `data/mapf` (MAPF benchmark maps and random scenarios),
`ext/lacam3` (commit 1c3ecf8, Release build).

## 1. Single robot: MovingAI grid benchmark (Sturtevant 2012)

**Published result:** every query in the `.scen` files carries its optimal length (8-connected, diagonal cost √2,
no corner cutting). Source: movingai.com/benchmarks, [benchmarks.pdf](https://webdocs.cs.ualberta.ca/~nathanst/papers/benchmarks.pdf).

**Run:** `python movingai_single.py --maps arena den312d lak303d ost003d --per-map 20` (20 queries per map spread over the
length buckets). ir-sim's `AStarPlanner` and `JPSPlanner` run on `irsim.world.map.Map(grid=...)` with 1 m cells.
A reference A\* written to the MovingAI rules checks the reading of the files.

| map | size | reference A\* = published | planner | success | median length / optimal | max | shorter than optimal | queries with corner cuts | median time s (max) |
|---|---|---|---|---|---|---|---|---|---|
| arena | 49×49 | 20/20 | A\* | 19/20 | 1.0000 | 1.0000 | 0 | 1 | 0.11 (2.4) |
| arena | 49×49 | 20/20 | JPS | 15/20 | 1.0000 | 1.1473 | 0 | 2 | 0.21 (0.7) |
| den312d | 65×81 | 20/20 | A\* | 15/20 | 1.0000 | 1.0552 | 3 | 10 | 0.69 (2.5) |
| den312d | 65×81 | 20/20 | JPS | 15/20 | 1.0000 | 1.0552 | 3 | 11 | 0.25 (0.9) |
| lak303d | 194×194 | 20/20 | A\* | 18/20 | 1.0072 | 1.0193 | 0 | 9 | 8.34 (17.8) |
| lak303d | 194×194 | 20/20 | JPS | 17/20 | 1.0129 | 1.0810 | 0 | 12 | 3.26 (10.6) |
| ost003d | 194×194 | 20/20 | A\* | 17/20 | 1.0033 | 1.0119 | 2 | 14 | 8.62 (15.2) |
| ost003d | 194×194 | 20/20 | JPS | 15/20 | 1.0119 | 1.0673 | 1 | 13 | 1.19 (8.3) |

**Result: not reproduced.** The reference A\* matches all 80 published lengths, so the data are read correctly.
ir-sim's A\* fails 11 of 80 solvable queries and JPS 18 of 80. A\* paths are up to 5.5 % longer than optimal, and JPS
paths up to 14.7 % longer (JPS should be optimal). Both cut blocked corners.

**Cause (confirmed by acting on it).** A planner node *i* sits at `i·res + origin`, and `check_node` tests a square of
one cell *centred* there. The grid stores cell *i* from `i·res` to `(i+1)·res`, so the square straddles four cells.
Free cells next to an obstacle look blocked, which closes one-cell passages. Replacing `check_node` with a lookup of
the node's own cell, on 12 failing or non-optimal A\* queries:

- all 5 failures are solved;
- the 2 longer-than-optimal paths become optimal;
- all remaining differences are paths *shorter* than optimal, from corner cutting.

So there are two separate issues:

1. **A half-cell offset** between planner nodes and grid cells. This is a bug: it causes the failures and the
   too-long paths.
2. **Diagonal moves past blocked corners are allowed.** This is a convention difference from MovingAI, and it is
   unsafe for a robot of any size.

Measured planning times: A\* takes 8 s and JPS 1–3 s on 194×194 maps. The reference A\*, in plain Python with
`heapq`, takes 0.03–0.04 s median (0.13 s max) on the same maps: about 200× faster than ir-sim's A\*, while
searching the same grid.

## 2. Multi robot: lacam3 (Okumura, "Engineering LaCAM\*", AAMAS 2024, arXiv 2308.04292)

**Published results** (arXiv HTML v2; the paper's PC was a 28-core i9-10940X, and runs were sequential):

- Sec. 8.1 and Fig. 8: on random-32-32-20 with 409 agents (25 instances × 4 seeds, 10 s), the enhanced LaCAM\*
  reduces cost by about 30 % against the original LaCAM\*. The Fig. 8 label is 29.5 %.
- Sec. 8.2: 800 instances (32 maps × 25, maximum agents ≤ 1000, 30 s). The original LaCAM\* solved all of them;
  the enhanced version failed one (maze-32-32-4); LNS2 solved 510/800 (64 %).

**Run:** `python run_lacam3.py all`, then `top`, then `report`. The option sets are copied from the repo's
`scripts/config/exp_all` and `exp_top`. Here: 1 seed instead of 4 (8.1), and 1 instance per map instead of 25 (8.2).
Machine: w1, i7-8700K, 6 cores.

**Repo note:** `exp_top/lacam3.yaml` passes `--recursive-time-out`, which the binary does not accept. Its flag is
`--recursive-time-limit`, which is used here.

### Results (2026-12-24)

**Sec. 8.1, random-32-32-20, 409 agents, 10 s, 25 instances, seed 1.** Both solvers solved 25/25.

| | original LaCAM\* settings (`baseline`) | lacam3 |
|---|---|---|
| sum-of-loss / LB, median | 2.811 | 2.018 |
| first solution, median | 21 ms | 434 ms |
| **cost reduction against `baseline`** | | **mean 28.2 % (range 23.3–31.7 %)** |
| paper | | about 30 % (Fig. 8 label 29.5 %), 4 seeds, i9-10940X |

**Reproduced.** 28.2 % on one seed against about 30 % on four. The gap is within the spread across instances
(23–32 %) and the difference in machines (6 cores here, 14 in the paper; lacam3's refiners are multi-threaded).
Building the C++ planner overlapped with a few of these runs.

**Sec. 8.2, 32 maps, maximum agents (≤ 1000), 30 s, instance 1 of each map.** LaCAM\* (`lacam2` settings) solved
32/32 and lacam3 solved 32/32. lacam3 has the lower sum-of-loss on 31 of 32 maps: median ratio to the lower bound
1.26 against 1.66 for LaCAM\*. It is near optimal on the city and game maps (1.002–1.02) and worst on mazes and rooms
(3–5). On maze-32-32-4 it is the only map where lacam3 is worse (5.40 against 5.18); that is also the map of the one
failure reported in the paper.

**Consistent with the paper:** LaCAM\* solves everything, and lacam3 solves everything here (the paper reports 1
failure in 800, which a sample of 32 is unlikely to hit) with much better quality. LNS2's 64 % was not re-run.

### Our planners against lacam3, on the same benchmark and metric

`python mapf_vs_lacam3.py 25 50 100 200 409` on random-32-32-20, instance 1, with the first *n* agents. The lower
bound is checked to equal lacam3's.

| agents | LB | lacam3, 10 s: SoL/LB, first solution | ours, prioritized planning (Python): SoL/LB, time | ours, CP-SAT (60 s limit): SoL/LB, time |
|---|---|---|---|---|
| 25 | 517 | 1.017, 68 ms | 1.116, 0.20 s | 1.021, 77 s ("optimal") |
| 50 | 1082 | 1.038, 38 ms | failed after 39 s | no solution, 87 s |
| 100 | 2253 | 1.056, 19 ms | failed after 28 s | not run |
| 200 | 4429 | 1.209, 72 ms | failed after 33 s | not run |
| 409 | 9101 | 1.960, 242 ms | failed after 29 s | not run |

What this says about our planners:

1. **CP-SAT's "optimal" is not sum-of-costs optimal.** It is optimal only among plans of the smallest makespan.
   lacam3 found a cheaper plan (1.017 against 1.021) by using a longer makespan. CP-SAT also overruns its limit,
   because model building is not counted.
2. **Our prioritized planning fails from 50 agents on this dense map**, and takes about 30 s to fail. lacam3 solves
   409 agents in 0.24 s. The warehouse results in [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md) were on a much smaller map; this is the real
   comparison.
3. The path planner to build is therefore not ours as written: either bind lacam3 (C++, MIT licence), or write PIBT
   or LaCAM on the C++ grid core in `cpp/`.

## 3. Our C++ planner (`cpp/`, irplan) in the ir-sim single-robot benchmark

Same 30 queries as [single_robot.md](single_robot.md); deterministic, so one run per query.
`cpp` inflates by radius + 0.05 m and `cpp_m15` by radius + 0.15 m, both on a 0.05 m raster with the shortcut on.
The length ratio is to the best safe path of any planner, including ours.

| map | planner | success | safe | plan time median (max) | length / best safe | min clearance median m | turning rad | executed: arrived, contacts |
|---|---|---|---|---|---|---|---|---|
| warehouse | ir-sim A\* | 10/10 | 1/10 | 6.0 s (16.8) | 1.005 | 0.07 | 11.4 | 10/10, 30 |
| warehouse | ir-sim RRT\* | 30/30 | 30/30 | 0.11 s (0.31) | 1.202 | 0.33 | 9.5 | 10/10, 0 |
| warehouse | ir-sim Informed RRT\* | 30/30 | 30/30 | 1.84 s (4.72) | 1.022 | 0.29 | 3.5 | 10/10, 9 |
| warehouse | **cpp** | 10/10 | 10/10 | **4.5 ms (13.8)** | **1.000** | 0.37 | 3.2 | 10/10, **0** |
| warehouse | **cpp_m15** | 7/10 | 7/7 | 2.9 ms (13.2) | 1.013 | 0.47 | 3.0 | 7/7, **0** |
| perlin | ir-sim A\* | 10/10 | 0/10 | 11.0 s (28.8) | 1.002 | 0.07 | 21.2 | 10/10, 58 |
| perlin | ir-sim RRT\* | 30/30 | 30/30 | 0.46 s (2.04) | 1.349 | 0.20 | 13.2 | 10/10, 3 |
| perlin | ir-sim Informed RRT\* | 27/30 | 27/27 | 3.83 s (9.70) | 1.132 | 0.20 | 8.6 | 9/9, 6 |
| perlin | **cpp** | 10/10 | 10/10 | **6.4 ms (14.3)** | **1.000** | 0.26 | 4.3 | 10/10, **0** |
| perlin | **cpp_m15** | 7/10 | 7/7 | 6.9 ms (13.0) | 1.054 | 0.36 | 6.5 | 7/7, **0** |
| cave | ir-sim A\* | 10/10 | 2/10 | 15.1 s (31.5) | 1.034 | 0.12 | 16.1 | 10/10, 19 |
| cave | ir-sim RRT\* | 30/30 | 30/30 | 0.37 s (0.88) | 1.265 | 0.58 | 24.0 | 10/10, 1 |
| cave | ir-sim Informed RRT\* | 30/30 | 30/30 | 3.01 s (6.99) | 1.204 | 0.54 | 19.5 | 10/10, 2 |
| cave | **cpp** | 10/10 | 10/10 | **30 ms (90)** | **1.000** | 0.56 | 2.0 | 10/10, 1 |
| cave | **cpp_m15** | 10/10 | 10/10 | 30 ms (90) | 1.002 | 0.66 | 2.0 | 10/10, **0** |

Full table with all planners: `python single_bench.py --report results/single_bench_all.jsonl`.

- **`cpp` gives the best safe path on all 30 queries**, faster than ir-sim's planners by median 12–83× (RRT, RRT\*), 400–1700× (A\*, JPS) and up to 4800× (PRM), with the least
  turning. One-off inflation per map takes 2–46 ms.
- **Execution:** `cpp` touched an obstacle once in 30 runs (cave query 8). Its planned clearance there was 0.058 m
  over the radius, and tracking error at a corner used it up. `cpp_m15` had 0 contacts in 24 runs.
- **`cpp_m15` failures (6/30) are correct refusals.** In 4 the goal has less clearance than radius + 0.15 m (the
  queries only guarantee radius + 0.1 m); in 2 a Perlin passage is narrower than 2 × (radius + 0.15 m).
- **There is no published result for these ir-sim maps.** The published check for this planner is MovingAI
  (5,140/5,140 optimal; [cpp/README.md](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md)).

## Summary against published results

| published result | ours | status |
|---|---|---|
| MovingAI grid optimal lengths (Sturtevant 2012) | ir-sim A\*/JPS: 11 and 18 failures in 80, up to 5.5 % and 14.7 % longer | **not reproduced**: half-cell offset (bug) and corner cutting (convention) |
| same | our C++ A\*: 5,140/5,140 equal within 1e-7, about 1 ms on 194² | **reproduced** |
| lacam3 Sec. 8.1: about 30 % cost reduction against LaCAM\* | 28.2 % (23–32 %), 25/25 solved | **reproduced** |
| lacam3 Sec. 8.2: LaCAM\* solves all, lacam3 fails 1/800 | 32/32 and 32/32 on instance 1 | **consistent** (sample of 32) |

## 4. Our C++ LaCAM against the lacam3 binary (2026-12-24)

`python mapf_bench_cpp.py random ...`, `top ...`, `report` ([`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py), results in
`results/mapf_cpp.jsonl`). Both metrics for every solver, the same lower bound. Our plans are checked by `check_plan`.
The full tables are in [cookbook chapter 15](../cookbook/15-scaling.md).

- **random-32-32-20, 25 instances per size, 10 s.** Ours and lacam3 `--no-all` (vanilla LaCAM) have the same success
  (25/25 up to 300 agents, 24/25 at 409) and the same quality (SoL/LB 1.149 vs 1.139 at 50 agents, 1.651 vs 1.670 at
  200, 3.017 vs 3.007 at 409). All our plans are valid.
- **32 maps, maximum agents, 30 s.** Both solve 26/32 and fail on the same 6 maps. The reference LaCAM\* settings
  (PIBT swap on) and lacam3 solve 32/32.
- **Our anytime mode** barely improves within 10 s (SoL/LB 3.049 at 409 agents vs 2.810 for the reference LaCAM\*
  settings), and its first solution comes 50× later (0.87 s vs 15 ms).

**Conclusion.** Vanilla LaCAM is reproduced by an independent implementation. The gap to LaCAM\* is most likely PIBT's
swap operation; testing that is the next experiment.

**Corrections to earlier sections.** The comparison in section 2 ("our planners against lacam3") put our sum of costs
next to lacam3's sum of loss. lacam3's sum of loss does not count waits at the goal. The CP-SAT claim there
(1.021 vs 1.017) compared different metrics; see [cookbook chapter 21](../cookbook/21-case-studies.md), cases 12 and 14.
`mapf_vs_lacam3.py` now prints lacam3 on both metrics. Rerun at 25 agents: lacam3 SoC/LB 1.044 (SoL/LB
1.017), CP-SAT SoC/LB 1.023. On the same metric CP-SAT's plan is the better one. (CP-SAT did not prove optimality
in that rerun, 82 s, with other jobs on the machine.)

## 5. The PIBT swap operation (2026-12-24)

Hypothesis from section 4: the gap between vanilla LaCAM and the reference LaCAM\* settings is PIBT's swap operation.
Test: implement only that, as an option (`mode = lacam_swap`, `lacamstar_swap`), exactly as in lacam3's `pibt.cpp`.
Run the same benchmark alone on the machine.

- **32 maps, 30 s:** LaCAM + swap solves **32/32** (vanilla 26/32), first solution median 0.10 s, max 0.77 s
  (reference LaCAM\* settings 0.33 s, 3.86 s). All plans valid.
- **random-32-32-20, 409 agents, 25 instances:** 25/25 (vanilla 24/25), first solution in 9 ms (vanilla 0.38 s),
  SoL/LB 2.868 (vanilla 3.017; reference LaCAM\* settings 2.810 on 10 instances).
- **Our warehouse, 16–48 robots:** valid on every instance. Sum of costs 1.2–1.9× CP-SAT's (vanilla LaCAM up to
  3.1×); worse than vanilla on one 24-robot instance (575 vs 510). One 48-robot instance unsolved by vanilla LaCAM in 10 s is solved by LaCAM + swap in 1 ms.

**Conclusion: confirmed.** The swap operation accounts for the difference. Our anytime mode does not improve
large instances within 30 s, and neither do the reference LaCAM\* settings. The remaining gap to lacam3 (SoL/LB 2.0
at 409 agents) is its further engineering. Full tables in [cookbook chapter 15](../cookbook/15-scaling.md).

## 6. Monte-Carlo configuration generation (2026-12-24)

Change: `mc10`, 10 PIBT runs per successor, keep the lowest edge cost + sum of distances (as lacam3's
`--pibt-num 10`). The reference was run with the same change (LaCAM\* settings, `--pibt-num 10`, no threads).

- **random-32-32-20, 10 instances:** SoL/LB 1.634 → 1.549 at 200 agents, 2.907 → 2.724 at 409 (reference
  1.608 → 1.520, 2.810 → 2.639). First solution 9 → 177 ms at 409 agents (reference 15 → 95 ms).
- **32 maps, 30 s:** per-map gain median 3.4 % (ours, 31 maps) and 3.6 % (reference, 32 maps); never worse. Ours
  leaves maze-32-32-4 unsolved (1 of 5 seeds solves it), the reference solves it in 3–24 s. Cause, measured: the
  greedy choice slows both on that maze, and our search throughput is 1.7× lower (8,262 vs 13,807 configurations
  in 10 s).

**Conclusion: reproduced** (same gain in both). Not the source of lacam3's large gain; that leaves SUO and LNS
refinement. Full text in [cookbook chapter 15](../cookbook/15-scaling.md).

## 7. LNS refinement (2026-12-24)

Change: `lacam_swap_lns`, MAPF-LNS after the first solution (groups of 1-30 agents, space-time A\*, keep if the
group's sum of costs does not rise), single-threaded, until the time limit. Reference: LaCAM\* settings with one
refiner (`--refiner-num 1`; needs multi-threading on, see cookbook case 17).

- **random-32-32-20, 10 instances, 10 s:** SoL/LB 1.634 -> 1.226 (200 agents), 2.907 -> 2.538 (409). Reference
  1.608 -> 1.224, 2.810 -> 2.486. lacam3 full: 1.185, 2.002.
- **32 maps, 30 s:** median per-map gain 1.2 % (ours) vs 10.8 % (reference). Ours runs 1-90 LNS rounds on the
  1,000-agent maps and thousands on small ones, where it equals or beats the reference.
- **Our warehouse vs CP-SAT (10 s vs 60 s):** sum of costs median 1.000 x CP-SAT, max 1.068
  ([`warehouse_vs_cpsat.py`](https://github.com/waxz/path-planner-dev/blob/main/warehouse_vs_cpsat.py), `results/warehouse_vs_cpsat.md`). Below two "proved optimal"
  CP-SAT values (368 vs 380, 514 vs 516): CP-SAT's optimum is only among minimum-makespan plans.

**Conclusion: reproduced** on small and medium instances; limited by low-level search speed on large ones (SIPP next).

## 8. SIPP in the refiner, and the refiner's objective (2026-12-25)

Change: SIPP instead of space-time A\* in the LNS refiner (`_lnssipp`), with either objective: arrival time (sum of
costs) or lacam3's sum of loss (`_lnssipp_sol`).

- **Speed:** hundreds to thousands of LNS rounds in 30 s on the 1,000-agent maps (A\*: 1-90).
- **Objective:** the SoC objective lowered SoC but raised SoL on large maps (brc202d SoL/LB 1.085 -> 1.198). The SoL
  objective: 1.022 (reference refiner 1.036).
- **32 maps, 30 s, SoL/LB median:** ours (SIPP, SoL) 1.305; reference LaCAM\* + refiner 1.373; lacam3 full 1.266.
  Ours <= reference on 19/32 maps, within 2 % of lacam3 on 15, better than lacam3 on 5. Behind on dense rooms and
  mazes. All 32 plans valid.
- **random-32-32-20, 10 s:** SoL/LB 1.173 at 200 agents (lacam3 full 1.185), 2.444 at 409 (lacam3 2.002).
- **Our warehouse vs CP-SAT (SoC objective):** median 0.999 x CP-SAT, max 1.035 (`results/warehouse_vs_cpsat_sipp.md`).

**Conclusion.** The refiner is reproduced, including its speed. The remaining gap to lacam3 is on dense maps.
