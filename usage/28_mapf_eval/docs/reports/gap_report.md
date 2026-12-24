# Gap report: our C++ MAPF planner against the lacam3 baselines

Date 2026-12-25. Machine: w1, i7-8700K (6 cores, 12 threads), 31 GB. Instances: MovingAI MAPF benchmark, random
scenarios. Ours: `cpp/build/irplan_mapf` (commit e2b0ad5). Baselines: the lacam3 binary (Kei18/lacam3 1c3ecf8) in three
settings. Data: `results/mapf_cpp.jsonl`, `results/cpu_time.jsonl`, `results/equal_cpu.jsonl`,
`results/warehouse_vs_cpsat_sipp.md`.

## The solvers

| name | what | threads |
|---|---|---|
| **ours, first solution** | LaCAM + PIBT swap, stops at the first solution | 1 |
| **ours, refined** | the same + LNS refinement with SIPP, sum-of-loss objective, until the time limit (`lacam_swap_lnssipp_sol`) | 1 |
| lacam3 vanilla | `--no-all`: plain LaCAM, first solution | 1 |
| reference LaCAM\* + refiner | LaCAM\* settings of the paper, one LNS refiner thread | ~2 |
| **lacam3, full** | all of the AAMAS-24 engineering: LaCAM\*, swap, Monte-Carlo generation, SUO, 4 refiners, recursion | 5–8 |

**Metrics.** SoL = sum of loss (lacam3's metric: waits at the goal are free), SoC = sum of costs (until final
arrival). Both are divided by the same lower bound (sum of shortest paths), so 1.000 is the bound and lower is better.
Every plan of ours is checked by an independent validator; all were valid.

## 1. Solution quality

### 32 maps, maximum agents (up to 1,000), instance 1, 30 s wall time

| solver | solved | SoL/LB median | SoL/LB geo-mean | SoC/LB median |
|---|---|---|---|---|
| ours, first solution | 32/32 | 1.695 | 1.817 | 2.094 |
| lacam3 vanilla | 26/32 | 1.579 | 1.653 | 1.835 |
| reference LaCAM\* + refiner | 32/32 | 1.373 | 1.563 | 1.745 |
| **ours, refined** | **32/32** | **1.305** | **1.569** | **1.534** |
| **lacam3, full** | 32/32 | **1.266** | **1.497** | **1.435** |

**Per map, ours (refined) against lacam3 (full), SoL:** median gap **+3.4 %**, geometric mean +4.8 %.

| gap | maps |
|---|---|
| ours better | 5: maze-128-128-10, empty-16-16, ht_mansion_n, empty-8-8, w_woundedcoast |
| 0–2 % worse | 10 (the city and game maps: Berlin, Boston, Paris, brc202d, den520d, orz900d, …) |
| 2–5 % | 3: maze-128-128-2, maze-32-32-2, random-64-64-10 |
| 5–15 % | 11 (rooms, dense random, lt_gallowstemplar_n, …) |
| > 15 % | 3: warehouse-10-20-10-2-1 (+31 %), maze-32-32-4 (+18 %), den312d (+17 %) |

Against the reference LaCAM\* + refiner: median −0.4 %, ours better or equal on 19 of 32 maps.

### random-32-32-20, 10 instances, 10 s wall time

| agents | solver | solved | SoL/LB | SoC/LB |
|---|---|---|---|---|
| 200 | ours, first solution | 10/10 | 1.634 | 1.851 |
| 200 | **ours, refined** | 10/10 | **1.173** | 1.279 |
| 200 | reference LaCAM\* + refiner | 10/10 | 1.224 | 1.359 |
| 200 | lacam3, full | 10/10 | 1.185 | 1.283 |
| 409 | ours, first solution | 10/10 | 2.907 | 3.459 |
| 409 | **ours, refined** | 10/10 | 2.414 | 2.989 |
| 409 | reference LaCAM\* + refiner | 10/10 | 2.486 | 2.925 |
| 409 | lacam3, full | 10/10 | **2.002** | **2.317** |

At 200 agents ours is slightly better than full lacam3; at 409 it is 21 % behind.

### Narrow-aisle warehouse (our ir-sim study), against CP-SAT

Sum of costs, ours refined with the SoC objective (`lacam_swap_lnssipp`), 10 s on one thread, against CP-SAT with
60 s and 8 workers: median **0.999 ×** CP-SAT, max 1.035, over 12 instances with 16–48 robots. Below three "proved
optima" of CP-SAT's minimum-makespan model.

## 2. Computation cost

### Time to the first solution (32 maps)

| solver | median | max |
|---|---|---|
| **ours** | **0.10 s** | **0.77 s** |
| lacam3 vanilla | 0.25 s | 3.10 s (6 maps unsolved in 30 s) |
| reference LaCAM\* + refiner | 0.15 s | 1.52 s |
| lacam3, full | 3.14 s | 19.4 s |

At 409 agents on random-32-32-20: ours 0.011 s, lacam3 full 0.303 s. Ours has a usable plan 10–30× sooner. lacam3
spends its first seconds on SUO and Monte-Carlo generation.

### CPU and memory at the same 30 s wall time (measured, 3 instances)

| instance | solver | CPU-s | cores used | peak memory | SoL/LB |
|---|---|---|---|---|---|
| Berlin_1_256, 1,000 agents | **ours, refined** | **30.9** | **1.0** | 509 MB | 1.011 |
| | reference LaCAM\* + refiner | 65.5 | 2.1 | 1,956 MB | 1.008 |
| | lacam3, full | 184.6 | 6.0 | 2,230 MB | 1.005 |
| random-32-32-20, 409 agents | **ours, refined** | **30.0** | **1.0** | **11 MB** | 2.258 |
| | reference LaCAM\* + refiner | 73.0 | 2.4 | 2,808 MB | 2.338 |
| | lacam3, full | 225.5 | 7.5 | 312 MB | 1.917 |
| maze-32-32-4, 395 agents | **ours, refined** | **29.7** | **1.0** | **45 MB** | 6.367 |
| | lacam3 vanilla | 31.2 | 1.0 | 3,036 MB | unsolved |
| | reference LaCAM\* + refiner | 70.6 | 2.2 | 5,900 MB | 3.915 |
| | lacam3, full | 139.8 | 4.6 | 770 MB | 4.327 |

**At equal wall time, lacam3 uses 4.6–7.5× the CPU of ours, and the reference refiner about 2.2×.** Ours also uses
far less memory on dense instances (11 MB against 312 MB–2.8 GB).

### Equal compute: ours with lacam3's CPU-seconds

Ours on one thread with a wall time equal to lacam3's measured CPU-seconds on the same instance
(`results/equal_cpu.jsonl`):

| instance | ours, 30 s | **ours, equal CPU** | lacam3, full: 30 s on 4.6–7.5 cores | gap at 30 s → at equal CPU |
|---|---|---|---|---|
| Berlin_1_256, 1,000 agents | 1.011 | **1.007** (185 s, 22,961 LNS rounds) | 1.005 | +0.6 % → **+0.2 %** |
| random-32-32-20, 409 agents | 2.258 | **2.059** (226 s, 306,892 rounds) | 1.917 | +18 % → **+7 %** |
| maze-32-32-4, 395 agents | 6.367 | **6.342** (140 s, 38,542 rounds) | 4.327 | +47 % → **+47 %** |

Two kinds of gap:
- **Compute.** On open and city maps, and partly on dense random ones, more refinement closes most of the gap. There,
  lacam3's lead at equal wall time is mostly its 5–7 extra cores.
- **Structure.** On maze-32-32-4 more refinement changes almost nothing (6.37 → 6.34 in 4.7× the time). LNS cannot
  repair a first solution this far from optimal. lacam3's lead there comes from the parts we have not reproduced:
  LaCAM\* search continuing in parallel with refinement, and SUO.

### Seed variance (3 seeds, `results/seed_variance.jsonl`)

The per-map gaps above come from one seed. Rerunning four maps with seeds 1-3, ours and lacam3 full, 30 s each:

| map | ours, seeds 1-3 | lacam3 full, seeds 1-3 | gap of medians | single-seed gap (§1) | verdict |
|---|---|---|---|---|---|
| Berlin_1_256 | 1.010-1.011 | 1.005-1.005 | +0.5 % | +0.6 % | real, small |
| random-32-32-20 | 2.278-2.364 | 1.952-2.000 | +17.9 % | +15 % | real |
| maze-32-32-4 | 4.778-5.444 | 3.435-5.441 | -1.2 % | +18 % | **noise**: spreads overlap |
| warehouse-10-20-10-2-1 | 1.794-2.171 | 1.311-1.369 | +44.4 % | +31 % | real, larger than one seed showed |

On city maps and dense random maps the seed spread is far below the gap, so those gaps are real. On maze-32-32-4
both solvers vary between seeds by up to 60 %, and the 18 % gap of §1 was seed noise. On warehouse-10-20-10-2-1 the
gap is real and about 45 %. It shrinks with more time (10 s → 30 s improved ours there by 16 %), so it is partly
compute.

## 3. Where the gap comes from

| lacam3 component | reproduced? | measured effect | in ours |
|---|---|---|---|
| PIBT swap | yes | 26 → 32/32 maps solved; 409 agents in 9 ms | on |
| Monte-Carlo configuration generation | yes | −3 to −6 % SoL, first solution 10–20× slower | optional (`mc10`), off in "refined" |
| LNS refinement (SIPP) | yes | the largest single gain: 1.695 → 1.305 median SoL/LB | on |
| LaCAM\* search continuing **in parallel** with refinement | no | ours searches, then refines; never returns to the search | – |
| SUO (space-utilisation optimisation) | no | not measured | – |
| 4 refiners in parallel, recursive LaCAM calls | no | part of the 4.6–7.5 cores above | – |

The remaining gap sits on dense rooms, dense random maps and the narrow warehouse map; on maze-32-32-4 it was
seed noise (see Seed variance). That is where the first
solution is far from optimal and a single refiner thread cannot repair it in 30 s. lacam3 attacks these maps with
more compute (more refiners, LaCAM\* in parallel) and with SUO, which spreads agents over the map before the search.

## 4. Bottom line

- **Quality:** at the same 30 s wall time, ours is 3.4 % behind full lacam3 per map (median), ahead on 5 of 32 maps
  and within 2 % on 10. It is ahead of the paper's LaCAM\* + refiner configuration.
- **Cost:** ours does this on **one core**, while lacam3 uses 4.6–7.5. Ours reaches its first plan 10–30× sooner
  and uses much less memory on dense instances.
- **At equal compute** (ours given lacam3's CPU-seconds), the gap falls to 0.2 % on a city map and 7 % on dense
  random-32-32-20. It stays at 47 % on maze-32-32-4.
- **Next:** the structural gap on mazes and rooms needs the search-side parts, LaCAM\* in parallel with refinement and
  SUO. Parallel refiners would buy back the compute gap on the other maps.

## Caveats
- One instance per map (32 maps), one seed. The lacam3 full and LaCAM\* rows on the 32 maps come from earlier runs
  (seed 1; part overlapped other jobs). The CPU table reran all solvers with seed 0 on 3 instances.
- Wall-time limits include start-up (distance tables). lacam3's distance tables use threads when allowed.
- "SoL/LB" medians over different sets of solved maps are not comparable when the solved counts differ (lacam3 vanilla,
  26/32).
