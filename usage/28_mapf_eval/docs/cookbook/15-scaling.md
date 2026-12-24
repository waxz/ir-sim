# 15. Scaling up: PIBT, LaCAM, LNS

*Level: advanced +. Needs: chapters 11–14. Code: [`code/ch15_pibt_lacam.py`](code/ch15_pibt_lacam.py); project:
[`cpp/include/irplan/mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp), [`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py).*

## PIBT: one step at a time

**Priority inheritance with backtracking** (Okumura, Machida, Défago and Tamura, AIJ 2022) plans only the *next*
configuration. Agents have priorities. The highest-priority agent picks its best neighbouring vertex, the one closest
to its goal. If an agent sits there, that agent **inherits** the priority and must move away first, recursively. If
it cannot, the caller tries its next vertex (backtracking).

```
PIBT(i):                                  # Q_from: now, Q_to: next (partly filled)
  C = neighbours(Q_from[i]) + [Q_from[i]], sorted by d_i, random tie-break
  for v in C:
     if v is taken in Q_to, or moving to v swaps with an agent whose Q_to is Q_from[i]: skip
     Q_to[i] = v
     k = agent at v now
     if k exists, k != i, Q_to[k] undecided and not PIBT(k): continue   # k could not make room
     return success
  Q_to[i] = Q_from[i]; return failure
```

Priorities grow by 1 each step an agent is away from its goal and reset when it arrives, so every agent eventually
becomes the most urgent. On graphs where every pair of adjacent vertices lies on a simple cycle, PIBT guarantees
that every agent *reaches* its goal at some step. It does not guarantee that all agents are at their goals at the same
time, so it is **not complete** for MAPF: it livelocks in dense areas. Each step costs about $O(n\Delta)$, so thousands of agents per millisecond.

## LaCAM: search over configurations, lazily

**LaCAM** (Okumura, AAAI 2023) makes PIBT complete. It runs a depth-first search over *configurations* (the tuple of
all agents' vertices), using PIBT to generate a successor instead of enumerating the $5^n$ possible ones.

- Each high-level node (a configuration) owns a **constraint tree**, explored breadth-first. Its nodes fix
  "agent $i$ moves to $v$" for the agents in priority order, one more per level, and are generated only when needed.
- To expand a configuration, take its next constraint node, fix those agents, and let PIBT place the rest. If the
  result is new, push it. If it was seen, push the old node again.
- A configuration is exhausted when its constraint tree is empty. With $n$ levels of up to 5 choices it eventually
  tries *every* successor.

So LaCAM is **complete** on finite graphs: it finds a solution or proves there is none (chapter 19). In practice
PIBT's first guess is usually good, and the tree is barely touched.

**LaCAM*** (Okumura, IJCAI 2023) adds two things for quality. Edges between configurations cost the number of
agents not resting at their goals. On revisiting a known configuration, a Dijkstra-style **rewiring** updates costs
and parents through the explored graph. After the first solution, the search continues, pruning nodes whose
$f=g+h$ cannot beat it. It is eventually optimal (for that edge cost, which is SoL).

**lacam3** ("Engineering LaCAM\*", AAMAS 2024) adds a PIBT **swap** operation, Monte-Carlo configuration generation
(several PIBT runs, keep the best), space-utilisation optimisation (SUO) and iterative refinement by LNS with SIPP, in
parallel threads.

## Our implementation, measured against the reference

[`mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp) implements PIBT and LaCAM from the papers, with the rewiring and an
optional anytime mode. Every plan goes through an independent checker (vertex, swap, moves, ends). Against the lacam3
binary on the MovingAI benchmark, both metrics, the same lower bound ([`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py)).

**random-32-32-20, 25 instances per size, 10 s, medians of the ratio to the lower bound; first = time to the first
solution.**

| agents | solver | solved | SoL/LB | SoC/LB | first, median (max) s |
|---|---|---|---|---|---|
| 50 | ours, LaCAM | 25/25 | 1.149 | 1.257 | 0.000 (0.00) |
| 50 | lacam3 `--no-all` (vanilla LaCAM) | 25/25 | 1.139 | 1.243 | 0.001 (0.00) |
| 200 | ours, LaCAM | 25/25 | 1.651 | 1.905 | 0.002 (0.04) |
| 200 | lacam3 vanilla | 25/25 | 1.670 | 1.909 | 0.005 (0.36) |
| 409 | ours, LaCAM | 24/25 | 3.017 | 3.799 | 0.375 (9.20) |
| 409 | lacam3 vanilla | 24/25 | 3.007 | 3.788 | 0.149 (6.51) |
| 409 | ours, anytime (LaCAM\*), 10 instances | 10/10 | 3.049 | 3.857 | 0.865 (4.60) |
| 409 | reference LaCAM\* settings, 10 instances | 10/10 | 2.810 | 3.367 | 0.015 (0.02) |
| 409 | lacam3, full, 10 instances | 10/10 | 2.002 | 2.317 | 0.303 (0.71) |

**32 maps at the maximum agent count (up to 1,000), instance 1, 30 s:**

| solver | solved | SoL/LB median | first solution median (max) |
|---|---|---|---|
| ours, LaCAM | 26/32 | 1.570 | 0.10 s (1.86) |
| lacam3 vanilla | 26/32 | 1.579 | 0.25 s (3.10) |
| ours, LaCAM\* | 26/32 | 1.570 | 0.10 s (1.83) |
| reference LaCAM\* settings | 32/32 | 1.656 | 0.33 s (3.86) |
| lacam3, full | 32/32 | 1.266 | 3.1 s (19.4) |

What this says:
1. **Our LaCAM is vanilla LaCAM.** Same success, same quality on both metrics, same 6 unsolved maps (den312d, two
   32 × 32 mazes, maze-128-128-2, both warehouse `-2-1` maps), comparable times. Every plan of ours passed the
   independent checker (e.g. 24/24 at 409 agents, 26/26 on the 32 maps).
2. **Our anytime mode does almost nothing in 10–30 s.** The reference LaCAM\* settings solved all 32 maps and found a
   first solution at 409 agents in 15 ms, against our 0.87 s. Those settings differ from vanilla mainly by PIBT's
   **swap** operation. That was the hypothesis for the next experiment, below.
3. **lacam3's engineering is worth a lot**: SoL/LB 2.00 against 2.81 at 409 agents, and near-optimal (1.00–1.02) on
   city and game maps.

Caveats: one seed; the 32-map rows for the reference LaCAM\* settings and lacam3 are reused 30 s runs with seed 1;
part of these runs overlapped other single-threaded jobs on the 12-thread machine.

## The swap operation, measured

PIBT moves an agent towards its goal and pushes whoever is in the way. In a corridor two agents heading in opposite
directions push each other back and forth. The **swap** operation (LaCAM\*, IJCAI 2023) detects this. Agent $i$'s best
vertex is held by $j$; following the corridor from there, they find no vertex of degree $\ge 3$ to pass at
(*swap required*). Pulling $j$ back along the corridor reaches a vertex where they can (*swap possible*). Then $i$
**reverses** its preferences, moves away from its goal, and pulls $j$ into its own vertex. A second case, **clear**,
does the same for a neighbour behind $i$. We implemented it exactly as in lacam3's `pibt.cpp`, as an option, and
changed nothing else. Benchmark alone on the machine.

**random-32-32-20, 25 instances per size, 10 s:**

| agents | solver | solved | SoL/LB | SoC/LB | first, median (max) s |
|---|---|---|---|---|---|
| 100 | ours, LaCAM | 25/25 | 1.303 | 1.447 | 0.001 (0.01) |
| 100 | ours, LaCAM + swap | 25/25 | 1.271 | 1.437 | 0.001 (0.00) |
| 300 | ours, LaCAM | 25/25 | 2.177 | 2.601 | 0.064 (1.81) |
| 300 | ours, LaCAM + swap | 25/25 | 2.164 | 2.537 | 0.005 (0.01) |
| 409 | ours, LaCAM | 24/25 | 3.017 | 3.799 | 0.375 (9.20) |
| 409 | ours, LaCAM + swap | **25/25** | **2.868** | **3.467** | **0.009 (0.01)** |
| 409 | reference LaCAM\* settings (10 instances) | 10/10 | 2.810 | 3.367 | 0.015 (0.02) |

**32 maps, maximum agents, 30 s:**

| solver | solved | first solution, median (max) | valid |
|---|---|---|---|
| ours, LaCAM | 26/32 | 0.10 s (1.86) | 26 |
| ours, LaCAM + swap | **32/32** | 0.10 s (**0.77**) | 32 |
| ours, LaCAM\* + swap | 32/32 | 0.10 s (0.76) | 32 |
| reference LaCAM\* settings | 32/32 | 0.33 s (3.86) | – |
| lacam3, full | 32/32 | 3.1 s (19.4) | – |

The six maps that vanilla LaCAM could not solve in 30 s (den312d, maze-32-32-2, maze-32-32-4, maze-128-128-2, both
warehouse `-2-1` maps) are solved with swap in under a second. Per map, the quality is close to the reference LaCAM\*
settings (e.g. warehouse-10-20-10-2-1: 2.494 vs 2.507; random-32-32-20: 2.753 vs 2.760; maze-32-32-4: 6.481 vs
5.179, the one clear loss).

**Conclusion.** The swap operation is the difference between vanilla LaCAM and the reference LaCAM\* settings on this
benchmark, both in completeness within the time limit and in speed at high density. The hypothesis from the first
comparison is confirmed by acting on it.

**What is still open.**
- **Our anytime mode adds almost nothing within 30 s.** On the 32 maps LaCAM\* + swap equals LaCAM + swap on all but
  three maps. The reference LaCAM\* settings behave the same way. Anytime improvement on large instances needs
  something other than continued search: the rest of lacam3's engineering (Monte-Carlo configuration generation,
  SUO, LNS refinement), which brings SoL/LB from about 2.8 to 2.0 at 409 agents.
- **Narrow-aisle warehouses.** On the warehouse of our ir-sim study (193 free cells), LaCAM + swap plans cost
  1.2–1.9× CP-SAT's sum of costs (at 32 robots: 763–975 against 498–559). At 32–48 robots swap cuts vanilla LaCAM's
  excess over CP-SAT by 26–63 %. At 24 robots it was worse on one instance of three (575 against 510). It solved one
  48-robot instance in 1 ms that vanilla LaCAM could not solve in 10 s. Quality, not success, is the issue there.

## Monte-Carlo configuration generation, measured

lacam3's `--pibt-num K` runs PIBT $K$ times per successor, with different random tie-breaks under the same
constraints. It keeps the candidate with the lowest edge cost plus $\sum_i d_i(\cdot)$. We implemented the same as
`mc<K>` (`lacam_swap_mc10`), single-threaded. We ran it next to the reference's LaCAM\* settings with `--pibt-num 10`
and threading off, so the same change was measured on both implementations.

**random-32-32-20, 10 instances, 10 s** (all solved; our plans all valid):

| agents | | ours SoL/LB | reference SoL/LB | ours first solution | reference first solution |
|---|---|---|---|---|---|
| 200 | 1 PIBT run | 1.634 | 1.608 | 2 ms | 5 ms |
| 200 | best of 10 | 1.549 (−5 %) | 1.520 (−5 %) | 39 ms | 29 ms |
| 409 | 1 PIBT run | 2.907 | 2.810 | 9 ms | 15 ms |
| 409 | best of 10 | 2.724 (−6 %) | 2.639 (−6 %) | 177 ms | 95 ms |

**32 maps, 30 s.** Per map the gain is the same in both: median 3.4 % for ours (0.7–24.4 %, 31 maps) and 3.6 % for
the reference (0.5–26.1 %, 32 maps). Neither is worse on any map. The first solution takes longer: median 0.78 s,
max 7.8 s (ours); 0.99 s, max 10.3 s (reference), against 0.10 s and 0.33 s with one run.

**One loss: maze-32-32-4.** Ours with 10 runs solved it with 1 seed of 5 within 30 s; swap alone solved it in
0.16 s. The reference with 10 runs solves it, slowly: 3–14 s, or 3–24 s without its occasional restarts from the
start configuration. Two causes, separated by measurement:
1. **The method:** choosing the candidate closest to the goals steers the depth-first search badly in this maze. In
   10 s neither implementation finds a solution with 10 runs and no restarts. With 1 run, both do in 0.15–0.25 s.
2. **Our throughput:** in 10 s ours generates 8,262 configurations against the reference's 13,807 (1.7× fewer).
   That is enough to miss a 30 s limit where the reference just makes it.

**Conclusion.** Monte-Carlo generation is reproduced: the same 3–6 % gain, the same cost in time, in both
implementations. It is not where lacam3's big gain comes from (SoL/LB 2.72 against 2.00 at 409 agents). The
remaining parts are SUO (space-utilisation optimisation) and LNS refinement. It also trades completeness within a
time limit for quality on maze-like maps, so it should be paired with restarts, or used only once a first solution
exists.

## LNS refinement, measured

lacam3's refiner is MAPF-LNS (see "Large neighbourhood search" below): remove the paths of a random group of 1–30 agents (at most a quarter
of all), replan them one by one around the others, and keep the result if the group's cost does not rise. Ours
([`refine.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/refine.hpp), mode `lacam_swap_lns`) does the same after LaCAM's first
solution, single-threaded, until the time limit. The differences: space-time A\* instead of SIPP, and sum of costs
instead of sum of loss. The reference's refiner runs in a parallel thread while LaCAM\* continues. (Our first reference
run had the refiner silently disabled; case 17 in chapter 21.)

**random-32-32-20, 10 instances, 10 s** (all solved; our plans all valid):

| agents | LaCAM + swap | + our LNS | reference LaCAM\* | + reference refiner | lacam3, full |
|---|---|---|---|---|---|
| 200 | 1.634 | **1.226** | 1.608 | 1.224 | 1.185 |
| 409 | 2.907 | **2.538** | 2.810 | 2.486 | 2.002 |

(SoL/LB, medians.) The two refiners give the same improvement. At 200 agents refinement alone brings LaCAM within
4 % of full lacam3.

**32 maps, 30 s:** median gain per map 1.2 % for ours, 10.8 % for the reference. The difference is speed, not method:

| map type | our LNS rounds in 30 s | ours, SoL/LB before → after | reference, before → after |
|---|---|---|---|
| empty-16-16 (128 agents) | 124,977 | 1.842 → **1.194** | 1.726 → 1.326 |
| random-32-32-10 (461) | 9,031 | 2.174 → **1.738** | 2.126 → 1.793 |
| random-64-64-10 (1,000) | 1,806 | 1.538 → 1.192 | 1.527 → **1.173** |
| warehouse-10-20-10-2-2 (1,000) | 68 | 1.241 → 1.143 | 1.240 → **1.052** |
| Berlin_1_256 (1,000) | 24 | 1.047 → 1.040 | 1.048 → **1.008** |
| orz900d (1,000) | 1 | 1.029 → 1.029 | 1.029 → 1.028 |

Where ours gets thousands of rounds, it matches or beats the reference. On large maps with 1,000 agents and paths of
hundreds of steps, our space-time A\* manages 1–90 rounds, and the plan barely changes. The reference's author
notes in the code that SIPP was better than A\* for this. SIPP is the next step.

**Our warehouse, against CP-SAT** ([`warehouse_vs_cpsat.py`](https://github.com/waxz/path-planner-dev/blob/main/warehouse_vs_cpsat.py), 10 s against 60 s with 8
workers; sum of costs):

| robots | CP-SAT (proved optimal?) | LaCAM + swap | best of 10 PIBT runs | + LNS |
|---|---|---|---|---|
| 16 | 235, 224, 194 (yes) | 421, 341, 240 | 447, 374, 240 | **235, 224, 194** |
| 24 | 324, 380, 341 (yes) | 411, 575, 462 | 442, 572, 441 | 325, **368**, 342 |
| 32 | 516 (yes), 498, 559 | 763, 801, 975 | 737, 863, 1041 | **514**, 532, **556** |
| 48 | 908, 901, 951 | 1603, 1696, 2311 | 1956, 1458, 2784 | 924, **873**, **936** |

LNS: median 1.000 × CP-SAT, at most 1.068. Two instances seem to break a proof: 368 is below CP-SAT's "proved optimal"
380, and 514 below 516. They do not. CP-SAT's model fixes the makespan to the smallest feasible value, and is optimal
only among those plans (chapter 14; case 14 in chapter 21). LNS, which has no makespan limit, found cheaper plans
with a longer makespan. Best-of-10 PIBT generation, by contrast, makes this warehouse *worse* (median 1.644 against
1.565): picking the candidate closest to the goals is a poor guide in narrow aisles.

**Conclusion.** Refinement is the part of lacam3 that matters most for quality, and is reproduced. On small and
medium instances ours equals the reference. On large ones it is limited by low-level search speed. On narrow-aisle
warehouses, LaCAM + swap + LNS reaches CP-SAT's quality in a sixth of the time. Still open: SUO, SIPP for the
refiner, and running refinement in parallel with LaCAM\*.

## SIPP in the refiner, and the objective, measured

On large maps our LNS was limited by its low-level planner: space-time A\* expands one state per (cell, time step),
and paths of hundreds of steps on 256 × 256 maps make that slow. **SIPP** (safe interval path planning, Phillips and
Likhachev 2011) plans over *safe intervals*: for each cell, the maximal time intervals in which no other agent is
there. A state is (cell, interval), reached as early as possible; waiting inside an interval is implicit. It is exact
for the same problem: a unit test checks that SIPP and space-time A\* give the same arrival time on every query.

**Speed.** In 30 s on the 1,000-agent maps, SIPP runs hundreds to thousands of LNS rounds where A\* ran 1–90.

**The objective.** Our first SIPP refiner minimised arrival times (sum of costs, SoC). On brc202d it lowered SoC/LB
from 1.333 to 1.292 and *raised* sum of loss from 1.085 to 1.198. The two metrics reward different behaviour. Sum of
loss does not charge an agent for waiting at its goal before stepping aside. A planner that minimises arrival time
replaces "rest at the goal, step aside, come back" with "wait elsewhere, arrive once". That is cheaper in SoC and
dearer in SoL. With A\* this was hidden by the few rounds it ran (case 18 in chapter 21). We added the reference's SoL
objective to SIPP: leaving the own goal costs 1, waiting there is free, and the agent leaves its goal as late as
possible. Modes: `lacam_swap_lnssipp` (SoC) and `lacam_swap_lnssipp_sol` (SoL).

**random-32-32-20, 10 instances, 10 s** (medians; all our plans valid):

| agents | refiner | SoL/LB | SoC/LB |
|---|---|---|---|
| 200 | ours, A\* | 1.226 | 1.290 |
| 200 | ours, SIPP, SoC objective | 1.214 | **1.217** |
| 200 | ours, SIPP, SoL objective | **1.173** | 1.279 |
| 200 | reference refiner | 1.224 | 1.359 |
| 200 | lacam3, full | 1.185 | 1.283 |
| 409 | ours, A\* | 2.538 | 3.089 |
| 409 | ours, SIPP, SoC objective | 2.442 | **2.491** |
| 409 | ours, SIPP, SoL objective | 2.444 | 2.994 |
| 409 | reference refiner | 2.486 | 2.925 |
| 409 | lacam3, full | **2.002** | **2.317** |

Each objective wins on its own metric. At 200 agents, refinement alone with the SoL objective beats full lacam3 on
lacam3's own metric.

**32 maps, 30 s** (SoL/LB medians; all solved, all our plans valid):

| | SoL/LB | SoC/LB |
|---|---|---|
| ours, LaCAM + swap, no refinement | 1.695 | 2.094 |
| ours, A\* LNS | 1.384 | 1.763 |
| ours, SIPP LNS, SoC objective | 1.520 | 1.572 |
| ours, SIPP LNS, SoL objective | **1.305** | 1.534 |
| reference LaCAM\* + refiner | 1.373 | 1.745 |
| lacam3, full | 1.266 | 1.435 |

Per map, ours (SIPP, SoL objective) is equal to or better than the reference refiner on 19 of 32 maps, within 2 % of
full lacam3 on 15, and better than lacam3 on 5 (maze-128-128-10 1.108 vs 1.259, ht_mansion_n 1.413 vs 1.454,
empty-16-16 1.167 vs 1.227, empty-8-8, w_woundedcoast). It is behind on the dense rooms and mazes (maze-32-32-4: 6.38
against the reference's 3.57; den312d, room-64-64-8). There LaCAM's first solution is poor, and the reference keeps
improving the search itself (LaCAM\*) in parallel with refining.

**Our warehouse, against CP-SAT** ([`warehouse_vs_cpsat.py`](https://github.com/waxz/path-planner-dev/blob/main/warehouse_vs_cpsat.py), SoC objective since CP-SAT is
scored by SoC): median 0.999 × CP-SAT's sum of costs, at most 1.035, in 10 s against 60 s with 8 workers. Below three
"proved optima" of the minimum-makespan model: 368 vs 380, 340 vs 341, 514 vs 516.

**Conclusions.**
1. SIPP removes the large-map bottleneck of the refiner, as the reference's author found.
2. **Optimise the metric you report.** The same refiner made the reported metric better or worse depending only on
   its objective.
3. What remains of lacam3's lead is on dense maps, from LaCAM\* running in parallel with refinement, and from SUO.
   Part of the lead at equal wall time is compute: lacam3 uses 4.6–7.5 cores, ours one. Given lacam3's CPU-seconds,
   ours closes the gap to 0.2 % on Berlin and 7 % on random-32-32-20, and not at all on maze-32-32-4
   ([gap_report.md](../reports/gap_report.md)).

## The demo: PIBT gets stuck, LaCAM does not

[`code/ch15_pibt_lacam.py`](code/ch15_pibt_lacam.py), random-32-32-20 scenario 1, 5 s:

| agents | PIBT alone | LaCAM |
|---|---|---|
| 50, 100 | solved | solved |
| 200, 300, 409 | stuck until the time limit | solved, 0.002 s to 2 s |

## Large neighbourhood search

**MAPF-LNS** (Li et al. 2021) starts from any solution. Repeatedly it picks a subset of agents (around one agent's
path, at an intersection, or at random), deletes their paths and replans them by prioritized planning against the
others, keeping the result if it is better. **MAPF-LNS2** (Li et al. 2022) starts from a plan *with* collisions and
repairs it the same way, minimising the number of collisions. It is very strong for finding solutions on dense maps.
lacam3 uses LNS-style refinement for quality, which is part of point 3 above.

## Exercises
1. Show that PIBT never produces a vertex or swap conflict when it succeeds.
2. Construct an instance where PIBT livelocks: two agents that push each other back and forth forever.
3. Why does LaCAM need the constraint tree to be breadth-first in the agent order? What breaks with depth-first?

## Mirror
| | |
|---|---|
| project code | [`mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp) (PIBT, LaCAM, rewiring, anytime), `irplan_mapf` CLI, `irplan.solve_mapf` |
| experiment | [`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py) (`results/mapf_cpp.jsonl`); [`code/ch15_pibt_lacam.py`](code/ch15_pibt_lacam.py); ir-sim runs in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) (8 and 32 robots, 0 contacts) |
| what it taught us | vanilla LaCAM reproduced; the metric mix-up (chapter 21, case 12); the swap operation is the gap to LaCAM\*, confirmed (32/32 maps, 9 ms at 409 agents) |
| open | refinement in parallel with LaCAM\* (dense maps); SUO; PIBT throughput |
