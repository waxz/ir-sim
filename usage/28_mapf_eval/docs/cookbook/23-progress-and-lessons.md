# 23. Progress and lessons: where the project stands

*Level: all. A snapshot of the project this book mirrors, as of 2026-12-25, and the lessons of chapter 21 turned into
rules. Update this chapter when a milestone changes.*

## The route so far

| step | question | answer, with the number that settled it | details |
|---|---|---|---|
| 1 | Can cuOpt or OR-Tools plan paths for many robots? | Not paths: they solve routing (task allocation). CP-SAT solves MAPF exactly but slowly. | [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md), ch. 14, 16 |
| 2 | Are ir-sim's single-robot planners usable? | No: A\* and JPS keep the robot radius on 5 of 60 paths; 226 contacts in 60 runs. | [single_robot.md](../reports/single_robot.md), ch. 5 |
| 3 | Do they match published optima? | No: 11 and 18 of 80 MovingAI queries unsolved. Cause: a half-cell offset. | [reproduction.md](../reports/reproduction.md) §1, ch. 3 |
| 4 | Our own grid planner (C++) | 5,140/5,140 MovingAI optima; best safe path on 30/30 ir-sim queries (median 4.5–30 ms per map); 0 contacts with a 0.15 m margin. | [cpp/README.md](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md), ch. 4, 5 |
| 5 | Is ir-sim fast enough? | For tens of robots without lidar (15–70× real time), yes; for 1,000 robots, lidar on grids or RL, no. | [sim_speed.md](../reports/sim_speed.md) |
| 6 | Reproduce lacam3's paper | Sec. 8.1: 28.2 % against about 30 %; Sec. 8.2: consistent. | [reproduction.md](../reports/reproduction.md) §2 |
| 7 | Our own LaCAM (C++) | Equals the reference's vanilla LaCAM on success, quality and failures. | §4, ch. 15 |
| 8 | PIBT swap | 26 → 32/32 maps; 409 agents in 9 ms. | §5, ch. 15 |
| 9 | Monte-Carlo generation | −3 to −6 % in both implementations; slows maze-like maps. | §6, ch. 15 |
| 10 | LNS refinement | the largest gain: CP-SAT quality on our warehouse. | §7, ch. 15 |
| 11 | SIPP in the refiner, matching objective | 32 maps: SoL/LB 1.305 (lacam3 full 1.266, reference refiner 1.373). | §8, ch. 15 |
| 12 | The gap to lacam3, quality and cost | median +3.4 % per map, on one core against 4.6–7.5. | [gap_report.md](../reports/gap_report.md) |

## Where we stand

Pictures of everything below: the [gallery](../media/README.md).

**One robot.** [`irplan`](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md) is the planner to use in ir-sim. Its A\* runs on an inflated grid with no
corner cutting, then a line-of-sight shortcut. It matches every MovingAI optimum, and in ir-sim it found the best
safe path on all 30 queries. Not done: time parametrisation, car-like robots (Hybrid A\*).

**Many robots, planning.** LaCAM + PIBT swap + LNS refinement with SIPP, all in C++:

| | ours | lacam3, full |
|---|---|---|
| 32 maps, 30 s: solved | 32/32 | 32/32 |
| SoL/LB, median | 1.305 | 1.266 |
| CPU cores | 1 | 4.6–7.5 |
| first plan, median | 0.10 s | 3.1 s |
| same CPU-seconds: gap on Berlin / random-32-32-20 | +0.2 % / +7 % | – |
| seed variance (3 seeds): maze-32-32-4 / warehouse-10-20-10-2-1 | −1 % (noise) / +44 % (real) | – |
| our warehouse, against CP-SAT | 0.999 × (10 s, 1 core) | CP-SAT: 60 s, 8 cores |

**Against ir-sim's own scenes** ([irsim_bench.md](../reports/irsim_bench.md)): one robot on ir-sim's Perlin example, ours is
the only planner driven without contact, in 0.5 s. 200 robots across ir-sim's ORCA circle: ours 200 / 200 in 203 s,
ir-sim's ORCA 180 / 200 after 400 s. Ten diff-drive robots on its RVO circle: both finish without contact, RVO faster
(11.9 s against 15.6 s).

**Many robots, execution.** Time-indexed tracking in ir-sim: 0 contacts for 8 and 32 robots without delays. Under
delays only an action dependency graph is safe, and that exists so far only in the book's demo (chapter 17).

**Open, in order of expected value** (from [MIRROR.md](MIRROR.md)):
1. The real remaining gaps: narrow warehouses (+44 %) and dense random maps (+18 %); on maze-32-32-4 the gap was
   seed noise. Candidates: parallel refiners and LaCAM\* in parallel with refinement.
2. Parallel refiners: the compute gap on open maps.
3. SUO, the last unreproduced part of lacam3.
4. ADG execution in ir-sim, with following distances.
5. PIBT throughput (1.7× below the reference).

## Lessons, as rules

Each rule comes from one or more cases of [chapter 21](21-case-studies.md). They are about method, not about MAPF.

| # | rule | learned from |
|---|---|---|
| 1 | **Reproduce a published number before trusting your own.** Every serious problem here was found that way. | cases 2, 5; MovingAI, lacam3 |
| 2 | **Score the plan before the execution.** A complete planner on a model that ignores the robot's size still collides. | case 1 |
| 3 | **One convention per program**: where a cell is, which metric, which lower bound. | cases 2, 3, 12 |
| 4 | **Same instances, same metric, same lower bound, computed by the same code.** Read the other side's metric code. | cases 12, 14 |
| 5 | **Optimise the metric you report.** A component that improves its own objective can worsen the system's. | case 18 |
| 6 | **"Optimal" for which problem?** Name the constraint that defines the optimum. | case 14 |
| 7 | **Validate the instrument first**: the follower, the executor, the time limit, the reference configuration. | cases 10, 11, 17 |
| 8 | **When a switch changes nothing, check that it ran.** Identical numbers to three decimals are a symptom. | case 17 |
| 9 | **Find the cause before the cure.** Change one thing, on many instances, against a fixed metric. | case 16 |
| 10 | **Separate the method from the implementation.** Run the reference with the same change. | Monte-Carlo generation on maze-32-32-4 |
| 11 | **Report compute, not only wall time.** CPU-seconds and memory change the conclusion. | [gap_report.md](../reports/gap_report.md) |
| 12 | **Measure the objective you care about; do not assume it.** "Smooth is fast" was false here. | case 7 |
| 13 | **Make every demo check its own claims.** The checks caught four bugs in this book's first drafts. | cases 6, 8, 13; ch. 2 |
| 14 | **Check every plan with an independent validator**, and test completeness on an unsolvable instance. | `check_plan`; ch. 19 |
| 15 | **A reactive layer must see everything the robot can hit.** | case 9 |
| 16 | **Time the whole call.** Model building, start-up and inference count. | case 14 |
| 17 | **Write down what you did not reproduce**: seeds, instances, machines. | ch. 20, 22 |

## How the book changed the project, and back

| the book said | the experiment did | the book now says |
|---|---|---|
| reproduce first (ch. 20) | found the half-cell offset and JPS's extra length | ch. 3, 5, case 2 |
| the swap is the likely gap (ch. 15) | confirmed: 26 → 32/32 maps | ch. 15, swap section |
| smooth paths are faster (ch. 8 draft) | false: 30.4 s against 29.1 s | ch. 8 table, case 7 |
| LNS is lacam3's main gain (ch. 15) | confirmed; but the refiner's objective mattered as much as its speed | ch. 15, case 18 |
| lacam3 is ahead (ch. 15) | ahead by +3.4 % at 5–7× the compute; structural only on mazes | ch. 15, [gap_report.md](../reports/gap_report.md) |

## Mirror
| | |
|---|---|
| project code | all of [`usage/28_mapf_eval`](https://github.com/waxz/path-planner-dev/tree/main/.) |
| experiment | [reproduction.md](../reports/reproduction.md) §1–8, [gap_report.md](../reports/gap_report.md), [single_robot.md](../reports/single_robot.md), [sim_speed.md](../reports/sim_speed.md) |
| what it taught us | the seventeen rules above |
| update when | a milestone in "Where we stand" changes, or a new case enters chapter 21 |
