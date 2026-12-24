# 20. Evaluation, benchmarks, reproduction

*Level: all. Project: [reproduction.md](../reports/reproduction.md), all benchmark scripts.*

## Benchmarks

| benchmark | what | published answers |
|---|---|---|
| MovingAI grid (Sturtevant 2012) | game and city maps; scenarios in length buckets | optimal length per query (8-connected, no corner cutting) |
| MovingAI MAPF (Stern et al. 2019) | 33 grids; random and even scenarios; up to 1,000 agents | none in the files; best known results on the MAPF tracker |
| MAPF tracker ([tracker.pathfinding.ai](https://tracker.pathfinding.ai)) | best known solutions and lower bounds for the MAPF benchmark | per instance: closed, solved or unknown |
| OMPL benchmarking, Planner Arena | sampling planners on arm and rigid-body problems | distributions of time and cost |
| POGEMA (2024) | partially observable MAPF for learning | baselines |
| League of Robot Runners (2023–) | lifelong MAPF competition | leaderboard |

## Metrics, and the traps

| metric | trap |
|---|---|
| success rate | report it first; a median over solved instances hides failures |
| path length / cost | which cost? SoC or SoL ([chapter 11](11-multi-robot-problem.md)); ratio to which lower bound? |
| planning time | wall clock around the whole call, including model building (chapter 14) |
| clearance | on a raster finer than the planner's ([single_robot.md](../reports/single_robot.md) uses 0.05 m) |
| executed contacts | depend on the follower too (chapter 10); validate it on known-good paths |
| anytime quality | cost at fixed times, not only the final cost |

## Fair comparison checklist

1. Same instances: same map files, same scenario lines, same agent counts.
2. Same metric, *computed by the same code*. We read lacam3's `get_sum_of_loss` to learn what its numbers meant.
3. Same lower bound. [`mapf_vs_lacam3.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_vs_lacam3.py) asserts that ours equals lacam3's.
4. Same time budget, same machine, one job per core, nothing else running.
5. Same tuning effort for every method.
6. Report failures, time-outs, and the instances where each method fails.
7. An independent validity checker for every plan: `check_plan` in [`mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp).

## Reproducing a published result

| published result | ours | status |
|---|---|---|
| MovingAI optimal lengths | our C++ A\*: 5,140/5,140 within 1e-7 | reproduced |
| same | ir-sim's A\*/JPS: 11 and 18 failures in 80, up to 5.5 % and 14.7 % long | not reproduced; cause found (chapter 5) |
| lacam3, Sec. 8.1: about 30 % cost reduction against LaCAM\* (409 agents, 10 s) | 28.2 % (23–32 %), 25/25 | reproduced (one seed of four) |
| lacam3, Sec. 8.2: LaCAM\* solves all, lacam3 fails 1 of 800 | 32/32 and 32/32 on instance 1 | consistent (sample of 32) |
| vanilla LaCAM (lacam3 binary, `--no-all`) | our C++ LaCAM: same success, same quality, same unsolved maps | reproduced by an independent implementation |

The last row is the strongest kind of reproduction: a second implementation written from the paper, run against the
original binary on the same instances.

**Say what you did not reproduce.** Here: one seed instead of four (Sec. 8.1), one instance per map instead of 25
(Sec. 8.2), LNS2's 64 % not re-run, a 6-core machine instead of 28 cores.

## Exercises
1. Our 32-map comparison used one instance per map. How many instances per map would you need to distinguish 1 failure
   in 800 from 0?
2. Write the comparison table you would put in a paper for our LaCAM against lacam3, including failures.

## Mirror
| | |
|---|---|
| project code | all benchmark scripts in [`usage/28_mapf_eval`](https://github.com/waxz/path-planner-dev/tree/main/.) |
| experiment | [reproduction.md](../reports/reproduction.md) |
| what it taught us | the checklist above, each item learned from a mistake in chapter 21 |
