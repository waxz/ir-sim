# Keeping book and project in step

**The rule:** theory guides the experiment, the experiment corrects the theory. Neither changes alone.

| when | do |
|---|---|
| starting work on a part | read its chapter first; the plan names the chapter |
| an experiment confirms or contradicts a chapter | change the text and its Mirror table in the same commit |
| a failure is explained | add it to [chapter 21](21-case-studies.md): symptom, what we believed, test, truth, lesson |
| a number changes | re-run the demo or the benchmark, change the number; never round a memory |
| an idea is only theory | say so in the Mirror table ("none yet") |
| a published result is used | reproduce it first, or mark it "quoted, not reproduced" |

Check: `python code/run_all.py` runs every demo, and each demo checks its own claims.

## Map

| chapter | project code | benchmark or experiment | state |
|---|---|---|---|
| 2 robot models | ir-sim kinematics | [`code/ch02_models.py`](code/ch02_models.py) | demos only; robots are discs |
| 3 maps | [`cpp/include/irplan/grid.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/grid.hpp) | [`cpp/tests/test_irplan.cpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/tests/test_irplan.cpp), [`code/ch03_maps.py`](code/ch03_maps.py) | in use |
| 4 search | [`cpp/include/irplan/astar.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/astar.hpp) | [`movingai_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/movingai_cpp.py) (5,140/5,140) | in use |
| 5 grid planning | `GridPlanner` in [`cpp/src/bindings.cpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/src/bindings.cpp) | [`single_bench.py`](https://github.com/waxz/path-planner-dev/blob/main/single_bench.py), [single_robot.md](../reports/single_robot.md) | in use; best safe path on 30/30 |
| 6 sampling | – (ir-sim's planners are the baseline) | [single_robot.md](../reports/single_robot.md) | theory ahead of code |
| 7 cars | – | [`code/ch02_models.py`](code/ch02_models.py) (Dubins) | theory ahead of code |
| 8 trajectories | shortcut in `astar.hpp` | [`code/ch08_smoothing.py`](code/ch08_smoothing.py) | shortcut in use; no time law yet |
| 9 reactive | ir-sim ORCA | [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) `astar+orca` | baseline only |
| 10 following | `execute` in [`single_bench.py`](https://github.com/waxz/path-planner-dev/blob/main/single_bench.py), `run` in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) | [reproduction.md](../reports/reproduction.md) section 3 | in use |
| 11 MAPF problem | `check_plan`, metrics in [`mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp) | [`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py) | in use |
| 12 prioritized | [`mapf_core.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_core.py) | [`scale_plan.py`](https://github.com/waxz/path-planner-dev/blob/main/scale_plan.py) | Python baseline |
| 13 CBS | [`code/mapf_small.py`](code/mapf_small.py) | [`code/ch13_cbs.py`](code/ch13_cbs.py) | teaching version |
| 14 reductions | `plan_cpsat` in [`mapf_core.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_core.py) | [`scale_plan.py`](https://github.com/waxz/path-planner-dev/blob/main/scale_plan.py), [`mapf_vs_lacam3.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_vs_lacam3.py) | reference for small instances |
| 15 scaling | [`cpp/include/irplan/mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp) (PIBT with swap, LaCAM, LaCAM\*) | [`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py), [`run_lacam3.py`](https://github.com/waxz/path-planner-dev/blob/main/run_lacam3.py) | in use |
| 16 allocation | [`task_alloc.py`](https://github.com/waxz/path-planner-dev/blob/main/task_alloc.py) | [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md) | comparison only |
| 17 execution | `run` in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) | [`code/ch17_execution.py`](code/ch17_execution.py) | ADG in the demo, not yet in ir-sim |
| 20 evaluation | all benchmark scripts | [reproduction.md](../reports/reproduction.md) | in use |
| 21 case studies | – | – | nineteen cases |
| 23 progress and lessons | all of `usage/28_mapf_eval` | [gap_report.md](../reports/gap_report.md), [reproduction.md](../reports/reproduction.md) | snapshot 2026-12-25 |

## Open questions the book asks the project
1. Chapter 15: **mostly answered.** PIBT swap, Monte-Carlo generation and LNS refinement (with SIPP and the matching
   objective) are reproduced; over 32 maps ours reaches SoL/LB 1.305 against 1.373 for the reference refiner and 1.266
   for full lacam3. Still open: dense rooms and mazes (refinement in parallel with LaCAM\*), SUO, PIBT throughput.
2. Chapter 17: ADG execution in ir-sim with continuous robots. How much margin does following at close range need?
3. Chapter 5: Theta\* or fillets on the same core, against the 29.1 s shortcut baseline of chapter 8.
4. Chapter 14: CP-SAT with the makespan bound for true sum-of-costs optimality, as the reference for small instances.
5. Chapter 9: ORCA with the shelves as obstacle lines. Does it remove the shelf contacts?
