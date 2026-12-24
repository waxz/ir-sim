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
| 3 maps | [`cpp/include/irplan/grid.hpp`](../cpp/include/irplan/grid.hpp) | [`cpp/tests/test_irplan.cpp`](../cpp/tests/test_irplan.cpp), [`code/ch03_maps.py`](code/ch03_maps.py) | in use |
| 4 search | [`cpp/include/irplan/astar.hpp`](../cpp/include/irplan/astar.hpp) | [`movingai_cpp.py`](../movingai_cpp.py) (5,140/5,140) | in use |
| 5 grid planning | `GridPlanner` in [`cpp/src/bindings.cpp`](../cpp/src/bindings.cpp) | [`single_bench.py`](../single_bench.py), [single_robot.md](../single_robot.md) | in use; best safe path on 30/30 |
| 6 sampling | – (ir-sim's planners are the baseline) | [single_robot.md](../single_robot.md) | theory ahead of code |
| 7 cars | – | [`code/ch02_models.py`](code/ch02_models.py) (Dubins) | theory ahead of code |
| 8 trajectories | shortcut in `astar.hpp` | [`code/ch08_smoothing.py`](code/ch08_smoothing.py) | shortcut in use; no time law yet |
| 9 reactive | ir-sim ORCA | [`mapf_eval.py`](../mapf_eval.py) `astar+orca` | baseline only |
| 10 following | `execute` in [`single_bench.py`](../single_bench.py), `run` in [`mapf_eval.py`](../mapf_eval.py) | [reproduction.md](../reproduction.md) section 3 | in use |
| 11 MAPF problem | `check_plan`, metrics in [`mapf.hpp`](../cpp/include/irplan/mapf.hpp) | [`mapf_bench_cpp.py`](../mapf_bench_cpp.py) | in use |
| 12 prioritized | [`mapf_core.py`](../mapf_core.py) | [`scale_plan.py`](../scale_plan.py) | Python baseline |
| 13 CBS | [`code/mapf_small.py`](code/mapf_small.py) | [`code/ch13_cbs.py`](code/ch13_cbs.py) | teaching version |
| 14 reductions | `plan_cpsat` in [`mapf_core.py`](../mapf_core.py) | [`scale_plan.py`](../scale_plan.py), [`mapf_vs_lacam3.py`](../mapf_vs_lacam3.py) | reference for small instances |
| 15 scaling | [`cpp/include/irplan/mapf.hpp`](../cpp/include/irplan/mapf.hpp) (PIBT with swap, LaCAM, LaCAM*) | [`mapf_bench_cpp.py`](../mapf_bench_cpp.py), [`run_lacam3.py`](../run_lacam3.py) | in use |
| 16 allocation | [`task_alloc.py`](../task_alloc.py) | [README.md](../README.md) | comparison only |
| 17 execution | `run` in [`mapf_eval.py`](../mapf_eval.py) | [`code/ch17_execution.py`](code/ch17_execution.py) | ADG in the demo, not yet in ir-sim |
| 20 evaluation | all benchmark scripts | [reproduction.md](../reproduction.md) | in use |
| 21 case studies | – | – | sixteen cases |

## Open questions the book asks the project
1. Chapter 15: **answered in part.** PIBT's swap operation closes the gap to the reference LaCAM* settings (32/32
   maps, 9 ms at 409 agents). Monte-Carlo generation gives the same 3–6 % in both implementations, and slows
   maze-like maps. Still open: does SUO or LNS refinement bring SoL/LB from 2.7 to 2.0 at 409 agents? Does it help
   on narrow-aisle warehouses, where LaCAM is 1.2–1.9× CP-SAT? And our PIBT throughput is 1.7× below the reference.
2. Chapter 17: ADG execution in ir-sim with continuous robots. How much margin does following at close range need?
3. Chapter 5: Theta* or fillets on the same core, against the 29.1 s shortcut baseline of chapter 8.
4. Chapter 14: CP-SAT with the makespan bound for true sum-of-costs optimality, as the reference for small instances.
5. Chapter 9: ORCA with the shelves as obstacle lines. Does it remove the shelf contacts?
