# 22. Doing research in planning

*Level: PhD. Needs: chapters 20 and 21.*

## The workflow used in this project

Each improvement goes through stages, and each stage leaves a written result. The same workflow as the SLAM project
(`slam-dev/docs/research_workflow.md`):

| stage | question | written result in this project |
|---|---|---|
| frame | what is to improve, by how much? | [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md), section 0 |
| audit | are the data, the scoring and the baseline sound? | audit notes in [single_robot.md](../reports/single_robot.md) |
| survey | who has solved this, and how? | survey tables in [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md), this book |
| plan | what counts as success? frozen before results | the frozen plan in [single_robot.md](../reports/single_robot.md) |
| prove | does it work where the answer is known? | MovingAI optima, CBS against joint search, lacam3 reproduction |
| build and measure | does it hold on full data? | [`cpp/`](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md), [reproduction.md](../reports/reproduction.md) |
| conclude | what do we know now? | the summary tables, chapter 21 |

**The most useful rule in practice: reproduce a published number before trusting your own.** Every serious problem
we found came from it: the half-cell offset, JPS's non-optimality, our metric mix-up.

## Open problems worth a thesis

1. **Execution-aware MAPF.** Plans that are good *after* delays, not only on the grid: optimise expected makespan under
   a delay model, with ADG-style execution (chapter 17).
2. **Tight lower bounds for dense instances.** At 409 agents on random-32-32-20, the best plans are about 2× LB. How
   much of that is the plan, and how much the bound?
3. **Lifelong and online MAPF** at warehouse scale with guarantees on throughput, not only per-episode cost.
4. **Heterogeneous robots**: sizes, speeds, kinematics in one MAPF model; continuous-time CBS scales poorly.
5. **Learning with guarantees**: learned guidance inside complete solvers, evaluated across map *types*.
6. **Joint allocation and paths** at scale: CBS-TA is optimal and small; sequential is large and myopic.
7. **Benchmarks that include robots**: the MovingAI MAPF benchmark has no dynamics, no delays, no sensing; ir-sim and
   SMART-type testbeds can close that gap.

## How to compare with a published method, honestly

- Same instances, same metric, same lower bound ([chapter 20](20-evaluation.md)).
- Same time budget, measured around the whole call, on one machine.
- Report failures and time-outs, not only medians of the solved ones.
- Run their code if it exists. Our LaCAM matches the lacam3 binary on success and time on the same instances. That
  says more than matching a number in a paper.
- Say what you did *not* reproduce (one seed instead of four, one instance per map instead of 25).

## Mirror
| | |
|---|---|
| project code | the whole project |
| experiment | [reproduction.md](../reports/reproduction.md) |
| what it taught us | the reproduce-first rule |
