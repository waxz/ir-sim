# The path-planning cookbook

From "where can the robot be?" to planning for a thousand robots at once: geometry, robot models, search, sampling,
optimal planning, many robots, and putting plans onto real machines. 23 chapters, beginner to PhD level.

**How it differs from a textbook**
- **Everything runs.** Each number quoted from the book's own code is printed by a program in [`code/`](code), and
  each program checks its own claims. Run `python code/run_all.py`.
- **Published results, reproduced.** MovingAI's optimal path lengths (all 5,140 queries on 6 maps) and the lacam3
  paper's main result (28.2 % against about 30 %) were re-run here, not quoted ([chapter 20](20-evaluation.md)).
- **Our own failures.** [Chapter 21](21-case-studies.md) collects nineteen of them. For each it gives the symptom,
  what we wrongly believed first, the test that settled it, and the lesson.
- **A testbed.** Plans are executed in [ir-sim](https://github.com/hanruihua/ir-sim), where contacts are counted.

## The book and the project mirror each other

```
        theory, guidance                         experiments, benchmarks
   cookbook/  ─────────────────────►  usage/28_mapf_eval: cpp/ (irplan), benchmarks, ir-sim runs
      ▲                                                 │
      └────────── results correct the text ◄────────────┘
```

Every chapter ends with a **Mirror** table: the project code that implements it, the experiment that tests it, and
what the result changed. The rules are in [MIRROR.md](MIRROR.md).

## Chapters

| | | level |
|---|---|---|
| **I** | **Foundations** | |
| 1 | [What planning is](01-what-is-planning.md) | beginner |
| 2 | [Robot models and configuration space](02-robot-models.md) | beginner + |
| 3 | [Maps, distances, collision checking](03-maps-and-collision.md) | beginner + |
| 4 | [Graph search: BFS, Dijkstra, A\*](04-graph-search.md) | intermediate |
| **II** | **One robot** | |
| 5 | [Grid planning in practice](05-grid-planning.md) | intermediate |
| 6 | [Sampling-based planning](06-sampling.md) | intermediate + |
| 7 | [Cars and dynamics: nonholonomic and kinodynamic planning](07-nonholonomic.md) | advanced |
| 8 | [Optimal paths and trajectories](08-trajectories.md) | advanced |
| 9 | [Reactive planning and safety](09-reactive.md) | intermediate + |
| 10 | [Following a path](10-following.md) | intermediate |
| **III** | **Many robots** | |
| 11 | [The multi-robot problem](11-multi-robot-problem.md) | intermediate + |
| 12 | [Prioritized planning](12-prioritized.md) | intermediate + |
| 13 | [Optimal search: CBS and its family](13-cbs.md) | advanced |
| 14 | [Reductions: ILP, SAT, constraint programming](14-reductions.md) | advanced |
| 15 | [Scaling up: PIBT, LaCAM, LNS](15-scaling.md) | advanced + |
| 16 | [Who goes where: task allocation](16-task-allocation.md) | intermediate + |
| 17 | [From grid plans to robots](17-execution.md) | advanced |
| **IV** | **Research** | |
| 18 | [Learning and planning](18-learning.md) | PhD |
| 19 | [Complexity and guarantees](19-complexity.md) | PhD |
| 20 | [Evaluation, benchmarks, reproduction](20-evaluation.md) | all |
| 21 | [Case studies: what went wrong here](21-case-studies.md) | all |
| 22 | [Doing research in planning](22-research.md) | PhD |
| 23 | [Progress and lessons: where the project stands](23-progress-and-lessons.md) | all |
| | [Reading list](READING.md) | |

## Paths
- **Where does the project stand?** 23, then [gap_report.md](../reports/gap_report.md).
- **One weekend:** 1, 2, 3, 4, then run `code/ch04_search.py` and `code/ch03_maps.py`.
- **My robot must get from A to B:** 1–5, 8, 10, 21.
- **My robot is a car:** 2, 6, 7, 8.
- **Several robots in one warehouse:** 11, 12, 15, 16, 17, 21.
- **I need optimal answers:** 4, 8, 13, 14, 19.
- **My planner works in tests and fails on the robot:** 3, 10, 17, 21.
- **I compare my method with a paper:** 20, 21, 22, 23.
- **I start a PhD:** all, then 19, 22, and reproduce one published table.

## Run the code

```bash
cd docs/cookbook/code
python run_all.py            # all demos, a few minutes; each checks itself
```

The demos need NumPy, SciPy and Matplotlib. Chapters 15 and 17 also call the project's C++ module: build it with
`cmake -B ../../../cpp/build ... && make -C ../../../cpp/build` ([cpp/README.md](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md)).
The MovingAI checks need the benchmark files (`MOVINGAI_GRID`, `MAPF_DATA`); without them those parts are skipped.

## Notation

| | |
|---|---|
| $q\in\mathcal C$ | configuration, configuration space |
| $\mathcal C_{\text{free}}$, $\mathcal C_{\text{obs}}$ | free and obstacle parts of $\mathcal C$ |
| $\mathcal A(q)$ | the set of points the robot occupies at $q$ |
| $G=(V,E)$ | graph; $w(u,v)$ edge cost |
| $g(v)$, $h(v)$, $f=g+h$ | cost so far, heuristic, priority in A\* |
| $d(v)$ | true cost to go; $d_i(v)$ for agent $i$ |
| $\tau$ | a path $[0,1]\to\mathcal C$; a trajectory is a path with a time law |
| $\pi_i$ | path of agent $i$ in MAPF, $\pi_i(t)$ its vertex at step $t$ |
| SoC, SoL, makespan | sum of costs, sum of loss, latest arrival ([chapter 11](11-multi-robot-problem.md)) |
| LB | lower bound $\sum_i d_i(s_i)$ |

## How far to trust it
- Numbers "from the demo" are printed by the code in this folder. Numbers from a paper name the paper and its table
  or section. Numbers from our project link to a result file.
- Timings depend on the machine (here an i7-8700K, 6 cores). Ratios between methods on the same machine are more
  reliable than absolute times.
- Claims about other people's code come from reading it at a fixed commit ([READING.md](READING.md)).
