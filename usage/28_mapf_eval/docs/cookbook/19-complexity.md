# 19. Complexity and guarantees

*Level: PhD. Needs: chapters 1, 4, 6, 11; computational complexity basics.*

## How hard is motion planning?

| problem | complexity | reference |
|---|---|---|
| shortest path in a graph | polynomial ($O(E+V\log V)$) | Dijkstra 1959 |
| point robot among polygons, shortest path in 2-D | polynomial (visibility graph, $O(n^2\log n)$; $O(n\log n)$ by continuous Dijkstra) | Lozano-Pérez and Wesley 1979; Hershberger and Suri 1999 |
| generalised mover's problem (many polyhedral parts, many DOF) | PSPACE-hard | Reif 1979 |
| path existence for fixed DOF, semi-algebraic obstacles | polynomial in the size of the input, exponential in DOF | Schwartz and Sharir 1983; Canny's roadmap 1988 |
| shortest path in 3-D among polyhedra | NP-hard | Canny and Reif 1987 |
| coordinated motion of many discs in a box | PSPACE-hard (rectangles); NP-hard (discs) | Hopcroft, Schwartz and Sharir 1984; Spirakis and Yap 1984 |
| MAPF feasibility on graphs | polynomial | Kornhauser, Miller and Spirakis 1984 |
| MAPF with optimal makespan or SoC | NP-hard, also on planar graphs and grids | Surynek 2010; Yu and LaValle 2013; Banfi et al. 2017 |

The pattern: **existence** is often easy, **optimality** hard; and the number of degrees of freedom, or of agents, is
the exponent.

## Completeness notions, precisely

- **Complete:** terminates; returns a solution if one exists, otherwise reports failure.
- **Resolution complete:** complete on a given discretisation. Refining the grid recovers solutions whose passages
  have positive width at that resolution.
- **Probabilistically complete:** $\Pr[\text{solved after }n\text{ samples}]\to1$ as $n\to\infty$, when a solution with
  positive clearance exists. RRT's failure probability decays exponentially in $n$ for a fixed problem
  (Kavraki et al. 1998 for PRM, with constants from the $\epsilon$-goodness of the free space).
- **Asymptotically optimal:** the cost converges to the optimum almost surely (Karaman and Frazzoli 2011).
- **LaCAM's completeness** (Okumura 2023): the search over configurations is exhaustive. Each configuration's
  constraint tree enumerates all successors lazily, so on a finite graph LaCAM finds a solution if one exists and
  otherwise reports none. Our C++ test of a pure corridor swap shows the second half: "no solution (search
  exhausted)". **Eventual optimality** of LaCAM\*: with the rewiring and the pruning $f\ge f_{\text{goal}}$, the
  incumbent converges to the optimum given unbounded time.

## Bounds you can use

- **Weighted A\*:** cost $\le w\,d^*$ (chapter 4).
- **Focal search:** cost $\le w\cdot$ the lower bound (chapter 13).
- **The MAPF lower bound** $\text{LB}=\sum_i d_i(s_i)$ is cheap and often loose by tens of percent in dense instances
  (chapter 15: random-32-32-20, 409 agents, the best plans we have are about 2× LB).
- **The clearance bound** of an inflated grid: $r-0.71\Delta$ (chapter 3).

## Where the theory is silent

- Guarantees for **execution** under delay and noise, beyond ADG's order preservation (chapter 17).
- Sample complexity of **learned** planners on new map types (chapter 18).
- Tight lower bounds for dense MAPF instances; the gap between the best known plans and the best bounds is the open
  question of the MAPF tracker ([tracker.pathfinding.ai](https://tracker.pathfinding.ai)).

## Exercises
1. Reduce 3-SAT to MAPF with makespan 3. Hint: Surynek's reduction uses gadgets for variables and clauses.
2. Show that MAPF feasibility on a tree can be decided by counting agents in subtrees.
3. Why does LaCAM's completeness argument need the graph to be finite? What fails on an infinite grid?

## Mirror
| | |
|---|---|
| project code | the exhaustive search and the "search exhausted" result in [`mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp) |
| experiment | `mapf_small` test in [`cpp/tests/test_irplan.cpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/tests/test_irplan.cpp) (unsolvable corridor reported as such) |
| what it taught us | completeness is testable on tiny instances: a solver that runs until timeout on an unsolvable instance is not complete as implemented |
