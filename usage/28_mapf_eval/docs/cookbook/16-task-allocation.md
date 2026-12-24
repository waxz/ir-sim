# 16. Who goes where: task allocation

*Level: intermediate +. Needs: chapter 11, linear programming basics. Code: [`code/ch16_assignment.py`](code/ch16_assignment.py);
project: [`task_alloc.py`](https://github.com/waxz/path-planner-dev/blob/main/task_alloc.py).*

## The layer above path finding

MAPF assumes each robot already has a goal. In a warehouse there are $n$ robots and $m$ tasks, and someone decides who
does what, in which order. That is an assignment or a routing problem, and its cost matrix comes from the path layer:
$C_{ij}$ is robot $i$'s travel distance to task $j$, from a BFS or A\*.

```
 tasks ──► allocation (assignment, VRP) ──► a goal sequence per robot ──► MAPF ──► execution
```

## One task per robot: assignment

Minimise $\sum_i C_{i\sigma(i)}$ over permutations $\sigma$. The LP relaxation of the assignment polytope has integral
vertices (Birkhoff–von Neumann), and the **Hungarian algorithm** (Kuhn 1955, Munkres 1957) solves it in
$O(n^3)$. For the **bottleneck** version, which minimises the longest trip, binary-search a threshold and test for a
perfect matching.

From the demo: 10 robots, 10 goals, 200 random instances, Euclidean costs.

| method | mean sum of distances | mean longest trip |
|---|---|---|
| greedy (cheapest pair first) | 57.6 | 16.6 |
| Hungarian (min sum) | 51.7 | 11.3 |
| bottleneck (min max), then min sum | 54.6 | 9.2 |

Greedy is worse on both. Min-sum and min-max disagree: the choice is the objective, a decision about the operation,
not about the algorithm. **Anonymous MAPF**, where any robot may take any goal, is solved optimally for makespan by
max-flow on the time-expanded graph (Yu and LaValle 2013). It is easier than labelled MAPF.

## Many tasks per robot: vehicle routing

Each robot gets an ordered list of tasks. That is the vehicle routing problem (VRP), NP-hard and the home of
OR-Tools' routing library and NVIDIA's cuOpt. From our comparison: 8 robots on the bottom row of the warehouse, pick
cells at random, grid distances, 5 s per solver ([README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md)).

| tasks | longest route allowed | OR-Tools (CPU, guided local search) | cuOpt (GPU, RTX 3070) |
|---|---|---|---|
| 57 | none | total 138, one robot does all | total 134, one robot does all |
| 57 | 60 | total 172 | total 162 |
| 57 | 40 | no solution | status "fail", **routes returned anyway, over the cap** |
| 142 | 50 | no solution in 5 s | total 306, feasible |

Three lessons:
1. **Total distance alone gives every task to one robot.** The robots start side by side on one row, and one tour
   that visits every task is cheaper than eight separate tours. Use a route-length cap, or minimise the longest route.
2. **Check the solver's status.** cuOpt returned a plan that broke the cap, with status 1 = fail. Code that reads
   only the routes executes an infeasible plan.
3. **The GPU solver was better on the harder capped instances**, and needed about 3 s of CUDA start-up included in
   its time.

## Allocation and paths together

| approach | idea |
|---|---|
| sequential | allocate on distances that ignore other robots, then MAPF; simple, the standard |
| CBS-TA (Hönig et al. 2018) | CBS whose root enumerates assignments lazily: optimal for assignment + paths |
| MAPD, lifelong MAPF (Ma et al. 2017) | tasks arrive over time; robots get a new goal on arrival |
| RHCR (Li et al. 2021) | rolling-horizon collision resolution: resolve conflicts only for the next $w$ steps, replan every $h$ |
| auctions, consensus-based bundle algorithm (CBBA, Choi et al. 2009) | decentralised allocation by bidding |

## Exercises
1. Show that the assignment LP has integral optimal vertices.
2. Our bottleneck routine breaks ties by the smallest sum. Why is that a lexicographic optimum, and why does it
   matter?
3. Design the cost matrix for a warehouse where robots must return to a charger after each task.

## Mirror
| | |
|---|---|
| project code | [`task_alloc.py`](https://github.com/waxz/path-planner-dev/blob/main/task_alloc.py) (OR-Tools and cuOpt on the same instance) |
| experiment | [`code/ch16_assignment.py`](code/ch16_assignment.py); the comparison above ([README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md)) |
| what it taught us | total distance concentrates all work on one robot; cuOpt's status must be checked |
| open | lifelong allocation with RHCR in ir-sim |
