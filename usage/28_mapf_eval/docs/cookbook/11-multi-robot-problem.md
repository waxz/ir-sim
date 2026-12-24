# 11. The multi-robot problem

*Level: intermediate +. Needs: chapter 4. Code: [`code/ch11_mapf_basics.py`](code/ch11_mapf_basics.py),
[`code/mapf_small.py`](code/mapf_small.py).*

## Multi-agent path finding (MAPF)

A graph $G=(V,E)$, typically a 4-connected grid, and $n$ agents with starts $s_i$ and goals $g_i$. Time is
discrete. In each step every agent moves to a neighbouring vertex or waits. A solution is a set of paths
$\pi_i:\{0,1,\dots\}\to V$ with $\pi_i(0)=s_i$, ending at $g_i$, after which the agent stays there, such that no two
agents conflict (Stern et al. 2019 define the variants):

| conflict | meaning | usually |
|---|---|---|
| vertex | $\pi_i(t)=\pi_j(t)$ | forbidden |
| edge (swap) | $\pi_i(t)=\pi_j(t+1)$ and $\pi_i(t+1)=\pi_j(t)$ | forbidden |
| following | $\pi_i(t+1)=\pi_j(t)$ | allowed on grids; forbidden in some robot models |
| cycle | agents rotate around a cycle in one step | allowed with following |

The MovingAI MAPF benchmark and all solvers in this book forbid vertex and swap conflicts and allow following and
cycles. Whether your robots can really follow at zero distance is a question for chapter 17.

## Objectives

| objective | definition |
|---|---|
| **makespan** | $\max_i T_i$, with $T_i$ the time of $i$'s final arrival |
| **sum of costs (SoC)** | $\sum_i T_i$ |
| **sum of loss (SoL)** | $\sum_i\#\{t:\ \pi_i(t-1)\neq g_i\ \text{or}\ \pi_i(t)\neq g_i\}$: waits at the goal are free, even if the agent leaves later |
| **lower bound (LB)** | $\sum_i d_i(s_i)$, the agents' shortest paths ignoring each other |

SoL $\le$ SoC, always. They differ when an agent reaches its goal, waits, and steps aside to let another pass. In
the demo's example plan, SoC is 8 and SoL is 7. lacam3 reports SoL; most of the literature reports SoC. **We
compared our planner's SoC with lacam3's SoL** and concluded that ours was 10–15 % worse. On the same metric it was
on par (case 12 in chapter 21). Always check *which* sum.

## Makespan and sum of costs pull apart

Minimising the makespan and minimising the sum of costs are different problems. Among plans with the smallest
makespan, the cheapest may cost more than the overall cheapest. The demo searches the joint state space exactly
(Dijkstra over positions plus a "finished" flag per agent) on random 5 × 4 grids with 3 agents. On 13 of 332
instances, the minimum-makespan plans cost more. For example, the minimum makespan 6 allows a sum of costs of 13,
while the optimum is 12 at makespan 7.

Our CP-SAT model searched the smallest makespan first and reported "optimal". It was optimal only among plans of that
makespan (chapter 14).

## Solvability

Not every instance has a solution. Two agents swapping the ends of a corridor cannot pass each other; the demo's
exact search proves it. One side pocket makes it solvable: SoC 8, makespan 5. In general:

- **Feasibility** of MAPF on graphs is decidable in polynomial time (Kornhauser, Miller and Spirakis 1984). On trees,
  and on biconnected graphs with at least two empty vertices, simple conditions decide it, and constructive
  algorithms (push-and-swap and relatives) find solutions with many moves.
- **Optimal** MAPF is NP-hard for makespan and for SoC (Yu and LaValle 2013; Surynek 2010), even on planar graphs
  and grids (chapter 19).

So: deciding *whether* is easy, finding the *best* is hard, and practical solvers sit between.

## The joint search, and why nobody uses it

Treat the $n$ agents as one robot in the product graph $V^n$, with $5^n$ moves per state (each agent: 4 moves or
wait). A\* there is optimal and complete, and exponential in $n$. The demo's exact solver handles 3 agents on 25
cells. **Operator decomposition** (Standley 2010) expands one agent at a time and makes 4–5 agents practical.
**M*** (Wagner and Choset 2011) couples agents only where they collide. Part III is about methods that never build
the product space: decoupling (chapter 12), conflict-driven search (13), reductions to solvers (14), and rules plus
lazy search (15).

## Exercises
1. In the corridor-with-pocket instance, write down an optimal plan and check its SoC by hand.
2. Construct a two-agent instance where SoL < SoC for every optimal plan.
3. Why is the "finished" flag needed in the joint search for SoC, but not for SoL?

## Mirror
| | |
|---|---|
| project code | `check_plan` and the two metrics in [`cpp/include/irplan/mapf.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/mapf.hpp) |
| experiment | [`code/ch11_mapf_basics.py`](code/ch11_mapf_basics.py); [`mapf_bench_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_bench_cpp.py) reports both metrics |
| what it taught us | the SoC/SoL mix-up; makespan-first CP-SAT is not SoC-optimal |
