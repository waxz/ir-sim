# 14. Reductions: ILP, SAT, constraint programming

*Level: advanced. Needs: chapters 11, 13, integer programming basics. Project: `plan_cpsat` in
[`mapf_core.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_core.py), [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md), [reproduction.md](../reports/reproduction.md).*

## The time-expanded graph

Copy the graph $T+1$ times, one layer per time step. Agent $i$'s path is a unit flow from $(s_i,0)$ to $(g_i,T)$ along
edges $(u,t)\to(v,t+1)$ with $v\in N(u)\cup\{u\}$. MAPF with makespan at most $T$ becomes a **multi-commodity flow**
with integrality (Yu and LaValle 2016).

## The model we use (CP-SAT)

Booleans $x_{i,t,v}$ (agent $i$ at $v$ at $t$) and $y_{i,t,u,v}$ (moves $u\to v$ between $t$ and $t+1$, with $u=v$ a
wait):

$$\begin{aligned}
&\textstyle\sum_{v\in N^+(u)}y_{i,t,u,v}=x_{i,t,u},\qquad \sum_{u\in N^-(v)}y_{i,t-1,u,v}=x_{i,t,v} &&\text{flow}\\
&x_{i,0,s_i}=1,\qquad x_{i,T,g_i}=1 &&\text{ends}\\
&\textstyle\sum_i x_{i,t,v}\le1 &&\text{vertex conflicts}\\
&\textstyle\sum_i\big(y_{i,t,u,v}+y_{i,t,v,u}\big)\le1\quad(u\neq v) &&\text{swap conflicts}
\end{aligned}$$

For the sum of costs, add $\text{done}_{i,t}$: true when $i$ is at its goal from $t$ on, with
$\text{done}_{i,t}\Rightarrow x_{i,t,g_i}$, $\text{done}_{i,t}\Rightarrow\text{done}_{i,t+1}$, and
$x_{i,t,g_i}\wedge\text{done}_{i,t+1}\Rightarrow\text{done}_{i,t}$. Minimise $\sum_{i,t}(1-\text{done}_{i,t})$.

**Pruning** makes it practical: create $x_{i,t,v}$ only if $d(s_i,v)\le t$ and $d(v,g_i)\le T-t$. These are
**MDD**-style reachability bounds (multi-value decision diagrams, Sharon et al. 2013), the same trick as in
MDD-SAT (Surynek et al. 2016).

## What we measured

On our warehouse (193 free cells), CP-SAT with 8 workers and a 60 s limit, against our Python PP
([README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md)):

| robots | PP solved | CP-SAT solved | CP-SAT proved optimal | CP-SAT time | SoC, PP / CP-SAT |
|---|---|---|---|---|---|
| 16 | 3/3 | 3/3 | 3/3 | 12–21 s | 296/235, 242/224, 223/194 |
| 24 | 3/3 | 3/3 | 3/3 | 14–21 s | 357/324, 444/380, 360/341 |
| 32 | 0/3 | 3/3 | 1/3 | 38–62 s | –/516, –/498, –/559 |
| 48 | 0/3 | 3/3 | 0/3 | 62–63 s | –/908, –/901, –/951 (bounds 668, 653, 798) |

Two lessons came from it.

**"Optimal" for which problem.** The model is solved for the smallest feasible $T$ first, and "optimal" was reported at
that $T$. That is the *minimum sum of costs among minimum-makespan plans*, not the minimum sum of costs
(chapter 11). The exact demo found such gaps on 13 of 332 tiny instances. On our warehouse, LNS refinement later found plans below two of CP-SAT's "proved
optima" (368 against 380, 514 against 516) by using a longer makespan (chapter 15). A true SoC optimum needs a
$T$ large enough to contain it. The standard bound is $T\le\max_i d_i+\text{(SoC of a known solution)}-\text{LB}$:
no agent can be delayed by more than the total delay of a known solution.

**Time limits that are not limits.** CP-SAT's 60 s limit covers the search, not the model building. Our runs took up to
77–87 s ([reproduction.md](../reports/reproduction.md)). When you compare solvers under a time limit, time the whole call.

## SAT, ILP or CP?

| | strength | weakness |
|---|---|---|
| SAT (MDD-SAT, Surynek) | makespan-optimal; very fast propagation; incremental over $T$ | SoC needs cardinality constraints |
| ILP / multi-commodity flow | LP relaxation gives lower bounds | large models; weak relaxation without cuts |
| BCP (branch-and-cut-and-price, Lam et al. 2019) | column generation over paths, strong cuts | complex; state of the art for proven SoC optima on dense small maps |
| CP-SAT (OR-Tools) | SAT search + LP + presolve; easy to model | memory grows as agents × cells × $T$ |

**Where GPU solvers fit.** NVIDIA cuOpt solves LP and (beta) MILP on GPUs, and vehicle routing. A time-expanded MAPF
model is a hard 0-1 feasibility problem. GPU primal heuristics have no known advantage there, so cuOpt's place is
task allocation (chapter 16), not path finding.

## Exercises
1. Show that the flow constraints with vertex constraints, but without swap constraints, allow two agents to pass
   through each other.
2. Prove the makespan bound for SoC optimality stated above.
3. Write the SoL objective instead of SoC. Which variables can you drop?

## Mirror
| | |
|---|---|
| project code | `plan_cpsat` in [`mapf_core.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_core.py) |
| experiment | [`scale_plan.py`](https://github.com/waxz/path-planner-dev/blob/main/scale_plan.py), [`mapf_vs_lacam3.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_vs_lacam3.py) |
| what it taught us | makespan-first is not SoC-optimal; time the whole solver call |
| open | the makespan bound for true SoC optimality in `plan_cpsat` |
