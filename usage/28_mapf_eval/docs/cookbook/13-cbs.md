# 13. Optimal search: CBS and its family

*Level: advanced. Needs: chapters 4, 11, 12. Code: [`code/ch13_cbs.py`](code/ch13_cbs.py), `cbs` in
[`code/mapf_small.py`](code/mapf_small.py).*

## Conflict-based search

CBS (Sharon, Stern, Felner and Sturtevant 2015) searches two levels.

**High level:** a tree of constraint sets. Each node holds constraints of the form "agent $i$ may not be at $v$ at
time $t$" (vertex) or "may not move $u\to v$ at $t$" (edge), one path per agent that obeys its constraints, and the
node's cost, the SoC of those paths.

**Low level:** space-time A\* for one agent under its constraints.

```
root: each agent's shortest path; no constraints
loop: take the cheapest node N
      find the first conflict between two agents i, j in N's paths
      none? -> N's paths are an optimal solution
      vertex conflict (v, t): two children, "i not at (v,t)" and "j not at (v,t)"
      edge conflict (u->v / v->u, t): "i not u->v at t" and "j not v->u at t"
      in each child, replan only the constrained agent
```

**Why it is optimal.** Every solution satisfies at least one child's constraints at each split. Whichever agent
"wins" the conflicted vertex, the other one obeys its child's constraint. So no solution is lost. A node's cost is
the sum of individual optima under *fewer* constraints than any solution below it needs, so it is a lower bound.
Best-first order then returns an optimal solution. **Complete** on solvable instances; on unsolvable ones plain CBS
may not terminate.

The demo checks this against the exact joint search: 40 random 5 × 5 instances with 3 agents, CBS equal to the
joint optimum on 40/40. It took 0.49 s against 7.54 s, with a median of 2 high-level nodes (max 1,603). The heavy
tail is typical. Most instances are easy, and a few hide **cardinal** conflicts that blow up the tree.

## Making CBS fast (ICBS and successors)

| technique | idea | reference |
|---|---|---|
| prioritising conflicts | split first on **cardinal** conflicts (both children cost more), then semi-cardinal | Boyarski et al. 2015 |
| bypassing | if a child finds a path of the same cost without the conflict, adopt it instead of branching | Boyarski et al. 2015 |
| admissible high-level heuristics | lower bounds from the conflict graph (CG), dependency graph (DG), weighted DG (WDG): minimum vertex cover | Felner et al. 2018; Li et al. 2019 |
| symmetry reasoning | rectangle, corridor and target symmetries: one split instead of exponentially many | Li et al. 2019, 2020, 2021 |
| disjoint splitting | "i must be at (v,t)" vs "i must not": children's solution sets do not overlap | Li et al. 2019 |

CBSH2-RTC, which combines these, solves many instances with more than a hundred agents optimally on open maps.
On dense maps it still runs out of time with a few dozen.

## Bounded-suboptimal: focal search

**ECBS** (Barer et al. 2014) uses **focal search** at both levels. Keep the open list ordered by a lower bound
$f$. From the nodes with $f\le w\cdot f_{\min}$ (the *focal* list), expand the one with the fewest conflicts. The
solution costs at most $w$ times the optimum, and conflicts are resolved greedily. **EECBS** (Li, Ruml and Koenig 2021)
uses explicit estimation search with online-learned cost-to-go, and is the strongest bounded-suboptimal CBS. With
$w=1.02$ it handles hundreds of agents on most benchmark maps.

## Other optimal solvers

| solver | space it searches | strength |
|---|---|---|
| ICTS (Sharon et al. 2013) | increasing cost tree: per-agent cost vectors, check with MDDs | many agents, few conflicts |
| M\* (Wagner and Choset 2011) | joint space, coupling only colliding agents | small dense groups |
| SAT/ILP/CP (chapter 14) | time-expanded graph | very dense small instances |
| BCP (Lam et al. 2019) | branch-and-cut-and-price | strong lower bounds |

## Exercises
1. Show that a node's cost in CBS is a lower bound for every solution in its subtree.
2. Construct a rectangle conflict: two agents crossing in an open area whose CBS tree grows exponentially in the
   rectangle's size.
3. Why does ECBS need focal search at the low level as well as the high level?

## Mirror
| | |
|---|---|
| project code | `cbs`, `st_astar`, `first_conflict` in [`code/mapf_small.py`](code/mapf_small.py) (teaching version) |
| experiment | [`code/ch13_cbs.py`](code/ch13_cbs.py) |
| what it taught us | the heavy tail (median 2 nodes, max 1,603) on 25-cell maps |
| open | no production CBS in the project; the decision for scale was LaCAM (chapter 15) |
