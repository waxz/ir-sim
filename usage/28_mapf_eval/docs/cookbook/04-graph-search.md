# 4. Graph search: BFS, Dijkstra, A\*

*Level: intermediate. Needs: chapter 3, a priority queue. Code: [`code/ch04_search.py`](code/ch04_search.py);
project: [`cpp/include/irplan/astar.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/astar.hpp).*

## A grid is a graph

Vertices are free cells. Edges join neighbours: 4 (up, down, left, right) or 8 (with diagonals). Costs are 1 for a
straight move and $\sqrt2$ for a diagonal. **Corner cutting** is the question of whether a diagonal move may pass
between two blocked cells, or next to one. The MovingAI benchmark forbids it if *either* side cell is blocked. A robot
of any size must forbid it too (chapter 5).

## Breadth-first search and Dijkstra

With equal edge costs, **BFS** visits vertices in order of their number of steps from the start. That is optimal.
With different costs, **Dijkstra's algorithm** keeps a priority queue ordered by the cost so far, $g(v)$, and always
expands the cheapest vertex. When a vertex leaves the queue its $g$ is final, because all costs are non-negative.
The cost is $O(E+V\log V)$ with a binary heap.

## A\*

Dijkstra searches in all directions. **A*** (Hart, Nilsson and Raphael 1968) orders the queue by

$$f(v)=g(v)+h(v),$$

where $h(v)$ estimates the cost from $v$ to the goal.

- $h$ is **admissible** if $h(v)\le d(v)$, the true cost to go. Then A\* returns an optimal path.
- $h$ is **consistent** if $h(u)\le w(u,v)+h(v)$ for every edge. Then $f$ never decreases along a path, a vertex is
  final when first expanded, and A\* expands no vertex that Dijkstra would skip. Consistent implies admissible.
- With $h=0$, A\* is Dijkstra.

**Why A\* is optimal (consistent $h$).** Suppose A\* expands the goal with cost $g>d^*$. On an optimal path there is a
vertex $u$ still in the queue with $g(u)=d^*(u)$, so $f(u)=g(u)+h(u)\le d^*<g$. A\* would have expanded $u$ first.
Contradiction.

**Heuristics for grids.** With $\Delta x=|x-x_g|$ and $\Delta y=|y-y_g|$:

| grid | exact cost on an empty map | heuristic |
|---|---|---|
| 4-connected | $\Delta x+\Delta y$ | Manhattan |
| 8-connected, no corner cutting | $(\sqrt2-1)\min(\Delta x,\Delta y)+\max(\Delta x,\Delta y)$ | octile |
| any-angle | $\sqrt{\Delta x^2+\Delta y^2}$ | Euclidean |

Each heuristic is the exact cost when there are no obstacles, which makes it the tightest admissible choice for that
grid. Manhattan on an 8-connected grid *overestimates* diagonal moves, so it is not admissible there.

From the demo, on a 120 × 120 grid with 25 % random obstacles, corner to corner:

| search | cost | / optimal | expansions |
|---|---|---|---|
| Dijkstra ($h=0$) | 191.92 | 1.0000 | 10692 |
| A\*, Euclidean | 191.92 | 1.0000 | 5972 |
| A\*, octile | 191.92 | 1.0000 | 4531 |
| A\*, Manhattan (inadmissible here) | 195.68 | 1.0196 | 366 |
| weighted A\*, $w=2$ | 204.61 | 1.0661 | 272 |
| weighted A\*, $w=5$ | 211.34 | 1.1012 | 227 |

A tighter admissible heuristic means fewer expansions at the same, optimal, cost. The inadmissible Manhattan
heuristic is twelve times faster and 2 % worse. That is no accident: it acts like a weighted heuristic.

## Weighted A\* and bounded suboptimality

With $f=g+w\,h$ and $w\ge1$, the path costs at most $w$ times the optimum (Pohl 1970). Above, $w=5$ gives
1.10 × optimal with 47 times fewer expansions than Dijkstra, 20 times fewer than A\*. The bound is loose: the real loss is usually far below $w$.
**ARA*** (Likhachev et al. 2003) starts with a large $w$ and lowers it while time remains, reusing the search. That
makes it *anytime*.

## Implementation details that matter

- **Ties.** Many vertices share the same $f$. Breaking ties towards the *larger* $g$ (closer to the goal) saves many
  expansions on open maps. [`astar.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/astar.hpp) does this.
- **Lazy deletion.** Push a vertex again when its $g$ improves; skip stale entries when popping. This is simpler and
  usually faster than decrease-key.
- **Reusing memory.** Allocate $g$, parent and closed arrays once, and reset them in $O(1)$ with a generation counter
  instead of clearing.
- **Floating point.** Store $g$ in double precision. Sums of $\sqrt2$ in single precision drift by about $10^{-4}$
  over long paths, enough to fail an exact comparison with a published optimum.

## Check yourself against published optima

The MovingAI grid benchmark (Sturtevant 2012) lists, for every query, the optimal length under these exact rules.
The demo reproduces all 130 arena queries (max error 1.6e-8). The project's C++ A\* reproduces all 5,140 queries
on six maps, and searches 194 × 194 maps in about 1 ms ([cpp/README.md](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md)). **Do this before
trusting any grid planner.** ir-sim's own A\* did not pass (chapter 5).

## Exercises
1. Prove that the octile distance is consistent on an 8-connected grid without corner cutting.
2. Show that weighted A\* returns a path of cost at most $w\,d^*$. Hint: look at the vertex on the optimal path that is
   in the queue when the goal is expanded.
3. Run the demo with corner cutting allowed. The cost drops from 191.92 to 169.08. Why is the "better" path
   useless for a robot?

## Mirror
| | |
|---|---|
| project code | [`astar.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/astar.hpp) (A\*, octile, no corner cutting, ties to larger $g$, generation counter) |
| experiment | [`movingai_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/movingai_cpp.py): 5,140/5,140 published optima; [`movingai_single.py`](https://github.com/waxz/path-planner-dev/blob/main/movingai_single.py): ir-sim's A\*/JPS fail 11 and 18 of 80 |
| what it taught us | reproduce published optima first; it found two problems in ir-sim's planners in minutes |
