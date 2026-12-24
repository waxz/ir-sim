# 5. Grid planning in practice

*Level: intermediate. Needs: chapters 3 and 4. Project: [`cpp/`](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md), [single_robot.md](../reports/single_robot.md),
[reproduction.md](../reports/reproduction.md).*

## The recipe

1. Rasterise the map at a resolution $\Delta$ that resolves the narrowest passage you care about.
2. Inflate by robot radius + margin, with margin $\ge0.71\Delta$ (chapter 3).
3. Search with A\* (8-connected, no corner cutting, octile heuristic).
4. Turn the cell path into world points: start, the cell centres, goal.
5. Shortcut with line of sight on the inflated grid.
6. Time-parametrise and follow (chapters 8 and 10).

Every step has a way to fail silently. This chapter is about those failures, measured.

## What went wrong in a real simulator's planners

ir-sim ships A\*, JPS, RRT, RRT\*, Informed RRT\* and PRM. We benchmarked them on three maps: a warehouse with 1 m
aisles, a Perlin-noise map and a cave. Each map had 10 queries, and every successful path was driven by a simulated
robot that counted contacts ([single_robot.md](../reports/single_robot.md)). The grid planners:

| map | planner | paths keeping the radius | median plan time | contacts when driven |
|---|---|---|---|---|
| warehouse | A\* | 1/10 | 6.0 s | 30 |
| Perlin | A\* | 0/10 | 11.0 s | 58 |
| cave | A\* | 2/10 | 15.1 s | 19 |
| all three | JPS | 2/30 | 3–13 s | 119 |

Three causes, each confirmed by changing it:

1. **The robot radius was ignored.** Cells were checked as squares of one cell, so paths hugged the walls at 0.07 m
   with a 0.2–0.5 m robot.
2. **The half-cell offset** (chapter 3) closed one-cell passages and lengthened paths. On MovingAI maps: 11 of 80
   queries unsolved and paths up to 5.5 % longer ([reproduction.md](../reports/reproduction.md)).
3. **A shapely polygon per node check** made a search over 30,000–60,000 cells take seconds.

And one convention difference: **corner cutting** was allowed. Under MovingAI's rules ir-sim's paths were sometimes
*shorter* than optimal, the sign of a different, and for robots unsafe, move model.

## Our planner, the same benchmark

[`irplan`](https://github.com/waxz/path-planner-dev/blob/main/cpp/README.md) follows the recipe above: one cell convention, exact distance transform, A\* with flat
arrays, line-of-sight shortcut. Same queries, same robot:

| map | planner | success | safe | median plan time | length / best safe | turning | contacts |
|---|---|---|---|---|---|---|---|
| warehouse | irplan, margin 0.05 m | 10/10 | 10/10 | 4.5 ms | 1.000 | 3.2 rad | 0 |
| Perlin | irplan, margin 0.05 m | 10/10 | 10/10 | 6.4 ms | 1.000 | 4.3 rad | 0 |
| cave | irplan, margin 0.05 m | 10/10 | 10/10 | 30 ms | 1.000 | 2.0 rad | 1 |
| cave | irplan, margin 0.15 m | 10/10 | 10/10 | 30 ms | 1.002 | 2.0 rad | 0 |
| warehouse | RRT\* (best shipped) | 30/30 | 30/30 | 0.11 s | 1.202 | 9.5 rad | 0 |

It found the best safe path on all 30 queries, 12–83 times faster than RRT and RRT\*, and 400–1,700 times faster
than ir-sim's A\* and JPS. The one contact (cave, margin 0.05 m) had 0.058 m of planned clearance, used up by
tracking error at a corner (chapter 10). With a 0.15 m margin, all 24 paths it could plan ran with no contact. On 6
of the 30 queries it refused the goal, which was closer than that margin to a wall, or a passage narrower than
$2(r+m)$. Both refusals are correct.

## Faster and better grid searches

| method | idea | gain | cost |
|---|---|---|---|
| **JPS** (Harabor and Grastien 2011) | on uniform-cost 8-grids, skip symmetric paths by "jumping" along straight lines; only *jump points* enter the queue | 3–30× fewer expansions | uniform costs only; optimal if implemented right (ir-sim's was not: +14.7 % on MovingAI) |
| **Theta*** (Nash et al. 2007), Lazy Theta\* | let a vertex's parent be any visible ancestor, not only a neighbour: any-angle paths during search | paths close to the true shortest, no post-processing | line-of-sight test per expansion |
| **shortcutting** after A\* | greedy line of sight to the farthest visible point | most of Theta\*'s gain at once per path | not optimal for the any-angle problem |
| **HPA*** (Botea et al. 2004) | clusters and entrances, plan on the abstract graph, then refine | big maps, many queries | slightly suboptimal |
| **D\* Lite** (Koenig and Likhachev 2002) | search backwards from the goal; when cells change, repair only what changed | replanning while mapping | memory, complexity |
| **costmaps** (Nav2) | cost rising near obstacles instead of a hard inflation | paths keep a comfortable distance | the cost is a tuning choice |

## Exercises
1. Our shortcut keeps the first and last points and is greedy. Find a map where greedy shortcutting is not the
   shortest path through the same cells.
2. Replace the hard margin with a cost $c(v)=1+\alpha\,\max(0,\,d_{\text{want}}-\text{clearance}(v))$. Which
   heuristic is still admissible?
3. JPS needs uniform costs. Why does a clearance cost break it?

## Mirror
| | |
|---|---|
| project code | [`cpp/include/irplan/`](https://github.com/waxz/path-planner-dev/tree/main/cpp/include/irplan) (`grid.hpp`, `astar.hpp`), `GridPlanner` in [`cpp/src/bindings.cpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/src/bindings.cpp) |
| experiment | [`single_bench.py`](https://github.com/waxz/path-planner-dev/blob/main/single_bench.py) (ir-sim maps, execution), [`movingai_single.py`](https://github.com/waxz/path-planner-dev/blob/main/movingai_single.py), [`movingai_cpp.py`](https://github.com/waxz/path-planner-dev/blob/main/movingai_cpp.py) |
| what it taught us | three silent failures in a widely used simulator's planners; the 0.15 m margin recommendation |
| open | Theta\* and JPS on the same core; a clearance cost instead of a hard margin |
