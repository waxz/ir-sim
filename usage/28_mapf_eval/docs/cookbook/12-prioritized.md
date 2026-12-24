# 12. Prioritized planning

*Level: intermediate +. Needs: chapters 4, 11. Code: [`code/ch12_pp.py`](code/ch12_pp.py); project:
[`mapf_core.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_core.py).*

## The idea

Order the agents. Plan agent 1 alone. Plan agent 2 avoiding agent 1's path, as a moving obstacle. Plan agent 3
avoiding both, and so on (Erdmann and Lozano-Pérez 1987; Silver's cooperative A\* 2005). Each step is a single-agent
search in **space-time**.

## Space-time A\*

States are $(v,t)$. Moves go from $(v,t)$ to $(u,t+1)$ for $u$ a neighbour of $v$ or $v$ itself. A **reservation
table** holds:
- vertex reservations $(v,t)$ of higher-priority agents;
- edge reservations $(u\to v,t)$, so that the reverse move $v\to u$ at the same step (a swap) is forbidden;
- for an agent that has finished, its goal $g$ from its arrival time onwards.

The heuristic is the single-agent distance $d_i(v)$ from a BFS on the static map: admissible, because reservations
only add constraints. Two details decide whether the result is correct:
1. An agent may **stop at its goal** only after the last reservation of that cell, or a later agent will be run over
   by an earlier one.
2. **Unplanned agents' starts** are occupied at $t=0$; reserve them or the first move collides.

**SIPP** (Phillips and Likhachev 2011) replaces discrete times by *safe intervals* per cell. It is exact for the
same problem, and far faster when time is long or continuous.

## What it promises: nothing

Prioritized planning is neither complete nor optimal. If agent 1's shortest path runs through agent 2's goal and
agent 2 has to arrive first, agent 1 is planned first and agent 2 can never finish. From the demo, 60 solvable
random 4 × 4 instances with 3 agents and 20 % obstacles:

| | solved |
|---|---|
| PP, index order | 52 / 60 |
| PP, best of all 6 orders | 57 / 60 |
| sum of costs / optimum, when solved | median 1.000, max 1.364 |

On larger maps the failure rate grows with density. In our warehouse (193 free cells) PP solved every instance
with 8–24 robots, and none with 32 or 48 ([README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md)). On random-32-32-20 our Python PP failed from
50 agents on, taking about 30 s to give up ([reproduction.md](../reports/reproduction.md)).

## Making it better

| fix | idea |
|---|---|
| random restarts | try other orders; cheap, recovers part of the failures |
| priority-based search, PBS (Ma et al. 2019) | search over *partial* priority orders, adding a priority only when two agents conflict; much more often successful |
| windowed (WHCA*, Silver 2005) | reserve only a time window; replan as you go |
| goal-aware orders | plan agents whose goals lie on others' shortest paths last |
| PP as a building block | LNS (chapter 15) repairs a few agents at a time by PP |

## Exercises
1. Build a 2-agent instance that PP solves in one order and not in the other.
2. Prove that space-time A\* with the static-distance heuristic is optimal *for the single agent given the
   reservations*.
3. Our PP reserves a finished agent's goal for a fixed horizon. What breaks if a later agent's path is longer than
   that horizon?

## Mirror
| | |
|---|---|
| project code | `plan_prioritized`, `space_time_astar` in [`mapf_core.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_core.py); `pp` in [`code/mapf_small.py`](code/mapf_small.py) |
| experiment | [`code/ch12_pp.py`](code/ch12_pp.py); [`scale_plan.py`](https://github.com/waxz/path-planner-dev/blob/main/scale_plan.py) (warehouse); [`mapf_vs_lacam3.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_vs_lacam3.py) |
| what it taught us | PP's failure point is sharp (24 → 32 robots in the warehouse); time to fail is long |
| open | SIPP and PBS in the C++ core |
