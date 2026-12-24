# 17. From grid plans to robots

*Level: advanced. Needs: chapters 10, 11, 15. Code: [`code/ch17_execution.py`](code/ch17_execution.py); project:
`run` in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py).*

## What the grid model assumes

A MAPF plan assumes that every agent moves one cell per step, all agents move simultaneously, moves take exactly one
step, and agents are points in cells. Real robots have different speeds, accelerate, are delayed by people, and have a
body. Following an agent that just left a cell is legal on the grid and a collision for two robots of 0.6 m in 1 m
cells, if the front robot stops.

## Time-indexed execution breaks under delay

Give each robot the schedule $\pi_i(t)$ and a tracking controller (chapter 10). In ir-sim with our LaCAM plans on the
warehouse, with no delays: 8 and 32 robots, 6 runs, 0 contacts, all arrived ([reproduction.md](../reports/reproduction.md),
the [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) runs). With delays the picture changes. The demo takes our C++ LaCAM plan for
32 robots on that warehouse (makespan 54), and delays each robot with probability $p$ per step:

| delay probability per step | time-indexed: conflicts (mean, 20 runs) | ADG: conflicts | ADG: makespan |
|---|---|---|---|
| 0 | 0 | 0 | 54 |
| 0.05 | 55.4 | 0 | 57.8 |
| 0.2 | 102.8 | 0 | 77.5 |

A robot that is late keeps to its own schedule; the others keep to theirs; they meet.

**Size the grid for the bodies.** Following moves are legal in grid MAPF. At a turn, a leader and its follower are
diagonal mid-step, cell / √2 apart, so the cell must be at least √2 (2r + margin). In ir-sim's 10-robot circle scene,
0.5 m cells for robots of radius 0.2 m gave 9 contacts, and 0.833 m cells none ([irsim_bench.md](../reports/irsim_bench.md),
case 19 in chapter 21).

## The action dependency graph

Hönig et al. (2019) keep the plan's **order** and drop its **timing**. Nodes are the actions of each robot (move from
$v_k$ to $v_{k+1}$). Edges are:
- **type 1:** a robot's own actions in order;
- **type 2:** if robot $j$ visits vertex $v$ *before* robot $i$ in the plan, then $i$'s action entering $v$ waits until
  $j$'s action leaving $v$ is done.

Execute an action when all its predecessors are done. Every execution order consistent with the graph is collision
free, whatever the delays, because no two robots ever reverse their plan order at a vertex. Delays only stretch the
makespan: 54 to 57.8 at 5 % per step.

**A deadlock our first version hit.** We first implemented "the earlier visitor must have left" literally. With no
delays at all, every run ended in deadlock. MAPF plans let robots **rotate** around a cycle, each moving into the
cell the next one leaves in the same step. With "must have left first" nobody in the cycle can start. The fix: in each
tick, compute the set of robots allowed to move as a greatest fixed point. Start from all robots ready to move, and
remove any whose predecessor at the target cell is neither gone nor moving away in this tick. Cycles then move
together. A real system has a choice: allow this, which needs robots that can follow at close range, or forbid
following and cycles in the planner (case 13 in chapter 21).

## Continuous time and kinodynamics

| approach | what it handles |
|---|---|
| ADG / temporal plan graph (TPG) | delays; any timing that respects the order |
| MAPF-POST (Hönig et al. 2016) | turns a grid plan into a plan with velocity limits and safety margins using a simple temporal network |
| CCBS (Andreychuk et al. 2022) | continuous-time CBS on weighted graphs: agents with volume, real durations |
| $k$-robust MAPF (Atzmon et al. 2018) | plans that tolerate up to $k$ steps of delay per agent |
| switchable ADG (Berndt et al. 2020) | reorders robots at a vertex online, when one is late, by optimisation |
| WinkTPG, SMART testbed (2025) | kinodynamically feasible speed profiles; execution with physics, delays and communication |

## Exercises
1. Prove that executing in any order consistent with the ADG never produces a vertex conflict.
2. Where does the ADG lose time compared with replanning from scratch when one robot is very late?
3. Your robots must keep 0.5 m from the robot ahead. Which edges do you add to the ADG?

## Mirror
| | |
|---|---|
| project code | `run` in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) (time-indexed, ir-sim); `execute` in [`code/ch17_execution.py`](code/ch17_execution.py) (ADG, discrete) |
| experiment | [`code/ch17_execution.py`](code/ch17_execution.py); [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) runs with `--methods lacam` |
| what it taught us | the rotation deadlock; time-indexed execution is not safe under delay |
| open | ADG execution in ir-sim with continuous robots and following distances |
