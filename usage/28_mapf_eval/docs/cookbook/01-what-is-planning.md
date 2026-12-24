# 1. What planning is

*Level: beginner. Needs: nothing.*

## The question

A robot is at $A$ and must reach $B$ without hitting anything. **Path planning** answers *which way*. Three other
questions sit next to it. Keep them apart, because mixing them causes most beginner bugs:

| question | name | output | chapter |
|---|---|---|---|
| which way? | path planning | a curve in space | 3–7 |
| how fast along it? | time parametrisation, trajectory | position as a function of time | 8 |
| what do the motors do now? | control, path following | velocity or torque commands | 10 |
| how do I avoid what I did not plan for? | reactive planning, collision avoidance | a corrected command | 9 |

With several robots, two more questions appear: **who goes where** (task allocation, chapter 16), and **who waits
for whom** (multi-agent path finding, chapters 11–15).

## The ingredients

1. **A robot model.** What shape the robot has and how it can move. A round robot that can move in any direction
   (*omnidirectional*) is the easy case. A car cannot move sideways. That one fact changes the mathematics
   (chapters 2 and 7).
2. **A map.** Obstacles as polygons, or as an occupancy grid: a raster of cells, each free or occupied (chapter 3).
3. **A cost.** Length, time, energy, distance kept from obstacles, or a weighted mix. "Optimal" means optimal *for
   a cost*. Optimal in length is often bad in time (chapter 8).
4. **Constraints.** Stay in free space. Respect speed and turning limits. With several robots, never be in the same
   place at the same time.

## What a planner promises

| property | meaning | example |
|---|---|---|
| **complete** | finds a path if one exists, and says "none" otherwise | A\* on a finite grid |
| **resolution complete** | complete for the given grid; a passage narrower than a cell may be missed | grid A\* |
| **probabilistically complete** | the probability of finding a path goes to 1 as it runs longer | RRT |
| **optimal** | the path it returns has the lowest cost | A\* with an admissible heuristic |
| **asymptotically optimal** | the cost converges to the optimum as it runs longer | RRT\*, PRM\* |
| **bounded suboptimal** | cost at most $w$ times the optimum | weighted A\*, ECBS |
| **anytime** | returns a solution early and improves it while time remains | ARA\*, LaCAM\* |

Promises hold for the *model*. A planner can be complete on its grid and still drive the real robot into a wall.
That happens when the grid ignores the robot's size, as ir-sim's grid planners did (chapter 5, case 1 in chapter 21).

## Global and local

A **global** planner sees the whole map and plans the whole route, typically once per second or less. A **local**
planner sees only the neighbourhood and corrects the motion many times per second. Most mobile robots run both: a
global path, and a local method that follows it and dodges what moves (chapter 9).

## One robot or many

One robot searches a space of dimension 2 or 3 (position, heading). $n$ robots planned together search a space of
dimension $2n$ or $3n$. For a grid with $V$ free cells, the joint state space has about $V^n$ states. On
the 32 × 32 grid of chapter 15, with 819 free cells and 409 robots, that is $819^{409}$. Part III is about not
searching that space directly.

## A map of the book

```
 geometry & models (2, 3) ─► search on graphs (4) ─► grids (5) ─────────────┐
                           └► sampling (6) ─► cars, dynamics (7) ─► trajectories (8) ─► following (10)
                                                                    reactive safety (9) ┘
 many robots: the problem (11) ─► decoupled (12) ─► optimal (13, 14) ─► scalable (15)
              who goes where (16) ─► execution on robots (17)
 research: learning (18), complexity (19), evaluation (20), case studies (21), method (22)
```

## Exercises
1. Name the cost you would minimise for a delivery robot in a hospital corridor, and one constraint that is not
   geometric.
2. Why is "complete" not enough to trust a planner on a real robot? Give two reasons.
3. For 10 robots on a 50 × 50 free grid, estimate the size of the joint state space. How long would it take to
   enumerate it at $10^9$ states per second?

## Mirror
| | |
|---|---|
| project code | the whole of [`usage/28_mapf_eval`](https://github.com/waxz/path-planner-dev/blob/main/README.md) |
| experiment | [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md) (the case study that started the project), [single_robot.md](../reports/single_robot.md) |
| what it taught us | the warning above: a complete planner on a model that ignores the robot's size still collides |
