# 6. Sampling-based planning

*Level: intermediate +. Needs: chapters 2–4, a little probability. Code: [`code/ch06_sampling.py`](code/ch06_sampling.py).*

## Why sample

A grid over $\mathcal C$ has $k^d$ cells for $k$ cells per axis and dimension $d$. That is fine for $d=2$, hard for
$d=3$, and hopeless for a 7-joint arm. Sampling planners never build $\mathcal C_{\text{free}}$ explicitly. They only ask a
collision checker two questions: is $q$ free, and is the segment $q_1q_2$ free.

## PRM: build a roadmap, then search it

The **probabilistic roadmap** (Kavraki et al. 1996):
1. sample $n$ free configurations;
2. connect each to its neighbours within radius $r$, or its $k$ nearest, if the segment is free;
3. add start and goal, and run Dijkstra or A\*.

The roadmap is reused for many queries. ir-sim's PRM rebuilt it for every query, which made it 7–31 s per query in
our benchmark ([single_robot.md](../reports/single_robot.md)). It also failed 8 of 30 cave queries: 500 samples were too
few for a 50 × 50 m map with narrow passages.

## RRT: grow a tree from the start

**RRT** (LaValle 1998), each iteration:
1. sample $x_{\text{rand}}$ (with a small probability, the goal);
2. find the nearest tree vertex $x_{\text{near}}$;
3. steer from $x_{\text{near}}$ towards $x_{\text{rand}}$ by at most $\eta$, giving $x_{\text{new}}$;
4. if the segment is free, add $x_{\text{new}}$ with parent $x_{\text{near}}$.

The tree is pulled towards the large unexplored regions, its **Voronoi bias**: the vertex whose Voronoi cell is
largest is the most likely to be extended. RRT is probabilistically complete. It is **not** asymptotically optimal:
the first path found is what it keeps, and with probability one it does not converge to the optimum
(Karaman and Frazzoli 2011).

## RRT\*: rewire to converge

RRT\* adds two steps. **Choose parent:** connect $x_{\text{new}}$ to the neighbour within radius $r_n$ that gives the
lowest cost from the root. **Rewire:** for every neighbour, if going through $x_{\text{new}}$ is cheaper, change its
parent. With

$$r_n=\min\Big\{\gamma\Big(\frac{\log n}{n}\Big)^{1/d},\ \eta\Big\},\qquad
\gamma>\gamma^*=2\Big(1+\frac1d\Big)^{1/d}\Big(\frac{\mu(\mathcal C_{\text{free}})}{\zeta_d}\Big)^{1/d},$$

where $\mu$ is the free volume and $\zeta_d$ the volume of the unit ball, RRT\* is asymptotically optimal
(Karaman and Frazzoli 2011). The radius shrinks just slowly enough that the expected number of neighbours grows like
$\log n$.

From the demo: five disc obstacles, start and goal at opposite corners of a 10 × 10 world, 8 seeds, median cost.
The straight line is 12.73 and goes through an obstacle.

| samples | RRT | RRT\* |
|---|---|---|
| 300 | 16.99 | 15.18 |
| 1000 | 16.99 | 13.69 |
| 2000 | 16.99 | 13.52 |

RRT stops improving when it first reaches the goal. RRT\* keeps lowering the cost. The demo checks that this cost
never increases over iterations.

## Informed sampling, and better orderings

Once a path of cost $c$ exists, only configurations with $\|q-q_s\|+\|q-q_g\|\le c$ can improve it. That set is an
ellipse with foci $q_s,q_g$. **Informed RRT*** (Gammell et al. 2014) samples only inside it; the ellipse shrinks as
$c$ falls. In our ir-sim benchmark it gave the shortest safe paths of the shipped planners: 1–14 % over the best,
at 2–4 s per query. **BIT*** (Gammell et al. 2015) and **FMT*** (Janson et al. 2015) process samples in order of
cost, like A\* on an implicit random graph. They usually converge faster than RRT\* for the same number of samples.

## Narrow passages

Uniform samples rarely fall into a narrow corridor. The chance falls with the corridor's volume, so it shrinks
fastest in high dimensions. Remedies: Gaussian or bridge sampling (sample pairs, keep the midpoint when both ends are
in collision), retraction to the medial axis, or a grid where the dimension allows it. In 2-D, a grid with a
distance transform is simply better (chapter 5): 4.5 ms against 0.1–0.5 s, and shorter paths.

## When to use what

| situation | use |
|---|---|
| 2-D, 3-D, grid map available | grid A\* with inflation (chapter 5) |
| many queries on a fixed map, $d\ge3$ | PRM (build once) |
| one query, $d\ge3$, need a path fast | RRT-Connect (two trees) |
| need near-optimal in $d\ge3$ | Informed RRT\*, BIT\* |
| differential constraints | kinodynamic RRT, lattices (chapter 7) |

## Exercises
1. Compute $\gamma^*$ for the demo's world ($d=2$, free area at most 100). The code uses $1.1\times$ a value of the
   same form. Is it above $\gamma^*$?
2. Why does RRT's Voronoi bias help exploration and hurt optimality?
3. Implement RRT-Connect in the demo and compare the number of samples to the first solution.

## Mirror
| | |
|---|---|
| project code | none of ours; ir-sim's `lib/path_planners/rrt*.py`, `probabilistic_road_map.py` are the baseline |
| experiment | [`code/ch06_sampling.py`](code/ch06_sampling.py); [single_robot.md](../reports/single_robot.md) (RRT\* 90/90 safe, 0.1–0.5 s, 18–31 % long; PRM 7–31 s) |
| what it taught us | in 2-D the grid wins on every axis; RRT's square sampling on non-square maps (audit note 3 in [single_robot.md](../reports/single_robot.md)) |
