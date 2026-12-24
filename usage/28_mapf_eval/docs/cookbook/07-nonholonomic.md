# 7. Cars and dynamics: nonholonomic and kinodynamic planning

*Level: advanced. Needs: chapters 2, 4, 6, ordinary differential equations. Code: [`code/ch02_models.py`](code/ch02_models.py)
(Dubins).*

## Can a car reach every pose?

The unicycle $\dot q=g_1(q)v+g_2(q)\omega$, with $g_1=(\cos\theta,\sin\theta,0)$ and $g_2=(0,0,1)$, can move along
$g_1$ and $g_2$ only. Their **Lie bracket**

$$[g_1,g_2]=\frac{\partial g_2}{\partial q}g_1-\frac{\partial g_1}{\partial q}g_2=(\sin\theta,\,-\cos\theta,\,0)$$

is the sideways direction. Alternating small forward-turn-backward-turn motions moves the robot along it: that is
parallel parking. The **Chow–Rashevskii theorem**: if the vector fields and their iterated brackets span the tangent
space everywhere, every configuration is reachable (small-time locally controllable for systems that can reverse).
Here $g_1,g_2,[g_1,g_2]$ span $\mathbb R^3$, so the unicycle reaches every pose, and the nonholonomic constraint costs
path length, not reachability.

**Consequence for planning.** A path that is collision-free for a point robot can be turned into a feasible path for
a reversing car, with the same topology and arbitrarily close to it (Laumond, Jacobs, Taïx and Murray 1994). A car that cannot reverse has no
such guarantee.

## Shortest paths with a minimum turning radius

**Dubins (1957):** forward only, curvature at most $1/\rho$. Every shortest path is one of six words, CSC or CCC
(C = arc of radius $\rho$, S = straight): LSL, RSR, LSR, RSL, RLR, LRL. With the start and goal transformed so that the
goal lies on the $x$-axis at distance $D\rho$, and headings $\alpha,\beta$, each word's three lengths $(t,p,q)$ have a
closed form, for example

$$\text{LSL:}\quad p=\sqrt{2+D^2-2\cos(\alpha-\beta)+2D(\sin\alpha-\sin\beta)},\qquad
t=\big(-\alpha+\operatorname{atan2}(\cos\beta-\cos\alpha,\ D+\sin\alpha-\sin\beta)\big)\bmod 2\pi .$$

Compute all feasible words and take the shortest. The demo integrates the result with the exact arc step of chapter
2 and reaches the goal pose within $5\times10^{-12}$ on 300 random queries. A sign error in one word (LRL) was
caught by exactly that check.

**Reeds and Shepp (1990):** forward and backward. 48 words in 9 families, with cusps. The shortest path is never
longer than Dubins'.

These lengths are also excellent **heuristics** for car planners: admissible, and much tighter than Euclidean
distance near the goal.

## Hybrid A\*

Grid A\* on $(x,y,\theta)$ cells, but each node stores a *continuous* pose (Dolgov et al. 2010, the planner of
Stanford's car in the DARPA Urban Challenge):
- expand with a few motion primitives (arcs left, straight, right; forward and backward);
- a node's cell is where its continuous pose falls; keep one pose per cell;
- heuristic: max(Reeds–Shepp length ignoring obstacles, 2-D grid distance ignoring kinematics);
- every so often try an **analytic expansion**, the Reeds–Shepp path to the goal, and accept it if it is free.

Not complete or optimal in the strict sense (it prunes continuous states by cell), but it is the workhorse of car
parking. Nav2's Smac Hybrid-A\* is a production version.

## State lattices

Precompute a set of feasible motion primitives that start and end exactly on lattice states
(Pivtoraiko and Kelly 2009). Then search with A\*. This gives resolution completeness and optimality *within the
lattice*, and handles any kinematic model the primitives were computed for.

## Kinodynamic planning

With dynamics, the state includes velocity: $x=(q,\dot q)$, $\dot x=f(x,u)$, $u\in U$. A straight line in state space
is usually not a trajectory. Methods:

| method | idea | limits |
|---|---|---|
| kinodynamic RRT (LaValle and Kuffner 2001) | extend by random controls held for a time | slow convergence; nearest-neighbour in state space is a poor distance |
| steering-function RRT\* (Webb and van den Berg 2013) | optimal two-point boundary solution for linear systems | needs a solvable boundary value problem |
| lattice with dynamic primitives | precomputed feasible trajectories | memory; fixed discretisation |
| optimisation (chapter 8) | trajectory as decision variables | local minima |

## Exercises
1. Compute $[g_1,[g_1,g_2]]$ for the unicycle. Is it needed for controllability?
2. Why is the Dubins length a better heuristic than the Euclidean distance for a car arriving at a parking pose?
3. Hybrid A\* keeps one continuous pose per cell. Construct a case where this loses the only feasible path.

## Mirror
| | |
|---|---|
| project code | none yet (ir-sim has `acker` kinematics; our planners assume a disc that can turn on the spot) |
| experiment | [`code/ch02_models.py`](code/ch02_models.py) (Dubins words, end-pose check) |
| what it taught us | integrate a closed-form path to test it; the LRL sign error passed every "it looks right" test |
| open | Hybrid A\* on the C++ grid core for the `acker` robots of ir-sim |
