# 8. Optimal paths and trajectories

*Level: advanced. Needs: chapters 3–7, calculus of variations helps. Code: [`code/ch08_smoothing.py`](code/ch08_smoothing.py).*

## Path, trajectory, and which one is optimal

A **path** $\tau:[0,1]\to\mathcal C$ is geometry. A **trajectory** $q(t)$ adds a time law $s(t)$, so that
$q(t)=\tau(s(t))$. "Shortest" is a property of paths and "fastest" of trajectories. They differ: a short path with
sharp corners forces the robot to stop at every corner.

## Optimal in what sense

| cost | name | gives |
|---|---|---|
| $\int\lVert\dot q\rVert\,dt$ | length | taut paths touching obstacles |
| $T$ | minimum time | bang-bang controls |
| $\int\lVert\dddot q\rVert^2dt$ | minimum jerk | smooth, human-like (Flash and Hogan 1985) |
| $\int\lVert q^{(4)}\rVert^2dt$ | minimum snap | quadrotor trajectories (Mellinger and Kumar 2011) |
| $\int c(q)\,dt$ with $c$ rising near obstacles | clearance cost | paths away from obstacles |

The **shortest path** among polygonal obstacles in the plane runs along the **visibility graph**: straight segments
between obstacle vertices (Lozano-Pérez and Wesley 1979). With a clearance requirement, it runs along arcs around the
inflated obstacles. Any-angle grid methods and shortcuts approximate it.

## Time-optimal parametrisation of a given path

Fix the path $\tau(s)$. Find the fastest $s(t)$ under limits on speed, acceleration and lateral acceleration
$v^2\kappa\le a_{\text{lat}}$. That is a 1-D problem in the phase plane $(s,\dot s)$, solved exactly by
**time-optimal path parametrisation** (TOPP: Bobrow, Dubowsky and Gibson 1985; Pham's TOPP-RA 2018). Its discrete
form is three passes:

1. a speed ceiling at every point: $v_i\le\min\{v_{\max},\sqrt{a_{\text{lat}}/\kappa_i}\}$;
2. a forward pass: $v_i\le\sqrt{v_{i-1}^2+2a_{\max}\Delta s}$;
3. a backward pass: $v_i\le\sqrt{v_{i+1}^2+2a_{\max}\Delta s}$.

A sharp corner has $\kappa\to\infty$, so the robot stops there. The demo uses this to time three versions of one
path: 1 m/s, 0.5 m/s² along the path, 0.5 m/s² lateral, robot radius 0.3 m, 0.05 m grid.

| path | length | turning | min clearance | vertices | drive time |
|---|---|---|---|---|---|
| A\* on the inflated grid | 17.70 m | 23.6 rad | 0.356 m | 321 | 38.7 s |
| + line-of-sight shortcut | 17.25 m | 3.8 rad | 0.356 m | 11 | 29.1 s |
| + gradient smoothing | 17.02 m | 5.8 rad | 0.405 m | 180 | 30.4 s |

The shortcut removes the grid's zig-zag: 25 % less time for 3 % less length. **The smoothing did not make the path
faster**, although it is shorter and keeps more clearance. Its gradient on a raster distance field leaves small
kinks, and each kink caps the speed. We expected "smooth = fast", wrote a check for it, and the check failed; four
settings of the smoother all lost to the shortcut, and one broke the radius ([chapter 21](21-case-studies.md)).
**Measure the objective you care about.** A smoother that optimises curvature and clearance does not optimise time.

## Optimising the trajectory directly

Write the trajectory as $N$ waypoints $x_{1..N}$ (or spline coefficients) and solve

$$\min_x\ \underbrace{\tfrac12\sum_i\lVert x_{i+1}-2x_i+x_{i-1}\rVert^2}_{\text{smoothness}}+\lambda\sum_i c(x_i)
\quad\text{s.t. dynamics, limits, fixed ends.}$$

| method | treatment of obstacles | notes |
|---|---|---|
| CHOMP (Ratliff et al. 2009) | gradient of a cost from the distance field, covariant (preconditioned by the smoothness metric) | our demo is a plain-gradient version |
| STOMP (Kalakrishnan et al. 2011) | sampling, no gradients | noisy costs |
| TrajOpt (Schulman et al. 2014) | sequential convex programming, signed distance linearised, trust region | constraints, not penalties |
| MPC / MPCC | optimise a short horizon repeatedly | the bridge to control (chapter 10) |
| Graphs of convex sets (Marcucci et al. 2023) | decompose free space into convex sets; a mixed-integer program, tight convex relaxation | global within the decomposition |

All are local except the last: they converge to a nearby local minimum, so they need a good initial path from search
or sampling. **The global-plus-local split of chapter 1 is a mathematical necessity, not a habit.**

## Optimality conditions, briefly

For $\min f(x)$ s.t. $g(x)\le0$, $h(x)=0$, a regular local minimum satisfies the KKT conditions:

$$\nabla f+\sum\mu_i\nabla g_i+\sum\lambda_j\nabla h_j=0,\quad \mu\ge0,\quad \mu_i g_i=0 .$$

Collision avoidance makes $g$ non-convex (the outside of an obstacle is not a convex set). This is why trajectory
optimisers depend on their start, and why convex decompositions (free-space corridors, GCS) are the current way to
global guarantees.

## Exercises
1. Show that, for a fixed path, minimum time with only $|\dot s|\le v$ and $|\ddot s|\le a$ gives a trapezoidal speed
   profile.
2. Replace the demo's smoother by fillets: arcs of radius $R$ at each shortcut corner, checked against the clearance.
   Does it beat 29.1 s?
3. Why does CHOMP precondition the gradient by the smoothness metric? What happens to waypoint spacing without it?

## Mirror
| | |
|---|---|
| project code | the line-of-sight shortcut in [`astar.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/astar.hpp); no time parametrisation yet |
| experiment | [`code/ch08_smoothing.py`](code/ch08_smoothing.py) |
| what it taught us | the smoother lost to the shortcut on drive time; the claim "smooth is fast" is now a measured statement, not an assumption |
| open | fillets or clothoids on the shortcut; time parametrisation in the C++ core |
