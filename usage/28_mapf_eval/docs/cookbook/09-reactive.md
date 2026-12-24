# 9. Reactive planning and safety

*Level: intermediate +. Needs: chapters 2–3, vectors; a little linear programming. Code: [`code/ch09_reactive.py`](code/ch09_reactive.py).*

## Why react

A global plan assumes the map is right and nothing moves. People and other robots do. Reactive methods choose the
next command from what the robot sees *now*, many times per second, without a full plan.

## Potential fields

Khatib (1986): attract to the goal, repel from obstacles,

$$F(q)=-\nabla U_{\text{att}}-\nabla U_{\text{rep}},\qquad
U_{\text{rep}}=\tfrac12\eta\Big(\frac1{d(q)}-\frac1{d_0}\Big)^2\ \text{for}\ d(q)<d_0 .$$

Cheap and smooth, and it has **local minima** where the forces cancel. In the demo a robot drives into a U-shaped
wall: it stops 4.71 m short of the goal with zero net force, and never leaves. **Navigation functions**
(Rimon and Koditschek 1992) are potentials with a single minimum, but only for special worlds (spheres, stars).
In practice, potentials are local layers on top of a global plan.

## Dynamic Window Approach

DWA (Fox, Burgard and Thrun 1997): sample velocity pairs $(v,\omega)$ reachable within one control period given the
acceleration limits, simulate each a short time ahead, discard those that collide, and score the rest by heading to
the goal, clearance and speed. It respects the robot's dynamics directly. Its scores are a tuning burden, and it
shares the local-minimum problem.

## Velocity obstacles and ORCA

For agents $A$ and $B$ with radii $r_A,r_B$, the **velocity obstacle** over horizon $\tau$ is the set of relative
velocities that cause a collision within $\tau$:

$$VO^\tau_{A|B}=\{v:\ \exists t\in[0,\tau],\ \lVert p_B-p_A-tv\rVert<r_A+r_B\}.$$

It is a truncated cone. **ORCA** (van den Berg, Guy, Lin and Manocha 2011): let $u$ be the smallest change of the
relative velocity that leaves $VO$. Each agent takes **half** of it. The allowed velocities of $A$ form a half-plane

$$ORCA^\tau_{A|B}=\{v:\ (v-(v_A+\tfrac12u))\cdot n\ge0\},$$

with $n$ the outward normal at the nearest point of $VO$'s boundary. With several neighbours, intersect the half-planes
and pick the velocity closest to the preferred one, a 2-D linear program solved in expected linear time. If the
program is infeasible, take the velocity that violates the constraints least. If all agents follow ORCA,
collision-free motion is guaranteed for holonomic disc agents with no velocity limits that make the program infeasible.

The demo implements the two-agent case: radius 0.5 m each, a head-on swap. Minimum distance 1.000 m (the sum of
radii); both arrive after 12.3 s. Its first version used the correction vector $u$ as the normal on the cone's legs.
That points the wrong way when the relative velocity is already outside the cone. Min distance was then
0.839 m, a collision. The reference code (RVO2) always uses the leg's left normal.

**Where ORCA fails, measured.** ir-sim's multi-robot method is ORCA with preferred velocities towards the goal. It
knows other robots but not static obstacles unless they are given as obstacle lines. In our warehouse runs, A\* paths
plus ORCA avoided every robot-robot contact, and pushed robots into shelves in 2 of 3 runs (4 and 3 contacts;
case 9 in chapter 21).
ORCA also deadlocks in narrow corridors, where two robots facing each other cannot pass. It resolves conflicts, it
does not plan.

## Control barrier functions

A **control barrier function** $h(x)$ with safe set $\{h\ge0\}$ (for example $h=\lVert p-p_o\rVert^2-r^2$). For a
control-affine system $\dot x=f(x)+g(x)u$, keep the system safe by requiring

$$\dot h(x,u)=\nabla h\,(f+gu)\ \ge\ -\alpha(h(x)),$$

with $\alpha$ an extended class-$\mathcal K$ function (Ames et al. 2017). Each control step solves a quadratic program:
the closest $u$ to the nominal command that satisfies all barrier constraints. It is a **safety filter**. It keeps
any planner's command safe, and like ORCA it can stall when constraints conflict. ir-sim has a CBF example
(`usage/21cbf_world`).

## Exercises
1. Derive the ORCA half-plane for two agents moving straight towards each other, with $\tau\to\infty$.
2. Show that if both agents take half of $u$, their new relative velocity is exactly on the boundary of $VO$.
3. Add a static obstacle to the demo as a third agent with zero velocity that takes no responsibility. What fraction
   of $u$ must the moving agent take?

## Mirror
| | |
|---|---|
| project code | ir-sim's ORCA (`group_behavior_methods.py`, pyrvo); `astar+orca` in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) |
| experiment | [`code/ch09_reactive.py`](code/ch09_reactive.py); [README.md](https://github.com/waxz/path-planner-dev/blob/main/README.md) stage 2 (A\* + ORCA: 0 robot contacts; 4, 3 and 0 shelf contacts) |
| what it taught us | reactive layers need the static map too; give ORCA the shelves as obstacle lines, or use a CBF filter with the distance field |
