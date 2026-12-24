# 2. Robot models and configuration space

*Level: beginner +. Needs: chapter 1, vectors, sine and cosine. Code: [`code/ch02_models.py`](code/ch02_models.py).*

## Configuration

A **configuration** $q$ is everything needed to say where every point of the robot is. For a disc in the plane it
is the centre $(x,y)$. For a body that can turn it is $(x,y,\theta)$, an element of $SE(2)$. For an arm it is the
joint angles. The set of all configurations is the **configuration space** $\mathcal C$. Its dimension is the number
of *degrees of freedom*.

Let $\mathcal A(q)$ be the set of points the robot occupies at $q$, and $\mathcal O$ the obstacles. Then

$$\mathcal C_{\text{obs}}=\{q:\ \mathcal A(q)\cap\mathcal O\neq\emptyset\},\qquad \mathcal C_{\text{free}}=\mathcal C\setminus\mathcal C_{\text{obs}}.$$

Planning is finding a continuous curve in $\mathcal C_{\text{free}}$. That is the whole idea of Lozano-Pérez (1983):
turn a moving body into a moving **point** in a larger space.

## The disc robot and the Minkowski sum

For a disc of radius $r$ that does not rotate, $\mathcal C_{\text{obs}}$ is the obstacles **grown by $r$**, their
Minkowski sum with the disc:

$$\mathcal C_{\text{obs}}=\mathcal O\oplus D_r=\{o+u:\ o\in\mathcal O,\ \|u\|\le r\}.$$

On a grid this is **inflation**: block every cell closer than $r$ to an obstacle, then plan for a point
(chapter 3). For a polygonal robot that rotates, $\mathcal C_{\text{obs}}$ is a different 2-D slice for every
heading. Planners then either work in 3-D, check the footprint explicitly, or use a disc that covers the
robot, which is conservative.

## How robots move

A model is $\dot q=f(q,u)$ with controls $u$.

| robot | state | controls | model | sideways motion |
|---|---|---|---|---|
| omnidirectional | $(x,y,\theta)$ | $v_x,v_y,\omega$ | $\dot x=v_x,\ \dot y=v_y,\ \dot\theta=\omega$ | yes |
| differential drive (unicycle) | $(x,y,\theta)$ | $v,\omega$ | $\dot x=v\cos\theta,\ \dot y=v\sin\theta,\ \dot\theta=\omega$ | no |
| car (bicycle) | $(x,y,\theta)$ | $v,\delta$ | as the unicycle with $\omega=\frac{v}{L}\tan\delta$, $\lvert\delta\rvert\le\delta_{\max}$ | no, and $\lvert\omega\rvert\le\lvert v\rvert/\rho_{\min}$ |
| double integrator | $(p,\dot p)$ | $a$ | $\ddot p=a,\ \lVert a\rVert\le a_{\max}$ | yes, but not instantly |

A differential-drive wheel pair gives $v=\tfrac{r_w}{2}(\omega_R+\omega_L)$ and
$\omega=\tfrac{r_w}{b}(\omega_R-\omega_L)$, with wheel radius $r_w$ and track width $b$.

**Holonomic and nonholonomic.** The unicycle cannot move sideways: $\dot x\sin\theta-\dot y\cos\theta=0$. This is a
constraint on *velocities* that cannot be integrated into a constraint on positions. Such a constraint is
**nonholonomic**. It does not shrink the set of reachable places: a car can parallel-park anywhere. It changes how
you get there (chapter 7). ir-sim models all four kinds (`omni`, `diff`, `acker`).

## Integrating the model

The unicycle with constant $v,\omega$ over a step $\Delta t$ moves on an arc. The exact step is

$$x'=x+\tfrac{v}{\omega}\big(\sin(\theta+\omega\Delta t)-\sin\theta\big),\quad
y'=y-\tfrac{v}{\omega}\big(\cos(\theta+\omega\Delta t)-\cos\theta\big),\quad \theta'=\theta+\omega\Delta t,$$

and the straight-line formula when $\omega=0$. Euler's step $x'=x+v\Delta t\cos\theta$ cuts the arc with a chord.
From the demo, a quarter of a circle of radius 1 m:

| step | Euler position error | exact arc |
|---|---|---|
| 0.098 s | 0.0694 m | 4e-16 m |
| 0.010 s | 0.0069 m | 6e-15 m |

The Euler error is first order: ten times smaller steps, ten times smaller error. **A full lap hides it.** Euler
steps on a circle form a regular polygon that closes exactly, so the end-of-lap error is zero for both. Our first
version of this demo measured that, and "showed" that Euler was perfect.

## Shortest paths for a car: a first look

A car that can only drive forward, with minimum turning radius $\rho$, has shortest paths made of at most three
pieces. Each piece is a left arc (L), a right arc (R) or a straight line (S), giving one of six words: LSL, RSR, LSR,
RSL, RLR, LRL (Dubins 1957). Chapter 7 derives them. The demo computes all six for 300 random pairs of poses, takes
the shortest, integrates it with the exact arc step, and lands on the goal pose within $5\times10^{-12}$.

## Exercises
1. Show that the unicycle constraint $\dot x\sin\theta-\dot y\cos\theta=0$ holds for the model above.
2. A square robot of side 0.6 m is planned as a disc. Which radius makes that safe? How much corridor width does the
   approximation waste?
3. Change the demo to a 1 ms step. Predict the Euler error first.

## Mirror
| | |
|---|---|
| project code | ir-sim's kinematics (`irsim/lib/algorithm/kinematics.py`); the disc model behind the inflation in [`cpp/include/irplan/grid.hpp`](https://github.com/waxz/path-planner-dev/blob/main/cpp/include/irplan/grid.hpp) |
| experiment | [`code/ch02_models.py`](code/ch02_models.py); the robots of [single_robot.md](../reports/single_robot.md) are discs of radius 0.2–0.5 m |
| what it taught us | the full-lap trap above, caught by the demo's own check |
