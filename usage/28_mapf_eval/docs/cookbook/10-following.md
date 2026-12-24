# 10. Following a path

*Level: intermediate. Needs: chapters 2, 8. Project: `execute` in [`single_bench.py`](https://github.com/waxz/path-planner-dev/blob/main/single_bench.py), `run` in
[`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py).*

## The gap between plan and motion

A planner's guarantee ends at the path. The robot is somewhere near it, with a velocity, delays and wheel slip. Every
centimetre of tracking error comes out of the clearance the planner left.

## Pure pursuit

Pick a point on the path a **lookahead** distance $L$ ahead of the robot's projection. Steer on the arc through it:
for a car or unicycle, the curvature is

$$\kappa=\frac{2\sin\alpha}{L},$$

with $\alpha$ the angle between the heading and the line to the lookahead point (Coulter 1992). Small $L$ gives
precise tracking and oscillation; large $L$ is smooth and **cuts corners** by about $L\sin(\phi/2)$ at a corner of
angle $\phi$.

For an omnidirectional robot, the same idea is a velocity towards the lookahead point. That is what our benchmarks
use.

## Two followers, measured

The single-robot benchmark first used a waypoint follower: head to the next waypoint, and switch to the one after
when within 0.3 m. On a path that kept 0.33 m of clearance it still touched obstacles. Switching 0.3 m early cuts
every corner by up to that much. The contacts then measure the follower, not the planner (case 10 in chapter 21).
The replacement projects the robot onto the path, searching forward from the current progress only, and aims 0.15 m
ahead along it. Then:

| | RRT\* path, warehouse query 0 |
|---|---|
| waypoint follower (switch at 0.3 m) | 1 contact |
| projection + 0.15 m lookahead | 0 contacts |

A second, quieter bug in the same follower: it scaled the speed by the distance to the lookahead point. With a
0.15 m lookahead the robot crawled at 0.6 m/s instead of 1 m/s, 27 s became 43 s, and nothing failed.
**Check that the robot moves as fast as you think.**

## Time-indexed tracking

A multi-robot plan is a schedule: robot $i$ should be at $\pi_i(t)$ at time $t$. Track the reference
$p_{\text{ref}}(t)$, interpolated between cells, with feed-forward plus feedback,

$$v=\dot p_{\text{ref}}(t)+K\,(p_{\text{ref}}(t)-p),\qquad \lVert v\rVert\le v_{\max}.$$

This is what [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) does with $K=2$, 1 s per grid step. It works while every robot keeps up.
A delayed robot breaks the schedule's assumptions (chapter 17).

## Feedback controllers with guarantees

| controller | for | property |
|---|---|---|
| pure pursuit | cars, unicycles | simple; corner cutting grows with $L$ |
| Stanley (Thrun et al. 2006) | cars, front-axle error | converges exponentially for small errors |
| Kanayama et al. (1990) | unicycle tracking a reference trajectory | Lyapunov-stable tracking |
| MPC, MPCC | any model with limits | handles constraints; needs a solver at the control rate |

## The margin budget

Plan with radius $r$ plus a margin $m$. The margin must cover the sum of:
- the grid bound $0.71\Delta$ (chapter 3);
- the follower's corner cutting and overshoot;
- localisation error;
- the robot's size uncertainty (bumpers, payload).

In our cave map, $m=0.05$ m (just over $0.71\Delta=0.035$ m) gave 1 contact in 30 runs, and $m=0.15$ m gave none
in 24 ([reproduction.md](../reports/reproduction.md), section 3).

## Exercises
1. Show that pure pursuit's corner-cutting distance at a corner of angle $\phi$ is about $L\sin(\phi/2)$ for small $L$.
2. Our follower searches the projection forward only, at most 1 m ahead. What goes wrong with a global
   nearest-point projection on a path that passes near itself?
3. Estimate the margin your own robot needs from the list above.

## Mirror
| | |
|---|---|
| project code | `execute` in [`single_bench.py`](https://github.com/waxz/path-planner-dev/blob/main/single_bench.py) (projection, lookahead 0.15 m); `run` in [`mapf_eval.py`](https://github.com/waxz/path-planner-dev/blob/main/mapf_eval.py) (time-indexed, $K=2$) |
| experiment | [single_robot.md](../reports/single_robot.md), [reproduction.md](../reports/reproduction.md) section 3 |
| what it taught us | the follower's corner cutting, and its slow speed; the 0.15 m margin |
