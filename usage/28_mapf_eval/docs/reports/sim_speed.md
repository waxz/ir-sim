# Is ir-sim too slow? (2026-12-24)

`python sim_speed.py` (table) on w1 (i7-8700K), display off, omni circle robots, `collision_mode: unobstructed`,
step 0.1 s, mean of 150 steps after 10 warm-up steps. Single thread. A lacam3 run was using about 5 of 12 hardware
threads at the same time, so the times may be slightly high.

| case | ms per step | steps/s | × real time | robot-steps/s |
|---|---|---|---|---|
| empty, 1 robot | 0.21 | 4814 | 481 | 4814 |
| empty, 10 robots | 1.43 | 699 | 70 | 6991 |
| empty, 50 robots | 6.56 | 152 | 15 | 7616 |
| empty, 100 robots | 12.9 | 78 | 8 | 7754 |
| empty, 200 robots | 20.3 | 49 | 5 | 9872 |
| empty, 400 robots | 54.5 | 18 | 1.8 | 7344 |
| empty, 1000 robots | 102.7 | 10 | 1.0 | 9736 |
| 20 boxes, 1 robot | 0.40 | 2482 | 248 | 2482 |
| 20 boxes, 10 robots | 1.37 | 729 | 73 | 7293 |
| 20 boxes, 50 robots | 5.42 | 185 | 18 | 9227 |
| 200 boxes, 1 robot | 2.48 | 403 | 40 | 403 |
| 200 boxes, 10 robots | 3.62 | 276 | 28 | 2765 |
| Perlin grid 30 × 30 m at 0.1 m, 1 robot | 0.63 | 1583 | 158 | 1583 |
| Perlin grid, 10 robots | 4.36 | 230 | 23 | 2296 |
| lidar (360 beams), 20 boxes, 1 robot | 3.10 | 322 | 32 | 322 |
| lidar (360 beams), 20 boxes, 10 robots | 41.3 | 24 | 2.4 | 242 |
| lidar (360 beams), Perlin grid, 1 robot | 30.1 | 33 | 3.3 | 33 |

## Where the time goes (cProfile)

- **Per object, in Python:** each robot costs about 0.1 ms per step (behaviour velocity, kinematics, rotating and
  translating its shapely geometry, status checks). Cost grows linearly, at 7–10 k robot-steps/s whatever the count.
  Collision checking does not blow up (it uses an STRtree).
- **Static obstacles are stepped and checked every step.** With 200 boxes and 1 robot, `check_arrive` and
  `np.linalg.norm` on each box cost about 12 µs per box, so 2.5 ms per step for obstacles that never move.
- **Grid maps:** `shapely.intersects` against the grid's collision geometry, about 0.3 ms per robot.
- **Lidar dominates when on:** `ray_casting_2d._nonparallel_hit_distances` tests 360 rays against every map segment.
  On a grid map that is about 30 ms per scan, 50–150× the cost of the robot itself.

## Verdict, per use

| use | needs | ir-sim | verdict |
|---|---|---|---|
| executing plans, tens of robots, no lidar (this case study) | faster than real time | 15–70× real time | **fine** |
| MAPF execution at benchmark scale (400–1000 robots) | ≥ 10× real time for batches | 1–2× real time | **too slow for batch evaluation**; acceptable for single demos |
| lidar on grid maps (SLAM, local planners) | ≥ real time | 3× real time per robot, 2.4× for 10 robots on boxes | **marginal**; too slow for many robots with lidar |
| reinforcement learning | 10⁴–10⁶ steps/s | 5 k steps/s single robot; 33 with lidar on a grid | **too slow** without parallel environments; GPU simulators are 100–1000× faster |
| planners called from Python | ms per query | ir-sim's A\*/JPS 3–30 s; ours (C++) 1–50 ms | the slowness was in the planners, not the simulator |

**Earlier slow measurements were the planners, not the simulator:** one robot running its planned path in the
single-robot benchmark took about 0.2 s of simulation for 300 steps.

## If speed is needed (options, cheapest first; none done)

1. Skip static obstacles in the per-step update and status checks: removes about 12 µs per obstacle per step.
2. Lidar: cast rays against an occupancy grid (DDA, vectorised over rays, or a precomputed distance field) instead of
   against every map segment.
3. Batch the robot update: one numpy array for all robot states and a vectorised kinematics step, instead of a
   Python loop over objects. This targets the per-robot 0.1 ms (expected 10–50×; not measured).
4. For RL scale: a vectorised or GPU environment, with ir-sim kept for visual checks and reference runs.
