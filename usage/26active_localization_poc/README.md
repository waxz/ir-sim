# PoC A: active collaborative localization (ground robots)

A runnable proof of concept for "observability-driven mobile anchors" in an IR-SIM
warehouse. It is a **planning and fusion** test on a 2-D kinematic simulator; it does
not simulate LiDAR-inertial odometry, so it says nothing about Swarm-LIO's point-cloud
front end.

```bash
python poc_a.py                          # 5 seeds x 4 policies, 90 s each (~1 min)
python poc_a.py --seeds 10 --duration 90
python poc_a.py --policy active --seeds 1 --render   # watch one run (needs a display)
```

Outputs `results/results.json` (summary and per-run metrics) and
`results/error_vs_time.png`.

## Setup

- 40 x 20 m warehouse, 12 racks (static IR-SIM obstacles), omni robots, 10 Hz.
- 3 **task** robots patrol random aisle points in the feature-sparse zone (x > 12).
- 3 **support** robots start in the dock zone (x < 10), where every robot gets a
  1 Hz absolute fix (sigma 0.05 m, stands in for map matching in a feature-rich area).
- Odometry is velocity with an unknown per-robot bias, 2 % scale error and noise.
- Mutual observation: 2 Hz relative position, range 8 m, sigma = 0.10 + 0.02 d,
  blocked by racks (Shapely, from the simulator's own geometry) and by other robots.
  Identity is assumed known (no data-association problem).
- Estimator: one joint EKF over all robots with position and odometry-bias states
  (`estimator.py`). It keeps cross-correlations, so repeated observations do not
  double count. This is a centralised upper bound, not a decentralised filter.

## Policies

| name | mutual obs | support robots |
|---|---|---|
| `none` | off | stay in the dock |
| `independent` | on | stay in the dock |
| `random` | on | wander to random free points |
| `active` | on | greedy dispatch: pick the cell with line of sight to the most uncertain task robot that maximises predicted trace reduction minus a travel-time cost; return to the dock to relocalise when their own trace exceeds a threshold |

## Metrics

Task-robot RMSE and mean covariance trace, fraction of time a task robot had a
teammate fix in the last 2 s, NEES (a consistent filter averages about 2 for 2 DOF),
support travel distance, fraction of time supports act as anchors, and collision
steps (IR-SIM `collision_flag`, collisions are counted, not blocking).

## Limits to keep in mind

- Navigation uses true positions; localization error does not feed back into motion.
- `LAMBDA_T` and `HELP_THRESH` were tuned on seeds 100-103; reported runs use seeds 0-9.
- Results depend on the layout and the 3 + 3 robot split. Check other team sizes
  and layouts before drawing conclusions.
- One simple greedy planner; no formation or MPC optimisation, no communication model.

## Results (seeds 0-9, 90 s, mean ± std over seeds)

| policy | task RMSE (m) | mean trace (m²) | obs. coverage | NEES | anchor frac | collision steps |
|---|---|---|---|---|---|---|
| none | 1.18 ± 0.34 | 1.90 ± 0.34 | 0.00 | 1.6 | 0.00 | 36 |
| independent | 0.65 ± 0.45 | 0.51 ± 0.31 | 0.50 | 2.1 | 0.00 | 22 |
| random | 0.24 ± 0.06 | 0.08 ± 0.02 | 0.77 | 1.8 | 0.00 | 44 |
| active | 0.29 ± 0.06 | 0.10 ± 0.03 | 0.70 | 2.0 | 0.58 | 49 |

What this shows, and what it does not:

- Mutual observation helps a lot: `none` -> `independent`/`active` cuts task RMSE
  by 45-80 %. The filter is roughly consistent (NEES close to 2).
- `active` beats `independent` (better in 7/10 paired seeds) but **does not beat
  `random`** on held-out seeds (better in 1/10, mean RMSE +0.05 m). The small gain seen
  on the tuning seeds did not hold. With 3 supports for 3 task robots in a 40 x 20 m
  warehouse, supports wandering randomly already give 77 % observation coverage.
- So this PoC does **not** support the claim that observability-driven dispatch beats
  naive roaming in this setup. The `active` policy uses 28 % less support travel, which
  is the one advantage visible here.
- Collision steps are non-zero for every policy, including `none`: the simple
  repulsion-based follower is not collision-safe in narrow aisles. Treat the collision
  column as a known defect of the controller, not a policy effect.

Next experiments worth running: fewer supports than task robots (1 support for 3 tasks),
more task robots, larger layouts, a proper collision-free controller, and a planner that
looks ahead along the target's route.
