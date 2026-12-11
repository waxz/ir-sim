# PoC A: active collaborative localization (ground robots)

A runnable proof of concept for "observability-driven mobile anchors" in an IR-SIM
warehouse. It is a **planning and fusion** test on a 2-D kinematic simulator; it does
not simulate LiDAR-inertial odometry, so it says nothing about Swarm-LIO's point-cloud
front end.

```bash
python poc_a.py                          # 5 seeds x 4 policies, 90 s each (~1 min; add --n-task N --n-support M to change the team)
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

## Results (seeds 0-9, 90 s)

Task-robot position RMSE in metres, mean ± std over 10 seeds. "T+S" is task + support
robots. The controller now skips repulsion that would leave free space, so rack
contacts are rare (see the last paragraph).

| team | none | independent | random | active |
|---|---|---|---|---|
| 3+3 | 1.13 ± 0.38 | 0.44 ± 0.24 | 0.27 ± 0.06 | 0.27 ± 0.04 |
| 3+1 | 1.09 ± 0.34 | 0.59 ± 0.27 | 0.37 ± 0.11 | 0.37 ± 0.07 |
| 5+2 | 1.12 ± 0.12 | 0.29 ± 0.12 | 0.28 ± 0.07 | 0.24 ± 0.03 |
| 5+1 | 1.03 ± 0.32 | 0.41 ± 0.15 | 0.36 ± 0.11 | 0.33 ± 0.15 |

Paired difference in RMSE (active minus other, per seed; negative favours active),
mean ± standard error:

| team | vs independent | vs random |
|---|---|---|
| 3+3 | -0.16 ± 0.08 (better 7/10) | +0.00 ± 0.01 (6/10) |
| 3+1 | -0.21 ± 0.09 (7/10) | +0.01 ± 0.05 (5/10) |
| 5+2 | -0.06 ± 0.04 (5/10) | -0.04 ± 0.03 (7/10) |
| 5+1 | -0.08 ± 0.09 (7/10) | -0.03 ± 0.04 (6/10) |

What this shows, and what it does not:

- Mutual observation helps a lot: against `none`, every other policy cuts RMSE
  by roughly 50-75 %. The filter is roughly consistent (NEES about 1.4-2.1, expected 2).
- Staying in the dock (`independent`) is clearly worse than any mobile support
  for small task teams (3+3, 3+1), where the difference is about two standard errors.
- **`active` is statistically indistinguishable from `random` roaming.** With 3 task
  robots the paired difference is about zero, even with a single support robot. With 5
  task robots `active` is slightly better (-0.03 to -0.04 m), but that is under two
  standard errors, so I would not call it a result. The earlier single-config finding
  stands: this PoC does not show that observability-driven dispatch beats naive roaming.
- `active` uses about 30 % less support travel (56-66 m against 82-87 m for the others)
  and keeps a support robot on anchor duty about 60 % of the time. That is its clearest
  advantage here.
- Likely reasons, not tested: random roaming in a small, open-aisle layout already
  gives 57-79 % observation coverage; task robots also observe each other; the planner is
  one-step greedy and ignores where the target is heading.
- Collisions (counted by this script, not IR-SIM): rack contacts are 0 in most runs
  and at most 9 steps per 90 s run (3+3 and 5+2 `active`); robot-robot touching is
  still 7-38 steps per run for every policy including `none`, so the follower is not
  fully collision-free. This does not differ systematically between policies.

## Follow-up: lookahead and "follow" policies

Two policies were added after the results above (`--policy follow|active_la`):

- `follow`: no information gain; go to the nearest cell with line of sight 1.5-4 m from
  the most uncertain task robot.
- `active_la`: the greedy planner, but each candidate viewpoint is scored against where
  the target will be when the support robot *arrives*, using the target's planned path
  (task robots are assumed to broadcast their paths, which `random` and `active` do not use).
  The literature points the same way: a two-step lookahead removed most of the failures of
  a greedy planner in Zhang et al. (arXiv 2212.14554).

Paired RMSE difference versus `random` (negative favours the policy), mean ± standard
error, with the number of seeds where it was better. `new seeds` are 10-29 and were run
*after* the idea was formed on seeds 0-9; `all` pools seeds 0-29.

| team | `active_la` new seeds (n=20) | `active_la` all (n=30) | `active` all (n=30) |
|---|---|---|---|
| 3+3 | -0.014 ± 0.025 (12/20) | -0.020 ± 0.018 (19/30) | +0.007 ± 0.018 |
| 3+1 | -0.006 ± 0.033 (8/20) | -0.019 ± 0.027 (14/30) | -0.036 ± 0.026 |
| 5+2 | -0.039 ± 0.022 (12/20) | -0.048 ± 0.017 (20/30) | -0.030 ± 0.017 |
| 5+1 | -0.087 ± 0.035 (12/20) | -0.091 ± 0.025 (20/30) | -0.047 ± 0.027 |

- With 5 task robots, lookahead beats random roaming: about -0.05 m (5+2) and -0.09 m
  (5+1) over 30 seeds, 2.9 and 3.6 standard errors. On the fresh seeds alone the effect is
  1.7 and 2.5 standard errors, so it is suggestive, not settled. Eight comparisons were
  looked at, so one near 2.5 is not strong evidence on its own.
- With 3 task robots there is no detectable difference from random roaming.
- Greedy `active` is still not distinguishable from random (all four teams under 2 SE).
- `follow` was only run on seeds 0-9: better than random in 5+1 (-0.078 ± 0.029), not
  elsewhere. It does not use path broadcast, so the gain there is not just information.
- Lookahead support robots travel about 30 % less than random roamers (55-62 m against
  82-87 m per run), but robot-robot contact steps are slightly higher than for random
  roaming in every team (for example 48 against 34 in 5+2), and 5+2 had rack contact steps
  (6.9 on average) where random had none.

Caveats: the planner constants were tuned on seeds 100-103 for the greedy planner only;
`active_la` shares them untuned. Lookahead uses information (task paths) that random roaming
does not, so the comparison is "informed dispatch versus uninformed roaming".

Next experiments worth running: an oracle or exhaustive-placement reference to show how
much headroom remains, more cluttered layouts with blocked cross aisles, larger task teams,
a collision-free multi-robot controller, and a decentralised estimator in place of the joint
filter.

## Headroom reference: `oracle` policy

`oracle` uses the lookahead dispatcher but also gives support robots an absolute
fix everywhere, so supports never drift. It is **not realisable**; it only bounds
how much is left to gain from better dispatch and better anchors. 30 seeds
(0–29), task-robot RMSE (m), paired differences as mean ± standard error
(wins/n for the first policy):

| team (task+support) | random | active_la | oracle | oracle − random | oracle − active_la | oracle travel (m) | anchor frac. |
|---|---|---|---|---|---|---|---|
| 3+3 | 0.280 | 0.260 | 0.227 | −0.053 ± 0.020 (21/30) | −0.033 ± 0.011 | 54 | 0.30 |
| 3+1 | 0.383 | 0.364 | 0.251 | −0.132 ± 0.018 (28/30) | −0.113 ± 0.020 | 71 | 0.55 |
| 5+2 | 0.280 | 0.232 | 0.210 | −0.071 ± 0.019 (22/30) | −0.022 ± 0.007 | 63 | 0.38 |
| 5+1 | 0.357 | 0.267 | 0.216 | −0.142 ± 0.025 (27/30) | −0.051 ± 0.011 | 68 | 0.51 |

Most of the remaining gap comes from support-robot drift, and it is largest with
a single support. Caveats: lookahead was designed after seeing seeds 0–9
(confirmed on 10–29); several comparisons were run, so no multiplicity
correction; navigation uses true positions; this is a 2-D EKF sim, not LIO.
