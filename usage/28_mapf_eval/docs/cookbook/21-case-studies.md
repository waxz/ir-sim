# 21. Case studies: what went wrong here

*Level: all. Each case: the symptom, what we believed first, the test that settled it, the truth, and the lesson.
All happened in this project, in its first weeks.*

## 1. The planner that ignored the robot
- **Symptom.** ir-sim's A\* and JPS produced plausible paths; driven by a simulated robot they touched obstacles 19–68
  times per 10 runs.
- **Believed first.** The follower was sloppy.
- **Test.** Measure each *planned* path's clearance on a fine distance transform: 0.07 m, with a 0.2–0.5 m robot.
- **Truth.** The grid check used a one-cell square, not the robot's footprint. 5 of 60 paths kept the radius.
- **Lesson.** Score the plan before you score the execution. Chapter 5.

## 2. The half-cell offset
- **Symptom.** On MovingAI maps ir-sim's A\* failed 11 of 80 solvable queries ("Open set is empty") and some paths
  were 5.5 % too long.
- **Believed first.** The map was read with the wrong axis order.
- **Test.** A reference A\* written to the benchmark's rules matched all 80 published lengths, so the reading was
  right. Then we replaced ir-sim's cell check with a lookup of the node's own cell: all 5 retested failures solved,
  the long paths optimal.
- **Truth.** Nodes at cell corners, map cells from the corner: every check straddled four cells.
- **Lesson.** One cell convention for the whole program. Chapter 3.

## 3. Shorter than optimal
- **Symptom.** After fixing case 2, some paths were *shorter* than the published optimum.
- **Believed first.** A bug in our length computation.
- **Truth.** ir-sim allows diagonal moves past blocked corners; MovingAI does not. Different move model, different
  optimum, and an unsafe one for robots.
- **Lesson.** "Better than optimal" means "a different problem". Chapter 4.

## 4. Seconds for a small grid
- **Symptom.** ir-sim's A\* took 6–15 s per query on 30,000–60,000 cells.
- **Truth.** A shapely polygon was built for every node check. Our flat-array A\* takes milliseconds on the same grids.
- **Lesson.** Profile before optimising, and the hot path is usually not the search.

## 5. JPS that was not optimal
- **Symptom.** JPS paths up to 14.7 % longer than MovingAI optima.
- **Truth, partly.** JPS is optimal on uniform 8-grids when implemented right. The shipped one shares the cell check
  of case 2; whether that alone explains the extra length was **not isolated**: we replaced the planner instead.
- **Lesson.** A method's guarantee belongs to a correct implementation.

## 6. The Dubins path that ended elsewhere
- **Symptom.** The Dubins demo's own check failed: integrated paths ended up to 4.2 m from the goal.
- **Truth.** A sign error in the last segment of the LRL word. LRL is the rarest shortest word (about 3 % of random
  queries), so most tests never use it.
- **Lesson.** Integrate a closed-form path to test it. Chapter 7.

## 7. Smooth is not fast
- **Symptom.** The check "the smoothed path is the fastest to drive" failed: 30.4 s against 29.1 s for the plain
  shortcut.
- **Believed first.** The smoother was under-tuned.
- **Test.** Four settings; none beat the shortcut, and the most aggressive broke the radius.
- **Truth.** Gradient smoothing on a raster distance field leaves small kinks, and each kink caps the speed.
- **Lesson.** Measure the objective you care about. Chapter 8.

## 8. Our ORCA let two robots collide
- **Symptom.** In the two-agent demo the minimum distance was 0.839 m for a 1.0 m sum of radii.
- **Truth.** On the cone's legs we took the constraint normal from the correction vector, which points inwards when
  the relative velocity is already outside the cone. RVO2 always uses the leg's left normal. Fixed: 1.000 m.
- **Lesson.** Compare with the reference implementation line by line when the geometry is subtle.

## 9. ORCA drove robots into shelves
- **Symptom.** A\* paths plus ir-sim's ORCA: no robot-robot contact, but 4 and 3 shelf contacts in 2 of 3 runs.
- **Truth.** ORCA was given the other robots and not the static obstacles.
- **Lesson.** A reactive layer must see everything the robot can hit. Chapter 9.

## 10. The follower measured itself
- **Symptom.** "Safe" paths with 0.33 m clearance still produced contacts; the robot also took 43 s for a 25 m path at
  "1 m/s".
- **Truth.** The waypoint follower switched waypoints 0.3 m early and cut corners. It also scaled the speed by the
  distance to a lookahead point only 0.15 m away. Fixed follower: 0 contacts, 27 s.
- **Lesson.** Validate the measuring instrument first. Chapter 10.

## 11. 30 of 32 arrived
- **Symptom.** A LaCAM plan for 32 robots, executed in ir-sim: 2 robots did not arrive, no contacts.
- **Believed first.** The plan was wrong.
- **Test.** The plan was valid by the independent checker; its execution ended at 119.9 s.
- **Truth.** The executor stopped at a fixed 120 s; the plan was 147 s long. With a limit that follows the plan's
  length: 32/32.
- **Lesson.** A time-out is a result about the harness until shown otherwise.

## 12. Ten percent worse, on a different metric
- **Symptom.** Our LaCAM's solution quality looked 10–15 % worse than lacam3's in vanilla mode.
- **Believed first.** Missing PIBT details. We added a tie-break rule, and things got worse (case 16).
- **Test.** Read lacam3's `get_sum_of_loss`: steps where an agent is not *resting at its goal*. Ours counted every step
  until final arrival.
- **Truth.** On the same metric, quality on par: SoL/LB 1.253 vs 1.230, 1.634 vs 1.674, 3.066 vs 4.124 on three
  instances at 50, 200 and 409 agents.
- **Lesson.** Same instances, same metric, same lower bound. Read the other side's metric code. Chapter 11.

## 13. The dependency graph that never moved
- **Symptom.** ADG execution of a valid 32-robot plan, with no delays at all, never finished.
- **Truth.** MAPF plans contain rotation cycles. "The earlier visitor must have left" never lets a cycle start. Fixed
  with a greatest-fixed-point rule: 0 conflicts under 5 % and 20 % delays.
- **Lesson.** A grid plan's semantics (simultaneous moves, following) must be preserved or explicitly forbidden.
  Chapter 17.

## 14. "Optimal" at the wrong makespan
- **Symptom.** CP-SAT reported optimal at 25 agents (SoC/LB 1.021) while lacam3 seemed to find 1.017.
- **Truths, two.** CP-SAT's optimum was at the smallest makespan only (chapter 11 shows the gap exactly on tiny
  instances). And lacam3's 1.017 was SoL, not SoC (case 12). On the same metric (SoC/LB), CP-SAT's plan is the
  *better* one: 1.023 against lacam3's 1.044 (`mapf_vs_lacam3.py 25`, rerun). Also, the 60 s limit excluded model
  building: 77–82 s in total.
- **Later confirmation.** LNS refinement found plans *cheaper* than CP-SAT's "proved optimal" ones on our warehouse:
  368 against 380 (24 robots) and 514 against 516 (32 robots), with a longer makespan.
- **Lesson.** Optimal for *which* problem, on *which* metric, in *how much* wall-clock time. Chapter 14.

## 15. A routing plan that broke its own limit
- **Symptom.** cuOpt returned routes, up to 66 long, for a cap of 40.
- **Truth.** Status 1 = fail. The routes were the best infeasible attempt.
- **Lesson.** Read the status before the solution. Chapter 16.

## 16. Tuning on single seeds
- **Symptom.** A tie-break rule (prefer unoccupied cells) in our PIBT seemed to help on one instance at 50 agents.
  At 409 agents it made 2 of 3 seeds fail.
- **Truth.** The reference uses random ties only; the gap we were chasing was case 12, not PIBT.
- **Lesson.** Change one thing, on many instances, against a fixed metric. Find the cause before the cure.

## 17. A reference feature that never ran
- **Symptom.** The reference LaCAM\* with its refiner switched on gave exactly the same costs as without it: SoL/LB
  1.608 and 2.810, to the last digit, on 20 instances.
- **Believed first.** Nothing. Identical numbers to three decimals are not a result, they are a sign that the
  switch did nothing.
- **Test.** Read when the reference starts its refiners: `set_refiner` returns early unless multi-threading is on.
  Our configuration, copied from the paper's LaCAM\* settings, contained `--no-multi-thread`.
- **Truth.** The refiner was silently disabled. With multi-threading on, the same instance went from 1.534 to 1.237.
  The 29 affected runs were discarded and rerun.
- **Lesson.** When a switch changes nothing, check that it ran. Option combinations are code paths, and a fixed
  configuration copied from one experiment can silently disable a feature in the next.

## 18. The faster refiner made the result worse
- **Symptom.** Replacing space-time A\* by SIPP in our LNS refiner gave 10–150 times more rounds, and a *worse*
  reported cost on large maps: sum of loss 1.085 → 1.198 on brc202d.
- **Believed first.** A bug in SIPP.
- **Test.** A unit test showed SIPP and A\* give the same arrival time on every query. Both metrics on the same run:
  sum of costs had *improved* (1.333 → 1.292).
- **Truth.** The refiner minimised arrival times (sum of costs), and the benchmark reports sum of loss, which does not
  charge for waiting at the goal before stepping aside. More rounds optimised the wrong objective harder. With the
  sum-of-loss objective in SIPP: brc202d 1.022, better than the reference's refiner (1.036).
- **Lesson.** Optimise the metric you report. A component that improves its own objective can worsen the system's.

## 19. A valid grid plan that collided
- **Symptom.** A MAPF plan that passed the checker, executed in ir-sim by 10 diff-drive robots (radius 0.2 m) on a
  0.5 m grid: 9 robot-robot contacts.
- **Believed first.** Tracking lag: diff-drive robots turn on the spot.
- **Test.** Measure the separation of the *references*, before any tracking. Two problems: robots jumped from their
  real start (anywhere in a cell) to the next cell's centre, and following moves at turns brought the planned
  positions to 0.042 m apart mid-step.
- **Truth.** Grid MAPF allows following: a robot may enter the cell another is leaving. At a turn the two bodies are
  diagonal mid-step, cell / sqrt(2) apart. Fixes: move to the own cell's centre first and to the exact goal last, and
  cells of at least sqrt(2) (2 r + margin). With 0.833 m cells: 0 contacts.
- **Lesson.** A plan is valid for its model. Check the model's assumptions against the robots' bodies before
  executing it. Chapter 17.
