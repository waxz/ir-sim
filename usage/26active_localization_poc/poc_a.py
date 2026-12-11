"""PoC A: active collaborative localization of ground robots in a warehouse.

Task robots patrol the feature-sparse zone (x > DOCK_X) where only dead reckoning
and teammate observations are available.  Support robots live in the feature-rich
dock zone (absolute map-matching fix).  Policies compared:

  none         odometry + absolute fixes only (no mutual observation)
  independent  mutual observation on; support robots stay in the dock
  random       mutual observation on; support robots wander randomly
  active       mutual observation on; support robots are dispatched as mobile
               anchors, chosen greedily to reduce task-robot covariance

Usage:
    python poc_a.py                      # 5 seeds x 4 policies, 90 s each
    python poc_a.py --seeds 10 --duration 120
    python poc_a.py --policy active --render --seeds 1
"""

from __future__ import annotations

import argparse
import itertools
import json
import tempfile
from pathlib import Path

import matplotlib
import matplotlib.pyplot
import numpy as np
from estimator import JointEKF, posterior_trace
from warehouse import (
    DOCK_X,
    ROBOT_R,
    Grid,
    Occluders,
    write_world_yaml,
)

import irsim

POLICIES = ("none", "independent", "random", "follow", "active", "active_la", "oracle")
# ``oracle`` = lookahead dispatch plus support robots that get an absolute fix
# everywhere (anchors never drift): a headroom reference, not a realistic policy.
DISPATCH = {
    "follow": "follow",
    "active": "greedy",
    "active_la": "lookahead",
    "oracle": "lookahead",
}
N_TASK, N_SUP = 3, 3  # overridden by configure()
N = N_TASK + N_SUP
DT = 0.1
VMAX = 1.0
OBS_RANGE = 8.0  # mutual-observation range (m)
PLAN_RANGE = 6.0  # planner keeps anchors within this distance of the target
OBS_PERIOD, ABS_PERIOD, REPLAN_PERIOD = 5, 10, 10  # steps
SIG_ABS = 0.05
HELP_THRESH = 0.05  # task-robot trace (m^2) above which help is requested
SELF_THRESH = 0.30  # support-robot trace above which it returns to the dock
LAMBDA_T = 0.002  # planner cost per second of travel (m^2 / s)


def configure(n_task: int, n_sup: int) -> None:
    """Set the team size (module-level so helper functions share it)."""
    global N_TASK, N_SUP, N
    N_TASK, N_SUP = n_task, n_sup
    N = n_task + n_sup


def start_positions() -> np.ndarray:
    """Tasks start at the dock edge, supports deeper in the dock, spread in y."""
    ty = np.linspace(2.5, 17.5, N_TASK) if N_TASK > 1 else [10.0]
    sy = np.linspace(3.5, 16.5, N_SUP) if N_SUP > 1 else [10.0]
    return np.array([[6.0, y] for y in ty] + [[2.5, y] for y in sy])


def sigma_rel(d: float) -> float:
    """Relative-observation std (m), grows with distance."""
    return 0.10 + 0.02 * d


class Follower:
    """Follows a Dijkstra path with pure pursuit; repels from close teammates."""

    def __init__(self) -> None:
        self.path: list[np.ndarray] = []
        self.goal: np.ndarray | None = None

    def set_goal(self, grid: Grid, pos: np.ndarray, goal: np.ndarray) -> None:
        _, parent = grid.dijkstra(pos)
        self.path = grid.path(parent, pos, goal)
        self.goal = np.asarray(goal, float)

    @property
    def arrived(self) -> bool:
        return self.goal is None or not self.path

    def cmd(
        self, pos: np.ndarray, others: np.ndarray, grid: Grid, yield_to: np.ndarray
    ) -> np.ndarray:
        """Velocity command.  ``yield_to`` are higher-priority teammates: stop when
        one is closer than 0.8 m and ahead.  Teammate repulsion is only applied if
        the resulting step stays in a free (inflated) grid cell, so it never pushes
        a robot into a rack."""
        while self.path and np.linalg.norm(self.path[0] - pos) < 0.3:
            self.path.pop(0)
        if not self.path:
            v_path = np.zeros(2)
        else:
            d = self.path[0] - pos
            v_path = VMAX * d / max(np.linalg.norm(d), 1e-6)
            if len(self.path) == 1:
                v_path *= min(1.0, np.linalg.norm(d) / 1.0)
        v_rep = np.zeros(2)
        for q in others:  # teammate repulsion
            r = pos - q
            n = np.linalg.norm(r)
            if 1e-6 < n < 1.0:
                v_rep += 0.8 * (1.0 - n) * r / n
        v = v_path + v_rep
        i, j = grid.cell(pos + 0.4 * v)
        if not grid.free[i, j]:
            v = v_path  # repulsion would leave the free space
        for q in yield_to:
            r = q - pos
            n = np.linalg.norm(r)
            if n < 0.8 and float(v @ r) > 0:
                return np.zeros(2)  # lower-priority robot waits
        nv = np.linalg.norm(v)
        return v if nv <= 1.2 else v * 1.2 / nv


def run_episode(policy: str, seed: int, duration: float, render: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    steps = int(duration / DT)

    starts = start_positions()
    with tempfile.TemporaryDirectory() as d:
        yml = Path(d) / "warehouse.yaml"
        write_world_yaml(yml, starts)
        env = irsim.make(
            str(yml),
            display=render,
            headless=not render,
            seed=seed,
            log_level="WARNING",
        )
    robots = env.robot_list
    statics = [o.geometry for o in env.obstacle_list]
    occ, grid = Occluders(statics), Grid(statics)

    sparse = grid.free & (grid.X > DOCK_X + 2)
    dock = grid.free & (grid.X < DOCK_X - 1)
    sparse_pts = np.argwhere(sparse)
    dock_pts = np.argwhere(dock)

    def rand_pt(pts):
        return grid.xy(tuple(pts[rng.integers(len(pts))]))

    # Odometry error model (unknown to the estimator): bias, scale error, noise.
    bias = rng.normal(0, 0.04, (N, 2))
    scale = rng.normal(0, 0.02, N)
    sig_w = 0.05

    truth = np.array([r.state[:2, 0] for r in robots])
    est = JointEKF(truth + rng.normal(0, 0.03, truth.shape))
    fol = [Follower() for _ in range(N)]

    err = np.zeros((steps, N))
    trace = np.zeros((steps, N))
    nees = []
    obs_hits = np.zeros((steps, N), bool)
    last_obs = np.full(N, -1e9)
    rack_hits = robot_hits = 0
    sup_dist = np.zeros(N_SUP)
    anchor_time = 0

    if render:
        import matplotlib.pyplot as plt

        env.get_axes().axvline(DOCK_X, color="k", ls="--", lw=0.8)
        plt.pause(0.01)

    for k in range(steps):
        pos = truth.copy()

        # ---- goals ------------------------------------------------------
        for i in range(N_TASK):
            if fol[i].arrived:
                fol[i].set_goal(grid, pos[i], rand_pt(sparse_pts))
        if policy in DISPATCH:
            if k % REPLAN_PERIOD == 0:
                plan_active(grid, occ, est, pos, fol, rng, dock_pts, DISPATCH[policy])
            anchoring = sum(
                1
                for s in range(N_SUP)
                if fol[N_TASK + s].goal is not None
                and fol[N_TASK + s].goal[0] > DOCK_X + 1
            )
            anchor_time += anchoring
        else:
            for s in range(N_SUP):
                f = fol[N_TASK + s]
                if f.arrived:
                    pts = sparse_pts if policy == "random" else dock_pts
                    pts = (
                        np.vstack([dock_pts, sparse_pts]) if policy == "random" else pts
                    )
                    f.set_goal(grid, pos[N_TASK + s], rand_pt(pts))

        # ---- act ----------------------------------------------------------
        acts = []
        for i in range(N):
            others = np.delete(pos, i, axis=0)
            acts.append(fol[i].cmd(pos[i], others, grid, pos[:i]))
        env.step(action=[a.reshape(2, 1) for a in acts], action_id=list(range(N)))
        new = np.array([r.state[:2, 0] for r in robots])
        vel = (new - truth) / DT
        for s in range(N_SUP):
            sup_dist[s] += np.linalg.norm(new[N_TASK + s] - truth[N_TASK + s])
        truth = new
        rack_hits += sum(occ.hits_static(p) for p in truth)
        robot_hits += (
            int(
                np.sum(
                    np.linalg.norm(truth[:, None] - truth[None], axis=2) < 2 * ROBOT_R
                )
                - N
            )
            // 2
        )

        # ---- sense + estimate ------------------------------------------------
        u = vel * (1 + scale[:, None]) + bias + rng.normal(0, sig_w, (N, 2))
        est.predict(u, DT)

        if k % ABS_PERIOD == 0:
            for i in range(N):
                if truth[i, 0] < DOCK_X or (policy == "oracle" and i >= N_TASK):
                    est.update_abs(i, truth[i] + rng.normal(0, SIG_ABS, 2), SIG_ABS)

        if policy != "none" and k % OBS_PERIOD == 0:
            for i in range(N):
                for j in range(i + 1, N):
                    d = np.linalg.norm(truth[j] - truth[i])
                    if d < OBS_RANGE and occ.clear(truth[i], truth[j], truth, (i, j)):
                        sg = sigma_rel(d)
                        z = truth[j] - truth[i] + rng.normal(0, sg, 2)
                        est.update_rel(i, j, z, sg)
                        last_obs[i] = last_obs[j] = k * DT

        # ---- log -----------------------------------------------------------------
        for i in range(N):
            e = est.pos(i) - truth[i]
            err[k, i] = np.linalg.norm(e)
            trace[k, i] = np.trace(est.cov(i))
            obs_hits[k, i] = (k * DT - last_obs[i]) < 2.0
        for i in range(N_TASK):
            e = est.pos(i) - truth[i]
            nees.append(float(e @ np.linalg.solve(est.cov(i), e)))

        if render:
            env.draw_points(est.x.reshape(N, 4)[:, :2].T, s=20, c="k", refresh=True)
            env.render(0.01)

    if render:
        env.end(0)
    else:
        matplotlib.pyplot.close("all")
    task = slice(0, N_TASK)
    return {
        "policy": policy,
        "seed": seed,
        "task_rmse": float(np.sqrt(np.mean(err[:, task] ** 2))),
        "task_max_err": float(err[:, task].max()),
        "task_mean_trace": float(trace[:, task].mean()),
        "support_rmse": float(np.sqrt(np.mean(err[:, N_TASK:] ** 2))),
        "task_obs_coverage": float(obs_hits[:, task].mean()),
        "task_nees": float(np.mean(nees)),  # consistent filter: ~2 (2-DOF)
        "support_travel_m": float(sup_dist.mean()),
        "anchor_frac": anchor_time / (steps * N_SUP),
        "rack_collision_steps": int(rack_hits),
        "robot_collision_steps": int(robot_hits),
        "err_series": err[:, task].mean(axis=1).tolist(),
    }


def predict_target(est_pt, true_pt, path, ahead):
    """Estimated target position after it walks ``ahead`` metres along its planned
    path (task robots are assumed to broadcast their path)."""
    pts = [true_pt, *path]
    walked = 0.0
    for a, b in itertools.pairwise(pts):
        seg = float(np.linalg.norm(b - a))
        if walked + seg >= ahead:
            p = a + (b - a) * (ahead - walked) / max(seg, 1e-9)
            return est_pt + (p - true_pt)
        walked += seg
    return est_pt + (pts[-1] - true_pt)


def plan_active(grid, occ, est, pos, fol, rng, dock_pts, mode="greedy") -> None:
    """Mobile-anchor dispatch.

    ``greedy``: maximise predicted covariance reduction at the target's current
    position minus a travel-time cost.  ``lookahead``: evaluate each candidate
    against where the target will be when the support arrives, using the target's
    planned path.  ``follow``: ignore information gain; go to the nearest cell
    with line of sight 1.5-4 m from the most uncertain target."""
    tasks = sorted(range(N_TASK), key=lambda t: -np.trace(est.cov(t)))
    free_sup = []
    for s in range(N_SUP):
        i = N_TASK + s
        if np.trace(est.cov(i)) > SELF_THRESH:  # too uncertain to help: re-localise
            if fol[i].goal is None or fol[i].goal[0] > DOCK_X - 1:
                fol[i].set_goal(
                    grid, pos[i], grid.xy(tuple(dock_pts[rng.integers(len(dock_pts))]))
                )
        else:
            free_sup.append(s)
    needy = [t for t in tasks if np.trace(est.cov(t)) > HELP_THRESH]

    # Distance fields for the available supports (true positions: own planner pose).
    fields = {s: grid.dijkstra(pos[N_TASK + s]) for s in free_sup}
    # Candidate cells: free cells near each needy target's *estimated* position.
    options = []  # (score, s, t, goal_xy)
    for t in needy:
        pt = est.pos(t)
        Pt = est.cov(t)
        centres = [pt]
        if mode == "lookahead":
            centres += [
                predict_target(pt, pos[t], fol[t].path, a) for a in (5.0, 10.0, 15.0)
            ]
        mask = np.zeros_like(grid.free)
        for c0 in centres:
            mask |= np.hypot(grid.X - c0[0], grid.Y - c0[1]) < PLAN_RANGE
        near = np.argwhere(grid.free & mask)
        near = near[:: max(1, len(near) // 120)]
        for s in free_sup:
            i = N_TASK + s
            Ps = est.cov(i)
            dist, _ = fields[s]
            best = None
            cand = [tuple(c) for c in near] + [grid.cell(pos[i])]
            for c in cand:
                if not np.isfinite(dist[c]):
                    continue
                xy = grid.xy(c)
                tgt = pt
                if mode == "lookahead":
                    tgt = predict_target(
                        pt, pos[t], fol[t].path, min(15.0, float(dist[c]))
                    )
                d = np.linalg.norm(xy - tgt)
                if mode == "follow":
                    if not (1.5 <= d <= 4.0) or not occ.clear(xy, tgt, pos, (i, t)):
                        continue
                    score = 100.0 - dist[c] / VMAX  # nearest viewpoint wins
                    if best is None or score > best[0]:
                        best = (score, s, t, xy)
                    continue
                if d > PLAN_RANGE or not occ.clear(xy, tgt, pos, (i, t)):
                    continue
                gain = np.trace(Pt) - posterior_trace(Pt, Ps, sigma_rel(d))
                score = gain - LAMBDA_T * dist[c] / VMAX
                if best is None or score > best[0]:
                    best = (score, s, t, xy)
            if best is not None and best[0] > 0:
                options.append(best)

    used_s, used_t = set(), set()
    for _score, s, t, xy in sorted(options, key=lambda o: -o[0]):
        if s in used_s or t in used_t:
            continue
        used_s.add(s)
        used_t.add(t)
        i = N_TASK + s
        if fol[i].goal is None or np.linalg.norm(fol[i].goal - xy) > 0.6:
            fol[i].set_goal(grid, pos[i], xy)
    for s in free_sup:  # unassigned supports head back to the dock
        if s not in used_s:
            i = N_TASK + s
            if fol[i].goal is None or fol[i].goal[0] > DOCK_X - 1:
                fol[i].set_goal(
                    grid, pos[i], grid.xy(tuple(dock_pts[rng.integers(len(dock_pts))]))
                )


def summarise(results: list[dict]) -> dict:
    keys = [
        "task_rmse",
        "task_max_err",
        "task_mean_trace",
        "support_rmse",
        "task_obs_coverage",
        "task_nees",
        "support_travel_m",
        "anchor_frac",
        "rack_collision_steps",
        "robot_collision_steps",
    ]
    out = {}
    for p in POLICIES:
        rs = [r for r in results if r["policy"] == p]
        if rs:
            out[p] = {
                k: (
                    float(np.mean([r[k] for r in rs])),
                    float(np.std([r[k] for r in rs])),
                )
                for k in keys
            }
            out[p]["n"] = len(rs)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--duration", type=float, default=90.0)
    ap.add_argument("--policy", choices=(*POLICIES, "all"), default="all")
    ap.add_argument("--n-task", type=int, default=3)
    ap.add_argument("--n-support", type=int, default=3)
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    a = ap.parse_args()
    if not a.render:
        matplotlib.use("Agg")
    configure(a.n_task, a.n_support)
    if a.out == Path(__file__).parent / "results":
        a.out = a.out / f"t{a.n_task}_s{a.n_support}"
    a.out.mkdir(parents=True, exist_ok=True)

    pols = POLICIES if a.policy == "all" else (a.policy,)
    results = []
    for p in pols:
        for s in range(a.seed_start, a.seed_start + a.seeds):
            r = run_episode(p, s, a.duration, a.render)
            results.append(r)
            print(
                f"{p:12s} seed {s}: task RMSE {r['task_rmse']:.2f} m, "
                f"trace {r['task_mean_trace']:.2f}, NEES {r['task_nees']:.1f}, "
                f"rack/robot coll {r['rack_collision_steps']}/{r['robot_collision_steps']}",
                flush=True,
            )

    summ = summarise(results)
    (a.out / "results.json").write_text(
        json.dumps(
            {
                "summary": summ,
                "runs": [
                    {k: v for k, v in r.items() if k != "err_series"} for r in results
                ],
            },
            indent=1,
        )
    )
    print(
        "\npolicy        task RMSE (m)   mean trace(m^2)  obs coverage  "
        "NEES  support travel(m)  anchor frac  collisions"
    )
    for p, m in summ.items():
        print(
            f"{p:12s}  {m['task_rmse'][0]:.2f}±{m['task_rmse'][1]:.2f}      "
            f"{m['task_mean_trace'][0]:.2f}±{m['task_mean_trace'][1]:.2f}       "
            f"{m['task_obs_coverage'][0]:.2f}        {m['task_nees'][0]:5.1f}  "
            f"{m['support_travel_m'][0]:7.1f}          {m['anchor_frac'][0]:.2f}"
            f"        {m['rack_collision_steps'][0]:.0f}/{m['robot_collision_steps'][0]:.0f}"
        )

    plot(results, a.out / "error_vs_time.png", a.duration)
    print(f"\nWrote {a.out}/results.json and error_vs_time.png")


def plot(results: list[dict], path: Path, duration: float) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for p in POLICIES:
        rs = [r["err_series"] for r in results if r["policy"] == p]
        if not rs:
            continue
        arr = np.array(rs)
        t = np.arange(arr.shape[1]) * DT
        m, sd = arr.mean(0), arr.std(0)
        ax.plot(t, m, label=p)
        ax.fill_between(t, m - sd, m + sd, alpha=0.15)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("mean task-robot position error (m)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
