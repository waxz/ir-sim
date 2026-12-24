"""
From single-robot to multi-robot path planning in ir-sim (proof of concept).

Stage 1  one robot: ir-sim's own AStarPlanner on env.get_map(), path tracked in the simulator.
Stage 2  N robots on the same map, four methods:
  astar       ir-sim A* per robot, no coordination (what stage 1 gives when copied N times)
  astar+orca  ir-sim A* per robot + ORCA (pyrvo, ir-sim's existing multi-robot method) to the next waypoint
  pp          prioritized planning: the same A* extended with time and a reservation table
  cpsat       time-expanded MAPF solved with OR-Tools CP-SAT
The grid for pp/cpsat is read from ir-sim's planner (its check_node), so all methods see the same free cells.
Collisions are counted, not prevented: world collision_mode is 'unobstructed'.

usage: python mapf_eval.py single
       python mapf_eval.py multi --n 8 --seeds 0 1 2
       python mapf_eval.py scale --n 4 8 16 24 32 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import numpy as np

import irsim
from irsim.lib.path_planners import AStarPlanner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mapf_core import (
    conflicts,
    plan_cpsat,
    plan_prioritized,
    random_instance,
    soc,
    warehouse,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RADIUS = 0.3  # robot radius, m (aisle is one 1 m cell)
TAU = 1.0  # seconds per grid move for time-indexed plans
VMAX = 1.5
DT = 0.1


# ---------------------------------------------------------------- world
def layout(rows=13, cols=21):
    """Warehouse in cell coordinates (ix, iy); interior cells 1..cols, 1..rows (border ring is cell 0 / last)."""
    return warehouse(rows, cols).T  # (x, y)


def world_yaml(occ, starts, goals):
    """ir-sim world: cell (ix, iy) centre at (ix, iy) metres; shelves as rectangles slightly inside their cells."""
    nx, ny = occ.shape
    lines = [
        "world:",
        f"  width: {nx + 1}",
        f"  height: {ny + 1}",
        "  offset: [-1, -1]",
        f"  step_time: {DT}",
        f"  sample_time: {DT}",
        "  collision_mode: 'unobstructed'",
        "  control_mode: 'auto'",
        "robot:",
    ]
    for s, g in zip(starts, goals, strict=False):
        lines += [
            "  - kinematics: {name: 'omni'}",
            f"    shape: {{name: 'circle', radius: {RADIUS}}}",
            f"    state: [{s[0]}, {s[1]}, 0]",
            f"    goal: [{g[0]}, {g[1]}, 0]",
            f"    vel_max: [{VMAX}, {VMAX}]",
            f"    vel_min: [{-VMAX}, {-VMAX}]",
            "    goal_threshold: 0.15",
        ]
    lines.append("obstacle:")
    # one rectangle per horizontal run of occupied cells
    for iy in range(ny):
        ix = 0
        while ix < nx:
            if occ[ix, iy]:
                j = ix
                while j + 1 < nx and occ[j + 1, iy]:
                    j += 1
                cx, length = (ix + j) / 2, (j - ix + 1) - 0.2
                lines += [
                    f"  - shape: {{name: 'rectangle', length: {length}, width: 0.8}}",
                    f"    state: [{cx}, {iy}, 0]",
                    "    color: 'k'",
                ]
                ix = j + 1
            else:
                ix += 1
    with tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", delete=False, dir=os.environ.get("TMPDIR")
    ) as f:
        f.write("\n".join(lines) + "\n")
    return f.name


def make_env(occ, starts, goals):
    path = world_yaml(occ, starts, goals)
    env = irsim.make(path, display=False, save_ani=False)
    os.unlink(path)
    return env


class AStar4(AStarPlanner):
    """ir-sim's A* with 4-connected moves: its 8-connected diagonals cut shelf corners (stage 1 result),
    because cells are checked without the robot radius."""

    @staticmethod
    def get_motion_model():
        return [[1, 0, 1], [0, 1, 1], [-1, 0, 1], [0, -1, 1]]


def irsim_grid(env, connect=4):
    """Free cells as ir-sim's A* sees them, in our cell coordinates (ix, iy) = world metres."""
    pl = (AStar4 if connect == 4 else AStarPlanner)(env.get_map(resolution=1.0))
    nx, ny = pl.x_width, pl.y_width
    occ = np.zeros((nx, ny), bool)
    for i in range(nx):
        for j in range(ny):
            occ[i, j] = pl.check_node(
                pl.calc_grid_position(i, pl.origin_x),
                pl.calc_grid_position(j, pl.origin_y),
            )
    # planner index i <-> world x = origin + i ; our layout cell ix = world x
    ox, oy = round(pl.origin_x), round(pl.origin_y)
    return occ, (ox, oy), pl


# ---------------------------------------------------------------- execution
def follow_waypoints(pos, wps, k):
    """Carrot on a geometric path (no timing). Returns velocity and the updated waypoint index."""
    while k < len(wps) - 1 and np.linalg.norm(wps[k] - pos) < 0.15:
        k += 1
    d = wps[k] - pos
    n = np.linalg.norm(d)
    v = d / n * min(1.0, n * 2) if n > 1e-6 else np.zeros(2)
    return v, k


def ref_at(path_xy, t):
    """Time-indexed reference: cell i at time i*TAU, linear in between, hold the last."""
    s = t / TAU
    i = int(np.floor(s))
    if i >= len(path_xy) - 1:
        return path_xy[-1], np.zeros(2)
    a = s - i
    p = (1 - a) * path_xy[i] + a * path_xy[i + 1]
    return p, (path_xy[i + 1] - path_xy[i]) / TAU


def run(env, method, plans, t_max=None):
    if t_max is None:  # long enough for the longest time-indexed plan
        t_max = max(120.0, max(len(p) for p in plans) * TAU + 30.0)
    robots = env.robot_list
    n = len(robots)
    k = [0] * n
    orca = None
    if method == "astar+orca":
        import pyrvo

        orca = pyrvo.RVOSimulator()
        orca.set_time_step(DT)
        # neighborDist, maxNeighbors, timeHorizon, timeHorizonObst, radius, maxSpeed
        orca.set_agent_defaults(3.0, 10, 2.0, 1.0, RADIUS + 0.05, 1.0)
        for r in robots:
            orca.add_agent(r.state[:2, 0].tolist())
    rr_pairs, ro_pairs = set(), set()
    rr_prev, ro_prev = set(), set()
    rr_events = ro_events = 0
    min_sep = np.inf
    traj = [[] for _ in range(n)]
    arrive_t = [None] * n
    steps = int(t_max / DT)
    for step in range(steps):
        t = step * DT
        vels = []
        for i, r in enumerate(robots):
            pos = r.state[:2, 0].astype(float)
            traj[i].append(pos.copy())
            if method in ("astar", "astar+orca"):
                v, k[i] = follow_waypoints(pos, plans[i], k[i])
            else:
                p, ff = ref_at(plans[i], t)
                v = ff + 2.0 * (p - pos)
            s = np.linalg.norm(v)
            if s > VMAX:
                v = v / s * VMAX
            vels.append(v)
        if orca is not None:
            for i, r in enumerate(robots):
                orca.set_agent_pref_velocity(i, vels[i].tolist())
                orca.set_agent_position(i, r.state[:2, 0].tolist())
            orca.do_step()
            vels = [np.array(orca.get_agent_velocity(i).to_tuple()) for i in range(n)]
        env.step(
            [r.vel_world2body(v.tolist()) for r, v in zip(robots, vels, strict=False)]
        )
        # contacts
        P = np.array([r.state[:2, 0] for r in robots], float)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1) + np.eye(n) * 1e9
        min_sep = min(min_sep, D.min())
        rr_now = {
            (i, j) for i, j in zip(*np.where(D < 2 * RADIUS), strict=False) if i < j
        }
        ro_now = {
            (i, id(o))
            for i, r in enumerate(robots)
            for o in r.collision_obj
            if o.role == "obstacle"
        }
        rr_events += len(rr_now - rr_prev)
        ro_events += len(ro_now - ro_prev)
        rr_pairs |= rr_now
        ro_pairs |= ro_now
        rr_prev, ro_prev = rr_now, ro_now
        for i, r in enumerate(robots):
            g = np.asarray(r.goal[:2, 0], float)
            if arrive_t[i] is None and np.linalg.norm(P[i] - g) < 0.15:
                arrive_t[i] = t + DT
            elif arrive_t[i] is not None and np.linalg.norm(P[i] - g) > 0.3:
                arrive_t[i] = None  # pushed away again
        if all(a is not None for a in arrive_t):
            break
    arrived = sum(a is not None for a in arrive_t)
    return {
        "arrived": arrived,
        "n": n,
        "success": arrived == n and rr_events == 0 and ro_events == 0,
        "robot_contacts": rr_events,
        "obstacle_contacts": ro_events,
        "min_separation": round(float(min_sep), 3) if n > 1 else None,
        "makespan_s": round(max(a for a in arrive_t if a is not None), 1)
        if arrived
        else None,
        "sum_time_s": round(sum(a for a in arrive_t if a is not None), 1),
        "traj": [np.array(tr) for tr in traj],
    }


# ---------------------------------------------------------------- planning wrappers
def plan_all(method, env, occ_ir, origin, pl, starts, goals, time_limit):
    ox, oy = origin
    to_idx = lambda c: (c[0] - ox, c[1] - oy)  # noqa: E731
    to_xy = lambda c: np.array([c[0] + ox, c[1] + oy], float)  # noqa: E731
    t0 = time.perf_counter()
    info = {}
    if method in ("astar", "astar+orca"):
        plans = []
        for s, g in zip(starts, goals, strict=False):
            rx, ry = pl.planning(
                np.array(s, float), np.array(g, float), show_animation=False
            )
            plans.append(np.c_[rx, ry][::-1])
        info["grid_cost"] = None
    else:
        si, gi = [to_idx(s) for s in starts], [to_idx(g) for g in goals]
        if method == "pp":
            paths = plan_prioritized(occ_ir, si, gi)
        elif method == "lacam":
            sys.path.insert(0, os.path.join(HERE, "cpp", "build"))
            import irplan

            d = irplan.solve_mapf(occ_ir.astype(np.uint8), si, gi, time_limit)
            info.update(valid=d["valid"], sum_of_loss_lb=d["sum_of_loss_lb"])
            paths = (
                [
                    [
                        tuple(int(v) for v in d["plan"][t, a])
                        for t in range(d["plan"].shape[0])
                    ]
                    for a in range(len(si))
                ]
                if d["solved"]
                else None
            )
        else:
            paths, cinfo = plan_cpsat(occ_ir, si, gi, time_limit=time_limit)
            info.update({k: v for k, v in cinfo.items() if k != "time"})
        if paths is None:
            return None, dict(plan_time_s=round(time.perf_counter() - t0, 3), **info)
        info["soc_steps"] = soc(paths, gi)
        info["grid_conflicts"] = conflicts(paths)
        plans = [np.array([to_xy(c) for c in p]) for p in paths]
    info["plan_time_s"] = round(time.perf_counter() - t0, 3)
    return plans, info


METHODS = ["astar", "astar+orca", "pp", "cpsat", "lacam"]


def multi(n, seed, methods=METHODS, time_limit=30.0, sim=True, fig=None):
    occ = layout()
    starts, goals = random_instance(occ, n, seed)
    starts = [tuple(int(v) for v in s) for s in starts]
    goals = [tuple(int(v) for v in g) for g in goals]
    rows = []
    trajs = {}
    for m in methods:
        env = make_env(occ, starts, goals)
        occ_ir, origin, pl = irsim_grid(env)
        plans, info = plan_all(m, env, occ_ir, origin, pl, starts, goals, time_limit)
        row = dict(method=m, n=n, seed=seed, **info)
        if plans is not None and sim:
            res = run(env, m, plans)
            trajs[m] = res.pop("traj")
            row.update(res)
        elif plans is None:
            row.update(success=False, failed_to_plan=True)
        env.end(0)
        rows.append(row)
    if fig:
        plot(occ, starts, goals, trajs, fig)
    return rows


def plot(occ, starts, goals, trajs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = list(trajs)
    f, axs = plt.subplots(1, len(ms), figsize=(4.2 * len(ms), 3.2), squeeze=False)
    cmap = plt.get_cmap("tab20")
    for ax, m in zip(axs[0], ms, strict=False):
        ax.imshow(
            occ.T,
            origin="lower",
            cmap="Greys",
            extent=(-0.5, occ.shape[0] - 0.5, -0.5, occ.shape[1] - 0.5),
        )
        for i, tr in enumerate(trajs[m]):
            ax.plot(tr[:, 0], tr[:, 1], color=cmap(i % 20), lw=1.2)
            ax.plot(*starts[i], "o", color=cmap(i % 20), ms=4)
            ax.plot(*goals[i], "x", color=cmap(i % 20), ms=5)
        ax.set_title(m)
        ax.set_xticks([])
        ax.set_yticks([])
    f.tight_layout()
    f.savefig(out, dpi=110)
    print("figure:", out)


def single():
    """Stage 1: ir-sim A* for one robot (as shipped, 8-connected; and 4-connected), tracked in the simulator."""
    for connect in (8, 4):
        single_one(connect)


def single_one(connect):
    occ = layout()
    s, g = (0, 0), (20, 12)
    env = make_env(occ, [s], [g])
    occ_ir, origin, pl = irsim_grid(env, connect)
    t0 = time.perf_counter()
    rx, ry = pl.planning(np.array(s, float), np.array(g, float), show_animation=False)
    path = np.c_[rx, ry][::-1]
    pt = time.perf_counter() - t0
    length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    res = run(env, "astar", [path])
    res.pop("traj")
    env.end(0)
    print(
        json.dumps(
            dict(
                connect=connect,
                grid_shape=list(occ_ir.shape),
                free_cells=int((~occ_ir).sum()),
                origin=origin,
                path_cells=len(path),
                path_length_m=round(length, 2),
                plan_time_s=round(pt, 4),
                **res,
            )
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["single", "multi", "scale"])
    ap.add_argument("--n", type=int, nargs="+", default=[8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "single":
        single()
    else:
        allrows = []
        for n in a.n:
            for sd in a.seeds:
                fig = (
                    os.path.join(a.out, f"traj_n{n}_s{sd}.png")
                    if a.stage == "multi"
                    else None
                )
                rows = multi(n, sd, a.methods, a.time_limit, sim=True, fig=fig)
                for r in rows:
                    print(json.dumps(r), flush=True)
                allrows += rows
        with open(os.path.join(a.out, f"{a.stage}.jsonl"), "w") as f:
            for r in allrows:
                f.write(json.dumps(r, default=str) + "\n")
