"""
Single-robot planner benchmark in ir-sim (plan frozen in single_robot.md).

python single_bench.py --maps warehouse perlin cave --queries 10 --seeds 3 --workers 6
python single_bench.py --report results/single_bench.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path
from typing import ClassVar

import numpy as np
import shapely
import yaml
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
USAGE = os.path.dirname(HERE)
sys.path.insert(0, HERE)

RASTER = 0.05
PLANNERS = ["astar", "jps", "rrt", "rrtstar", "irrtstar", "prm", "cpp", "cpp_m15"]
CPP_MARGIN = {"cpp": 0.05, "cpp_m15": 0.15}
SAMPLING = {"rrt", "rrtstar", "irrtstar", "prm"}


# ---------------------------------------------------------------- maps
def map_yaml(name: str) -> tuple[str, float]:
    """World yaml text (one omni circle robot, collision_mode unobstructed) and robot radius."""
    if name == "warehouse":
        from mapf_eval import layout, world_yaml

        path = world_yaml(layout(), [(0, 0)], [(20, 12)])
        txt = Path(path).read_text()
        os.unlink(path)
        return txt, 0.3
    if name == "perlin":
        cfg = yaml.safe_load(
            Path(os.path.join(USAGE, "20path_planning/path_planning.yaml")).read_text()
        )
        r = 0.2
    elif name == "cave":
        cfg = yaml.safe_load(
            Path(os.path.join(USAGE, "10grid_map/grid_map.yaml")).read_text()
        )
        cfg["world"]["obstacle_map"] = os.path.join(
            os.path.dirname(USAGE), "irsim/world/map", cfg["world"]["obstacle_map"]
        )
        r = 0.5
    else:
        raise ValueError(name)
    cfg["world"]["collision_mode"] = "unobstructed"
    cfg["world"]["control_mode"] = "auto"
    cfg["robot"] = [
        {
            "kinematics": {"name": "omni"},
            "shape": {"name": "circle", "radius": r},
            "state": [1, 1, 0],
            "goal": [2, 2, 0],
            "vel_max": [1.5, 1.5],
            "vel_min": [-1.5, -1.5],
            "goal_threshold": 0.2,
        }
    ]
    return yaml.safe_dump(cfg), r


def make_env(name: str):
    import irsim

    txt, r = map_yaml(name)
    with tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", delete=False, dir=os.environ.get("TMPDIR")
    ) as f:
        f.write(txt)
    env = irsim.make(f.name, display=False, save_ani=False, seed=0)
    os.unlink(f.name)
    return env, r


def occupancy_raster(env_map):
    """Occupancy (bool, [x, y]) on a 0.05 m raster: ir-sim grid cells above 50 and obstacle geometries."""
    ox, oy = (float(v) for v in np.asarray(env_map.world_offset).flatten())
    nx, ny = round(env_map.width / RASTER), round(env_map.height / RASTER)
    xs = ox + (np.arange(nx) + 0.5) * RASTER
    ys = oy + (np.arange(ny) + 0.5) * RASTER
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    occ = np.zeros((nx, ny), bool)
    if env_map.grid is not None:
        gr = env_map.grid_resolution[0]
        gi = np.clip(((X - ox) / gr).astype(int), 0, env_map.grid.shape[0] - 1)
        gj = np.clip(((Y - oy) / gr).astype(int), 0, env_map.grid.shape[1] - 1)
        occ |= env_map.grid[gi, gj] > 50
    for o in env_map.obstacle_list:
        occ |= shapely.contains_xy(o._geometry, X, Y)
    return occ, (ox, oy)


def clearance_raster(env_map):
    """Distance (m) from each 0.05 m raster cell centre to the nearest obstacle or map edge."""
    occ, origin = occupancy_raster(env_map)
    occ = np.pad(occ, 1, constant_values=True)  # the map edge is an obstacle
    d = ndimage.distance_transform_edt(~occ)[1:-1, 1:-1] * RASTER - RASTER / 2
    return d, origin


def clear_at(D, origin, pts):
    ox, oy = origin
    i = np.clip(((pts[:, 0] - ox) / RASTER).astype(int), 0, D.shape[0] - 1)
    j = np.clip(((pts[:, 1] - oy) / RASTER).astype(int), 0, D.shape[1] - 1)
    return D[i, j]


def make_queries(name, n, seed=0):
    env, r = make_env(name)
    D, origin = clearance_raster(env.get_map(resolution=0.1))
    env.end(0)
    ok = r + 0.1 <= D
    lab, _ = ndimage.label(ok)
    rng = np.random.default_rng(seed)
    cand = np.argwhere(ok)
    diag = math.hypot(*D.shape) * RASTER
    out = []
    while len(out) < n:
        a, b = cand[rng.integers(len(cand))], cand[rng.integers(len(cand))]
        if (
            lab[tuple(a)] != lab[tuple(b)]
            or np.linalg.norm(a - b) * RASTER < 0.4 * diag
        ):
            continue

        def to_xy(c):
            return [
                round(origin[0] + (c[0] + 0.5) * RASTER, 2),
                round(origin[1] + (c[1] + 0.5) * RASTER, 2),
            ]

        out.append((to_xy(a), to_xy(b)))
    return out


# ---------------------------------------------------------------- planners
def build(planner, env, env_map, r):
    from irsim.lib.path_planners import (
        RRT,
        AStarPlanner,
        InformedRRTStar,
        JPSPlanner,
        PRMPlanner,
        RRTStar,
    )

    if planner == "astar":
        return AStarPlanner(env_map)
    if planner == "jps":
        return JPSPlanner(env_map)
    if planner == "rrt":
        return RRT(env_map, robot=env.robot, max_iter=5000)
    if planner == "rrtstar":
        return RRTStar(
            env_map,
            robot=env.robot,
            expand_dis=1.5,
            max_iter=5000,
            search_until_max_iter=False,
        )
    if planner == "irrtstar":
        return InformedRRTStar(env_map, robot=env.robot, max_iter=1500)
    if planner == "prm":
        return PRMPlanner(
            env_map, robot_radius=r, n_sample=500, n_knn=10, max_edge_len=5.0
        )
    if planner in CPP_MARGIN:
        return CppPlanner(env_map, r, CPP_MARGIN[planner])
    raise ValueError(planner)


class CppPlanner:
    """Our C++ planner (cpp/, module irplan): A* on the 0.05 m raster inflated by radius + margin, no corner cutting,
    line-of-sight shortcut. Inflation is done once per map and timed separately (prep_time)."""

    _occ: ClassVar[dict] = {}

    def __init__(self, env_map, r, margin):
        sys.path.insert(0, os.path.join(HERE, "cpp", "build"))
        import irplan

        key = id(env_map)
        if key not in CppPlanner._occ:
            CppPlanner._occ[key] = occupancy_raster(env_map)
        occ, (ox, oy) = CppPlanner._occ[key]
        t = time.perf_counter()
        self.pl = irplan.GridPlanner(
            occ.astype(np.uint8),
            res=RASTER,
            ox=ox,
            oy=oy,
            radius=r,
            margin=margin,
            connectivity=8,
            border_blocked=True,
        )
        self.prep_time = time.perf_counter() - t

    def planning(self, start, goal, show_animation=False):
        path, _info = self.pl.plan(
            (float(start[0]), float(start[1])), (float(goal[0]), float(goal[1])), True
        )
        return path.T if len(path) else None


def path_metrics(path, r, D, origin):
    seg = np.diff(path, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    length = float(seglen.sum())
    pts = [path[:1]]
    for p, s, L in zip(path[:-1], seg, seglen, strict=False):
        k = max(1, math.ceil(L / RASTER))
        pts.append(p + s * (np.arange(1, k + 1)[:, None] / k))
    pts = np.vstack(pts)
    cl = clear_at(D, origin, pts)
    m = seglen > 1e-9
    h = np.arctan2(seg[m, 1], seg[m, 0])
    turn = (
        float(np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi).sum())
        if len(h) > 1
        else 0.0
    )
    return {
        "length": round(length, 3),
        "min_clear": round(float(cl.min()), 3),
        "safe": bool(cl.min() >= r - RASTER),
        "turn_rad": round(turn, 2),
        "vertices": len(path),
    }


def execute(env, path, r, lookahead=0.15, trace=None):
    """Path tracker at 1 m/s: projects the robot on the path and aims 0.15 m ahead along it,
    so the follower adds little corner cutting; counts obstacle contact onsets.
    trace: optional list that receives the robot position at every step."""
    rob = env.robot
    rob.set_state([path[0, 0], path[0, 1], 0], init=True)
    rob.set_goal([path[-1, 0], path[-1, 1], 0], init=True)
    seg = np.diff(path, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    cum = np.r_[0, np.cumsum(seglen)]
    L = float(cum[-1])
    s_prog, contacts, prev = 0.0, 0, False
    t_max = 3 * L + 10
    dt = env.step_time

    def point_at(s):
        s = min(max(s, 0.0), L)
        i = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
        return path[i] + seg[i] * ((s - cum[i]) / seglen[i] if seglen[i] > 0 else 0.0)

    for step in range(int(t_max / dt)):
        pos = rob.state[:2, 0].astype(float)
        if trace is not None:
            trace.append(pos.copy())
        # projection, searched forward from the current progress only (no jumping across the path)
        best, best_s = 1e9, s_prog
        for i in range(np.searchsorted(cum, s_prog, side="right") - 1, len(seg)):
            if cum[i] > s_prog + 1.0:
                break
            if seglen[i] == 0:
                continue
            u = np.clip(np.dot(pos - path[i], seg[i]) / seglen[i] ** 2, 0, 1)
            dd = np.linalg.norm(path[i] + u * seg[i] - pos)
            if dd < best and cum[i] + u * seglen[i] >= s_prog:
                best, best_s = dd, cum[i] + u * seglen[i]
        s_prog = best_s
        d = point_at(s_prog + lookahead) - pos
        n = np.linalg.norm(d)
        v = d / n * min(1.0, 2 * (L - s_prog) + 2 * n) if n > 1e-6 else np.zeros(2)
        env.step([rob.vel_world2body(v.tolist())])
        now = (
            any(o.role == "obstacle" or o.role == "map" for o in rob.collision_obj)
            or rob.collision
        )
        contacts += int(now and not prev)
        prev = now
        if s_prog >= L - 1e-6 and np.linalg.norm(path[-1] - rob.state[:2, 0]) < 0.2:
            return {
                "arrived": True,
                "exec_time": round((step + 1) * dt, 1),
                "contacts": contacts,
            }
    return {"arrived": False, "exec_time": None, "contacts": contacts}


def execute_traj(env, path, r):
    """Execute and return (positions over time, contact onsets)."""
    trace = []
    res = execute(env, path, r, trace=trace)
    trace.append(env.robot.state[:2, 0].astype(float).copy())
    return np.array(trace), res["contacts"]


_CACHE = {}


def job(args):
    name, qi, start, goal, planner, seed, do_exec = args
    if name not in _CACHE:
        env, r = make_env(name)
        m = env.get_map(resolution=0.1)
        _CACHE[name] = (env, r, m, *clearance_raster(m))
    env, r, m, D, origin = _CACHE[name]
    random.seed(seed)
    np.random.seed(seed)
    from irsim.util import random as irand

    irand.set_seed(seed)
    pl = build(planner, env, m, r)
    prep = getattr(pl, "prep_time", None)
    t = time.perf_counter()
    try:
        kw = {"show_animation": False}
        if planner == "prm":
            kw["rng"] = np.random.default_rng(seed)
        out = pl.planning(np.array(start, float), np.array(goal, float), **kw)
        err = None
    except Exception as e:  # a crash is a result
        out, err = None, f"{type(e).__name__}: {e}"
    dt = time.perf_counter() - t
    row = {
        "map": name,
        "query": qi,
        "planner": planner,
        "seed": seed,
        "plan_time": round(dt, 4),
        "success": False,
        "error": err,
    }
    if prep is not None:
        row["prep_time"] = round(prep, 3)
    if out is not None and np.asarray(out).size >= 4:
        p = np.asarray(out, float)
        p = p.T if p.shape[0] == 2 and p.shape[1] != 2 else p
        if np.linalg.norm(p[0] - start) > np.linalg.norm(p[-1] - start):
            p = p[::-1]
        ends_ok = (
            np.linalg.norm(p[0] - start) < 0.3 and np.linalg.norm(p[-1] - goal) < 0.3
        )
        row.update(success=bool(ends_ok), **path_metrics(p, r, D, origin))
        if do_exec and ends_ok:
            row.update(execute(env, p, r))
        row["path"] = np.round(p, 3).tolist()
    return row


# ---------------------------------------------------------------- report
def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    best = {}
    for r in rows:
        if r["success"] and r["safe"]:
            k = (r["map"], r["query"])
            best[k] = min(best.get(k, 1e9), r["length"])
    print(
        "| map | planner | success | safe | plan time median (max) s | length / best safe | min clearance median m | turning rad | executed: arrived, contacts |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for mp in dict.fromkeys(r["map"] for r in rows):
        for pl in PLANNERS:
            R = [r for r in rows if r["map"] == mp and r["planner"] == pl]
            if not R:
                continue
            S = [r for r in R if r["success"]]
            safe = [r for r in S if r["safe"]]
            ratio = [
                r["length"] / best[(mp, r["query"])]
                for r in S
                if (mp, r["query"]) in best
            ]
            ex = [r for r in S if "arrived" in r]
            tm = [r["plan_time"] for r in R]
            fmt = (
                (lambda v: f"{v:.4f}")
                if np.median(tm) < 0.01
                else (lambda v: f"{v:.2f}")
            )
            cells = [
                f"{len(S)}/{len(R)}",
                f"{len(safe)}/{len(S)}",
                f"{fmt(np.median(tm))} ({fmt(max(tm))})",
            ]
            cells.append(f"{np.median(ratio):.3f}" if ratio else "-")
            if S:
                cells += [
                    f"{np.median([r['min_clear'] for r in S]):.2f}",
                    f"{np.median([r['turn_rad'] for r in S]):.1f}",
                    f"{sum(r['arrived'] for r in ex)}/{len(ex)}, {sum(r['contacts'] for r in ex)}",
                ]
            else:
                cells += ["-"] * 3
            print(f"| {mp} | {pl} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="+", default=["warehouse", "perlin", "cave"])
    ap.add_argument("--planners", nargs="+", default=PLANNERS)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--out", default=os.path.join(HERE, "results", "single_bench.jsonl")
    )
    ap.add_argument("--report")
    a = ap.parse_args()
    if a.report:
        report(a.report)
        sys.exit()
    jobs = []
    for mp in a.maps:
        qs = make_queries(mp, a.queries)
        for qi, (s, g) in enumerate(qs):
            for pl in a.planners:
                for sd in range(a.seeds if pl in SAMPLING else 1):
                    jobs.append((mp, qi, s, g, pl, sd, sd == 0))
    print(len(jobs), "jobs", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with Pool(a.workers, maxtasksperchild=40) as pool, open(a.out, "w") as f:
        for i, row in enumerate(pool.imap_unordered(job, jobs)):
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 20 == 0:
                print(
                    i,
                    row["map"],
                    row["planner"],
                    row["plan_time"],
                    row["success"],
                    flush=True,
                )
