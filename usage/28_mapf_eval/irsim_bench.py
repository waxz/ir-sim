"""ir-sim's own example scenes, run with ir-sim's methods and with ours; metrics and ir-sim-rendered animations.

Scenes (unchanged from ir-sim's usage/ folder except where noted):
  planning   usage/20path_planning/path_planning.yaml: one diff-drive robot (r 0.2 m) on a Perlin map. ir-sim's six
             planners with the settings of its example scripts, and ours. Each path is driven by the same diff-drive
             path follower in ir-sim.
  circle10   usage/11collision_avoidance/collision_avoidance.yaml: 10 diff-drive robots swap across a circle.
             ir-sim: its RVO behaviour (loop off). Ours: LaCAM + LNS on a grid (cell_size: 0.833 m), time-indexed
             diff-drive tracking at 0.8 m/s (RVO's limit is 1 m/s).
  orca200    usage/19orca_world/orca_behavior_world.yaml: 200 omni robots (r 1 m) swap across a 140 m circle.
             ir-sim: its ORCA group behaviour. Ours: LaCAM + LNS on a grid (cell_size: 3.05 m), time-indexed tracking
             at ORCA's 2 m/s.
Changed everywhere: collision_mode 'unobstructed' (contacts are counted, not prevented), loop off.

python irsim_bench.py planning|circle10|orca200|compare|report|all [--no-gif]
"""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
USAGE = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "cpp" / "build"))
OUT = HERE / "docs" / "media" / "irsim_bench"
RES = HERE / "results" / "irsim_bench.jsonl"
DPI = 55


def make(cfg, gif):
    import irsim

    with tempfile.NamedTemporaryFile(
        "w", suffix=".yaml", delete=False, dir=os.environ.get("TMPDIR")
    ) as f:
        yaml.safe_dump(cfg, f)
    env = irsim.make(f.name, display=False, save_ani=gif, seed=0)
    os.unlink(f.name)
    return env


def finish(env, gif, name):
    if not gif:
        env.end(0)
        return
    env.end(0, ani_name=name)
    src = Path(sys.path[0]) / "animation" / f"{name}.gif"
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), OUT / f"{name}.gif")
    shutil.rmtree(Path(sys.path[0]) / "animation", ignore_errors=True)


def to_diff(theta, v_xy, vmax, wmax):
    """World-frame desired velocity -> (v, omega) for a diff-drive robot: turn towards it, drive with the
    component along the heading."""
    s = float(np.hypot(*v_xy))
    if s < 1e-6:
        return np.array([[0.0], [0.0]])
    a = (math.atan2(v_xy[1], v_xy[0]) - theta + math.pi) % (2 * math.pi) - math.pi
    w = float(np.clip(3.0 * a, -wmax, wmax))
    v = float(np.clip(s * max(0.0, math.cos(a)), 0.0, vmax))
    return np.array([[v], [w]])


def record(name, **kw):
    RES.parent.mkdir(parents=True, exist_ok=True)
    with RES.open("a") as f:
        f.write(json.dumps({"scene": name, **kw}) + "\n")
    print(json.dumps({"scene": name, **kw}), flush=True)


# ------------------------------------------------------------------ scene 1: single-robot planning
def scene_planning(gif):
    from single_bench import RASTER, clear_at, clearance_raster, occupancy_raster

    from irsim.lib.path_planners import (
        RRT,
        AStarPlanner,
        InformedRRTStar,
        JPSPlanner,
        PRMPlanner,
        RRTStar,
    )

    base = yaml.safe_load(
        (USAGE / "20path_planning" / "path_planning.yaml").read_text()
    )
    base["world"]["collision_mode"] = "unobstructed"
    rob = base["robot"][0]
    rob.pop("behavior", None)
    r = rob["shape"]["radius"]
    rob["plot"] = {"show_trajectory": True, "traj_color": "#257de0", "show_goal": True}

    def planners(env):
        import irplan

        occ, (ox, oy) = occupancy_raster(env.get_map(resolution=0.1))
        gp = irplan.GridPlanner(
            occ.astype(np.uint8), res=RASTER, ox=ox, oy=oy, radius=r, margin=0.15
        )
        m1, m2 = env.get_map(resolution=0.1), env.get_map(resolution=0.2)
        return {
            "ir-sim A*": lambda s, g: AStarPlanner(m2).planning(
                s, g, show_animation=False
            ),
            "ir-sim JPS": lambda s, g: JPSPlanner(m2).planning(
                s, g, show_animation=False
            ),
            "ir-sim RRT": lambda s, g: RRT(
                m1, robot=env.robot, expand_dis=1.5, max_iter=5000
            ).planning(s, g, show_animation=False),
            "ir-sim RRT*": lambda s, g: RRTStar(
                m1,
                robot=env.robot,
                expand_dis=1.5,
                max_iter=5000,
                search_until_max_iter=False,
            ).planning(s, g, show_animation=False),
            "ir-sim Informed RRT*": lambda s, g: InformedRRTStar(
                m1,
                robot=env.robot,
                expand_dis=1.5,
                max_iter=5000,
                search_until_max_iter=True,
            ).planning(s, g, show_animation=False),
            "ir-sim PRM": lambda s, g: PRMPlanner(
                m1, robot_radius=r, n_sample=500, n_knn=10, max_edge_len=5.0
            ).planning(s, g, show_animation=False),
            "ours (irplan)": lambda s, g: (
                gp.plan((float(s[0]), float(s[1])), (float(g[0]), float(g[1])), True)[
                    0
                ].T
            ),
        }

    env0 = make(base, False)
    D, origin = clearance_raster(env0.get_map(resolution=0.1))
    names = list(planners(env0))
    env0.end(0)
    for name in names:
        import random

        random.seed(0)
        np.random.seed(0)
        env = make(base, gif)
        s = env.robot.state[:2, 0].copy()
        g = env.robot.goal[:2, 0].copy()
        t0 = time.perf_counter()
        out = planners(env)[name](s, g)
        pt = time.perf_counter() - t0
        if out is None or np.asarray(out).size < 4:
            record("planning", method=name, plan_time_s=round(pt, 3), success=False)
            finish(env, gif, f"planning_{tag(name)}")
            continue
        p = np.asarray(out, float)
        p = p.T if p.shape[0] == 2 and p.shape[1] != 2 else p
        if np.linalg.norm(p[0] - s) > np.linalg.norm(p[-1] - s):
            p = p[::-1]
        seg = np.diff(p, axis=0)
        length = float(np.linalg.norm(seg, axis=1).sum())
        dense = np.vstack(
            [p[0]]
            + [
                a + (b - a) * k / max(1, int(np.ceil(np.linalg.norm(b - a) / 0.05)))
                for a, b in itertools.pairwise(p)
                for k in range(
                    1, max(1, int(np.ceil(np.linalg.norm(b - a) / 0.05))) + 1
                )
            ]
        )
        min_clear = float(clear_at(D, origin, dense).min())
        if gif:
            env.draw_trajectory(p.T, traj_type="--", color="#666666", linewidth=1.2)
        res = follow_diff(env, p, gif)
        record(
            "planning",
            method=name,
            plan_time_s=round(pt, 3),
            success=True,
            length_m=round(length, 2),
            min_clear_m=round(min_clear, 3),
            safe=bool(min_clear >= r),
            **res,
        )
        finish(env, gif, f"planning_{tag(name)}")


def tag(name):
    name = name.lower().replace("*", "star")
    t = "".join(c if c.isalnum() else "_" for c in name)
    while "__" in t:
        t = t.replace("__", "_")
    return t.strip("_")


def follow_diff(env, path, gif, speed=1.0, lookahead=0.3, render_every=4):
    """Diff-drive path follower (projection + lookahead), counts obstacle contact onsets."""
    rob = env.robot
    seg = np.diff(path, axis=0)
    seglen = np.linalg.norm(seg, axis=1)
    cum = np.r_[0, np.cumsum(seglen)]
    L = float(cum[-1])
    s_prog, contacts, prev = 0.0, 0, False
    vmax, wmax = float(rob.vel_max[0, 0]), float(rob.vel_max[1, 0])

    def point_at(sv):
        sv = min(max(sv, 0.0), L)
        i = min(np.searchsorted(cum, sv, side="right") - 1, len(seg) - 1)
        return path[i] + seg[i] * ((sv - cum[i]) / seglen[i] if seglen[i] > 0 else 0.0)

    for step in range(int((3 * L + 20) / env.step_time)):
        pos = rob.state[:2, 0].astype(float)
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
        n = float(np.linalg.norm(d))
        v_xy = d / n * min(speed, 2 * (L - s_prog) + 2 * n) if n > 1e-6 else np.zeros(2)
        env.step([to_diff(float(rob.state[2, 0]), v_xy, vmax, wmax)])
        if gif and step % render_every == 0:
            env.render(0, figure_kwargs={"dpi": DPI})
        now = (
            any(o.role == "obstacle" or o.role == "map" for o in rob.collision_obj)
            or rob.collision
        )
        contacts += int(now and not prev)
        prev = now
        if s_prog >= L - 1e-6 and np.linalg.norm(path[-1] - rob.state[:2, 0]) < 0.2:
            if gif:
                env.render(0, figure_kwargs={"dpi": DPI})
            return {
                "arrived": True,
                "exec_time_s": round((step + 1) * env.step_time, 1),
                "contacts": contacts,
            }
    return {"arrived": False, "exec_time_s": None, "contacts": contacts}


# ------------------------------------------------------------------ multi-robot scenes
def run_multi(env, actions, t_max, gif, render_every, radius_of, done_tol):
    """Step until all robots are at their goals; returns metrics. actions(t) -> list of actions or None (behaviours)."""
    robots = env.robot_list
    n = len(robots)
    goals = np.array([r.goal[:2, 0] for r in robots], float)
    radii = np.array([radius_of(r) for r in robots])
    arrive = [None] * n
    rr_prev, rr_events, min_sep = set(), 0, math.inf
    ro_prev, ro_events = set(), 0
    t0 = time.perf_counter()
    steps = int(t_max / env.step_time)
    for k in range(steps):
        t = k * env.step_time
        a = actions(t)
        env.step(a) if a is not None else env.step()
        if gif and k % render_every == 0:
            env.render(0, figure_kwargs={"dpi": DPI})
        P = np.array([r.state[:2, 0] for r in robots], float)
        D = np.linalg.norm(P[:, None] - P[None], axis=-1) - radii[:, None] - radii[None]
        np.fill_diagonal(D, np.inf)
        min_sep = min(min_sep, float(D.min()))
        now = {(i, j) for i, j in zip(*np.where(D < 0), strict=True) if i < j}
        rr_events += len(now - rr_prev)
        rr_prev = now
        ro = {
            (i, id(o))
            for i, r in enumerate(robots)
            for o in r.collision_obj
            if o.role == "obstacle"
        }
        ro_events += len(ro - ro_prev)
        ro_prev = ro
        for i in range(n):
            dgo = np.linalg.norm(P[i] - goals[i])
            if arrive[i] is None and dgo < done_tol:
                arrive[i] = t + env.step_time
            elif arrive[i] is not None and dgo > 2 * done_tol:
                arrive[i] = None
        if all(x is not None for x in arrive):
            break
    if gif:
        env.render(0, figure_kwargs={"dpi": DPI})
    arrived = sum(x is not None for x in arrive)
    return {
        "robots": n,
        "arrived": arrived,
        "success": arrived == n and rr_events == 0 and ro_events == 0,
        "makespan_s": round(max(x for x in arrive if x is not None), 1)
        if arrived
        else None,
        "mean_arrival_s": round(float(np.mean([x for x in arrive if x is not None])), 1)
        if arrived
        else None,
        "robot_contacts": rr_events,
        "obstacle_contacts": ro_events,
        "min_gap_m": round(min_sep, 3),
        "sim_wall_s": round(time.perf_counter() - t0, 1),
    }


def grid_plan(env, cell, radius, time_limit=2.0):
    """MAPF on a grid of `cell` metres over the world (no static obstacles in these scenes): snap starts and goals to
    cells, plan with LaCAM + swap + LNS (SIPP, sum of costs), return world-frame waypoints per robot."""
    import irplan

    w = env._world
    ox, oy = float(w.offset[0]), float(w.offset[1])
    W, H = round(w.width / cell), round(w.height / cell)
    occ = np.zeros((W, H), np.uint8)
    robots = env.robot_list

    def snap(p):
        return (
            int(np.clip((p[0] - ox) // cell, 0, W - 1)),
            int(np.clip((p[1] - oy) // cell, 0, H - 1)),
        )

    S = [snap(r.state[:2, 0]) for r in robots]
    G = [snap(r.goal[:2, 0]) for r in robots]
    assert len(set(S)) == len(S), "two robots start in one cell: use a finer grid"
    assert len(set(G)) == len(G), "two goals in one cell: use a finer grid"
    t0 = time.perf_counter()
    d = irplan.solve_mapf(occ, S, G, time_limit, 0, "lacam_swap_lnssipp")
    pt = time.perf_counter() - t0
    assert d["valid"] == "ok", d
    plan = d["plan"]

    def centre(c):
        return np.array([ox + (c[0] + 0.5) * cell, oy + (c[1] + 0.5) * cell])

    # the plan separates robots only at cell centres: first move every robot to the centre of its own start cell
    # (it starts inside that cell), follow the plan, then move inside the goal cell to the exact goal
    paths = []
    for a, r in enumerate(robots):
        pts = [r.state[:2, 0].astype(float)] + [
            centre(plan[t, a]) for t in range(plan.shape[0])
        ]
        pts.append(r.goal[:2, 0].astype(float))
        paths.append(np.array(pts))
    return paths, {
        "plan_time_s": round(pt, 2),
        "grid": [W, H],
        "cell_m": cell,
        "makespan_steps": int(d["makespan"]),
        "sum_of_costs_steps": int(d["sum_of_costs"]),
    }


def cell_size(world, radius, margin=0.15):
    """Smallest cell that keeps bodies apart in grid MAPF. Following moves are legal there: at a turn, leader and
    follower are diagonal mid-step, cell / sqrt(2) apart, which must be at least 2 r + margin. Rounded up so that the
    world is a whole number of cells."""
    cmin = math.sqrt(2) * (2 * radius + margin)
    return world / math.floor(world / cmin)


def tracker(env, paths, tau, kinematics):
    robots = env.robot_list

    def actions(t):
        out = []
        for r, p in zip(robots, paths, strict=True):
            sidx = t / tau
            i = int(np.floor(sidx))
            if i >= len(p) - 1:
                ref, ff = p[-1], np.zeros(2)
            else:
                a = sidx - i
                ref = (1 - a) * p[i] + a * p[i + 1]
                ff = (p[i + 1] - p[i]) / tau
            pos = r.state[:2, 0].astype(float)
            v = ff + 2.0 * (ref - pos)
            vmax = float(r.vel_max[0, 0])
            sp = float(np.linalg.norm(v))
            if sp > vmax:
                v = v / sp * vmax
            if kinematics == "diff":
                out.append(
                    to_diff(float(r.state[2, 0]), v, vmax, float(r.vel_max[1, 0]))
                )
            else:
                out.append(r.vel_world2body(v.tolist()))
        return out

    return actions


def scene_circle10(gif):
    base = yaml.safe_load(
        (USAGE / "11collision_avoidance" / "collision_avoidance.yaml").read_text()
    )
    base["world"]["collision_mode"] = "unobstructed"
    rb = base["robot"][0]
    rb["behavior"]["loop"] = False
    # ir-sim, RVO
    env = make(base, gif)
    res = run_multi(env, lambda t: None, 60, gif, 2, lambda r: r.radius, 0.25)
    record("circle10", method="ir-sim RVO", **res)
    finish(env, gif, "circle10_irsim_rvo")
    # ours
    cfg = json.loads(json.dumps(base))
    cfg["robot"][0].pop("behavior")
    env = make(cfg, gif)
    cell = cell_size(10.0, 0.2)
    paths, info = grid_plan(env, cell, 0.2)
    res = run_multi(
        env,
        tracker(env, paths, cell / 0.8, "diff"),
        60,
        gif,
        2,
        lambda r: r.radius,
        0.25,
    )
    record("circle10", method=f"ours (LaCAM + LNS, {cell:.3f} m grid)", **info, **res)
    finish(env, gif, "circle10_ours")


def scene_orca200(gif):
    base = yaml.safe_load(
        (USAGE / "19orca_world" / "orca_behavior_world.yaml").read_text()
    )
    base["world"]["collision_mode"] = "unobstructed"
    base["robot"][0].get("plot", {})["show_trajectory"] = False
    # ir-sim saves a frame only on its sampling clock: render every step and let sample_time (1.4 s) pick frames
    base["world"]["sample_time"] = 1.4
    env = make(base, gif)
    res = run_multi(env, lambda t: None, 400, gif, 1, lambda r: r.radius, 0.5)
    record("orca200", method="ir-sim ORCA", **res)
    finish(env, gif, "orca200_irsim_orca")
    cfg = json.loads(json.dumps(base))
    cfg["robot"][0].pop("group_behavior")
    env = make(cfg, gif)
    cell = cell_size(290.0, 1.0)
    paths, info = grid_plan(env, cell, 1.0)
    res = run_multi(
        env,
        tracker(env, paths, cell / 2.0, "omni"),
        400,
        gif,
        1,
        lambda r: r.radius,
        0.5,
    )
    record("orca200", method=f"ours (LaCAM + LNS, {cell:.3f} m grid)", **info, **res)
    finish(env, gif, "orca200_ours")


# ------------------------------------------------------------------ side-by-side animations and the report
def side_by_side(names, titles, out_name, height=360):
    """Frame-aligned montage of ir-sim GIFs (the shorter ones hold their last frame)."""
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
    seqs = []
    for n in names:
        im = Image.open(OUT / f"{n}.gif")
        fr = []
        for k in range(im.n_frames):
            im.seek(k)
            f = im.convert("RGB")
            fr.append(f.resize((round(f.width * height / f.height), height)))
        seqs.append(fr)
    T = max(len(q) for q in seqs)
    W = sum(q[0].width for q in seqs)
    frames = []
    for k in range(T):
        canvas = Image.new("RGB", (W, height + 24), (255, 255, 255))
        x = 0
        draw = ImageDraw.Draw(canvas)
        for q, title in zip(seqs, titles, strict=True):
            f = q[min(k, len(q) - 1)]
            canvas.paste(f, (x, 24))
            draw.text((x + 8, 4), title, fill=(25, 25, 25), font=font)
            x += f.width
        frames.append(canvas.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
    frames[0].save(
        OUT / f"{out_name}.gif",
        save_all=True,
        append_images=frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )


def report():
    latest = {}
    for line in RES.read_text().splitlines():  # the latest run of each (scene, method)
        r = json.loads(line)
        latest[(r["scene"], r["method"])] = r
    rows = list(latest.values())
    L = [
        "# ir-sim's own scenes: ir-sim's methods against ours",
        "",
        "Generated by [`irsim_bench.py`](https://github.com/waxz/path-planner-dev/blob/main/irsim_bench.py). Scenes are ir-sim's example files, changed only where stated:",
        "`collision_mode: unobstructed` (contacts are counted, not prevented) and `loop: false`. Animations are rendered",
        "by ir-sim itself.",
        "",
    ]
    P = [r for r in rows if r["scene"] == "planning"]
    if P:
        L += [
            "## 1. One robot: `usage/20path_planning/path_planning.yaml`",
            "",
            "Diff-drive robot, radius 0.2 m, Perlin map. ir-sim's six planners with the settings of its example scripts;",
            "ours with a 0.15 m margin. Every path is driven by the same diff-drive path follower.",
            "",
            "| planner | plan time | length | min clearance | keeps the radius | driven: arrived, time, contacts |",
            "|---|---|---|---|---|---|",
        ]
        for r in P:
            if not r.get("success"):
                L.append(f"| {r['method']} | {r['plan_time_s']} s | no path | | | |")
                continue
            L.append(
                f"| {r['method']} | {r['plan_time_s']} s | {r['length_m']} m | {r['min_clear_m']} m | "
                f"{'yes' if r['safe'] else 'no'} | {r['arrived']}, {r['exec_time_s']} s, {r['contacts']} |"
            )
        L += [
            "",
            "Notes. Our planning time includes building the 0.05 m raster and inflating it. ir-sim's RRT and RRT* give",
            "the same path here: with the example's `connect_circle_dist: 0.5`, RRT*'s rewiring radius",
            "0.5 * sqrt(log n / n) falls below 0.05 m after a few hundred nodes, so it never rewires.",
            "",
            "![planning](../media/irsim_bench/planning_compare.gif)",
            "",
        ]
    for scene, title, note in (
        (
            "circle10",
            "Ten diff-drive robots swap across a circle: `usage/11collision_avoidance/collision_avoidance.yaml`",
            "ir-sim: its RVO behaviour. Ours: LaCAM + LNS on a grid sized for the robots' bodies, time-indexed tracking.",
        ),
        (
            "orca200",
            "200 robots swap across a 140 m circle: `usage/19orca_world/orca_behavior_world.yaml`",
            "ir-sim: its ORCA group behaviour. Ours: LaCAM + LNS on a grid, time-indexed tracking at ORCA's 2 m/s.",
        ),
    ):
        R = [r for r in rows if r["scene"] == scene]
        if not R:
            continue
        L += [
            f"## {title}",
            "",
            note,
            "",
            "| method | arrived | last arrival | mean arrival | robot contacts | smallest gap | planning time |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in R:
            L.append(
                f"| {r['method']} | {r['arrived']}/{r['robots']} | {r['makespan_s']} s | {r['mean_arrival_s']} s | "
                f"{r['robot_contacts']} | {r['min_gap_m']} m | {r.get('plan_time_s', 'online')} "
                f"{'s' if 'plan_time_s' in r else ''} |"
            )
        L += ["", f"![{scene}](../media/irsim_bench/{scene}_compare.gif)", ""]
    L += [
        "## How the grid is sized for real robots",
        "",
        "Grid MAPF allows a robot to follow another into the cell it is leaving. With bodies, at a turn the two are",
        "diagonal mid-step, cell / sqrt(2) apart. The cell must therefore be at least sqrt(2) (2 r + margin); here the",
        "margin is 0.15 m (`cell_size`). With 0.5 m cells for 0.2 m robots, our first runs had 9 contacts; with the",
        "start and goal moves inside their own cells and 0.833 m cells, none.",
        "",
    ]
    (HERE / "docs" / "reports" / "irsim_bench.md").write_text("\n".join(L) + "\n")
    print("report written")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    gif = "--no-gif" not in sys.argv
    if what in ("planning", "all"):
        scene_planning(gif)
    if what in ("circle10", "all"):
        scene_circle10(gif)
    if what in ("orca200", "all"):
        scene_orca200(gif)
    if what in ("compare", "all") and gif:
        side_by_side(
            [
                "planning_ir_sim_astar",
                "planning_ir_sim_rrtstar",
                "planning_ours_irplan",
            ],
            ["ir-sim A*", "ir-sim RRT*", "ours (irplan)"],
            "planning_compare",
        )
        side_by_side(
            ["circle10_irsim_rvo", "circle10_ours"],
            ["ir-sim RVO", "ours: LaCAM + LNS"],
            "circle10_compare",
        )
        side_by_side(
            ["orca200_irsim_orca", "orca200_ours"],
            ["ir-sim ORCA", "ours: LaCAM + LNS"],
            "orca200_compare",
        )
    if what in ("report", "all"):
        report()
