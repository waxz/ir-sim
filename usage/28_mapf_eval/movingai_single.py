"""
ir-sim single-robot grid planners on the MovingAI grid benchmark (Sturtevant 2012), against the published optimal
lengths in the .scen files (8-connected, diagonal cost sqrt(2), no corner cutting).

A reference A* with those rules checks that the benchmark is read correctly: it must match every published length.

python movingai_single.py --maps arena den312d lak303d ost003d --per-map 20 --workers 6
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

DATA = os.environ.get(
    "MOVINGAI_GRID", "/mnt/disk-1/dev/planning_bench/data/movingai_grid"
)
HERE = os.path.dirname(os.path.abspath(__file__))
SQ2 = math.sqrt(2)


def read_map(path):
    """Blocked mask indexed [x, y] (x = column, y = row as in the scen files)."""
    with open(path) as f:
        lines = f.read().splitlines()
    h = int(lines[1].split()[1])
    w = int(lines[2].split()[1])
    rows = lines[4 : 4 + h]
    free = np.array([[c in ".GS" for c in row[:w]] for row in rows], bool)  # [y, x]
    return ~free.T


def read_scen(path):
    out = []
    with open(path) as f:
        for line in f.read().splitlines()[1:]:
            p = line.split("\t") if "\t" in line else line.split()
            if len(p) < 9:
                continue
            out.append(
                {
                    "bucket": int(p[0]),
                    "sx": int(p[4]),
                    "sy": int(p[5]),
                    "gx": int(p[6]),
                    "gy": int(p[7]),
                    "opt": float(p[8]),
                }
            )
    return out


def ref_astar(blocked, s, g):
    """Octile A*, no corner cutting (MovingAI rules)."""
    W, H = blocked.shape

    def hfun(x, y):
        dx, dy = abs(x - g[0]), abs(y - g[1])
        return SQ2 * min(dx, dy) + abs(dx - dy)

    dist = {s: 0.0}
    open_ = [(hfun(*s), 0.0, s)]
    closed = set()
    while open_:
        _, d, c = heapq.heappop(open_)
        if c in closed:
            continue
        if c == g:
            return d
        closed.add(c)
        x, y = c
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < W and 0 <= ny < H) or blocked[nx, ny]:
                    continue
                if dx and dy and (blocked[x + dx, y] or blocked[x, y + dy]):
                    continue
                nd = d + (SQ2 if dx and dy else 1.0)
                if nd < dist.get((nx, ny), 1e18):
                    dist[(nx, ny)] = nd
                    heapq.heappush(open_, (nd + hfun(nx, ny), nd, (nx, ny)))
    return None


def path_check(blocked, path):
    """Length, and whether the path visits blocked cells or cuts a blocked corner (MovingAI rules)."""
    W, H = blocked.shape
    length, bad_cell, cut = 0.0, 0, 0
    P = np.rint(path).astype(int)
    for (x0, y0), (x1, y1) in itertools.pairwise(P):
        dx, dy = x1 - x0, y1 - y0
        length += math.hypot(dx, dy)
        if not (0 <= x1 < W and 0 <= y1 < H) or blocked[x1, y1]:
            bad_cell += 1
        elif (
            abs(dx) == 1
            and abs(dy) == 1
            and (blocked[x0 + dx, y0] or blocked[x0, y0 + dy])
        ):
            cut += 1
    return length, bad_cell, cut


def densify(path):
    """JPS returns jump points: expand to unit steps so cells and corners can be checked."""
    out = [path[0]]
    for a, b in itertools.pairwise(path):
        d = b - a
        n = round(np.abs(d).max())
        for k in range(1, n + 1):
            out.append(a + d * k / n)
    return np.array(out)


def job(args):
    mapname, sc, planners = args
    from irsim.lib.path_planners import AStarPlanner, JPSPlanner
    from irsim.world.map import Map

    blocked = read_map(os.path.join(DATA, "maps", mapname + ".map"))
    W, H = blocked.shape
    s, g = (sc["sx"], sc["sy"]), (sc["gx"], sc["gy"])
    row = {"map": mapname, "bucket": sc["bucket"], "opt": sc["opt"], "size": [W, H]}
    t = time.perf_counter()
    ref = ref_astar(blocked, s, g)
    row.update(ref=ref, ref_time=round(time.perf_counter() - t, 3))
    m = Map(width=W, height=H, resolution=1.0, grid=blocked.astype(float) * 100)
    for name in planners:
        pl = (AStarPlanner if name == "astar" else JPSPlanner)(m)
        t = time.perf_counter()
        try:
            out = pl.planning(
                np.array(s, float), np.array(g, float), show_animation=False
            )
        except Exception as e:
            out = None
            row[f"{name}_error"] = f"{type(e).__name__}: {e}"
        dt = time.perf_counter() - t
        r = {"time": round(dt, 3), "success": False}
        if out is not None and np.asarray(out).size >= 2:
            p = np.asarray(out, float).T[::-1]
            p = densify(p)
            ends = bool(np.allclose(p[0], s) and np.allclose(p[-1], g))
            L, bad, cut = path_check(blocked, p)
            r.update(
                success=ends,
                length=round(L, 4),
                ratio=round(L / sc["opt"], 4) if sc["opt"] > 0 else None,
                blocked_cells=bad,
                corner_cuts=cut,
            )
        row[name] = r
    return row


def pick(scen, n):
    """n scenarios spread evenly over the buckets (bucket = optimal length // 4)."""
    idx = np.linspace(0, len(scen) - 1, n).round().astype(int)
    return [scen[i] for i in idx]


def report(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    print(
        "| map | size | queries | reference A* = published | planner | success | median length / optimal | max | "
        "shorter than optimal | corner cuts (queries) | median time s (max) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for mp in dict.fromkeys(r["map"] for r in rows):
        R = [r for r in rows if r["map"] == mp]
        refok = sum(r["ref"] is not None and abs(r["ref"] - r["opt"]) < 1e-3 for r in R)
        for pl in ("astar", "jps"):
            X = [r[pl] for r in R if pl in r]
            if not X:
                continue
            S = [x for x in X if x["success"]]
            rat = [x["ratio"] for x in S if x["ratio"]]
            short = sum(x["ratio"] < 1 - 1e-6 for x in S if x["ratio"])
            cutq = sum(x["corner_cuts"] > 0 or x["blocked_cells"] > 0 for x in S)
            tm = [x["time"] for x in X]
            print(
                f"| {mp} | {R[0]['size'][0]}x{R[0]['size'][1]} | {len(R)} | {refok}/{len(R)} | {pl} | {len(S)}/{len(X)} | "
                f"{np.median(rat):.4f} | {max(rat):.4f} | {short} | {cutq} | {np.median(tm):.2f} ({max(tm):.1f}) |"
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--maps", nargs="+", default=["arena", "den312d", "lak303d", "ost003d"]
    )
    ap.add_argument("--per-map", type=int, default=20)
    ap.add_argument("--planners", nargs="+", default=["astar", "jps"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument(
        "--out", default=os.path.join(HERE, "results", "movingai_single.jsonl")
    )
    ap.add_argument("--report")
    a = ap.parse_args()
    if a.report:
        report(a.report)
        raise SystemExit
    jobs = [
        (mp, sc, a.planners)
        for mp in a.maps
        for sc in pick(
            read_scen(os.path.join(DATA, "scen", mp + ".map.scen")), a.per_map
        )
    ]
    print(len(jobs), "jobs", flush=True)
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        for row in pool.imap_unordered(job, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
