"""Our C++ planner (cpp/, irplan) on the full MovingAI scenario files: cost must equal the published optimum."""

import os
import sys

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp", "build")
)
import irplan
from movingai_single import DATA, read_map, read_scen

maps = sys.argv[1:] or ["arena", "den312d", "lak303d", "ost003d"]
print(
    "| map | size | queries | cost = published (1e-3) | max abs error | unsolved | search time median / max ms | expanded median |"
)
print("|---|---|---|---|---|---|---|---|")
for mp in maps:
    blocked = read_map(f"{DATA}/maps/{mp}.map")
    pl = irplan.GridPlanner(
        blocked.astype(np.uint8),
        res=1.0,
        radius=0.0,
        margin=0.0,
        connectivity=8,
        border_blocked=False,
    )
    sc = read_scen(f"{DATA}/scen/{mp}.map.scen")
    err, ok, uns, ts, ex = [], 0, 0, [], []
    for s in sc:
        cost, cells, n, t = pl.plan_cells(s["sx"], s["sy"], s["gx"], s["gy"])
        if cost < 0:
            uns += 1
            continue
        e = abs(cost - s["opt"])
        err.append(e)
        ok += e < 1e-3
        ts.append(t * 1e3)
        ex.append(n)
    W, H = blocked.shape
    print(
        f"| {mp} | {W}x{H} | {len(sc)} | {ok}/{len(sc)} | {max(err):.2e} | {uns} | {np.median(ts):.3f} / {max(ts):.2f} | {int(np.median(ex))} |"
    )
