"""Chapter 4: BFS, Dijkstra, A*, weighted A*; heuristic quality measured by expansions; MovingAI check if present."""

import math
import os
from pathlib import Path

import numpy as np
from common import astar, check, octile, random_grid

DATA = os.environ.get(
    "MOVINGAI_GRID", "/mnt/disk-1/dev/planning_bench/data/movingai_grid"
)


def main():
    print("Chapter 4: search")
    b = random_grid(120, 120, 0.25, 7)
    s, g = (2, 2), (117, 117)
    b[s] = b[g] = False
    zero = lambda a, c: 0.0  # noqa: E731
    manh = lambda a, c: abs(a[0] - c[0]) + abs(a[1] - c[1])  # noqa: E731
    eucl = lambda a, c: math.hypot(a[0] - c[0], a[1] - c[1])  # noqa: E731
    rows = []
    for name, h, w in [
        ("Dijkstra (h = 0)", zero, 1),
        ("A*, Euclidean", eucl, 1),
        ("A*, octile", octile, 1),
        ("A*, Manhattan (inadmissible on 8-grid)", manh, 1),
        ("weighted A*, w = 2", octile, 2),
        ("weighted A*, w = 5", octile, 5),
    ]:
        cost, _path, exp = astar(b, s, g, h=h, w=w)
        rows.append((name, cost, exp))
    opt = rows[0][1]
    print("  | search | cost | / optimal | expansions |")
    for name, cost, exp in rows:
        print(f"  | {name} | {cost:.2f} | {cost / opt:.4f} | {exp} |")
    check(
        "A* with admissible heuristics is optimal",
        all(abs(c - opt) < 1e-9 for n, c, e in rows[1:3]),
    )
    check(
        "weighted A* cost <= w x optimal",
        rows[4][1] <= 2 * opt + 1e-9 and rows[5][1] <= 5 * opt + 1e-9,
    )
    check("better heuristic, fewer expansions", rows[2][2] <= rows[1][2] <= rows[0][2])

    # corner cutting changes the answer
    c1 = astar(b, s, g)[0]
    c2 = astar(b, s, g, corner_cutting=True)[0]
    print(
        f"  corner cutting allowed: cost {c2:.2f} vs {c1:.2f} without (shorter, and unsafe for a robot)"
    )
    check("corner cutting never longer", c2 <= c1 + 1e-9)

    # MovingAI published optima (if the benchmark is on disk)
    scen = os.path.join(DATA, "scen", "arena.map.scen")
    if os.path.exists(scen):
        lines = Path(os.path.join(DATA, "maps", "arena.map")).read_text().splitlines()
        H, W = int(lines[1].split()[1]), int(lines[2].split()[1])
        blk = ~np.array([[c in ".GS" for c in row[:W]] for row in lines[4 : 4 + H]]).T
        sc = [
            line.split()
            for line in Path(scen).read_text().splitlines()[1:]
            if line.strip()
        ]
        err = max(
            abs(
                astar(blk, (int(p[4]), int(p[5])), (int(p[6]), int(p[7])))[0]
                - float(p[8])
            )
            for p in sc
        )
        print(
            f"  MovingAI arena: {len(sc)} published optima reproduced, max error {err:.1e}"
        )
        check("MovingAI optimal lengths", err < 1e-3)
    else:
        print(
            "  (MovingAI data not found; set MOVINGAI_GRID to check published optima)"
        )


if __name__ == "__main__":
    main()
