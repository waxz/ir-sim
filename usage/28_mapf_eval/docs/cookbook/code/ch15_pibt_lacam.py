"""Chapter 15: PIBT alone gets stuck; LaCAM on top of it completes. Uses the project's C++ module (cpp/build)."""

import os
import sys
from pathlib import Path

import numpy as np
from common import check

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "cpp", "build"))
DATA = os.environ.get("MAPF_DATA", "/mnt/disk-1/dev/planning_bench/data/mapf")


def load(mp, k, n):
    lines = Path(f"{DATA}/maps/{mp}.map").read_text().splitlines()
    H, W = int(lines[1].split()[1]), int(lines[2].split()[1])
    occ = ~np.array([[c in ".GS" for c in row[:W]] for row in lines[4 : 4 + H]]).T
    scen = (
        Path(f"{DATA}/scen/scen-random/{mp}-random-{k}.scen").read_text().splitlines()
    )
    sc = [line.split() for line in scen[1:]][:n]
    return (
        occ.astype(np.uint8),
        [(int(p[4]), int(p[5])) for p in sc],
        [(int(p[6]), int(p[7])) for p in sc],
    )


def main():
    print("Chapter 15: PIBT and LaCAM")
    try:
        import irplan
    except ImportError:
        print("  (build ../../cpp first: the C++ module irplan is needed)")
        return
    if not os.path.exists(f"{DATA}/maps/random-32-32-20.map"):
        print("  (MovingAI MAPF benchmark not found; set MAPF_DATA)")
        return
    print("  random-32-32-20, scenario 1, 5 s limit")
    print(
        "  | agents | PIBT: solved, s | LaCAM: solved, s, sum of loss / LB | plan valid |"
    )
    ok_all = True
    pibt_fail = False
    for n in (50, 100, 200, 300, 409):
        occ, S, G = load("random-32-32-20", 1, n)
        p = irplan.solve_mapf(occ, S, G, 5.0, 0, "pibt")
        lc = irplan.solve_mapf(occ, S, G, 5.0, 0, "lacam")
        pibt_fail |= not p["solved"]
        ok_all &= lc["solved"] and lc["valid"] == "ok"
        print(
            f"  | {n} | {p['solved']}, {p['seconds']:.3f} | {lc['solved']}, {lc['seconds']:.3f}, "
            f"{lc['sum_of_loss'] / lc['sum_of_loss_lb']:.3f} | {lc['valid']} |"
        )
    check("LaCAM solves every instance with a valid plan", ok_all)
    check("PIBT alone fails on some (it is incomplete)", pibt_fail)


if __name__ == "__main__":
    main()
