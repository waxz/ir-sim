"""Our MAPF planners (prioritized planning, CP-SAT) vs lacam3 on the MovingAI MAPF benchmark, same metric:
sum-of-loss / LB, LB = sum of shortest-path lengths (lacam3's definition)."""

import os
import subprocess
import sys
import time
from pathlib import Path

from mapf_core import bfs_dist, conflicts, plan_cpsat, plan_prioritized, soc
from movingai_single import read_map
from run_lacam3 import BIN, DATA, SOLVERS, TMP

mp, k = "random-32-32-20", 1
occ = read_map(f"{DATA}/maps/{mp}.map")  # [x, y]
lines = (
    Path(f"{DATA}/scen/scen-random/{mp}-random-{k}.scen").read_text().splitlines()[1:]
)
S = [(int(line.split()[4]), int(line.split()[5])) for line in lines]
G = [(int(line.split()[6]), int(line.split()[7])) for line in lines]
print(
    "Ours (PP, CP-SAT) are scored as sum of costs until final arrival (SoC); lacam3 is shown on both metrics."
)
print(
    "| agents | LB | lacam3 10 s: SoC/LB (SoL/LB), first sol ms | PP: SoC/LB, time s | CP-SAT 60 s: SoC/LB, time s, optimal |"
)
print("|---|---|---|---|---|")
for n in [int(v) for v in sys.argv[1:]] or [25, 50, 100, 200, 409]:
    s, g = S[:n], G[:n]
    lb = sum(int(bfs_dist(occ, a)[b]) for a, b in zip(s, g, strict=False))
    out = os.path.join(TMP, "l3.txt")
    subprocess.run(
        [
            BIN,
            "-m",
            f"{DATA}/maps/{mp}.map",
            "-i",
            f"{DATA}/scen/scen-random/{mp}-random-{k}.scen",
            "-N",
            str(n),
            "-t",
            "10",
            "-s",
            "1",
            "-o",
            out,
            *SOLVERS["lacam3"],
        ],
        capture_output=True,
    )
    R = dict(
        line.strip().split("=", 1)
        for line in Path(out).read_text().splitlines()
        if "=" in line
    )
    l3 = (
        f"{int(R['soc']) / lb:.3f} ({int(R['sum_of_loss']) / lb:.3f}), {R['comp_time_initial_solution']}"
        if R.get("solved") == "1"
        else "unsolved"
    )
    assert int(R["sum_of_loss_lb"]) == lb, (R["sum_of_loss_lb"], lb)
    t = time.perf_counter()
    pp = plan_prioritized(occ, s, g)
    tp = time.perf_counter() - t
    ppc = (
        f"{soc(pp, g) / lb:.3f}, {tp:.2f}"
        if pp and conflicts(pp) == (0, 0)
        else f"failed, {tp:.2f}"
    )
    if n <= 50:
        t = time.perf_counter()
        cp, info = plan_cpsat(occ, s, g, time_limit=60.0)
        tc = time.perf_counter() - t
        cpc = (
            f"{soc(cp, g) / lb:.3f}, {tc:.1f}, {info.get('optimal')}"
            if cp
            else f"none, {tc:.1f}"
        )
    else:
        cpc = "not run"
    print(f"| {n} | {lb} | {l3} | {ppc} | {cpc} |", flush=True)
