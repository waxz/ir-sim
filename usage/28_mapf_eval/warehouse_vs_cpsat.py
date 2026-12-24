"""Our C++ MAPF modes against CP-SAT on the warehouse of the case study (CP-SAT sums of costs from
results/scale_plan.jsonl, 60 s, 8 workers). Same instances (mapf_core.random_instance), same metric (sum of costs)."""

import json
import os
import sys
from pathlib import Path

import numpy as np
from mapf_core import random_instance, warehouse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "cpp", "build"))
import irplan  # noqa: E402

MODES = sys.argv[1:] or ["lacam_swap", "lacam_swap_lns"]
cp = {}
for line in Path(HERE, "results", "scale_plan.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r.get("cp_ok"):
        cp[(r["n"], r["seed"])] = (r["cp_soc"], r.get("cp_optimal"), r.get("cp_bound"))
occ = warehouse().T
print(
    "| robots | seed | LB | CP-SAT 60 s (proved optimal) | " + " | ".join(MODES) + " |"
)
print("|" + "---|" * (4 + len(MODES)))
ratios = {m: [] for m in MODES}
for (n, sd), (c, opt, _bound) in sorted(cp.items()):
    s, g = random_instance(occ, n, sd)
    s = [tuple(map(int, x)) for x in s]
    g = [tuple(map(int, x)) for x in g]
    cells = []
    for m in MODES:
        d = irplan.solve_mapf(occ.astype(np.uint8), s, g, 10.0, 0, m)
        assert d["valid"] == "ok", (n, sd, m, d["valid"])
        cells.append(str(d["sum_of_costs"]))
        ratios[m].append(d["sum_of_costs"] / c)
    print(
        f"| {n} | {sd} | {d['sum_of_loss_lb']} | {c} ({'yes' if opt else 'no'}) | "
        + " | ".join(cells)
        + " |"
    )
for m in MODES:
    print(
        f"  {m}: sum of costs / CP-SAT, median {np.median(ratios[m]):.3f}, max {max(ratios[m]):.3f}"
    )
