"""
Reproduce published lacam3 results (Okumura, "Engineering LaCAM*", AAMAS 2024, arXiv 2308.04292) with the repo's own
option sets (scripts/config/exp_all/{baseline,lacam3}.yaml and exp_top/{lacam2,lacam3}.yaml). Runs are sequential, as
in the paper.

python run_lacam3.py all      # Sec. 8.1: random-32-32-20, 409 agents, 25 instances, 10 s, baseline vs lacam3
python run_lacam3.py top      # Sec. 8.2: 32 maps, max agents (<= 1000), 30 s, lacam2 vs lacam3
python run_lacam3.py report
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

# benchmark data (data/mapf) and the lacam3 build (ext/lacam3/build/main); see README "Setup"
ROOT = os.environ.get("PLANNING_BENCH", "/mnt/disk-1/dev/planning_bench")
BIN = f"{ROOT}/ext/lacam3/build/main"
DATA = f"{ROOT}/data/mapf"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "lacam3.jsonl")
TMP = os.environ.get("TMPDIR", "/tmp")

COMMON3 = [
    "--checkpoints-duration",
    "1",
    "--pibt-num",
    "10",
    "--random-insert-prob1",
    "0.001",
    "--random-insert-prob2",
    "0.01",
    "--scatter-margin",
    "10",
    "--refiner-num",
    "4",
]
SOLVERS = {
    # exp_all/baseline.yaml: original LaCAM* settings
    "baseline": [
        "--checkpoints-duration",
        "1",
        "--pibt-num",
        "1",
        "--random-insert-prob1",
        "0.001",
        "--random-insert-prob2",
        "0.0",
        "--no-scatter",
        "--no-refiner",
        "--no-multi-thread",
    ],
    "lacam3": COMMON3,
    # exp_top/lacam2.yaml
    "lacam2": [
        "--checkpoints-duration",
        "1",
        "--no-multi-thread",
        "--no-scatter",
        "--no-refiner",
        "--pibt-num",
        "1",
        "--random-insert-prob1",
        "0.001",
        "--random-insert-prob2",
        "0.0",
    ],
    # exp_top/lacam3.yaml; its "--recursive-time-out" is not a flag of the binary, the binary has --recursive-time-limit
    "lacam3_top": [*COMMON3, "--recursive-rate", "0.2", "--recursive-time-limit", "1"],
}
TOP_MAPS = [
    "Berlin_1_256",
    "Boston_0_256",
    "brc202d",
    "Paris_1_256",
    "den312d",
    "den520d",
    "empty-16-16",
    "empty-32-32",
    "empty-48-48",
    "empty-8-8",
    "ht_chantry",
    "ht_mansion_n",
    "lak303d",
    "lt_gallowstemplar_n",
    "maze-128-128-10",
    "maze-128-128-2",
    "maze-32-32-2",
    "maze-32-32-4",
    "orz900d",
    "ost003d",
    "random-32-32-10",
    "random-32-32-20",
    "random-64-64-10",
    "random-64-64-20",
    "room-32-32-4",
    "room-64-64-16",
    "room-64-64-8",
    "w_woundedcoast",
    "warehouse-10-20-10-2-1",
    "warehouse-10-20-10-2-2",
    "warehouse-20-40-10-2-1",
    "warehouse-20-40-10-2-2",
]


def n_agents(scen, cap=1000):
    with open(scen) as f:
        return min(sum(1 for _ in f) - 1, cap)


def run(exp, solver, mp, k, t, seed=1):
    scen = f"{DATA}/scen/scen-random/{mp}-random-{k}.scen"
    n = n_agents(scen)
    out = os.path.join(TMP, f"lacam3_{exp}_{solver}_{mp}_{k}.txt")
    cmd = [
        BIN,
        "-m",
        f"{DATA}/maps/{mp}.map",
        "-i",
        scen,
        "-N",
        str(n),
        "-t",
        str(t),
        "-s",
        str(seed),
        "-o",
        out,
        *SOLVERS[solver],
    ]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=10 * t + 60)
    res = {
        "exp": exp,
        "solver": solver,
        "map": mp,
        "instance": k,
        "agents": n,
        "time_limit": t,
        "seed": seed,
        "returncode": p.returncode,
    }
    if os.path.exists(out):
        for line in Path(out).read_text().splitlines():
            key, _, val = line.strip().partition("=")
            if key in (
                "solved",
                "soc",
                "soc_lb",
                "makespan",
                "makespan_lb",
                "sum_of_loss",
                "sum_of_loss_lb",
                "comp_time",
                "comp_time_initial_solution",
                "cost_initial_solution",
            ):
                res[key] = int(val)
        os.unlink(out)
    return res


def report():
    import numpy as np

    rows = [json.loads(line) for line in Path(OUT).read_text().splitlines()]
    A = [r for r in rows if r["exp"] == "all"]
    if A:
        print("Sec. 8.1, random-32-32-20, 409 agents, 10 s")
        by = {}
        for r in A:
            by.setdefault(r["solver"], {})[r["instance"]] = r
        for s, d in by.items():
            ok = [r for r in d.values() if r.get("solved")]
            print(
                f"  {s}: solved {len(ok)}/{len(d)}, sum_of_loss/LB median {np.median([r['sum_of_loss'] / r['sum_of_loss_lb'] for r in ok]):.3f}, "
                f"first solution median {np.median([r['comp_time_initial_solution'] for r in ok]):.0f} ms"
            )
        if {"baseline", "lacam3"} <= by.keys():
            common = sorted(set(by["baseline"]) & set(by["lacam3"]))
            imp = [
                1 - by["lacam3"][k]["sum_of_loss"] / by["baseline"][k]["sum_of_loss"]
                for k in common
                if by["lacam3"][k].get("solved") and by["baseline"][k].get("solved")
            ]
            print(
                f"  cost reduction lacam3 vs baseline (sum-of-loss): mean {100 * np.mean(imp):.1f} %, "
                f"range {100 * min(imp):.1f}-{100 * max(imp):.1f} %  (paper: about 30 %, Fig. 8 label 29.5 %)"
            )
    T = [r for r in rows if r["exp"] == "top"]
    if T:
        print("\nSec. 8.2, 32 maps, max agents, 30 s, instance 1")
        print(
            "| map | agents | lacam2 solved, SoL/LB | lacam3 solved, SoL/LB | first solution ms (lacam3) |"
        )
        print("|---|---|---|---|---|")
        for mp in TOP_MAPS:
            R = {r["solver"]: r for r in T if r["map"] == mp}
            if not R:
                continue

            def cell(r):
                if r and r.get("solved"):
                    return f"{r.get('solved', 0)}, {r['sum_of_loss'] / r['sum_of_loss_lb']:.3f}"
                return "0, -"

            l3 = R.get("lacam3_top")
            print(
                f"| {mp} | {next(iter(R.values()))['agents']} | {cell(R.get('lacam2'))} | {cell(l3)} | "
                f"{l3.get('comp_time_initial_solution', '-') if l3 else '-'} |"
            )
        for s in ("lacam2", "lacam3_top"):
            X = [r for r in T if r["solver"] == s]
            print(f"  {s}: solved {sum(bool(r.get('solved')) for r in X)}/{len(X)}")


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "report":
        report()
        raise SystemExit
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f:
        if what == "all":
            for k in range(1, 26):
                for s in ("baseline", "lacam3"):
                    r = run("all", s, "random-32-32-20", k, 10)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(
                        r.get("solver"),
                        k,
                        r.get("solved"),
                        r.get("sum_of_loss"),
                        flush=True,
                    )
        elif what == "top":
            for mp in TOP_MAPS:
                for s in ("lacam2", "lacam3_top"):
                    r = run("top", s, mp, 1, 30)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(
                        r.get("solver"),
                        mp,
                        r.get("agents"),
                        r.get("solved"),
                        r.get("sum_of_loss"),
                        flush=True,
                    )
