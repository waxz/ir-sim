"""Our C++ LaCAM / LaCAM* (cpp/build/irplan_mapf) vs the lacam3 binary, MovingAI MAPF benchmark.
Both metrics for every solver, against the same lower bound (sum of shortest path lengths):
  SoL = lacam3's sum-of-loss (waits at the goal before leaving it again are free)
  SoC = sum of costs until each agent's final arrival (stricter)
python mapf_bench_cpp.py random     # random-32-32-20, n in 50..409, instances 1..25, 10 s
python mapf_bench_cpp.py top        # 32 maps, max agents, instance 1, 30 s
python mapf_bench_cpp.py report"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from run_lacam3 import BIN as L3
from run_lacam3 import DATA, SOLVERS, TOP_MAPS, n_agents

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.path.join(HERE, "cpp", "build", "irplan_mapf")
OUT = os.path.join(HERE, "results", "mapf_cpp.jsonl")
TMP = os.environ.get("TMPDIR", "/tmp")


def ours(mp, k, n, t, mode="lacam", seed=0):
    p = subprocess.run(
        [
            OURS,
            f"{DATA}/maps/{mp}.map",
            f"{DATA}/scen/scen-random/{mp}-random-{k}.scen",
            str(n),
            str(t),
            str(seed),
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=t * 3 + 60,
    )
    r = json.loads(p.stdout.strip().splitlines()[-1])
    r["solver"] = "ours_" + mode
    r["soc"] = r.pop("sum_of_costs")
    return r


def ref(mp, k, n, t, name, opts, seed=0):
    out = os.path.join(TMP, "ref.txt")
    if os.path.exists(out):
        os.unlink(out)
    subprocess.run(
        [
            L3,
            "-m",
            f"{DATA}/maps/{mp}.map",
            "-i",
            f"{DATA}/scen/scen-random/{mp}-random-{k}.scen",
            "-N",
            str(n),
            "-t",
            str(t),
            "-s",
            str(seed),
            "-o",
            out,
            *opts,
        ],
        capture_output=True,
        timeout=t * 3 + 60,
    )
    R = (
        dict(
            line.strip().split("=", 1)
            for line in Path(out).read_text().splitlines()
            if "=" in line
        )
        if os.path.exists(out)
        else {}
    )
    g = lambda k, d=0: int(R.get(k, d))  # noqa: E731
    return {
        "solver": name,
        "solved": g("solved"),
        "sum_of_loss": g("sum_of_loss"),
        "soc": g("soc"),
        "sum_of_loss_lb": g("sum_of_loss_lb"),
        "seconds": g("comp_time") / 1e3,
        "first_solution_seconds": g("comp_time_initial_solution", -1000) / 1e3,
        "valid": "(ref checks itself)",
    }


RUNS = [
    ("ours_lacam", lambda mp, k, n, t: ours(mp, k, n, t, "lacam")),
    ("ours_lacam_swap", lambda mp, k, n, t: ours(mp, k, n, t, "lacam_swap")),
    (
        "lacam3_vanilla",
        lambda mp, k, n, t: ref(mp, k, n, t, "lacam3_vanilla", ["--no-all"]),
    ),
    ("ours_lacamstar", lambda mp, k, n, t: ours(mp, k, n, t, "lacamstar")),
    ("ours_lacamstar_swap", lambda mp, k, n, t: ours(mp, k, n, t, "lacamstar_swap")),
    (
        "lacamstar_ref",
        lambda mp, k, n, t: ref(mp, k, n, t, "lacamstar_ref", SOLVERS["lacam2"]),
    ),
    ("lacam3", lambda mp, k, n, t: ref(mp, k, n, t, "lacam3", SOLVERS["lacam3_top"])),
    ("ours_lacam_swap_lns", lambda mp, k, n, t: ours(mp, k, n, t, "lacam_swap_lns")),
    (
        "ours_lacam_swap_lnssipp",
        lambda mp, k, n, t: ours(mp, k, n, t, "lacam_swap_lnssipp"),
    ),
    (
        "ours_lacam_swap_lnssipp_sol",
        lambda mp, k, n, t: ours(mp, k, n, t, "lacam_swap_lnssipp_sol"),
    ),
    (
        "lacamstar_ref_lns",
        lambda mp, k, n, t: ref(
            mp,
            k,
            n,
            t,
            "lacamstar_ref_lns",
            # lacam3 starts refiners only when multi-threading is on (planner.cpp, set_refiner)
            [
                x
                for x in SOLVERS["lacam2"]
                if x not in ("--no-refiner", "--no-multi-thread")
            ]
            + ["--refiner-num", "1"],
        ),
    ),
    ("ours_lacam_swap_mc10", lambda mp, k, n, t: ours(mp, k, n, t, "lacam_swap_mc10")),
    (
        "ours_lacamstar_swap_mc10",
        lambda mp, k, n, t: ours(mp, k, n, t, "lacamstar_swap_mc10"),
    ),
    (
        "lacamstar_ref_mc10",
        lambda mp, k, n, t: ref(
            mp,
            k,
            n,
            t,
            "lacamstar_ref_mc10",
            [
                *SOLVERS["lacam2"][: SOLVERS["lacam2"].index("--pibt-num")],
                "--pibt-num",
                "10",
                *SOLVERS["lacam2"][SOLVERS["lacam2"].index("--pibt-num") + 2 :],
            ],
        ),
    ),
]


def table(rows, keys):
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(str(r[k]) for k in keys) + " |")


def summarize(X):
    S = [r for r in X if r["solved"]]
    if not S:
        return {
            "solved": f"0/{len(X)}",
            "SoL": "-",
            "SoC": "-",
            "first": "-",
            "valid": "-",
        }
    q = lambda key: f"{np.median([r[key] / r['sum_of_loss_lb'] for r in S]):.3f}"  # noqa: E731
    fs = [
        r["first_solution_seconds"]
        if r.get("first_solution_seconds", -1) >= 0
        else r["seconds"]
        for r in S
    ]
    return {
        "solved": f"{len(S)}/{len(X)}",
        "SoL": q("sum_of_loss"),
        "SoC": q("soc"),
        "first": f"{np.median(fs):.3f} ({max(fs):.2f})",
        "valid": sum(r["valid"] == "ok" for r in S)
        if X[0]["solver"].startswith("ours")
        else "-",
    }


def report():
    rows = [json.loads(line) for line in Path(OUT).read_text().splitlines()]
    R = [r for r in rows if r["exp"] == "random"]
    if R:
        print(
            "random-32-32-20, instances 1..25, 10 s; medians of ratio to LB; first = time to first solution, median (max) s"
        )
        out = []
        for n in sorted({r["agents"] for r in R}):
            for s, _ in RUNS:
                X = [r for r in R if r["agents"] == n and r["solver"] == s]
                if X:
                    out.append(dict(agents=n, solver=s, **summarize(X)))
        table(out, ["agents", "solver", "solved", "SoL", "SoC", "first", "valid"])
    T = [r for r in rows if r["exp"] == "top"]
    if T:
        print("\n32 maps, max agents (<= 1000), instance 1, 30 s; SoL / LB per map")
        names = [s for s, _ in RUNS]
        print("| map | agents | " + " | ".join(names) + " |")
        print("|" + "---|" * (2 + len(names)))
        for mp in TOP_MAPS:
            X = {r["solver"]: r for r in T if r["map"] == mp}
            if not X:
                continue

            def cell(r):
                if r and r["solved"]:
                    return f"{r['sum_of_loss'] / r['sum_of_loss_lb']:.3f}"
                return "unsolved"

            print(
                f"| {mp} | {next(iter(X.values()))['agents']} | "
                + " | ".join(cell(X.get(s)) for s in names)
                + " |"
            )
        out = [
            dict(solver=s, **summarize([r for r in T if r["solver"] == s]))
            for s in names
            if any(r["solver"] == s for r in T)
        ]
        print()
        table(out, ["solver", "solved", "SoL", "SoC", "first", "valid"])


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "report":
        report()
        raise SystemExit
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else [s for s, _ in RUNS]
    with open(OUT, "a") as f:
        if what == "random":
            ns = (
                [int(v) for v in sys.argv[3].split(",")]
                if len(sys.argv) > 3
                else [50, 100, 200, 300, 409]
            )
            kmax = int(sys.argv[4]) if len(sys.argv) > 4 else 25
            for n in ns:
                for k in range(1, kmax + 1):
                    for s, fn in RUNS:
                        if s not in only:
                            continue
                        r = fn("random-32-32-20", k, n, 10)
                        r.update(exp="random", agents=n, instance=k)
                        f.write(json.dumps(r) + "\n")
                        f.flush()
                print("random", n, flush=True)
        elif what == "top":
            for mp in TOP_MAPS:
                n = n_agents(f"{DATA}/scen/scen-random/{mp}-random-1.scen")
                for s, fn in RUNS:
                    if s not in only:
                        continue
                    r = fn(mp, 1, n, 30)
                    r.update(exp="top", agents=n, instance=1, map=mp)
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                print("top", mp, flush=True)
