"""Chapter 17: executing a MAPF plan when robots are delayed. Time-indexed execution vs an action dependency
graph (ADG, Hoenig et al. 2019). Plan: our C++ LaCAM on the warehouse of the case study (32 robots)."""

import os
import sys

import numpy as np
from common import check

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "cpp", "build"))
sys.path.insert(0, os.path.join(HERE, "..", "..", ".."))


def compress(path):
    """Drop waits: the sequence of distinct vertices with the plan time of each arrival."""
    out = [(path[0], 0)]
    for t in range(1, len(path)):
        if path[t] != path[t - 1]:
            out.append((path[t], t))
    return out


def execute(paths, p_delay, rng, use_adg):
    n = len(paths)
    seqs = [compress(p) for p in paths]
    # visits of each vertex in plan order: (arrival time, agent, index in seq)
    visits = {}
    for a, s in enumerate(seqs):
        for k, (v, t) in enumerate(s):
            visits.setdefault(v, []).append((t, a, k))
    for v in visits:
        visits[v].sort()
    k = [0] * n  # index of the vertex each agent is at
    T = max(len(p) for p in paths)
    conflicts = 0
    t = 0
    while any(k[a] < len(seqs[a]) - 1 for a in range(n)) and t < 20 * T:
        cand = []
        for a in range(n):
            if k[a] >= len(seqs[a]) - 1 or rng.random() < p_delay:
                continue
            if (
                not use_adg and t < seqs[a][k[a] + 1][1] - 1
            ):  # time-indexed: do not run ahead of the schedule
                continue
            cand.append(a)
        moving = set(cand)
        if use_adg:
            # an agent may enter v when every earlier visitor of v (plan order) has left it, or is leaving it in
            # this tick; the movable set is the greatest fixed point (lets rotation cycles move together)
            changed = True
            while changed:
                changed = False
                for a in list(moving):
                    v_next, t_plan = seqs[a][k[a] + 1]
                    for tv, b, kb in visits[v_next]:
                        if (tv, b, kb) >= (t_plan, a, k[a] + 1):
                            break
                        if k[b] > kb or (k[b] == kb and b in moving):
                            continue
                        moving.discard(a)
                        changed = True
                        break
        before = [seqs[a][k[a]][0] for a in range(n)]
        for a in moving:
            k[a] += 1
        after = [seqs[a][k[a]][0] for a in range(n)]
        conflicts += len(after) - len(set(after))
        pos = {v: a for a, v in enumerate(before)}
        for a in range(n):
            b = pos.get(after[a])
            if (
                b is not None
                and b != a
                and after[b] == before[a]
                and before[a] != after[a]
            ):
                conflicts += 1
        t += 1
    return conflicts, t


def main():
    print("Chapter 17: executing plans with delays")
    try:
        import irplan
        from mapf_core import random_instance, warehouse
    except ImportError:
        print("  (needs the project's C++ module irplan)")
        return
    occ = warehouse().T
    S, G = random_instance(occ, 32, 0)
    S = [tuple(map(int, c)) for c in S]
    G = [tuple(map(int, c)) for c in G]
    d = irplan.solve_mapf(occ.astype(np.uint8), S, G, 10.0)
    paths = [
        [tuple(d["plan"][t, a]) for t in range(d["plan"].shape[0])] for a in range(32)
    ]
    print(f"  plan: 32 robots, makespan {d['makespan']}, valid {d['valid']}")
    rng = np.random.default_rng(0)
    print(
        f"  | delay probability per step | time-indexed: conflicts (mean of 20 runs) | ADG: conflicts | ADG: makespan (plan {d['makespan']}) |"
    )
    adg_ok = True
    ti_bad = False
    for p in (0.0, 0.05, 0.2):
        ti = [execute(paths, p, rng, False)[0] for _ in range(20)]
        ad = [execute(paths, p, rng, True) for _ in range(20)]
        adg_ok &= all(c == 0 for c, _ in ad)
        ti_bad |= p > 0 and np.mean(ti) > 0
        print(
            f"  | {p} | {np.mean(ti):.1f} | {sum(c for c, _ in ad)} | {np.mean([m for _, m in ad]):.1f} |"
        )
    check("ADG execution never collides", adg_ok)
    check("time-indexed execution collides once robots are delayed", ti_bad)


if __name__ == "__main__":
    main()
