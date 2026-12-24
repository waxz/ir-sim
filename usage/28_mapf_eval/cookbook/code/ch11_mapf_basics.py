"""Chapter 11: the MAPF problem. Metrics, an unsolvable swap, and min-makespan vs min-sum-of-costs."""

import numpy as np
from common import check
from mapf_small import joint_optimal, makespan, soc, sol, valid


def main():
    print("Chapter 11: the multi-agent problem")
    # 1. two agents swap the ends of a corridor: unsolvable; with one side pocket: solvable
    corridor = np.zeros((4, 1), bool)
    c, _ = joint_optimal(corridor, [(0, 0), (3, 0)], [(3, 0), (0, 0)])
    print(f"  corridor 4x1, swap ends: {'unsolvable' if c is None else c}")
    check("a pure corridor swap is unsolvable", c is None)
    pocket = np.ones((4, 2), bool)
    pocket[:, 0] = False
    pocket[1, 1] = False
    c, paths = joint_optimal(pocket, [(0, 0), (3, 0)], [(3, 0), (0, 0)])
    print(
        f"  with one side pocket: optimal sum of costs {c}, makespan {makespan(paths, [(3, 0), (0, 0)])}"
    )
    check(
        "pocket makes it solvable and the plan is valid", c is not None and valid(paths)
    )

    # 2. the two metrics of chapter 11 on one plan: an agent that waits at its goal, then steps aside
    goals = [(1, 0), (3, 0)]
    paths = [
        [(0, 0), (1, 0), (1, 0), (1, 1), (1, 0)],
        [(2, 0), (2, 0), (2, 0), (2, 0), (3, 0)],
    ]
    print(
        f"  example plan: sum of costs {soc(paths, goals)}, sum of loss {sol(paths, goals)} "
        f"(the wait at the goal before stepping aside is free in sum of loss)"
    )
    check("sum of loss <= sum of costs", sol(paths, goals) <= soc(paths, goals))

    # 3. minimum makespan does not give minimum sum of costs: search random small instances
    rng = np.random.default_rng(4)
    found = tried = 0
    for _trial in range(400):
        b = rng.random((5, 4)) < 0.2
        free = [tuple(x) for x in np.argwhere(~b)]
        if len(free) < 8:
            continue
        idx = rng.permutation(len(free))[:6]
        S, G = [free[i] for i in idx[:3]], [free[i] for i in idx[3:]]
        c_opt, p_opt = joint_optimal(b, S, G)
        if c_opt is None:
            continue
        tried += 1
        # smallest makespan, then best sum of costs at that makespan
        T = max(len(p) - 1 for p in p_opt)
        Tmin = T
        for t in range(1, T + 1):
            if joint_optimal(b, S, G, max_makespan=t)[0] is not None:
                Tmin = t
                break
        c_T, _ = joint_optimal(b, S, G, max_makespan=Tmin)
        if c_T > c_opt:
            found += 1
            if found == 1:
                print(
                    f"  example: min makespan {Tmin} allows sum of costs {c_T}; the optimum is {c_opt} "
                    f"at makespan {makespan(p_opt, G)}"
                )
    print(
        f"  {found} of {tried} random 5x4 instances with 3 agents: the minimum-makespan plans cost more"
    )
    check("min makespan and min sum of costs can conflict", found > 0)


if __name__ == "__main__":
    main()
