"""Chapter 13: conflict-based search is optimal; check it against joint-space Dijkstra."""

import time

import numpy as np
from common import check
from mapf_small import cbs, joint_optimal, valid


def main():
    print("Chapter 13: conflict-based search")
    rng = np.random.default_rng(2)
    same = n = 0
    t_cbs = t_joint = 0.0
    nodes = []
    for _trial in range(400):
        b = rng.random((5, 5)) < 0.2
        free = [tuple(x) for x in np.argwhere(~b)]
        idx = rng.permutation(len(free))[:6]
        S, G = [free[i] for i in idx[:3]], [free[i] for i in idx[3:]]
        t = time.perf_counter()
        c_opt, _ = joint_optimal(b, S, G)
        t_joint += time.perf_counter() - t
        if c_opt is None:
            continue
        t = time.perf_counter()
        c, paths, k = cbs(b, S, G)
        t_cbs += time.perf_counter() - t
        n += 1
        nodes.append(k)
        same += c == c_opt and valid(paths)
        if n >= 40:
            break
    print(
        f"  {n} random 5x5 instances, 3 agents: CBS cost = joint optimum on {same}/{n}"
    )
    print(
        f"  CBS high-level nodes: median {int(np.median(nodes))}, max {max(nodes)}; "
        f"time CBS {t_cbs:.2f} s vs joint search {t_joint:.2f} s"
    )
    check("CBS is optimal", same == n)


if __name__ == "__main__":
    main()
