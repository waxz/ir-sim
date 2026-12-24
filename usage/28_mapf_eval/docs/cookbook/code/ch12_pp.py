"""Chapter 12: prioritized planning is fast and incomplete; the order matters."""

import itertools

import numpy as np
from common import check
from mapf_small import joint_optimal, pp, soc, valid


def main():
    print("Chapter 12: prioritized planning")
    rng = np.random.default_rng(1)
    stats = {"inst": 0, "pp_ok": 0, "some_order_ok": 0, "gap": []}
    for _trial in range(300):
        b = rng.random((4, 4)) < 0.2
        free = [tuple(x) for x in np.argwhere(~b)]
        if len(free) < 8:
            continue
        idx = rng.permutation(len(free))[:6]
        S, G = [free[i] for i in idx[:3]], [free[i] for i in idx[3:]]
        c_opt, _ = joint_optimal(b, S, G)
        if c_opt is None:
            continue
        stats["inst"] += 1
        p = pp(b, S, G)
        if p is not None:
            assert valid(p)
            stats["pp_ok"] += 1
            stats["gap"].append(soc(p, G) / c_opt)
        if p is not None or any(
            pp(b, S, G, list(o)) is not None for o in itertools.permutations(range(3))
        ):
            stats["some_order_ok"] += 1
        if stats["inst"] >= 60:
            break
    n = stats["inst"]
    print(f"  {n} solvable random 4x4 instances, 3 agents, 20 % obstacles:")
    print(
        f"    PP in index order solved {stats['pp_ok']}/{n}; some order solves {stats['some_order_ok']}/{n}"
    )
    print(
        f"    when it solves: sum of costs / optimum median {np.median(stats['gap']):.3f}, max {max(stats['gap']):.3f}"
    )
    check("PP is incomplete (fails on some solvable instance)", stats["pp_ok"] < n)
    check(
        "trying other orders recovers some failures",
        stats["some_order_ok"] > stats["pp_ok"],
    )


if __name__ == "__main__":
    main()
