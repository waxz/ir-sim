"""Chapter 6: RRT vs RRT* on a 2-D world with disc obstacles: success, cost over iterations, the gamma radius."""

import math

import numpy as np
from common import check

OBS = [
    ((5, 5), 2.0),
    ((2.5, 7.5), 1.0),
    ((7.5, 2.5), 1.0),
    ((5, 9), 0.8),
    ((8.5, 6.5), 1.0),
]
START, GOAL, R = np.array([0.5, 0.5]), np.array([9.5, 9.5]), 0.1


def free_seg(a, b):
    for c, r in OBS:
        c = np.asarray(c)
        d = b - a
        t = np.clip(np.dot(c - a, d) / max(np.dot(d, d), 1e-12), 0, 1)
        if np.linalg.norm(a + t * d - c) < r + R:
            return False
    return True


def plan(n, star, seed, eta=1.0):
    rng = np.random.default_rng(seed)
    V = [START]
    par, cost = [-1], [0.0]
    best, hist = math.inf, []
    gamma = (
        2 * math.sqrt(1.5) * math.sqrt(100 / math.pi) * 1.1
    )  # > gamma* for d = 2, free area <= 100
    for it in range(1, n + 1):
        x = GOAL if rng.random() < 0.05 else rng.uniform(0, 10, 2)
        P = np.array(V)
        i = int(np.argmin(np.sum((P - x) ** 2, 1)))
        d = x - V[i]
        L = np.linalg.norm(d)
        y = V[i] + d * min(1, eta / max(L, 1e-12))
        if not free_seg(V[i], y):
            hist.append(best)
            continue
        if star:
            r = min(gamma * math.sqrt(math.log(len(V) + 1) / (len(V) + 1)), eta)
            near = np.flatnonzero(np.sum((P - y) ** 2, 1) <= r * r)
            j = min(
                near,
                key=lambda k: (
                    cost[k] + np.linalg.norm(V[k] - y)
                    if free_seg(V[k], y)
                    else math.inf
                ),
                default=i,
            )
            if not free_seg(V[j], y):
                j = i
            V.append(y)
            par.append(j)
            cost.append(cost[j] + np.linalg.norm(V[j] - y))
            k_new = len(V) - 1
            for k in near:  # rewire
                c = cost[k_new] + np.linalg.norm(V[k] - y)
                if c < cost[k] - 1e-12 and free_seg(y, V[k]):
                    delta = cost[k] - c
                    par[k] = k_new
                    # propagate the improvement to the subtree
                    cost[k] = c
                    kids = [m for m in range(len(V)) if par[m] == k]
                    while kids:
                        m = kids.pop()
                        cost[m] -= delta
                        kids += [q for q in range(len(V)) if par[q] == m]
        else:
            V.append(y)
            par.append(i)
            cost.append(cost[i] + np.linalg.norm(V[i] - y))
        if np.linalg.norm(V[-1] - GOAL) < 1e-9:
            best = min(best, cost[-1])
        if star and best < math.inf:
            gi = [k for k in range(len(V)) if np.linalg.norm(V[k] - GOAL) < 1e-9]
            best = min(cost[k] for k in gi)
        hist.append(best)
        if not star and best < math.inf:
            hist += [best] * (n - it)
            break
    return hist


def main():
    print("Chapter 6: sampling-based planning")
    straight = np.linalg.norm(GOAL - START)
    rows = {}
    for name, star in (("RRT", False), ("RRT*", True)):
        H = np.array([plan(2000, star, s) for s in range(8)])
        rows[name] = H
        for n in (300, 1000, 2000):
            v = H[:, n - 1]
            ok = np.isfinite(v)
            print(
                f"  {name:5s} after {n:4d} samples: solved {ok.sum()}/8, median cost {np.median(v[ok]) if ok.any() else math.nan:.2f}"
                f" (straight line {straight:.2f})"
            )
    a, b = rows["RRT"][:, -1], rows["RRT*"][:, -1]
    check("RRT* ends shorter than RRT (median over seeds)", np.median(b) < np.median(a))
    check(
        "RRT* cost never increases",
        all(np.all(np.diff(h[np.isfinite(h)]) <= 1e-9) for h in rows["RRT*"]),
    )


if __name__ == "__main__":
    main()
