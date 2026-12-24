"""Chapter 16: which robot goes to which goal. Greedy vs Hungarian (sum) vs bottleneck (max) assignment."""

import numpy as np
from common import check
from scipy.optimize import linear_sum_assignment


def bottleneck(C):
    """Minimise the largest cost: binary search over thresholds, perfect matching test by Hungarian."""
    vals = np.unique(C)
    lo, hi = 0, len(vals) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        big = np.where(vals[mid] >= C, 0.0, 1.0)
        r, c = linear_sum_assignment(big)
        if big[r, c].sum() == 0:
            hi = mid
        else:
            lo = mid + 1
    M = np.where(vals[lo] >= C, C, 1e9)
    return linear_sum_assignment(M)  # among feasible ones, the smallest sum


def main():
    print("Chapter 16: task assignment")
    rng = np.random.default_rng(0)
    res = {"greedy": [], "hungarian": [], "bottleneck": []}
    for _ in range(200):
        R, G = rng.uniform(0, 20, (10, 2)), rng.uniform(0, 20, (10, 2))
        C = np.linalg.norm(R[:, None] - G[None], axis=2)
        # greedy: repeatedly the globally cheapest pair
        free_r, free_g, gr = set(range(10)), set(range(10)), []
        for i, j in sorted(np.ndindex(10, 10), key=lambda ij: C[ij]):
            if i in free_r and j in free_g:
                gr.append(C[i, j])
                free_r.discard(i)
                free_g.discard(j)
        r, c = linear_sum_assignment(C)
        rb, cb = bottleneck(C)
        res["greedy"].append((sum(gr), max(gr)))
        res["hungarian"].append((C[r, c].sum(), C[r, c].max()))
        res["bottleneck"].append((C[rb, cb].sum(), C[rb, cb].max()))
    for k, v in res.items():
        v = np.array(v)
        print(
            f"  {k:10s}: mean sum of distances {v[:, 0].mean():.1f}, mean longest trip {v[:, 1].mean():.1f}"
        )
    H, B, Gd = (np.array(res[k]) for k in ("hungarian", "bottleneck", "greedy"))
    check(
        "Hungarian has the smallest sum",
        np.all(H[:, 0] <= Gd[:, 0] + 1e-9) and np.all(H[:, 0] <= B[:, 0] + 1e-9),
    )
    check("bottleneck has the smallest longest trip", np.all(B[:, 1] <= H[:, 1] + 1e-9))


if __name__ == "__main__":
    main()
