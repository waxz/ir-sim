"""Chapter 8: from a grid path to a trajectory. Shortcut, gradient smoothing with a clearance cost, and a
trapezoidal time law. Disc world as in chapter 6, 0.05 m grid, robot radius 0.3 m."""

import itertools
import math

import numpy as np
from ch03_maps import line_cells
from common import astar, check
from scipy import ndimage

OBS = [
    ((5, 5), 2.0),
    ((2.5, 7.5), 1.0),
    ((7.5, 2.5), 1.0),
    ((5, 9), 0.8),
    ((8.5, 6.5), 1.0),
]
RES, RAD = 0.05, 0.3


def world():
    n = int(10 / RES)
    xs = (np.arange(n) + 0.5) * RES
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    occ = np.zeros((n, n), bool)
    for c, r in OBS:
        occ |= np.hypot(X - c[0], Y - c[1]) <= r
    dist = (
        ndimage.distance_transform_edt(~np.pad(occ, 1, constant_values=True))[
            1:-1, 1:-1
        ]
        - 0.5
    ) * RES
    return occ, dist


def clearance(dist, p):
    i = np.clip((p[:, 0] / RES).astype(int), 0, dist.shape[0] - 1)
    j = np.clip((p[:, 1] / RES).astype(int), 0, dist.shape[1] - 1)
    return dist[i, j]


def dense(p, step=0.02):
    out = [p[0]]
    for a, b in itertools.pairwise(p):
        k = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * t / k for t in range(1, k + 1)]
    return np.array(out)


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def turning(p):
    d = np.diff(p, axis=0)
    d = d[np.linalg.norm(d, axis=1) > 1e-9]
    h = np.arctan2(d[:, 1], d[:, 0])
    return float(np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi).sum())


def drive_time(p, vmax=1.0, amax=0.5, alat=0.5, step=0.02):
    """Time to drive a path with speed, acceleration and lateral-acceleration limits: v <= sqrt(alat / kappa),
    then a forward and a backward pass (the discrete form of time-optimal path parametrisation). A sharp
    corner has kappa -> infinity, so the robot stops there."""
    q = dense(p, step)
    d = np.diff(q, axis=0)
    ds = np.linalg.norm(d, axis=1)
    h = np.arctan2(d[:, 1], d[:, 0])
    dh = np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi)
    kappa = np.r_[0, dh / np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-9), 0]
    v = np.minimum(vmax, np.sqrt(alat / np.maximum(kappa, 1e-9)))
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * amax * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * amax * ds[i]))
    return float(np.sum(2 * ds / np.maximum(v[:-1] + v[1:], 1e-9)))


def main():
    print("Chapter 8: smoothing and timing")
    _occ, dist = world()
    cfree = dist >= RAD + 0.05
    s, g = (int(0.5 / RES), int(0.5 / RES)), (int(9.5 / RES), int(9.5 / RES))
    _cost, cells, _ = astar(~cfree, s, g)
    grid = np.array([((i + 0.5) * RES, (j + 0.5) * RES) for i, j in cells])
    # shortcut: farthest visible point, line of sight on the inflated grid
    sc, a = [grid[0]], 0
    while a < len(grid) - 1:
        b = len(grid) - 1
        while b > a + 1 and not all(
            cfree[i, j] for i, j in line_cells(*(grid[a] / RES), *(grid[b] / RES))
        ):
            b -= 1
        sc.append(grid[b])
        a = b
    sc = np.array(sc)
    # gradient smoothing: smoothness (second differences) + clearance penalty, endpoints fixed
    x = dense(sc, 0.1)
    gy, gx = np.gradient(dist, RES)[1], np.gradient(dist, RES)[0]
    want = RAD + 0.15
    for _ in range(3000):
        lap = np.zeros_like(x)
        lap[1:-1] = x[:-2] - 2 * x[1:-1] + x[2:]
        c = clearance(dist, x)
        i = np.clip((x[:, 0] / RES).astype(int), 0, dist.shape[0] - 1)
        j = np.clip((x[:, 1] / RES).astype(int), 0, dist.shape[1] - 1)
        push = np.where(c < want, want - c, 0.0)[:, None] * np.stack(
            [gx[i, j], gy[i, j]], 1
        )
        step = 0.4 * lap + 0.3 * push
        step[0] = step[-1] = 0
        x = x + step
    rows = [
        ("A* on the inflated grid", grid),
        ("+ line-of-sight shortcut", sc),
        ("+ gradient smoothing", x),
    ]
    print(
        "  | path | length m | turning rad | min clearance m | vertices | drive time s (1 m/s, 0.5 m/s2, lateral 0.5 m/s2) |"
    )
    T = {}
    for name, p in rows:
        T[name] = drive_time(p)
        print(
            f"  | {name} | {length(p):.2f} | {turning(p):.1f} | {clearance(dist, dense(p)).min():.3f} | {len(p)} | {T[name]:.1f} |"
        )
    check("shortcut is shorter than the grid path", length(sc) < length(grid))
    check(
        "shortcut keeps the radius",
        clearance(dist, dense(sc)).min() >= RAD - 0.71 * RES,
    )
    check("smoothing turns less than the grid path", turning(x) < turning(grid))
    check("smoothing keeps the radius", clearance(dist, dense(x)).min() >= RAD)
    check(
        "smoothing raises the clearance above the shortcut's",
        clearance(dist, dense(x)).min() > clearance(dist, dense(sc)).min(),
    )
    faster = T["+ gradient smoothing"] < T["+ line-of-sight shortcut"]
    print(
        f"  smoothing {'is' if faster else 'is NOT'} faster to drive than the shortcut here "
        f"({T['+ gradient smoothing']:.1f} s vs {T['+ line-of-sight shortcut']:.1f} s): measure the objective you care about"
    )


if __name__ == "__main__":
    main()
