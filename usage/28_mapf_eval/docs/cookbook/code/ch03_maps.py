"""Chapter 3: grids, distance transforms, inflation, line of sight, and the half-cell offset."""

import math

import numpy as np
from common import check, random_grid
from scipy import ndimage


def edt_1d(f):
    """Felzenszwalb-Huttenlocher lower envelope of parabolas; f = 0 at sites, inf elsewhere. Returns squared distance."""
    n = len(f)
    d = np.empty(n)
    v = np.zeros(n, int)
    z = np.empty(n + 1)
    k = 0
    z[0], z[1] = -np.inf, np.inf
    first = np.flatnonzero(np.isfinite(f))
    if len(first) == 0:
        return np.full(n, np.inf)
    v[0] = first[0]
    for q in range(first[0] + 1, n):
        if not np.isfinite(f[q]):
            continue
        while True:
            s = ((f[q] + q * q) - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k])
            if s <= z[k] and k > 0:
                k -= 1
            else:
                break
        if s <= z[k]:
            v[k] = q
            continue
        k += 1
        v[k], z[k], z[k + 1] = q, s, np.inf
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


def edt(blocked):
    f = np.where(blocked, 0.0, np.inf)
    f = np.apply_along_axis(edt_1d, 1, f)
    f = np.apply_along_axis(edt_1d, 0, f)
    return np.sqrt(f)


def line_cells(x0, y0, x1, y1):
    """Amanatides-Woo: every cell (unit grid) the segment touches; exact corner crossings add both side cells."""
    i, j = math.floor(x0), math.floor(y0)
    ie, je = math.floor(x1), math.floor(y1)
    dx, dy = x1 - x0, y1 - y0
    sx, sy = int(np.sign(dx)), int(np.sign(dy))
    tdx = abs(1 / dx) if dx else math.inf
    tdy = abs(1 / dy) if dy else math.inf
    tmx = (
        ((math.floor(x0) + 1 - x0) if sx > 0 else (x0 - math.floor(x0))) * tdx
        if sx
        else math.inf
    )
    tmy = (
        ((math.floor(y0) + 1 - y0) if sy > 0 else (y0 - math.floor(y0))) * tdy
        if sy
        else math.inf
    )
    out = [(i, j)]
    while (i, j) != (ie, je):
        if abs(tmx - tmy) < 1e-12:
            out += [(i + sx, j), (i, j + sy)]
            i, j, tmx, tmy = i + sx, j + sy, tmx + tdx, tmy + tdy
        elif tmx < tmy:
            i, tmx = i + sx, tmx + tdx
        else:
            j, tmy = j + sy, tmy + tdy
        out.append((i, j))
    return out


def main():
    print("Chapter 3: maps")
    # 1. distance transform equals brute force and scipy
    b = random_grid(40, 30, 0.08, 1)
    d = edt(b)
    pts = np.argwhere(b)
    brute = np.array(
        [
            [np.min(np.hypot(pts[:, 0] - i, pts[:, 1] - j)) for j in range(30)]
            for i in range(40)
        ]
    )
    print(f"  EDT max error vs brute force: {np.abs(d - brute).max():.2e}")
    check("Felzenszwalb EDT = brute force", np.allclose(d, brute))
    check(
        "Felzenszwalb EDT = scipy", np.allclose(d, ndimage.distance_transform_edt(~b))
    )

    # 2. clearance guarantee of an inflated grid: sample points along random free segments
    res, r = 0.05, 0.3
    occ = random_grid(200, 200, 0.004, 2)
    occ = ndimage.binary_dilation(occ, iterations=3)  # blobs
    clear = (edt(occ) - 0.5) * res  # clearance of each cell centre (lower bound)
    cfree = clear >= r
    fine = (
        ndimage.distance_transform_edt(~np.kron(occ, np.ones((8, 8), bool))) * res / 8
    )  # 8x finer truth
    rng = np.random.default_rng(3)
    worst = math.inf
    tested = 0
    while tested < 400:
        a, c = rng.uniform(0, 200, 2), rng.uniform(0, 200, 2)
        cells = line_cells(*a, *c)
        if not all(0 <= i < 200 and 0 <= j < 200 and cfree[i, j] for i, j in cells):
            continue
        tested += 1
        for t in np.linspace(0, 1, 200):
            p = (a + t * (c - a)) * 8
            worst = min(worst, fine[min(int(p[0]), 1599), min(int(p[1]), 1599)])
    print(
        f"  {tested} free segments of the inflated grid: worst true clearance {worst:.3f} m "
        f"for radius {r} m (bound radius - 0.71 res = {r - 0.71 * res:.3f})"
    )
    check(
        "clearance >= radius - 0.71 res (up to the 1/8-cell truth raster)",
        worst >= r - 0.71 * res - res / 8,
    )

    # 3. the half-cell offset: a node at a cell corner, checked with a one-cell square, sees 4 cells
    W = 7
    g = np.zeros((W, 3), bool)
    g[:, 0] = g[:, 2] = True  # a one-cell corridor at y = 1
    node_centre_ok = all(not g[i, 1] for i in range(W))
    # a square centred at the corner (i, 1) spans cells i-1..i and 0..1 -> touches the walls at y = 0
    corner_square_blocked = any(g[i - 1 : i + 1, 0:2].any() for i in range(1, W))
    print(
        f"  one-cell corridor: free for cell-centred nodes = {node_centre_ok}, "
        f"blocked for corner-placed squares = {corner_square_blocked}"
    )
    check(
        "the half-cell offset closes one-cell passages",
        node_centre_ok and corner_square_blocked,
    )


if __name__ == "__main__":
    main()
