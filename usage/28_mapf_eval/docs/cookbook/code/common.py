"""Small shared helpers for the planning cookbook demos (NumPy only)."""

import heapq
import math

import numpy as np

SQ2 = math.sqrt(2.0)
N4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]
N8 = [*N4, (1, 1), (1, -1), (-1, 1), (-1, -1)]


def random_grid(w, h, density, seed):
    """Blocked mask indexed [x, y]."""
    return np.random.default_rng(seed).random((w, h)) < density


def moves(blocked, c, conn=8, corner_cutting=False):
    """Neighbours of cell c with their step costs (MovingAI rules unless corner_cutting)."""
    W, H = blocked.shape
    x, y = c
    for dx, dy in N8 if conn == 8 else N4:
        nx, ny = x + dx, y + dy
        if not (0 <= nx < W and 0 <= ny < H) or blocked[nx, ny]:
            continue
        if (
            dx
            and dy
            and not corner_cutting
            and (blocked[x + dx, y] or blocked[x, y + dy])
        ):
            continue
        yield (nx, ny), (SQ2 if dx and dy else 1.0)


def octile(a, b):
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (SQ2 - 1) * min(dx, dy) + max(dx, dy)


def astar(blocked, s, g, h=octile, conn=8, w=1.0, corner_cutting=False):
    """Weighted A* (w=1: A*; h=0: Dijkstra). Returns cost, path, expansions."""
    gs = {s: 0.0}
    par = {s: None}
    openq = [(w * h(s, g), 0.0, s)]
    closed = set()
    exp = 0
    while openq:
        _f, gc, c = heapq.heappop(openq)
        if c in closed:
            continue
        closed.add(c)
        exp += 1
        if c == g:
            path = [c]
            while par[path[-1]] is not None:
                path.append(par[path[-1]])
            return gc, path[::-1], exp
        for n, step in moves(blocked, c, conn, corner_cutting):
            ng = gc + step
            if ng < gs.get(n, math.inf):
                gs[n] = ng
                par[n] = c
                heapq.heappush(openq, (ng + w * h(n, g), ng, n))
    return math.inf, None, exp


def check(name, ok):
    print(("  ok   " if ok else "  FAIL ") + name)
    if not ok:
        raise SystemExit(1)
