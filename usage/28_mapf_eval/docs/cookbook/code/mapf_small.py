"""Exact and classic MAPF solvers for small instances (4-connected grid, vertex and swap conflicts forbidden).
joint_optimal: Dijkstra on the joint state (positions + 'finished' flags), the ground truth.
cbs: conflict-based search (Sharon et al. 2015). pp: prioritized planning with space-time A*."""

import heapq
import itertools
from collections import deque

MOVES = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


def nbrs(blocked, c):
    W, H = blocked.shape
    for dx, dy in MOVES:
        n = (c[0] + dx, c[1] + dy)
        if 0 <= n[0] < W and 0 <= n[1] < H and not blocked[n]:
            yield n


def bfs(blocked, src):
    d = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        for n in nbrs(blocked, c):
            if n not in d:
                d[n] = d[c] + 1
                q.append(n)
    return d


def soc(paths, goals):
    """Sum of costs: per agent, steps until its final arrival at the goal."""
    tot = 0
    for p, g in zip(paths, goals, strict=False):
        k = len(p) - 1
        while k > 0 and p[k - 1] == g:
            k -= 1
        tot += k
    return tot


def sol(paths, goals):
    """Sum of loss (lacam3's definition): steps where the agent is not resting at its goal."""
    T = max(len(p) for p in paths)
    at = lambda p, t: p[min(t, len(p) - 1)]  # noqa: E731
    return sum(
        sum(1 for t in range(1, T) if at(p, t - 1) != g or at(p, t) != g)
        for p, g in zip(paths, goals, strict=False)
    )


def makespan(paths, goals):
    return max(soc([p], [g]) for p, g in zip(paths, goals, strict=False))


def valid(paths):
    T = max(len(p) for p in paths)
    at = lambda p, t: p[min(t, len(p) - 1)]  # noqa: E731
    for t in range(T):
        if len({at(p, t) for p in paths}) < len(paths):
            return False
        if t + 1 < T:
            for a, b in itertools.combinations(paths, 2):
                if (
                    at(a, t) == at(b, t + 1)
                    and at(a, t + 1) == at(b, t)
                    and at(a, t) != at(a, t + 1)
                ):
                    return False
    return True


def joint_successors(blocked, Q, goals):
    """All joint moves without vertex or swap conflicts. Q: tuple of (cell, finished)."""
    opts = []
    for (c, f), g in zip(Q, goals, strict=False):
        if f:
            opts.append([(c, True)])
        else:
            o = [(n, False) for n in nbrs(blocked, c)]
            if c == g:
                o.append((c, True))  # decide to stay forever
            opts.append(o)
    for combo in itertools.product(*opts):
        cells = [x[0] for x in combo]
        if len(set(cells)) < len(cells):
            continue
        prev = [x[0] for x in Q]
        if any(
            prev[i] == cells[j] and prev[j] == cells[i] and prev[i] != cells[i]
            for i in range(len(Q))
            for j in range(i + 1, len(Q))
        ):
            continue
        yield combo


def joint_optimal(blocked, starts, goals, max_makespan=None):
    """Minimum sum of costs (exact), optionally among plans with makespan <= max_makespan. None if unsolvable."""
    start = tuple((s, False) for s in starts)
    goal_state = tuple((g, True) for g in goals)
    dist = {(start, 0): 0}
    par = {(start, 0): None}
    pq = [(0, 0, start)]
    while pq:
        c, t, Q = heapq.heappop(pq)
        if dist.get((Q, t if max_makespan else 0)) != c:
            continue
        if goal_state == Q:
            seq, k = [], (Q, t if max_makespan else 0)
            while k is not None:
                seq.append(k[0])
                k = par[k]
            seq = seq[::-1]
            paths = [[q[i][0] for q in seq] for i in range(len(starts))]
            return c, paths
        if max_makespan and t >= max_makespan:
            continue
        for nxt in joint_successors(blocked, Q, goals):
            step = sum(1 for (cell, f) in nxt if not f)
            key = (nxt, t + 1 if max_makespan else 0)
            if c + step < dist.get(key, 1 << 60):
                dist[key] = c + step
                par[key] = (Q, t if max_makespan else 0)
                heapq.heappush(pq, (c + step, t + 1, nxt))
    return None, None


# ------------------------------------------------------------------ space-time A* with constraints
def st_astar(
    blocked, s, g, vcons=frozenset(), econs=frozenset(), horizon=200, goal_free_after=0
):
    """Shortest path avoiding vertex constraints (cell, t) and edge constraints (u, v, t: move u->v at t->t+1).
    The agent may stop only at a time after which no vertex constraint on g exists."""
    h = bfs(blocked, g)
    if s not in h:
        return None
    last = max([t for (c, t) in vcons if c == g], default=-1)
    last = max(last, goal_free_after - 1)
    pq = [(h[s], 0, s)]
    par = {(s, 0): None}
    while pq:
        _f, t, c = heapq.heappop(pq)
        if c == g and t > last:
            path = [(c, t)]
            while par[path[-1]] is not None:
                path.append(par[path[-1]])
            return [p[0] for p in reversed(path)]
        if t >= horizon:
            continue
        for n in nbrs(blocked, c):
            if (n, t + 1) in vcons or (c, n, t) in econs or (n, t + 1) in par:
                continue
            par[(n, t + 1)] = (c, t)
            heapq.heappush(pq, (t + 1 + h.get(n, 1 << 30), t + 1, n))
    return None


def first_conflict(paths):
    T = max(len(p) for p in paths)
    at = lambda p, t: p[min(t, len(p) - 1)]  # noqa: E731
    for t in range(T):
        seen = {}
        for i, p in enumerate(paths):
            c = at(p, t)
            if c in seen:
                return ("v", seen[c], i, c, t)
            seen[c] = i
        if t + 1 < T:
            for i, j in itertools.combinations(range(len(paths)), 2):
                a, b = paths[i], paths[j]
                if (
                    at(a, t) == at(b, t + 1)
                    and at(a, t + 1) == at(b, t)
                    and at(a, t) != at(a, t + 1)
                ):
                    return ("e", i, j, (at(a, t), at(a, t + 1)), t)
    return None


def cbs(blocked, starts, goals, max_nodes=200000):
    """Conflict-based search; returns (sum of costs, paths, high-level nodes expanded)."""
    n = len(starts)
    cons = [(frozenset(), frozenset()) for _ in range(n)]
    paths = [st_astar(blocked, starts[i], goals[i]) for i in range(n)]
    if any(p is None for p in paths):
        return None, None, 0
    tie = itertools.count()
    openq = [(soc(paths, goals), next(tie), cons, paths)]
    expanded = 0
    while openq and expanded < max_nodes:
        cost, _, cons, paths = heapq.heappop(openq)
        expanded += 1
        conf = first_conflict(paths)
        if conf is None:
            return cost, paths, expanded
        kind, i, j, where, t = conf
        for a in (i, j):
            v, e = cons[a]
            if kind == "v":
                v = v | {(where, t)}
            else:
                u, w = where if a == i else (where[1], where[0])
                e = e | {(u, w, t)}
            new_cons = list(cons)
            new_cons[a] = (v, e)
            p = st_astar(blocked, starts[a], goals[a], v, e)
            if p is None:
                continue
            new_paths = list(paths)
            new_paths[a] = p
            heapq.heappush(
                openq, (soc(new_paths, goals), next(tie), new_cons, new_paths)
            )
    return None, None, expanded


def pp(blocked, starts, goals, order=None):
    """Prioritized planning in the given order; None if some agent finds no path."""
    order = order or list(range(len(starts)))
    paths = [None] * len(starts)
    v, e = set(), set()
    for k, a in enumerate(order):
        # lower-priority agents' starts are occupied at t = 0
        v0 = v | {(starts[b], 0) for b in order[k + 1 :]}
        # cells where higher-priority agents rest forever
        rest = {}
        for b in order[:k]:
            rest[paths[b][-1]] = len(paths[b]) - 1
        vv = set(v0)
        H = 60
        for c, t0 in rest.items():
            for t in range(t0, H):
                vv.add((c, t))
        p = st_astar(
            blocked, starts[a], goals[a], frozenset(vv), frozenset(e), horizon=H
        )
        if p is None:
            return None
        paths[a] = p
        for t, c in enumerate(p):
            v.add((c, t))
            if t + 1 < len(p):
                e.add((p[t + 1], c, t))  # forbid the reverse move (swap)
    return paths
