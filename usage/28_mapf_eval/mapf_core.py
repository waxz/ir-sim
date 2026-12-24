"""
Multi-agent path finding (MAPF) proof of concept on a 4-connected grid.

Three planners, same instance format (grid, starts, goals as (row, col) cells):
  - independent: one A* per agent, ignores the others (lower bound on cost, not collision-free)
  - prioritized: space-time A* in agent order with a reservation table (classic, fast, incomplete)
  - cpsat: time-expanded network solved with OR-Tools CP-SAT; vertex and swap conflicts forbidden;
    smallest feasible makespan first, then minimum sum of costs at that makespan

A path is a list of cells, one per time step; an agent stays at its goal after its path ends.
"""

from __future__ import annotations

import heapq
import time
from collections import deque

import numpy as np

MOVES = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]


# ---------------------------------------------------------------- maps and instances
def warehouse(rows: int = 13, cols: int = 21) -> np.ndarray:
    """Shelf bars one cell high, aisles one cell wide, one cross aisle in the middle."""
    occ = np.zeros((rows, cols), bool)
    mid = cols // 2
    for r in range(2, rows - 2, 2):
        occ[r, 2 : cols - 2] = True
        occ[r, mid] = False
    return occ


def random_instance(occ: np.ndarray, n: int, seed: int):
    rng = np.random.default_rng(seed)
    free = [tuple(c) for c in np.argwhere(~occ)]
    idx = rng.permutation(len(free))
    starts = [free[i] for i in idx[:n]]
    goals = [free[i] for i in idx[n : 2 * n]]
    return starts, goals


def neighbors(occ, c):
    r, k = c
    for dr, dk in MOVES:
        rr, kk = r + dr, k + dk
        if 0 <= rr < occ.shape[0] and 0 <= kk < occ.shape[1] and not occ[rr, kk]:
            yield (rr, kk)


def bfs_dist(occ, src):
    d = np.full(occ.shape, np.iinfo(np.int32).max, np.int64)
    d[src] = 0
    q = deque([src])
    while q:
        c = q.popleft()
        for nb in neighbors(occ, c):
            if d[nb] > d[c] + 1:
                d[nb] = d[c] + 1
                q.append(nb)
    return d


# ---------------------------------------------------------------- metrics
def at(path, t):
    return path[min(t, len(path) - 1)]


def soc(paths, goals):
    """Sum of costs: per agent, the last time it is not at its goal, plus one."""
    total = 0
    for p, g in zip(paths, goals, strict=False):
        last = len(p) - 1
        while last > 0 and p[last - 1] == g:
            last -= 1
        total += last
    return total


def conflicts(paths):
    """Count vertex and swap conflicts between agents."""
    T = max(len(p) for p in paths)
    v = e = 0
    for t in range(T):
        seen = {}
        for a, p in enumerate(paths):
            c = at(p, t)
            if c in seen:
                v += 1
            seen[c] = a
        if t + 1 < T:
            moves = {(at(p, t), at(p, t + 1)) for p in paths}
            for p in paths:
                u, w = at(p, t), at(p, t + 1)
                if u != w and (w, u) in moves:
                    e += 1
    return v, e // 2


# ---------------------------------------------------------------- planners
def space_time_astar(occ, s, g, hmap, vres, eres, goal_res_after, horizon):
    """A* over (cell, t). vres: set of (cell, t); eres: set of (u, v, t) moves u->v at t->t+1.
    goal_res_after: cell -> time after which the cell is permanently taken by a finished agent."""
    # earliest time we may stop at the goal: after the last reservation of the goal cell
    last_goal_res = max([t for (c, t) in vres if c == g], default=-1)
    open_ = [(hmap[s], 0, s, None)]
    parent = {}
    best = {(s, 0): 0}
    while open_:
        _f, t, c, par = heapq.heappop(open_)
        if (c, t) in parent:
            continue
        parent[(c, t)] = par
        if c == g and t > last_goal_res:
            path = [(c, t)]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return [x[0] for x in reversed(path)]
        if t >= horizon:
            continue
        for nb in neighbors(occ, c):
            nt = t + 1
            if (nb, nt) in vres or (nb, c, t) in eres:
                continue
            if nb in goal_res_after and nt >= goal_res_after[nb]:
                continue
            if best.get((nb, nt), 1 << 30) <= nt:
                continue
            best[(nb, nt)] = nt
            heapq.heappush(open_, (nt + hmap[nb], nt, nb, (c, t)))
    return None


def plan_independent(occ, starts, goals):
    paths = []
    for s, g in zip(starts, goals, strict=False):
        h = bfs_dist(occ, g)
        p = space_time_astar(occ, s, g, h, set(), set(), {}, 10 * occ.size)
        paths.append(p)
    return paths


def plan_prioritized(occ, starts, goals, horizon=None):
    horizon = horizon or 4 * occ.size
    vres, eres, goal_after = set(), set(), {}
    # start cells are taken at t=0 by their owners; reserve them for a short while to avoid instant hits
    paths = []
    for a, (s, g) in enumerate(zip(starts, goals, strict=False)):
        h = bfs_dist(occ, g)
        own_start = {(starts[b], 0) for b in range(len(starts)) if b > a}
        p = space_time_astar(occ, s, g, h, vres | own_start, eres, goal_after, horizon)
        if p is None:
            return None
        for t, c in enumerate(p):
            vres.add((c, t))
            if t + 1 < len(p):
                eres.add((c, p[t + 1], t))
        goal_after[g] = len(p) - 1
        paths.append(p)
    return paths


def plan_cpsat(occ, starts, goals, time_limit=30.0, workers=8, max_extra=12, log=False):
    """Time-expanded network on OR-Tools CP-SAT. Returns (paths, info)."""
    from ortools.sat.python import cp_model

    n = len(starts)
    d_from = [bfs_dist(occ, s) for s in starts]
    d_to = [bfs_dist(occ, g) for g in goals]
    lb = max(int(d_from[a][goals[a]]) for a in range(n))
    free = [tuple(c) for c in np.argwhere(~occ)]
    t0 = time.perf_counter()
    for T in range(lb, lb + max_extra + 1):
        left = time_limit - (time.perf_counter() - t0)
        if left <= 0:
            break
        m = cp_model.CpModel()
        x = {}  # (a, t, cell) -> bool
        for a in range(n):
            for t in range(T + 1):
                for c in free:
                    if d_from[a][c] <= t and d_to[a][c] <= T - t:
                        x[a, t, c] = m.new_bool_var("")
        y = {}  # (a, t, u, v) -> bool, move u->v between t and t+1 (u == v is a wait)
        for (a, t, u), xv in list(x.items()):
            if t == T:
                continue
            outs = []
            for v in neighbors(occ, u):
                if (a, t + 1, v) in x:
                    y[a, t, u, v] = m.new_bool_var("")
                    outs.append(y[a, t, u, v])
            m.add(sum(outs) == xv)
        ins = {}
        for (a, t, _u, v), yv in y.items():
            ins.setdefault((a, t + 1, v), []).append(yv)
        for (a, t, c), xv in x.items():
            if t > 0:
                m.add(sum(ins.get((a, t, c), [])) == xv)
        for a in range(n):
            m.add(x[a, 0, starts[a]] == 1)
            m.add(x[a, T, goals[a]] == 1)
        # vertex conflicts
        occ_tc = {}
        for (_a, t, c), xv in x.items():
            occ_tc.setdefault((t, c), []).append(xv)
        for lst in occ_tc.values():
            if len(lst) > 1:
                m.add_at_most_one(lst)
        # swap conflicts (edge used in both directions in the same step)
        edge = {}
        for (_a, t, u, v), yv in y.items():
            if u != v:
                key = (t, min(u, v), max(u, v))
                edge.setdefault(key, []).append(yv)
        for lst in edge.values():
            if len(lst) > 1:
                m.add_at_most_one(lst)
        # sum of costs: done[a,t] = at goal from t onward
        cost = []
        for a in range(n):
            g = goals[a]
            done = [m.new_bool_var("") for _ in range(T + 1)]
            m.add(done[T] == 1)
            for t in range(T + 1):
                if (a, t, g) in x:
                    m.add_implication(done[t], x[a, t, g])
                else:
                    m.add(done[t] == 0)
                if t < T:
                    m.add_implication(done[t], done[t + 1])
                    # leaving the goal state only if not at goal: done[t] >= x[a,t,g] and done[t+1]
                    if (a, t, g) in x:
                        m.add_bool_or([done[t], x[a, t, g].Not(), done[t + 1].Not()])
            cost += [1 - dv for dv in done[:T]]
        m.minimize(sum(cost))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = left
        solver.parameters.num_workers = workers
        solver.parameters.log_search_progress = log
        st = solver.solve(m)
        if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            paths = []
            for a in range(n):
                p = []
                for t in range(T + 1):
                    p.append(
                        next(
                            c
                            for c in free
                            if (a, t, c) in x and solver.value(x[a, t, c])
                        )
                    )
                paths.append(p)
            info = {
                "makespan": T,
                "optimal": st == cp_model.OPTIMAL,
                "soc": int(solver.objective_value),
                "bound": int(solver.best_objective_bound),
                "vars": len(x) + len(y),
                "time": time.perf_counter() - t0,
            }
            return paths, info
        if st not in (cp_model.INFEASIBLE,):
            break  # time ran out on this makespan
    return None, {"time": time.perf_counter() - t0}
