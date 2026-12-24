"""Chapter 9: reactive methods. A potential field stuck in a U; two agents swapping with ORCA."""

import math

import numpy as np
from common import check


def potential_field():
    goal = np.array([10.0, 0.0])
    # U-shaped wall of points opening towards the robot
    wall = [np.array([6.0, y]) for y in np.linspace(-2, 2, 21)]
    wall += [np.array([x, 2.0]) for x in np.linspace(4, 6, 11)] + [
        np.array([x, -2.0]) for x in np.linspace(4, 6, 11)
    ]
    x = np.array([0.0, 0.0])
    for _ in range(4000):
        f = (goal - x) / max(np.linalg.norm(goal - x), 1e-9)  # attractive, unit
        for w in wall:
            d = np.linalg.norm(x - w)
            if d < 1.5:
                f += 0.15 * (1 / d - 1 / 1.5) / d**2 * (x - w) / d  # repulsive (Khatib)
        x = x + 0.01 * f
    return x, np.linalg.norm(goal - x), np.linalg.norm(f)


def orca_half_plane(pa, pb, va, vb, r, tau):
    """ORCA constraint for agent a against b (van den Berg et al. 2011): returns (point, normal) of the half-plane
    {v : (v - point) . normal >= 0}."""
    p, v = pb - pa, va - vb
    R = 2 * r
    w = v - p / tau
    wl = np.linalg.norm(w)
    dot = np.dot(w, p)
    if dot < 0 and dot * dot > R * R * wl * wl:  # project on the cut-off circle
        n = w / wl
        u = (R / tau - wl) * n
    else:  # project on a leg of the cone
        L = math.sqrt(max(np.dot(p, p) - R * R, 1e-12))
        if p[0] * w[1] - p[1] * w[0] > 0:
            d = np.array([p[0] * L - p[1] * R, p[0] * R + p[1] * L]) / np.dot(p, p)
        else:
            d = -np.array([p[0] * L + p[1] * R, -p[0] * R + p[1] * L]) / np.dot(p, p)
        u = np.dot(v, d) * d - v
        n = np.array(
            [-d[1], d[0]]
        )  # feasible side of the leg (RVO2: det(d, point - v) <= 0)
    return va + 0.5 * u, n


def orca_swap(tau=2.0, r=0.5, vmax=1.0, dt=0.05):
    pos = [
        np.array([0.0, 0.01]),
        np.array([10.0, -0.01]),
    ]  # tiny offset breaks the exact symmetry
    goal = [np.array([10.0, 0.0]), np.array([0.0, 0.0])]
    vel = [np.zeros(2), np.zeros(2)]
    dmin, t = math.inf, 0.0
    while t < 30:
        new = []
        for a in (0, 1):
            b = 1 - a
            pref = goal[a] - pos[a]
            pref = (
                pref / max(np.linalg.norm(pref), 1e-9) * min(vmax, np.linalg.norm(pref))
            )
            pt, n = orca_half_plane(pos[a], pos[b], vel[a], vel[b], r, tau)
            v = (
                pref if np.dot(pref - pt, n) >= 0 else pref - np.dot(pref - pt, n) * n
            )  # closest feasible to pref
            if np.linalg.norm(v) > vmax:
                v = v / np.linalg.norm(v) * vmax
            new.append(v)
        vel = new
        pos = [pos[a] + vel[a] * dt for a in (0, 1)]
        dmin = min(dmin, np.linalg.norm(pos[0] - pos[1]))
        t += dt
        if all(np.linalg.norm(pos[a] - goal[a]) < 0.05 for a in (0, 1)):
            break
    return dmin, t, [np.linalg.norm(pos[a] - goal[a]) for a in (0, 1)]


def main():
    print("Chapter 9: reactive methods")
    x, dg, fn = potential_field()
    print(
        f"  potential field: stops at ({x[0]:.2f}, {x[1]:.2f}), {dg:.2f} m from the goal, |force| {fn:.3f}"
    )
    check("the potential field is trapped in the U (local minimum)", dg > 3)
    dmin, t, err = orca_swap()
    print(
        f"  ORCA head-on swap (r = 0.5): min distance {dmin:.3f} m (needs >= 1.0), both arrive after {t:.1f} s"
    )
    check("ORCA keeps the two agents apart", dmin >= 1.0 - 0.02)
    check("ORCA agents reach their goals", max(err) < 0.05)


if __name__ == "__main__":
    main()
