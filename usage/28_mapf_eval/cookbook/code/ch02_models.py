"""Chapter 2: robot models. Exact unicycle step vs Euler; Dubins shortest paths (six words), checked by integration."""

import math

import numpy as np
from common import check


def unicycle_exact(x, y, th, v, w, dt):
    if abs(w) < 1e-12:
        return x + v * dt * math.cos(th), y + v * dt * math.sin(th), th
    return (
        x + v / w * (math.sin(th + w * dt) - math.sin(th)),
        y - v / w * (math.cos(th + w * dt) - math.cos(th)),
        th + w * dt,
    )


def unicycle_euler(x, y, th, v, w, dt):
    return x + v * dt * math.cos(th), y + v * dt * math.sin(th), th + w * dt


def mod2pi(a):
    return a % (2 * math.pi)


def dubins(q0, q1, rho):
    """Shortest Dubins path (Shkel-Lumelsky formulas). Returns (length, word, segment lengths in units of rho)."""
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    D = math.hypot(dx, dy) / rho
    th = math.atan2(dy, dx)
    a, b = mod2pi(q0[2] - th), mod2pi(q1[2] - th)
    sa, sb, ca, cb, cab = (
        math.sin(a),
        math.sin(b),
        math.cos(a),
        math.cos(b),
        math.cos(a - b),
    )
    out = []
    p2 = 2 + D * D - 2 * cab + 2 * D * (sa - sb)  # LSL
    if p2 >= 0:
        t = math.atan2(cb - ca, D + sa - sb)
        out.append(("LSL", (mod2pi(-a + t), math.sqrt(p2), mod2pi(b - t))))
    p2 = 2 + D * D - 2 * cab + 2 * D * (sb - sa)  # RSR
    if p2 >= 0:
        t = math.atan2(ca - cb, D - sa + sb)
        out.append(("RSR", (mod2pi(a - t), math.sqrt(p2), mod2pi(-b + t))))
    p2 = -2 + D * D + 2 * cab + 2 * D * (sa + sb)  # LSR
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(-ca - cb, D + sa + sb) - math.atan2(-2, p)
        out.append(("LSR", (mod2pi(-a + t), p, mod2pi(-mod2pi(b) + t))))
    p2 = D * D - 2 + 2 * cab - 2 * D * (sa + sb)  # RSL
    if p2 >= 0:
        p = math.sqrt(p2)
        t = math.atan2(ca + cb, D - sa - sb) - math.atan2(2, p)
        out.append(("RSL", (mod2pi(a - t), p, mod2pi(b - t))))
    tmp = (6 - D * D + 2 * cab + 2 * D * (sa - sb)) / 8  # RLR
    if abs(tmp) <= 1:
        p = mod2pi(2 * math.pi - math.acos(tmp))
        t = mod2pi(a - math.atan2(ca - cb, D - sa + sb) + p / 2)
        out.append(("RLR", (t, p, mod2pi(a - b - t + p))))
    tmp = (6 - D * D + 2 * cab + 2 * D * (sb - sa)) / 8  # LRL
    if abs(tmp) <= 1:
        p = mod2pi(2 * math.pi - math.acos(tmp))
        t = mod2pi(-a - math.atan2(ca - cb, D + sa - sb) + p / 2)
        out.append(("LRL", (t, p, mod2pi(b - a - t + p))))
    word, seg = min(out, key=lambda o: sum(o[1]))
    return sum(seg) * rho, word, seg


def integrate(q0, word, seg, rho, steps=2000):
    x, y, th = q0
    for ch, L in zip(word, seg, strict=False):
        w = {"L": 1 / rho, "R": -1 / rho, "S": 0.0}[ch]
        for _ in range(steps):
            x, y, th = unicycle_exact(x, y, th, 1.0, w, L * rho / steps)
    return x, y, th


def main():
    print("Chapter 2: robot models")
    # exact vs Euler on a circle of radius 1 m, one lap
    for n in (
        64,
        640,
    ):  # steps per lap; compare after a quarter lap (a full Euler lap is a closed polygon)
        dt = 2 * math.pi / n
        qe, qx = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        for _ in range(n // 4):
            qe = unicycle_euler(*qe, 1.0, 1.0, dt)
            qx = unicycle_exact(*qx, 1.0, 1.0, dt)
        print(
            f"  quarter lap, dt={dt:.3f} s: Euler position error {math.hypot(qe[0] - 1, qe[1] - 1):.4f} m, "
            f"exact {math.hypot(qx[0] - 1, qx[1] - 1):.1e} m"
        )
    check(
        "exact arc integration stays on the circle",
        math.hypot(qx[0] - 1, qx[1] - 1) < 1e-9,
    )
    # Dubins
    rng = np.random.default_rng(0)
    worst, words = 0.0, {}
    for _ in range(300):
        q0 = (*rng.uniform(-5, 5, 2), rng.uniform(-math.pi, math.pi))
        q1 = (*rng.uniform(-5, 5, 2), rng.uniform(-math.pi, math.pi))
        L, word, seg = dubins(q0, q1, 1.0)
        e = integrate(q0, word, seg, 1.0)
        err = math.hypot(e[0] - q1[0], e[1] - q1[1]) + abs(
            (e[2] - q1[2] + math.pi) % (2 * math.pi) - math.pi
        )
        worst = max(worst, err)
        words[word] = words.get(word, 0) + 1
        assert math.hypot(q1[0] - q0[0], q1[1] - q0[1]) - 1e-9 <= L
    print(
        f"  300 random Dubins queries, worst end-pose error after integrating the path: {worst:.1e}"
    )
    print(f"  shortest words: {dict(sorted(words.items()))}")
    check("Dubins paths reach the goal pose", worst < 1e-6)
    L, word, _ = dubins((0, 0, 0), (0, 0, math.pi), 1.0)
    print(
        f"  turn around on the spot (rho=1): {word}, length {L:.3f} = {L / math.pi:.3f} pi"
    )


if __name__ == "__main__":
    main()
