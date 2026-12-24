"""How fast is ir-sim? Time per env.step for robot count, obstacles, grid maps and lidar (display off).
python sim_speed.py            # table
python sim_speed.py profile    # cProfile of two typical cases
"""

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import yaml

import irsim

TMP = os.environ.get("TMPDIR")


def make(cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, dir=TMP) as f:
        yaml.safe_dump(cfg, f)
    env = irsim.make(f.name, display=False, save_ani=False, seed=0)
    os.unlink(f.name)
    return env


def robots(n, side, r=0.2, lidar=False):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n):
        x, y = rng.uniform(1, side - 1, 2)
        d = {
            "kinematics": {"name": "omni"},
            "shape": {"name": "circle", "radius": r},
            "state": [float(x), float(y), 0],
            "goal": [float(side - x), float(side - y), 0],
            "vel_max": [1, 1],
            "vel_min": [-1, -1],
        }
        if lidar:
            d["sensors"] = [
                {
                    "type": "lidar2d",
                    "range_min": 0,
                    "range_max": 10,
                    "angle_range": 6.28,
                    "number": 360,
                    "noise": False,
                }
            ]
        out.append(d)
    return out


def case(name, n, obstacles=None, grid=None, lidar=False, side=None):
    side = side or max(20, int(4 * np.sqrt(n)) + 4)
    world = {
        "width": side,
        "height": side,
        "step_time": 0.1,
        "sample_time": 0.1,
        "collision_mode": "unobstructed",
        "control_mode": "auto",
    }
    if grid:
        world["obstacle_map"] = grid
    cfg = {"world": world, "robot": robots(n, side, lidar=lidar)}
    if obstacles:
        cfg["obstacle"] = obstacles(side)
    return name, cfg


def boxes(k):
    def f(side):
        rng = np.random.default_rng(1)
        return [
            {
                "shape": {"name": "rectangle", "length": 1.0, "width": 0.6},
                "state": [float(x), float(y), 0],
            }
            for x, y in rng.uniform(2, side - 2, (k, 2))
        ]

    return f


PERLIN = {
    "name": "perlin",
    "resolution": 0.1,
    "complexity": 0.08,
    "fill": 0.15,
    "fractal": 1,
    "attenuation": 0.5,
    "seed": 56,
}


def timed(cfg, steps=150, warm=10):
    env = make(cfg)
    acts = [np.array([[0.5], [0.3]]) for _ in env.robot_list]
    for _ in range(warm):
        env.step(acts)
    t = time.perf_counter()
    for _ in range(steps):
        env.step(acts)
    dt = (time.perf_counter() - t) / steps
    env.end(0)
    return dt


CASES = (
    [case(f"empty, {n} robots", n) for n in (1, 10, 50, 100, 200)]
    + [case(f"20 boxes, {n} robots", n, boxes(20)) for n in (1, 10, 50)]
    + [case(f"200 boxes, {n} robots", n, boxes(200), side=40) for n in (1, 10)]
    + [
        case(f"perlin grid 30x30 m @0.1, {n} robots", n, grid=PERLIN, side=30)
        for n in (1, 10)
    ]
    + [
        case(f"lidar 360 beams, 20 boxes, {n} robots", n, boxes(20), lidar=True)
        for n in (1, 10)
    ]
    + [
        case(
            f"lidar 360 beams, perlin grid, {n} robots",
            n,
            grid=PERLIN,
            lidar=True,
            side=30,
        )
        for n in (1,)
    ]
)

if __name__ == "__main__":
    if sys.argv[1:] == ["profile"]:
        import cProfile
        import pstats

        for name, cfg in [CASES[3], CASES[-1]]:
            env = make(cfg)
            acts = [np.array([[0.5], [0.3]]) for _ in env.robot_list]
            pr = cProfile.Profile()
            pr.enable()
            for _ in range(50):
                env.step(acts)
            pr.disable()
            env.end(0)
            print(f"\n### {name}: 50 steps")
            pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
        raise SystemExit
    print("| case | ms per step | steps/s | x real time (step 0.1 s) | robot-steps/s |")
    print("|---|---|---|---|---|")
    rows = []
    for name, cfg in CASES:
        dt = timed(cfg)
        n = len(cfg["robot"])
        print(
            f"| {name} | {dt * 1e3:.2f} | {1 / dt:.0f} | {0.1 / dt:.0f} | {n / dt:.0f} |",
            flush=True,
        )
        rows.append({"case": name, "ms": dt * 1e3, "n": n})
    Path("results/sim_speed.json").write_text(json.dumps(rows, indent=1))
