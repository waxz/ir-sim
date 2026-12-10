"""Warehouse layout, YAML generation, grid planner and line-of-sight helpers."""

from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np
import shapely
import yaml
from shapely.geometry import LineString, Point
from shapely.prepared import prep

WORLD_W, WORLD_H = 40.0, 20.0
DOCK_X = 10.0  # x < DOCK_X is the feature-rich zone (absolute map-matching fix)
ROBOT_R = 0.25

# Rack rows (centre y) x rack segments (centre x); cross aisles lie between segments.
RACK_ROWS_Y = (4.0, 8.0, 12.0, 16.0)
RACK_SEG_X = (16.0, 24.0, 32.0)
RACK_LEN, RACK_WID = 6.0, 1.0


def rack_specs() -> list[tuple[float, float, float, float]]:
    return [(x, y, RACK_LEN, RACK_WID) for y in RACK_ROWS_Y for x in RACK_SEG_X]


def write_world_yaml(path: Path, starts: np.ndarray, vmax: float = 1.5) -> None:
    """Write an IR-SIM world with omni robots at ``starts`` (N, 2) and the racks."""
    colors = ["royalblue", "tomato", "seagreen", "orange", "purple", "teal"]
    robots = [
        {
            "kinematics": {"name": "omni"},
            "shape": {"name": "circle", "radius": ROBOT_R},
            "state": [float(x), float(y), 0.0],
            "vel_min": [-vmax, -vmax],
            "vel_max": [vmax, vmax],
            "color": colors[i % len(colors)],
            "plot": {"show_trail": True, "trail_alpha": 0.15},
        }
        for i, (x, y) in enumerate(starts)
    ]
    obstacles = [
        {
            "shape": {"name": "rectangle", "length": ln, "width": wd},
            "state": [cx, cy, 0.0],
            "color": "gray",
        }
        for cx, cy, ln, wd in rack_specs()
    ]
    world = {
        "world": {
            "width": WORLD_W,
            "height": WORLD_H,
            "step_time": 0.1,
            "sample_time": 0.1,
            "offset": [0, 0],
            "collision_mode": "unobstructed",  # collisions are counted, not blocking
            "control_mode": "auto",
        },
        "robot": robots,
        "obstacle": obstacles,
    }
    path.write_text(yaml.safe_dump(world, sort_keys=False))


class Occluders:
    """Line-of-sight test against static racks (from the simulator's own geometry)
    and other robots (as discs)."""

    def __init__(self, static_geoms: list) -> None:
        self._union = prep(shapely.union_all(static_geoms))

    def hits_static(self, p: np.ndarray) -> bool:
        """True if a robot disc at ``p`` overlaps a rack."""
        return bool(self._union.intersects(Point(p).buffer(ROBOT_R)))

    def clear(self, a: np.ndarray, b: np.ndarray, robots: np.ndarray, skip=()) -> bool:
        if self._union.intersects(LineString([a, b])):
            return False
        ab = b - a
        denom = float(ab @ ab)
        for k, p in enumerate(robots):
            if k in skip:
                continue
            t = 0.0 if denom == 0 else float(np.clip((p - a) @ ab / denom, 0, 1))
            if np.linalg.norm(a + t * ab - p) < ROBOT_R:
                return False
        return True


class Grid:
    """Occupancy grid over the warehouse with Dijkstra shortest paths."""

    def __init__(self, static_geoms: list, res: float = 0.5, margin: float = 0.6):
        self.res = res
        self.nx, self.ny = int(WORLD_W / res), int(WORLD_H / res)
        xs = (np.arange(self.nx) + 0.5) * res
        ys = (np.arange(self.ny) + 0.5) * res
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")
        blocked = np.zeros((self.nx, self.ny), bool)
        for g in static_geoms:
            blocked |= shapely.contains_xy(g.buffer(margin), self.X, self.Y)
        blocked |= (margin > self.X) | (WORLD_W - margin < self.X)
        blocked |= (margin > self.Y) | (WORLD_H - margin < self.Y)
        self.free = ~blocked

    def cell(self, p) -> tuple[int, int]:
        i = int(np.clip(p[0] / self.res, 0, self.nx - 1))
        j = int(np.clip(p[1] / self.res, 0, self.ny - 1))
        if self.free[i, j]:
            return i, j
        # snap to the nearest free cell
        d = (self.X - p[0]) ** 2 + (self.Y - p[1]) ** 2
        d[~self.free] = np.inf
        k = np.unravel_index(np.argmin(d), d.shape)
        return int(k[0]), int(k[1])

    def xy(self, c) -> np.ndarray:
        return np.array([(c[0] + 0.5) * self.res, (c[1] + 0.5) * self.res])

    def dijkstra(self, src_xy):
        """Distance field and parent map from ``src_xy`` (8-connected)."""
        s = self.cell(src_xy)
        dist = np.full((self.nx, self.ny), np.inf)
        parent = {}
        dist[s] = 0.0
        pq = [(0.0, s)]
        steps = [
            (dx, dy, np.hypot(dx, dy) * self.res)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if (dx, dy) != (0, 0)
        ]
        while pq:
            d, (i, j) = heapq.heappop(pq)
            if d > dist[i, j]:
                continue
            for dx, dy, w in steps:
                a, b = i + dx, j + dy
                if not (0 <= a < self.nx and 0 <= b < self.ny and self.free[a, b]):
                    continue
                if dx and dy and not (self.free[i + dx, j] and self.free[i, j + dy]):
                    continue  # no diagonal corner cutting
                nd = d + w
                if nd < dist[a, b]:
                    dist[a, b] = nd
                    parent[(a, b)] = (i, j)
                    heapq.heappush(pq, (nd, (a, b)))
        return dist, parent

    def path(self, parent, src_xy, goal_xy) -> list[np.ndarray]:
        s, g = self.cell(src_xy), self.cell(goal_xy)
        out, c = [self.xy(g)], g
        while c != s:
            if c not in parent:
                return [self.xy(s)]
            c = parent[c]
            out.append(self.xy(c))
        return out[::-1]
