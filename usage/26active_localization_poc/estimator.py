"""Joint EKF for N planar robots.

State per robot: position (x, y) and velocity-measurement bias (bx, by).
Prediction uses bias-corrupted velocity odometry; updates are absolute fixes
(map matching in the feature-rich zone) and pairwise relative-position
measurements (a teammate seen by LiDAR).  A single joint filter keeps all
cross-correlations, so repeated mutual observations never double count
(no data incest).  It is a centralised upper bound for a decentralised system.
"""

from __future__ import annotations

import numpy as np


class JointEKF:
    def __init__(
        self,
        pos0: np.ndarray,
        sigma_pos=0.05,
        sigma_bias=0.05,
        q_vel=0.05,
        q_scale=0.02,
        q_bias=0.003,
    ):
        self.n = len(pos0)
        self.x = np.zeros(4 * self.n)
        for i, p in enumerate(pos0):
            self.x[4 * i : 4 * i + 2] = p
        self.P = np.zeros((4 * self.n, 4 * self.n))
        for i in range(self.n):
            self.P[4 * i : 4 * i + 2, 4 * i : 4 * i + 2] = sigma_pos**2 * np.eye(2)
            self.P[4 * i + 2 : 4 * i + 4, 4 * i + 2 : 4 * i + 4] = (
                sigma_bias** 2 * np.eye(2)
            )
        self.q_vel, self.q_scale, self.q_bias = q_vel, q_scale, q_bias

    def pos(self, i: int) -> np.ndarray:
        return self.x[4 * i : 4 * i + 2]

    def cov(self, i: int) -> np.ndarray:
        return self.P[4 * i : 4 * i + 2, 4 * i : 4 * i + 2]

    def predict(self, u: np.ndarray, dt: float) -> None:
        """u: (N, 2) measured velocities (true + bias + noise)."""
        F = np.eye(4 * self.n)
        Q = np.zeros_like(F)
        for i in range(self.n):
            p, b = slice(4 * i, 4 * i + 2), slice(4 * i + 2, 4 * i + 4)
            self.x[p] += (u[i] - self.x[b]) * dt
            F[p, b] = -dt * np.eye(2)
            qp = (np.hypot(self.q_vel, self.q_scale * np.linalg.norm(u[i])) * dt) ** 2
            Q[p, p] = qp * np.eye(2)
            Q[b, b] = (self.q_bias**2 * dt) * np.eye(2)
        self.P = F @ self.P @ F.T + Q

    def _update(self, H: np.ndarray, innov: np.ndarray, R: np.ndarray) -> float:
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x += K @ innov
        I_KH = np.eye(4 * self.n) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form
        return float(innov @ np.linalg.solve(S, innov))

    def update_abs(self, i: int, z: np.ndarray, sigma: float) -> None:
        H = np.zeros((2, 4 * self.n))
        H[:, 4 * i : 4 * i + 2] = np.eye(2)
        self._update(H, z - self.pos(i), sigma**2 * np.eye(2))

    def update_rel(self, i: int, j: int, z: np.ndarray, sigma: float) -> None:
        """z = p_j - p_i + noise."""
        H = np.zeros((2, 4 * self.n))
        H[:, 4 * i : 4 * i + 2] = -np.eye(2)
        H[:, 4 * j : 4 * j + 2] = np.eye(2)
        self._update(H, z - (self.pos(j) - self.pos(i)), sigma**2 * np.eye(2))


def posterior_trace(P_t: np.ndarray, P_s: np.ndarray, sigma: float) -> float:
    """Trace of the target's 2x2 covariance after one relative measurement from a
    support robot with own covariance ``P_s`` (cross-correlations ignored)."""
    R = sigma**2 * np.eye(2) + P_s
    return float(np.trace(np.linalg.inv(np.linalg.inv(P_t) + np.linalg.inv(R))))
