"""Planar odometry from differential-drive wheel encoders and an optional gyro.

Inputs are per-step wheel travel increments (metres), which an
:class:`~irsim_devices.sensors.encoder.Encoder` reading converts to via
:func:`ticks_to_distance`, plus the gyroscope z rate of an
:class:`~irsim_devices.sensors.imu.IMU`.

* :class:`DiffEncoderOdometry` — classic wheel-only dead reckoning.
* :class:`ImuEncoderOdometry` — heading from the gyro, with the gyro bias estimated
  online against the encoder yaw rate in a 2-state Kalman filter
  (state ``[heading, gyro_bias]``). Encoder yaw-rate innovations that are
  inconsistent with the filter are rejected as wheel slip, so slip does not corrupt
  heading. Translation still comes from the encoders (the IMU cannot observe
  distance), so slip *along* the direction of travel is flagged, not corrected.

Both keep the pose as ``(x, y, theta)`` in the frame of the first pose.
"""

from __future__ import annotations

import math

import numpy as np


def ticks_to_distance(
    d_ticks: float, cpr: int, wheel_radius: float, gear_ratio: float = 1.0
) -> float:
    """Wheel travel (m) for ``d_ticks`` encoder counts at the wheel shaft."""
    return 2.0 * math.pi * wheel_radius * d_ticks / (cpr * gear_ratio)


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class DiffEncoderOdometry:
    """Wheel-only dead reckoning (midpoint integration).

    Args:
        track_width: Distance between the drive wheels (m).
        pose: Initial ``(x, y, theta)``.
    """

    def __init__(self, track_width: float, pose=(0.0, 0.0, 0.0)) -> None:
        if track_width <= 0:
            raise ValueError("track_width must be positive")
        self.track_width = float(track_width)
        self.pose = np.asarray(pose, dtype=float).copy()

    def update(self, dt: float, d_left: float, d_right: float, **_) -> np.ndarray:
        d = 0.5 * (d_left + d_right)
        dth = (d_right - d_left) / self.track_width
        x, y, th = self.pose
        mid = th + 0.5 * dth
        self.pose = np.array(
            [x + d * math.cos(mid), y + d * math.sin(mid), _wrap(th + dth)]
        )
        return self.pose.copy()


class ImuEncoderOdometry(DiffEncoderOdometry):
    """Gyro heading + encoder distance, with zero-velocity gyro-bias calibration.

    Heading integrates the bias-corrected gyro. While the encoders report the
    robot stationary the gyro reading *is* its bias, so a scalar Kalman filter
    updates the bias estimate then (zero-velocity update). While moving, a constant
    gyro-vs-encoder yaw-rate disagreement cannot be told apart from a wheel
    calibration error, so the encoders are **not** used to learn the bias; they
    only flag slip: if the encoder yaw rate differs from the gyro by more than
    ``slip_thresh + slip_thresh_per_rate * |omega|`` the step is marked
    ``slipping``. Translation still comes from the encoders (the IMU cannot
    observe distance), so slip is flagged, not corrected, along the travel direction.

    Args:
        track_width: Distance between the drive wheels (m).
        gyro_noise: Gyro white-noise std per sample (rad/s).
        gyro_bias_walk: Gyro bias random walk (rad/s/sqrt(s)).
        stationary_eps: Wheel travel per step (m) below which the robot counts as
            stationary.
        slip_thresh: Base yaw-rate disagreement (rad/s) flagged as slip.
        slip_thresh_per_rate: Extra threshold per rad/s of turn rate.
        pose: Initial ``(x, y, theta)``.

    Attributes:
        gyro_bias: Current bias estimate (rad/s).
        slipping: ``True`` if the latest step was flagged as slip.
        n_slip: Count of steps flagged as slip.
    """

    def __init__(
        self,
        track_width: float,
        gyro_noise: float = 0.005,
        gyro_bias_walk: float = 1e-3,
        stationary_eps: float = 1e-5,
        slip_thresh: float = 0.15,
        slip_thresh_per_rate: float = 0.1,
        pose=(0.0, 0.0, 0.0),
    ) -> None:
        super().__init__(track_width, pose)
        self.gyro_noise = gyro_noise
        self.gyro_bias_walk = gyro_bias_walk
        self.stationary_eps = stationary_eps
        self.slip_thresh = slip_thresh
        self.slip_thresh_per_rate = slip_thresh_per_rate
        self.gyro_bias = 0.0
        self._P = 1e-2  # bias variance
        self.slipping = False
        self.n_slip = 0

    def update(
        self, dt: float, d_left: float, d_right: float, gyro_z: float = 0.0, **_
    ) -> np.ndarray:
        if dt <= 0:
            raise ValueError("dt must be positive")
        self._P += self.gyro_bias_walk**2 * dt
        stationary = abs(d_left) < self.stationary_eps and abs(d_right) < (
            self.stationary_eps
        )
        if stationary:  # zero-velocity update: gyro reading = bias + noise
            K = self._P / (self._P + self.gyro_noise**2)
            self.gyro_bias += K * (gyro_z - self.gyro_bias)
            self._P *= 1.0 - K
        omega = gyro_z - self.gyro_bias
        w_enc = (d_right - d_left) / self.track_width / dt
        self.slipping = (not stationary) and abs(w_enc - omega) > (
            self.slip_thresh + self.slip_thresh_per_rate * abs(omega)
        )
        self.n_slip += int(self.slipping)
        dth = omega * dt
        d = 0.5 * (d_left + d_right)
        x, y, th = self.pose
        mid = th + 0.5 * dth
        self.pose = np.array(
            [x + d * math.cos(mid), y + d * math.sin(mid), _wrap(th + dth)]
        )
        return self.pose.copy()
