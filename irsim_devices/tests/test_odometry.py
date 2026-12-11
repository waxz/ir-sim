import numpy as np
import pytest

from irsim_devices.estimation import (
    DiffEncoderOdometry,
    ImuEncoderOdometry,
    ticks_to_distance,
)

B = 0.5


def _drive(odo, v, w, T, dt=0.02, gyro_bias=0.0, l_scale=1.0, slip=None, seed=0):
    rng = np.random.default_rng(seed)
    gt = np.zeros(3)
    for _ in range(150):  # initial 3 s at rest (zero-velocity calibration)
        odo.update(dt, 0.0, 0.0, gyro_z=gyro_bias + rng.normal(0, 0.005))
    for i in range(int(T / dt)):
        gt += dt * np.array(
            [v * np.cos(gt[2] + w * dt / 2), v * np.sin(gt[2] + w * dt / 2), w]
        )
        dl, dr = (v - w * B / 2) * dt, (v + w * B / 2) * dt
        dl, dr = dl * l_scale, dr
        if slip and slip[0] <= i * dt < slip[1]:
            dl *= 1.5
        gyro = w + gyro_bias + rng.normal(0, 0.005)
        odo.update(dt, dl + rng.normal(0, 1e-4), dr + rng.normal(0, 1e-4), gyro_z=gyro)
    return gt


def test_ticks_to_distance():
    assert ticks_to_distance(2048, 2048, 0.1) == pytest.approx(2 * np.pi * 0.1)


def test_wheel_only_straight_and_circle_exact():
    o = DiffEncoderOdometry(B)
    gt = _drive(o, 1.0, 0.0, 5.0)
    assert o.pose[0] == pytest.approx(gt[0], abs=0.02)
    o = DiffEncoderOdometry(B)
    gt = _drive(o, 1.0, 0.5, 12.0)
    assert np.linalg.norm(o.pose[:2] - gt[:2]) < 0.05


def test_gyro_bias_is_estimated_when_stationary():
    o = ImuEncoderOdometry(B)
    rng = np.random.default_rng(0)
    for _ in range(300):  # 6 s standing still
        o.update(0.02, 0.0, 0.0, gyro_z=0.02 + rng.normal(0, 0.005))
    assert o.gyro_bias == pytest.approx(0.02, abs=0.003)
    assert abs(o.pose[2]) < 0.02


def test_slip_is_rejected_and_heading_beats_wheel_only():
    wheel, fused = DiffEncoderOdometry(B), ImuEncoderOdometry(B)
    gt = _drive(wheel, 1.0, 0.0, 40.0, slip=(10.0, 14.0), l_scale=1.0)
    _drive(fused, 1.0, 0.0, 40.0, slip=(10.0, 14.0), l_scale=1.0)
    assert fused.n_slip > 0
    assert abs(fused.pose[2] - gt[2]) < 0.2 * abs(wheel.pose[2] - gt[2])
    assert abs(fused.pose[2] - gt[2]) < 0.05


def test_miscalibrated_wheel_heading_drift_is_corrected():
    wheel, fused = DiffEncoderOdometry(B), ImuEncoderOdometry(B)
    gt = _drive(wheel, 1.0, 0.0, 60.0, l_scale=0.98)
    _drive(fused, 1.0, 0.0, 60.0, l_scale=0.98)
    assert abs(wheel.pose[2] - gt[2]) > 0.1
    assert abs(fused.pose[2] - gt[2]) < 0.03
