"""Numerical tests for the IMU model."""

import numpy as np
import pytest

from irsim_devices.core import set_seed
from irsim_devices.sensors import IMU


def test_zero_noise_matches_truth():
    imu = IMU(state=np.zeros(3), noise=False, step_time=0.1)
    # constant yaw rate 0.5 rad/s, forward speed 1 m/s along x (theta ~ 0 start)
    imu.step(np.array([0.1, 0.0, 0.05]))
    assert imu.angular_velocity[2] == pytest.approx(0.5)
    assert imu.linear_acceleration[2] == pytest.approx(9.80665)


def test_heading_wrap_has_no_spike():
    imu = IMU(state=np.array([0.0, 0.0, 3.13]), noise=False, step_time=0.01)
    imu.step(np.array([0.0, 0.0, -3.13]))
    # true rotation is +(2*pi - 6.26) rad over 0.01 s
    expected = (2 * np.pi - 6.26) / 0.01
    assert imu.angular_velocity[2] == pytest.approx(expected, rel=1e-6)
    assert abs(imu.angular_velocity[2]) < 50.0


def test_no_first_step_acceleration_spike():
    imu = IMU(state=np.zeros(3), noise=False, step_time=0.1)
    for k in range(1, 5):
        imu.step(np.array([0.1 * k, 0.0, 0.0]))  # constant 1 m/s
        assert imu.linear_acceleration[0] == pytest.approx(0.0, abs=1e-9)


def test_body_frame_acceleration():
    imu = IMU(state=np.zeros(3), noise=False, step_time=1.0)
    th = np.pi / 2  # facing +y; world accel along +y is body +x
    imu.step(np.array([0.0, 0.0, th]))
    imu.step(np.array([0.0, 1.0, th]))  # v: 0 -> 1 m/s along +y
    assert imu.linear_acceleration[0] == pytest.approx(1.0)
    assert imu.linear_acceleration[1] == pytest.approx(0.0, abs=1e-9)


def test_white_noise_std_gaussian_model():
    set_seed(0)
    dt, n = 0.01, 20000
    imu = IMU(
        state=np.zeros(3), step_time=dt, noise_model="gaussian", profile="mpu6050"
    )
    z = []
    for _ in range(n):
        imu.step(np.zeros(3))
        z.append(imu.angular_velocity[2])
    assert np.std(z) == pytest.approx(8.73e-5 / np.sqrt(dt), rel=0.05)
    assert np.allclose(imu.gyro_bias, 0.0)


def test_bias_random_walk_variance_growth():
    dt, steps, runs = 0.1, 400, 200
    final = []
    for seed in range(runs):
        set_seed(seed)
        imu = IMU(state=np.zeros(3), step_time=dt, gyro_bias_walk_std=1e-3)
        for _ in range(steps):
            imu.step(np.zeros(3))
        final.append(imu.gyro_bias[2])
    # Var = K^2 * T
    expected = 1e-3 * np.sqrt(dt * steps)
    assert np.std(final) == pytest.approx(expected, rel=0.2)


def test_substepping_shapes():
    imu = IMU(state=np.zeros(3), step_time=0.05, imu_rate=1000)
    imu.step(np.zeros(3))
    assert imu.angular_velocity_batch.shape == (50, 3)


def test_shock_rate_is_per_step():
    set_seed(1)
    imu = IMU(
        state=np.zeros(3),
        step_time=0.05,
        imu_rate=1000,
        noise_model="gaussian",
        gyro_noise_std=0.0,
        accel_noise_std=0.0,
        shock_prob=0.1,
        shock_accel_std=5.0,
    )
    hits, n = 0, 2000
    for _ in range(n):
        imu.step(np.zeros(3))
        hits += int(np.any(np.abs(imu.linear_acceleration_batch[:, 0]) > 0))
    assert hits / n == pytest.approx(0.1, abs=0.03)
