"""
Unit tests for the SOC Extended Kalman Filter (ekf.py).

The properties we insist on:
  * Starting from a deliberately WRONG SOC, the filter converges to the truth.
  * With no noise and a correct start, it stays essentially exact.
  * Its reported uncertainty (sqrt of covariance) shrinks as it learns.
  * The covariance stays positive (a broken filter often goes negative).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from battery_model import BatteryParams, BatteryPlant
from ekf import SOCEKF


def _run(true_z0, est_z0, I=4.0, N=600, dt=1.0, v_noise=0.0, seed=0):
    p = BatteryParams()
    plant = BatteryPlant(p, x0=[true_z0, 0.0, 0.0, p.T_amb], seed=seed)
    ekf = SOCEKF(p, dt, x0=[est_z0, 0.0, 0.0])
    err = []
    for _ in range(N):
        plant.step(I, dt)
        Vt, _ = plant.measure(I, v_noise_std=v_noise)
        ekf.step(I, Vt)
        err.append(abs(plant.soc - ekf.soc))
    return np.array(err), plant, ekf


def test_converges_from_wrong_initial_soc():
    # Filter starts 25% SOC too high; must converge to within 2% SOC.
    err, plant, ekf = _run(true_z0=0.35, est_z0=0.60, v_noise=5e-3, seed=1)
    assert err[-1] < 0.02, f"final SOC error {err[-1]*100:.1f}% too large"
    # And it must be much better at the end than at the start.
    assert err[-1] < 0.25 * err[0]


def test_noise_free_correct_start_stays_accurate():
    err, plant, ekf = _run(true_z0=0.50, est_z0=0.50, v_noise=0.0)
    assert err.max() < 5e-3


def test_uncertainty_shrinks():
    p = BatteryParams()
    dt = 1.0
    plant = BatteryPlant(p, x0=[0.40, 0.0, 0.0, p.T_amb], seed=2)
    ekf = SOCEKF(p, dt, x0=[0.65, 0.0, 0.0])
    std0 = ekf.soc_std
    for _ in range(300):
        plant.step(4.0, dt)
        Vt, _ = plant.measure(4.0, v_noise_std=5e-3)
        ekf.step(4.0, Vt)
    assert ekf.soc_std < std0, "SOC uncertainty should decrease as filter learns"


def test_covariance_stays_positive():
    _, _, ekf = _run(true_z0=0.35, est_z0=0.60, v_noise=5e-3, seed=3)
    # Diagonal variances must remain strictly positive.
    assert np.all(np.diag(ekf.P) > 0)


def test_converges_under_discharge_too():
    # Same guarantee when discharging (I < 0).
    err, plant, ekf = _run(true_z0=0.70, est_z0=0.45, I=-4.0, v_noise=5e-3, seed=4)
    assert err[-1] < 0.02


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
