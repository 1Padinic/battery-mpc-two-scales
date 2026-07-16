"""
Unit tests for the battery plant (battery_model.py).

Strategy: don't test the code against itself -- test it against *physics we can
work out by hand*. Each test encodes a property that must hold for any correct
2-RC + thermal cell:

  * OCV(z) is monotonically increasing and hits the right endpoints.
  * SOC obeys Coulomb counting:  dSOC = eta * I * t / Q_cap.
  * Each RC voltage relaxes to its steady state  Vj_ss = I * Rj.
  * The thermal node balances:  steady dT = Q_gen * R_th.
"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from battery_model import (BatteryParams, BatteryPlant, ocv, docv_dz,
                           _SOC_TABLE, _OCV_TABLE)


def test_ocv_endpoints_and_monotonic():
    z = np.linspace(0.0, 1.0, 1001)
    v = ocv(z)
    # Endpoints roughly match the table we fit to.
    assert abs(ocv(0.0) - 3.00) < 0.05
    assert abs(ocv(1.0) - 4.20) < 0.05
    # Monotonically increasing: no negative slope anywhere on [0,1].
    assert np.all(np.diff(v) > 0), "OCV(z) must be strictly increasing on [0,1]"


def test_ocv_fit_tracks_table():
    # Polynomial fit should reproduce the lookup points to within a few mV.
    err = np.max(np.abs(ocv(_SOC_TABLE) - _OCV_TABLE))
    assert err < 0.02, f"OCV fit error {err*1000:.1f} mV too large"


def test_docv_matches_numeric_derivative():
    z0 = 0.5
    num = (ocv(z0 + 1e-6) - ocv(z0 - 1e-6)) / 2e-6
    assert abs(docv_dz(z0) - num) < 1e-4


def test_coulomb_counting():
    # Charge at constant current; SOC should rise by eta*I*t/Q_cap.
    p = BatteryParams()
    plant = BatteryPlant(p, x0=[0.30, 0.0, 0.0, p.T_amb])
    I, dt, N = 6.0, 1.0, 300          # 6 A for 300 s
    for _ in range(N):
        plant.step(I, dt)
    expected = 0.30 + p.eta * I * (N * dt) / p.Q_cap
    assert abs(plant.soc - expected) < 1e-4


def test_rc_steady_state():
    # Hold a constant current MUCH longer than tau2; V1->I*R1, V2->I*R2.
    p = BatteryParams()
    plant = BatteryPlant(p, x0=[0.50, 0.0, 0.0, p.T_amb])
    I, dt = 5.0, 1.0
    for _ in range(5000):             # >> tau2 = 300 s
        plant.step(I, dt)
    _, V1, V2, _ = plant.x
    assert abs(V1 - I * p.R1) < 1e-3
    assert abs(V2 - I * p.R2) < 1e-3


def test_thermal_steady_state():
    # With constant current, temperature should settle at
    #   T_amb + Q_gen * R_th,  where Q_gen uses the steady RC voltages.
    p = BatteryParams()
    plant = BatteryPlant(p, x0=[0.50, 0.0, 0.0, p.T_amb])
    I, dt = 8.0, 1.0
    for _ in range(20000):            # >> thermal time constant C_th*R_th
        plant.step(I, dt)
    _, V1, V2, T = plant.x
    Q_gen = I**2 * p.R0 + V1**2 / p.R1 + V2**2 / p.R2
    T_expected = p.T_amb + Q_gen * p.R_th
    assert abs(T - T_expected) < 0.2


def test_charge_raises_soc_discharge_lowers():
    p = BatteryParams()
    plant = BatteryPlant(p, x0=[0.50, 0.0, 0.0, p.T_amb])
    plant.step(+10.0, 1.0)
    assert plant.soc > 0.50           # charging
    plant2 = BatteryPlant(p, x0=[0.50, 0.0, 0.0, p.T_amb])
    plant2.step(-10.0, 1.0)
    assert plant2.soc < 0.50          # discharging


def test_terminal_voltage_above_ocv_when_charging():
    # During charge the overpotentials push V_t above the open-circuit value.
    p = BatteryParams()
    plant = BatteryPlant(p, x0=[0.50, 0.1, 0.2, p.T_amb])
    Vt = plant.terminal_voltage(plant.x, I=5.0)
    assert Vt > ocv(0.50)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
