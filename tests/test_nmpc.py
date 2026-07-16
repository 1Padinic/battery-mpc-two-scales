"""
Unit tests for the NMPC controller (nmpc.py).

We test the controller's *decisions* against control intuition:
  * Far below the SOC target -> push maximum charging current (limit active).
  * Already at the target    -> command ~zero current (self-tapering).
  * Target below current SOC -> command discharge (negative current).
  * The hard current limit is never exceeded, and the solver stays healthy.
Closed-loop behaviour (constraint tapering, health trade-off) is checked
separately in test_closed_loop.py.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from battery_model import BatteryParams
from nmpc import NMPCController, PRESETS


def _mpc(z_ref=0.80, weights=None, **kw):
    # dt=5 s is the intended operating sample time: with Np=20 that is a 100 s
    # horizon, long enough for the controller to act on the cell's dynamics.
    # (At dt=1 s the 20 s horizon is too short to justify saturating the current.)
    p = BatteryParams()
    return NMPCController(p, dt=5.0, Np=20, Nc=5,
                          weights=weights or PRESETS["fast_charge"],
                          z_ref=z_ref, **kw), p


def test_solver_reports_optimal():
    mpc, p = _mpc()
    mpc.solve(np.array([0.30, 0.0, 0.0, p.T_amb]), u_prev=0.0)
    assert mpc.last_status == "optimal"


def test_max_current_far_from_target():
    mpc, p = _mpc(z_ref=0.80)
    u = mpc.solve(np.array([0.30, 0.0, 0.0, p.T_amb]), u_prev=0.0)
    assert u > 9.5, f"expected near-max charge current, got {u:.2f} A"


def test_self_tapers_at_target():
    mpc, p = _mpc(z_ref=0.80)
    u = mpc.solve(np.array([0.80, 0.0, 0.0, p.T_amb]), u_prev=0.0)
    assert abs(u) < 0.5, f"at target the controller should back off, got {u:.2f} A"


def test_discharges_when_target_below():
    mpc, p = _mpc(z_ref=0.30)
    u = mpc.solve(np.array([0.80, 0.0, 0.0, p.T_amb]), u_prev=0.0)
    assert u < -1.0, f"target below SOC should command discharge, got {u:.2f} A"


def test_respects_hard_current_limit():
    mpc, p = _mpc(z_ref=1.0, I_max=10.0)
    # Even with an extreme target the command must stay within +/-I_max.
    for z in [0.05, 0.3, 0.6, 0.95]:
        u = mpc.solve(np.array([z, 0.0, 0.0, p.T_amb]), u_prev=0.0)
        assert -10.0 - 1e-6 <= u <= 10.0 + 1e-6


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
