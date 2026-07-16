"""
Closed-loop verification tests: plant + EKF + MPC running together.

These are the system-level guarantees -- the ones that actually matter for the
project's claims:
  * The EKF converges to the true SOC inside the loop (not just in isolation).
  * The MPC never violates the current / voltage / temperature limits and
    reaches the SOC target.
  * On a thermally-stressed cell, MPC honours the 45 C limit while the
    temperature-blind CC-CV baseline overheats -- the core value proposition.
  * The health-aware objective lowers cumulative polarization vs plain
    fast-charge.

Horizons/durations are trimmed for test speed while still exercising the
behaviour with margin.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from battery_model import BatteryParams
from nmpc import NMPCController, PRESETS
from simulate import (simulate, make_mpc_policy, make_cccv_policy,
                      time_to_soc, constraint_report)

DT = 1.0


def _mpc(params, preset, **kw):
    # Slightly shorter horizon than the demo (Np=15) purely to keep tests fast.
    return NMPCController(params, DT, Np=15, Nc=4, weights=PRESETS[preset],
                          z_ref=0.80, V_max=4.19, T_max=44.5, **kw)


def test_ekf_converges_in_closed_loop():
    pp = BatteryParams()
    log = simulate(make_mpc_policy(_mpc(pp, "fast_charge")), pp, pp,
                   dt=DT, t_end=500, est_z0=0.35, seed=1)
    assert abs(log["soc_err"][-1]) < 0.02        # within 2% SOC by the end


def test_mpc_respects_all_limits_and_reaches_target():
    pp = BatteryParams()
    log = simulate(make_mpc_policy(_mpc(pp, "fast_charge")), pp, pp,
                   dt=DT, t_end=900, seed=1)
    rep = constraint_report(log)
    assert not rep["I_violation"]
    assert not rep["V_violation"]
    assert not rep["T_violation"]
    assert time_to_soc(log, 0.80, DT) is not None     # target reached


def test_mpc_thermal_advantage_over_cccv():
    # Low-impedance cell, hot + poorly cooled -> temperature is the binding limit.
    hot = BatteryParams(R0=0.006, R1=0.010, C1=2000.0, R2=0.015, C2=12000.0,
                        T_amb=32.0, R_th=8.0)
    x0 = (0.20, 0, 0, 32.0)
    log_mpc = simulate(make_mpc_policy(_mpc(hot, "fast_charge")), hot, hot,
                       dt=DT, t_end=800, x0_true=x0, seed=1)
    log_cccv = simulate(make_cccv_policy(z_ref=0.80), hot, hot,
                        dt=DT, t_end=800, x0_true=x0, seed=1)
    rep_mpc = constraint_report(log_mpc)
    rep_cccv = constraint_report(log_cccv)
    # MPC keeps temperature within limit; CC-CV (blind to temperature) exceeds it.
    assert not rep_mpc["T_violation"], f"MPC T_peak={rep_mpc['T_peak']:.1f} should be <=45"
    assert rep_cccv["T_peak"] > 45.0, f"CC-CV should overheat, got {rep_cccv['T_peak']:.1f}"


def test_health_aware_reduces_polarization():
    hot = BatteryParams(R0=0.006, R1=0.010, C1=2000.0, R2=0.015, C2=12000.0,
                        T_amb=32.0, R_th=8.0)
    x0 = (0.20, 0, 0, 32.0)
    kw = dict(dt=DT, t_end=1000, x0_true=x0, seed=1)
    log_fast = simulate(make_mpc_policy(_mpc(hot, "fast_charge")), hot, hot, **kw)
    log_health = simulate(make_mpc_policy(_mpc(hot, "health_aware")), hot, hot, **kw)
    pol_fast = np.mean(np.abs(log_fast["V1t"]) + np.abs(log_fast["V2t"]))
    pol_health = np.mean(np.abs(log_health["V1t"]) + np.abs(log_health["V2t"]))
    assert pol_health < pol_fast, "health-aware should lower mean polarization"


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
