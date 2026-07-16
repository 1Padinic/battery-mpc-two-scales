"""
simulate.py
===========
The CLOSED LOOP. This is where the three pieces meet:

    plant  --(noisy V_t, T)-->  EKF  --(x_hat)-->  controller  --(I)-->  plant

Each sample step k:
  1. The plant emits noisy sensor readings for its CURRENT true state.
  2. The EKF consumes (I_{k-1}, V_t) and updates its SOC/voltage estimate.
  3. The controller (MPC or the CC-CV baseline) uses the estimate + measured
     temperature to choose the current I_k.
  4. I_k is applied and the plant integrates forward to step k+1.

Crucially the controller and EKF NEVER read the plant's true internal state --
only measurements. `ctrl_params` / `ekf_params` can differ from the plant's
true parameters, which is how we probe robustness to model mismatch.
"""
from __future__ import annotations
import numpy as np
from battery_model import BatteryParams, BatteryPlant
from ekf import SOCEKF
from nmpc import NMPCController, PRESETS


def simulate(policy, plant_params: BatteryParams, ekf_params: BatteryParams,
             dt=1.0, t_end=2000.0,
             x0_true=(0.20, 0.0, 0.0, 25.0),
             est_z0=0.35,
             v_noise=5e-3, t_noise=0.2, seed=0):
    """Run one closed-loop experiment.

    policy(k, x_est, T_meas, Vt_meas, u_prev) -> current I  [A]
        x_est = [z_hat, V1_hat, V2_hat] from the EKF; T_meas from the sensor.

    Returns a dict of time-series numpy arrays for plotting/analysis.
    """
    plant = BatteryPlant(plant_params, x0=list(x0_true), seed=seed)
    ekf = SOCEKF(ekf_params, dt, x0=[est_z0, 0.0, 0.0])

    n = int(round(t_end / dt))
    log = {k: np.zeros(n) for k in
           ["t", "I", "Vt", "Vt_true", "T", "soc_true", "soc_est", "soc_err", "V1t", "V2t"]}

    u_prev = 0.0
    for k in range(n):
        # 1. sensors (noisy) for the current true state
        Vt_meas, T_meas = plant.measure(u_prev, v_noise_std=v_noise, t_noise_std=t_noise)
        Vt_true = plant.terminal_voltage(plant.x, u_prev)   # noise-free, for honest checks
        # 2. estimator update (uses the PREVIOUS current + this voltage)
        x_est = ekf.step(u_prev, Vt_meas)          # [z, V1, V2]
        # 3. control decision
        I = policy(k, x_est, T_meas, Vt_meas, u_prev)
        # 4. log, then apply and advance
        log["t"][k] = k * dt
        log["I"][k] = I
        log["Vt"][k] = Vt_meas
        log["Vt_true"][k] = Vt_true
        log["T"][k] = plant.temperature
        log["soc_true"][k] = plant.soc
        log["soc_est"][k] = ekf.soc
        log["soc_err"][k] = ekf.soc - plant.soc
        log["V1t"][k] = plant.x[1]
        log["V2t"][k] = plant.x[2]
        plant.step(I, dt)
        u_prev = I

    return log


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
def make_mpc_policy(mpc: NMPCController):
    """Wrap an NMPC controller as a simulate() policy."""
    def policy(k, x_est, T_meas, Vt_meas, u_prev):
        x_mpc = np.array([x_est[0], x_est[1], x_est[2], T_meas])
        return mpc.solve(x_mpc, u_prev=u_prev)
    return policy


def make_cccv_policy(I_max=10.0, V_max=4.2, z_ref=0.80, Kp=150.0):
    """Classic Constant-Current / Constant-Voltage charging -- the baseline
    that MPC has to beat.

    * CC phase: drive the maximum current while terminal voltage is below V_max.
    * CV phase: once V_max is reached, use simple proportional feedback to hold
      the voltage at V_max (which naturally tapers the current).
    * Stop (I=0) once the estimated SOC reaches the target.
    CC-CV is a fixed heuristic: it reacts to voltage only, never anticipates the
    limit, and has no notion of temperature."""
    band = 0.10           # start folding back this far below V_max (avoids overshoot)
    state = {"I": 0.0}
    def policy(k, x_est, T_meas, Vt_meas, u_prev):
        z_est = x_est[0]
        if z_est >= z_ref:
            state["I"] = 0.0
        elif Vt_meas < V_max - band:
            state["I"] = I_max                          # CC phase
        else:
            # CV phase with foldback: begin tapering inside the band so the
            # terminal voltage eases up to the limit instead of overshooting.
            state["I"] = np.clip(u_prev - Kp * (Vt_meas - (V_max - band)), 0.0, I_max)
        return state["I"]
    return policy


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def time_to_soc(log, target, dt=1.0):
    """First time [s] the TRUE SOC reaches `target`, or None if never."""
    idx = np.where(log["soc_true"] >= target)[0]
    return float(idx[0] * dt) if len(idx) else None


def constraint_report(log, I_max=10.0, V_min=2.5, V_max=4.2, T_min=0.0, T_max=45.0,
                      tol_I=1e-3, tol_V=2e-3, tol_T=1e-2):
    """Summarize peak values and whether any limit was violated. Violations are
    judged on the TRUE (noise-free) terminal voltage so sensor noise doesn't
    create phantom violations; the noisy measurement is only for plotting."""
    Vt_true = log["Vt_true"]
    return {
        "I_peak": float(np.max(np.abs(log["I"]))),
        "V_peak": float(np.max(Vt_true)),
        "V_min": float(np.min(Vt_true)),
        "T_peak": float(np.max(log["T"])),
        "I_violation": bool(np.max(np.abs(log["I"])) > I_max + tol_I),
        "V_violation": bool(np.max(Vt_true) > V_max + tol_V or np.min(Vt_true) < V_min - tol_V),
        "T_violation": bool(np.max(log["T"]) > T_max + tol_T),
    }


if __name__ == "__main__":
    # Fast-charge: MPC vs CC-CV, identical cell and noise.
    pp = BatteryParams()
    dt = 1.0
    mpc = NMPCController(pp, dt=dt, Np=20, Nc=5, weights=PRESETS["fast_charge"], z_ref=0.80)

    log_mpc = simulate(make_mpc_policy(mpc), pp, pp, dt=dt, t_end=1600, seed=1)
    log_cccv = simulate(make_cccv_policy(z_ref=0.80), pp, pp, dt=dt, t_end=1600, seed=1)

    for name, log in [("MPC", log_mpc), ("CC-CV", log_cccv)]:
        rep = constraint_report(log)
        tt = time_to_soc(log, 0.80, dt)
        tt_s = f"{tt:.0f} s" if tt else "not reached"
        print(f"{name:6s}: t->80% = {tt_s:12s} | "
              f"I_peak={rep['I_peak']:.2f} A  V_peak={rep['V_peak']:.3f} V  "
              f"T_peak={rep['T_peak']:.2f} C  | "
              f"violations V/T = {rep['V_violation']}/{rep['T_violation']}")
