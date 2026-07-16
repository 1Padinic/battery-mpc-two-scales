"""
run_pybamm_demo.py
==================
Closed loop with a PHYSICS-BASED plant: PyBAMM's electrochemical SPMe model of a
real LG M50 cell (Chen2020) stands in for the battery, while our 2-RC-ECM EKF
and MPC control it. The controller's internal model does NOT match the plant's
physics, so this tests robustness to real model mismatch.

Because PyBAMM stepping and calibration are relatively slow, this runs in modes
so each invocation stays inside the compute budget:

    python3 run_pybamm_demo.py calib     # identify ECM (OCV, R0) -> cache
    python3 run_pybamm_demo.py mpc        # closed loop with MPC   -> cache log
    python3 run_pybamm_demo.py cccv       # closed loop with CC-CV -> cache log
    python3 run_pybamm_demo.py plot       # build the comparison figures
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from battery_model import BatteryParams
from ekf import SOCEKF
from nmpc import NMPCController, PRESETS
from simulate import make_cccv_policy
from pybamm_plant import PyBaMMPlant, calibrate_ecm

FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)
CALIB = os.path.join(FIG, "pybamm_calib.npz")
DT, ZREF, T_AMB = 10.0, 0.80, 25.0   # dt=10 s -> Np*dt = 200 s horizon, matched
                                     # to the PyBAMM cell's slow (~500 s) thermal rise
V_MAX_CTRL, T_MAX_CTRL = 4.18, 44.5


def _params_from_calib(d):
    """Rebuild the ECM BatteryParams from cached scalars (nominal RC/thermal)."""
    return BatteryParams(Q_Ah=5.0, eta=1.0, R0=float(d["R0"]),
                         R1=0.010, C1=3000.0, R2=0.015, C2=15000.0,
                         C_th=float(d["C_th"]), R_th=float(d["R_th"]), T_amb=T_AMB)


def do_calib():
    params, ocv_coeffs = calibrate_ecm(T_amb_C=T_AMB)
    np.savez(CALIB, ocv_coeffs=ocv_coeffs, R0=params.R0, C_th=params.C_th, R_th=params.R_th)
    print(f"calibrated: R0={params.R0*1000:.1f} mOhm, C_th={params.C_th:.0f} J/K, "
          f"R_th={params.R_th:.2f} K/W; cached -> {os.path.relpath(CALIB)}")


def closed_loop(policy_kind, t_end=2400, est_soc0=0.35, seed=1):
    d = np.load(CALIB)
    ocv_coeffs = d["ocv_coeffs"]
    params = _params_from_calib(d)
    plant = PyBaMMPlant(initial_soc=0.20, T_amb_C=T_AMB, seed=seed)
    ekf = SOCEKF(params, DT, x0=[est_soc0, 0.0, 0.0], ocv_coeffs=ocv_coeffs)
    if policy_kind == "mpc":
        mpc = NMPCController(params, DT, Np=20, Nc=5, weights=PRESETS["fast_charge"],
                             z_ref=ZREF, I_min=0.0, dI_max=3.0,
                             V_max=V_MAX_CTRL, T_max=T_MAX_CTRL, ocv_coeffs=ocv_coeffs)
    else:
        cccv = make_cccv_policy(z_ref=ZREF)

    n = int(round(t_end / DT))
    log = {k: np.zeros(n) for k in ["t", "I", "Vt", "T", "soc_true", "soc_est"]}
    u_prev = 0.0
    for k in range(n):
        Vt, T_meas = plant.measure(u_prev, v_noise_std=5e-3, t_noise_std=0.2)
        x_est = ekf.step(u_prev, Vt)
        if policy_kind == "mpc":
            I = mpc.solve(np.array([x_est[0], x_est[1], x_est[2], T_meas]), u_prev=u_prev)
        else:
            I = cccv(k, x_est, T_meas, Vt, u_prev)
        log["t"][k], log["I"][k], log["Vt"][k] = k * DT, I, Vt
        log["T"][k], log["soc_true"][k], log["soc_est"][k] = plant.temperature, plant.soc, ekf.soc
        plant.step(I, DT)
        u_prev = I
    out = os.path.join(FIG, f"pybamm_log_{policy_kind}.npz")
    np.savez(out, **log)
    reached = np.where(log["soc_true"] >= ZREF)[0]
    tt = f"{reached[0]*DT/60:.1f} min" if len(reached) else "not reached"
    print(f"{policy_kind:5s}: t->80%={tt:11s}  Vpeak={log['Vt'].max():.3f} V  "
          f"Tpeak={log['T'].max():.2f} C  final SOC est/true={log['soc_est'][-1]:.3f}/{log['soc_true'][-1]:.3f}")


def do_plot():
    lm = dict(np.load(os.path.join(FIG, "pybamm_log_mpc.npz")))
    lc = dict(np.load(os.path.join(FIG, "pybamm_log_cccv.npz")))
    # Figure 1: MPC vs CC-CV on the electrochemical cell.
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.suptitle("PyBAMM electrochemical cell — ECM-based MPC vs CC-CV", fontsize=14)
    for log, lab, c in [(lc, "CC-CV", "#dc2626"), (lm, "MPC", "#2563eb")]:
        t = log["t"] / 60
        ax[0, 0].plot(t, log["soc_true"], color=c, label=lab)
        ax[0, 1].plot(t, log["I"], color=c, label=lab)
        ax[1, 0].plot(t, log["Vt"], color=c, label=lab)
        ax[1, 1].plot(t, log["T"], color=c, label=lab)
    ax[0, 0].axhline(ZREF, ls=":", color="#6b7280"); ax[0, 0].set_title("True SOC (PyBAMM)"); ax[0, 0].set_ylabel("SOC")
    ax[0, 1].set_title("Current (limit ±10 A)"); ax[0, 1].set_ylabel("I [A]"); ax[0, 1].axhline(10, ls="--", lw=1, color="#9ca3af")
    ax[1, 0].set_title("Terminal voltage (2.5–4.2 V)"); ax[1, 0].set_ylabel("V_t [V]"); ax[1, 0].axhline(4.2, ls="--", lw=1, color="#dc2626")
    ax[1, 1].set_title("Temperature (limit 45 °C)"); ax[1, 1].set_ylabel("T [°C]"); ax[1, 1].axhline(45, ls="--", lw=1, color="#dc2626")
    for a in ax.flat:
        a.set_xlabel("time [min]"); a.grid(alpha=0.25); a.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = os.path.join(FIG, "scenario_E_pybamm.png"); fig.savefig(p1, dpi=130); plt.close(fig)

    # Figure 2: EKF tracks the true electrochemical SOC despite ECM mismatch.
    fig2, ax2 = plt.subplots(1, 2, figsize=(12, 4))
    t = lm["t"] / 60
    ax2[0].plot(t, lm["soc_true"], color="#111827", lw=2, label="true SOC (PyBAMM)")
    ax2[0].plot(t, lm["soc_est"], color="#16a34a", ls="--", lw=2, label="EKF estimate (2-RC ECM)")
    ax2[0].set_title("EKF tracks the electrochemical cell's SOC"); ax2[0].set_ylabel("SOC"); ax2[0].legend()
    ax2[1].plot(t, 100 * (lm["soc_est"] - lm["soc_true"]), color="#7c3aed")
    ax2[1].axhline(0, color="#9ca3af", lw=1)
    ax2[1].set_title("SOC estimation error (ECM vs electrochemical truth)"); ax2[1].set_ylabel("error [% SOC]")
    for a in ax2:
        a.set_xlabel("time [min]"); a.grid(alpha=0.25)
    fig2.tight_layout()
    p2 = os.path.join(FIG, "pybamm_ekf.png"); fig2.savefig(p2, dpi=130); plt.close(fig2)
    print(f"saved -> {os.path.basename(p1)}, {os.path.basename(p2)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "calib"
    if cmd == "calib":
        do_calib()
    elif cmd in ("mpc", "cccv"):
        closed_loop(cmd)
    elif cmd == "plot":
        do_plot()
