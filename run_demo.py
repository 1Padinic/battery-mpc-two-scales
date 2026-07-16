"""
run_demo.py
===========
Runs the demonstration scenarios and writes all figures to figures/.

Usage:
    python3 run_demo.py [scenario]
    scenario in {arch, A, B, C, all}   (default: all)

Scenarios
---------
A  Mild fast-charge, voltage-limited.  MPC vs CC-CV. Expectation: MPC ties the
   near-optimal CC-CV and the EKF converges from a wrong initial SOC.
B  Thermally-stressed fast-charge (hot ambient, poor cooling). MPC vs CC-CV.
   Expectation: MPC honours the 45 C limit by tapering; CC-CV, blind to
   temperature, overheats.
C  Fast-charge vs health-aware on the same stressed cell. Expectation:
   health-aware runs cooler / lower polarization for slightly more time.
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from battery_model import BatteryParams
from nmpc import NMPCController, PRESETS
from simulate import (simulate, make_mpc_policy, make_cccv_policy,
                      time_to_soc, constraint_report)

FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)

DT = 5.0          # control/sample interval [s]. With Np=20 this gives a 100 s
                  # prediction horizon -- long enough for the MPC to anticipate
                  # the slow thermal rise (tau_thermal ~ C_th*R_th ~ hundreds of s).
Z_REF = 0.80
LIMITS = dict(I=(-10, 10), V=(2.5, 4.2), T=(0, 45))
# Constraint back-off: the controller aims a hair inside the true limits so the
# real (RK4-integrated) plant stays within them despite predict/plant mismatch.
# This is standard robust-MPC "constraint tightening".
V_MAX_CTRL, T_MAX_CTRL = 4.18, 44.5


def build_mpc(params, weights, z_ref=Z_REF, p_ref=0.0, I_min=0.0, dI_max=3.0):
    # I_min=0: charging demos forbid discharge. The 100 s horizon lets the MPC
    # anticipate the thermal limit and back off early; a gentle slew cap
    # (dI_max=3 A/step) then removes the last of the current ripple.
    return NMPCController(params, DT, Np=20, Nc=5, weights=weights,
                          z_ref=z_ref, p_ref=p_ref, I_min=I_min, dI_max=dI_max,
                          V_max=V_MAX_CTRL, T_max=T_MAX_CTRL)
C_MPC, C_BASE, C_TRUE, C_EST = "#2563eb", "#dc2626", "#111827", "#16a34a"


# ---------------------------------------------------------------------------
def _limit_lines(ax, lo, hi, color="#9ca3af"):
    for y in (lo, hi):
        ax.axhline(y, ls="--", lw=1, color=color, alpha=0.8)


def plot_comparison(logs, labels, colors, title, fname, dt=DT):
    """4-panel comparison: SOC, current, terminal voltage, temperature."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5))
    fig.suptitle(title, fontsize=14, weight="medium")

    for log, lab, c in zip(logs, labels, colors):
        t = log["t"] / 60.0                      # minutes
        ax[0, 0].plot(t, log["soc_true"], color=c, label=lab)
        ax[0, 1].plot(t, log["I"], color=c, label=lab)
        ax[1, 0].plot(t, log["Vt"], color=c, alpha=0.9, label=lab)
        ax[1, 1].plot(t, log["T"], color=c, label=lab)

    ax[0, 0].axhline(Z_REF, ls=":", color="#6b7280", label="target")
    ax[0, 0].set_title("State of charge"); ax[0, 0].set_ylabel("SOC [-]")
    ax[0, 1].set_title("Current  (limit ±10 A)"); ax[0, 1].set_ylabel("I [A]")
    _limit_lines(ax[0, 1], *LIMITS["I"])
    ax[1, 0].set_title("Terminal voltage  (2.5–4.2 V)"); ax[1, 0].set_ylabel("V_t [V]")
    _limit_lines(ax[1, 0], *LIMITS["V"]); ax[1, 0].set_ylim(3.2, 4.35)
    ax[1, 1].set_title("Temperature  (limit 45 °C)"); ax[1, 1].set_ylabel("T [°C]")
    ax[1, 1].axhline(45, ls="--", lw=1, color="#dc2626", alpha=0.8)
    for a in ax.flat:
        a.set_xlabel("time [min]"); a.grid(alpha=0.25); a.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(FIG, fname)
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


def plot_ekf(log, fname, est0=None, true0=None, dt=DT):
    """EKF convergence: true vs estimated SOC, and the estimation error."""
    t = log["t"] / 60.0
    soc_true, soc_est = log["soc_true"], log["soc_est"]
    if est0 is not None:
        # Prepend the deliberately-wrong initial guess so the starting error is
        # visible; the filter corrects it within the first steps (steep low-SOC OCV).
        t = np.concatenate([[0.0], t + dt / 60.0])
        soc_true = np.concatenate([[true0], soc_true])
        soc_est = np.concatenate([[est0], soc_est])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(t, soc_true, color=C_TRUE, lw=2, label="true SOC")
    ax[0].plot(t, soc_est, color=C_EST, ls="--", lw=2, label="EKF estimate")
    ax[0].set_title("EKF tracks the true SOC (started 15 pp wrong: 0.35 vs 0.20)")
    ax[0].set_ylabel("SOC [-]"); ax[0].legend()
    ax[1].plot(t, 100 * (soc_est - soc_true), color="#7c3aed")
    ax[1].axhline(0, color="#9ca3af", lw=1)
    ax[1].set_title("SOC estimation error"); ax[1].set_ylabel("error [percentage points SOC]")
    for a in ax:
        a.set_xlabel("time [min]"); a.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(FIG, fname)
    fig.savefig(path, dpi=130); plt.close(fig)
    return path


def plot_architecture(fname="architecture.png"):
    """Render the closed-loop block diagram as an image."""
    fig, ax = plt.subplots(figsize=(11, 4.2)); ax.axis("off")
    ax.set_xlim(0, 11); ax.set_ylim(0, 4.2)
    def box(x, y, w, h, text, fc):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="#111827", lw=1.5, zorder=2))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10, zorder=3)
    def arrow(x1, y1, x2, y2, text="", above=True):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=1.8, color="#111827"), zorder=1)
        if text:
            ax.text((x1+x2)/2, (y1+y2)/2 + (0.22 if above else -0.28),
                    text, ha="center", fontsize=8.5, color="#374151")
    box(0.3, 1.6, 2.2, 1.0, "PLANT\n2RC + thermal\n(the real cell)", "#dbeafe")
    box(4.2, 1.6, 2.2, 1.0, "EKF\nSOC estimator", "#dcfce7")
    box(8.1, 1.6, 2.4, 1.0, "MPC\noptimizer (CasADi)", "#fee2e2")
    arrow(2.5, 2.3, 4.2, 2.3, "noisy V_t, I")
    arrow(6.4, 2.3, 8.1, 2.3, "x̂ = [SOC,V1,V2]")
    arrow(9.3, 1.6, 9.3, 0.6); arrow(9.3, 0.6, 1.4, 0.6); arrow(1.4, 0.6, 1.4, 1.6)
    ax.text(5.3, 0.38, "optimal current  I  (first move, receding horizon)",
            ha="center", fontsize=9, color="#374151")
    ax.text(3.35, 2.42, "sensors", ha="center", fontsize=8, style="italic", color="#6b7280")
    fig.tight_layout()
    path = os.path.join(FIG, fname)
    fig.savefig(path, dpi=140); plt.close(fig)
    return path


# ---------------------------------------------------------------------------
def _summary(name, log):
    rep = constraint_report(log)
    tt = time_to_soc(log, Z_REF, DT)
    tt_s = f"{tt/60:.1f} min" if tt else "not reached"
    # Cumulative-stress metrics over the CHARGING window (up to reaching target):
    # mean polarization |V1|+|V2| (a proxy for electrochemical stress / plating
    # risk) and mean temperature.
    idx = int(tt / DT) if tt else len(log["t"])
    pol_mean = float(np.mean(np.abs(log["V1t"][:idx]) + np.abs(log["V2t"][:idx])))
    T_mean = float(np.mean(log["T"][:idx]))
    flag = "  <-- VIOLATION" if (rep["V_violation"] or rep["T_violation"] or rep["I_violation"]) else ""
    print(f"  {name:16s}: t->80%={tt_s:11s} | I_peak={rep['I_peak']:.2f}A "
          f"V_peak={rep['V_peak']:.3f}V T_peak={rep['T_peak']:.2f}C "
          f"| mean_pol={pol_mean*1000:.0f}mV T_mean={T_mean:.1f}C{flag}")
    return rep, tt


def scenario_A():
    print("Scenario A — mild fast-charge (voltage-limited):")
    pp = BatteryParams()
    mpc = build_mpc(pp, PRESETS["fast_charge"])
    log_mpc = simulate(make_mpc_policy(mpc), pp, pp, dt=DT, t_end=1500, seed=1)
    log_base = simulate(make_cccv_policy(z_ref=Z_REF), pp, pp, dt=DT, t_end=1500, seed=1)
    _summary("MPC", log_mpc); _summary("CC-CV", log_base)
    p1 = plot_comparison([log_base, log_mpc], ["CC-CV (baseline)", "MPC"],
                         [C_BASE, C_MPC], "Scenario A — mild fast-charge: MPC vs CC-CV", "scenario_A_compare.png")
    p2 = plot_ekf(log_mpc, "scenario_A_ekf.png", est0=0.35, true0=0.20)
    print(f"  saved: {os.path.basename(p1)}, {os.path.basename(p2)}")


def scenario_B():
    print("Scenario B — thermally-stressed fast-charge:")
    hot = BatteryParams(R0=0.006, R1=0.010, C1=2000.0, R2=0.015, C2=12000.0, T_amb=32.0, R_th=8.0)          # hot ambient + poor cooling
    mpc = build_mpc(hot, PRESETS["fast_charge"])
    log_mpc = simulate(make_mpc_policy(mpc), hot, hot, dt=DT, t_end=2400,
                       x0_true=(0.20, 0, 0, 32.0), seed=1)
    log_base = simulate(make_cccv_policy(z_ref=Z_REF), hot, hot, dt=DT, t_end=2400,
                        x0_true=(0.20, 0, 0, 32.0), seed=1)
    _summary("MPC", log_mpc); _summary("CC-CV", log_base)
    p1 = plot_comparison([log_base, log_mpc], ["CC-CV (baseline)", "MPC"],
                         [C_BASE, C_MPC], "Scenario B — thermally-stressed: MPC respects 45 °C, CC-CV overheats", "scenario_B_compare.png")
    print(f"  saved: {os.path.basename(p1)}")


def scenario_C():
    print("Scenario C — fast-charge vs health-aware (same thermally-stressed cell):")
    hot = BatteryParams(R0=0.006, R1=0.010, C1=2000.0, R2=0.015, C2=12000.0, T_amb=32.0, R_th=8.0)
    mpc_fast = build_mpc(hot, PRESETS["fast_charge"])
    mpc_health = build_mpc(hot, PRESETS["health_aware"])
    log_fast = simulate(make_mpc_policy(mpc_fast), hot, hot, dt=DT, t_end=2400,
                        x0_true=(0.20, 0, 0, 32.0), seed=1)
    log_health = simulate(make_mpc_policy(mpc_health), hot, hot, dt=DT, t_end=2400,
                          x0_true=(0.20, 0, 0, 32.0), seed=1)
    _summary("MPC fast", log_fast); _summary("MPC health", log_health)
    p1 = plot_comparison([log_fast, log_health], ["MPC fast-charge", "MPC health-aware"],
                         [C_MPC, "#d97706"], "Scenario C — fast-charge vs health-aware objective", "scenario_C_compare.png")
    print(f"  saved: {os.path.basename(p1)}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("arch", "all"):
        print("architecture:", os.path.basename(plot_architecture()))
    if which in ("A", "all"):
        scenario_A()
    if which in ("B", "all"):
        scenario_B()
    if which in ("C", "all"):
        scenario_C()
