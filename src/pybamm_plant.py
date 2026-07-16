"""
pybamm_plant.py
===============
A PHYSICS-BASED plant: instead of our own 2-RC equivalent-circuit cell, the
"real" battery here is a PyBAMM electrochemical model (Single Particle Model
with electrolyte, SPMe) of a real commercial cell (LG M50, the "Chen2020"
parameter set, 5 Ah, 2.5-4.2 V) with a lumped thermal model.

Why this matters: our EKF and MPC still think in 2-RC-ECM terms, but the plant
they now face is a full electrochemical model with concentration-dependent
open-circuit voltage, solid/electrolyte diffusion, and nonlinear overpotentials.
Nothing about the controller's internal model matches the plant's physics --
so this is a genuine test of whether feedback + state estimation survive real
model mismatch (they should; that's the whole point of closed-loop control).

Sign convention (matches the rest of the project): current I > 0 = CHARGING.
PyBAMM's own convention is the opposite (positive = discharge), so the plant
applies -I internally.
"""
from __future__ import annotations
import numpy as np
import pybamm

from battery_model import BatteryParams


def _base_param(T_amb_C=25.0):
    p = pybamm.ParameterValues("Chen2020")
    # Widen PyBAMM's own voltage cut-off events so the MPC (not PyBAMM) governs
    # the operating limits; otherwise a transient touch of 4.2 V halts the solver.
    p["Upper voltage cut-off [V]"] = 4.5
    p["Lower voltage cut-off [V]"] = 2.0
    p["Ambient temperature [K]"] = 273.15 + T_amb_C
    p["Initial temperature [K]"] = 273.15 + T_amb_C
    return p


class PyBaMMPlant:
    """Electrochemical ground-truth cell. Same external interface the closed
    loop needs: step(I, dt), measure(...), .soc, .temperature."""

    def __init__(self, initial_soc=0.2, T_amb_C=25.0, seed=None):
        self.model = pybamm.lithium_ion.SPMe(options={"thermal": "lumped"})
        p = _base_param(T_amb_C)
        self.Q_Ah = float(p["Nominal cell capacity [A.h]"])
        p = p.set_initial_stoichiometries(initial_soc)
        p["Current function [A]"] = "[input]"
        self.param = p
        self.sim = pybamm.Simulation(self.model, parameter_values=p)
        self.initial_soc = float(initial_soc)
        self._soc = float(initial_soc)
        self.rng = np.random.default_rng(seed)
        # Establish an initial solution (a short rest) so measure() works before
        # the first real control step.
        self.sim.step(0.5, inputs={"Current function [A]": 0.0})

    # ---- dynamics ---------------------------------------------------------
    def step(self, I, dt):
        """Advance the electrochemical cell dt seconds under charging current I."""
        self.sim.step(dt, inputs={"Current function [A]": -float(I)})   # -I: charge
        dc = float(self.sim.solution["Discharge capacity [A.h]"].entries[-1])
        self._soc = self.initial_soc - dc / self.Q_Ah      # true SOC from PyBAMM
        return self._soc

    def terminal_voltage(self):
        return float(self.sim.solution["Terminal voltage [V]"].entries[-1])

    @property
    def temperature(self):
        T_K = float(self.sim.solution["Volume-averaged cell temperature [K]"].entries[-1])
        return T_K - 273.15

    @property
    def soc(self):
        return self._soc

    def measure(self, I=None, v_noise_std=0.0, t_noise_std=0.0):
        """Noisy sensor readings of the CURRENT state (V_t [V], T [degC])."""
        V = self.terminal_voltage()
        T = self.temperature
        if v_noise_std > 0:
            V += self.rng.normal(0.0, v_noise_std)
        if t_noise_std > 0:
            T += self.rng.normal(0.0, t_noise_std)
        return V, T


# ---------------------------------------------------------------------------
# Calibration: fit a 2-RC ECM to the PyBAMM cell so the EKF/MPC have a (rough,
# deliberately imperfect) internal model of it.
# ---------------------------------------------------------------------------
def _extract_ocv(deg=8):
    """Slow (C/20) discharge in PyBAMM -> terminal voltage ~ OCV(SOC). Returns
    polynomial coefficients (highest power first), matching battery_model."""
    model = pybamm.lithium_ion.SPMe()
    p = _base_param()
    Q = float(p["Nominal cell capacity [A.h]"])
    p = p.set_initial_stoichiometries(0.99)
    p["Current function [A]"] = Q / 20.0        # +C/20 = slow discharge
    sim = pybamm.Simulation(model, parameter_values=p)
    sim.solve([0, 20 * 3600])                   # stops at the 2.0 V cut-off
    sol = sim.solution
    V = sol["Terminal voltage [V]"].entries
    dc = sol["Discharge capacity [A.h]"].entries
    soc = 0.99 - dc / Q
    m = (soc > 0.03) & (soc < 0.98)             # trim the noisy extremes
    coeffs = np.polyfit(soc[m], V[m], deg)
    return coeffs


def _estimate_R0(soc=0.5):
    """Instantaneous voltage jump on a current step -> series resistance R0."""
    model = pybamm.lithium_ion.SPMe(options={"thermal": "lumped"})
    p = _base_param()
    p = p.set_initial_stoichiometries(soc)
    p["Current function [A]"] = "[input]"
    sim = pybamm.Simulation(model, parameter_values=p)
    sim.step(0.5, inputs={"Current function [A]": 0.0})
    V_rest = float(sim.solution["Terminal voltage [V]"].entries[-1])
    Ipulse = 5.0
    sim.step(0.5, inputs={"Current function [A]": Ipulse})   # discharge pulse
    V_load = float(sim.solution["Terminal voltage [V]"].entries[-1])
    return abs(V_rest - V_load) / Ipulse


def _estimate_thermal(Qgen_10A, T_amb_C=25.0):
    """Fit lumped-thermal C_th, R_th to PyBAMM's temperature rise at 10 A, so the
    MPC's thermal PREDICTION matches the real cell (otherwise it mispredicts the
    heating and its current chatters). Model: dT settles at T_amb + dT_ss with
    dT_ss = Qgen*R_th and time constant tau = C_th*R_th."""
    from scipy.optimize import curve_fit
    model = pybamm.lithium_ion.SPMe(options={"thermal": "lumped"})
    p = _base_param(T_amb_C)
    p = p.set_initial_stoichiometries(0.3)
    p["Current function [A]"] = "[input]"
    sim = pybamm.Simulation(model, parameter_values=p)
    ts, Ts = [], []
    for k in range(100):                        # 500 s of 10 A charge
        sim.step(5.0, inputs={"Current function [A]": -10.0})
        ts.append((k + 1) * 5.0)
        Ts.append(float(sim.solution["Volume-averaged cell temperature [K]"].entries[-1]) - 273.15)
    ts, Ts = np.array(ts), np.array(Ts)
    # Physical bounds keep the (dT_ss, tau) fit well-conditioned when the data
    # hasn't fully reached the thermal plateau.
    f = lambda t, dTss, tau: T_amb_C + dTss * (1.0 - np.exp(-t / tau))
    (dTss, tau), _ = curve_fit(f, ts, Ts, p0=[25.0, 220.0],
                               bounds=([8.0, 60.0], [45.0, 500.0]), maxfev=20000)
    R_th = dTss / Qgen_10A
    C_th = tau / R_th
    return float(C_th), float(R_th)


def calibrate_ecm(T_amb_C=25.0):
    """Return (BatteryParams, ocv_coeffs) approximating the PyBAMM Chen2020 cell.
    OCV, R0 and the lumped-thermal parameters are all identified from PyBAMM; the
    RC pairs stay nominal (their mismatch is part of the robustness test)."""
    ocv_coeffs = _extract_ocv()
    R0 = _estimate_R0()
    R1, C1, R2, C2 = 0.010, 3000.0, 0.015, 15000.0    # nominal RC pairs
    Qgen_10A = 100.0 * (R0 + R1 + R2)                 # ECM heat at 10 A steady [W]
    C_th, R_th = _estimate_thermal(Qgen_10A, T_amb_C)
    params = BatteryParams(
        Q_Ah=5.0, eta=1.0, R0=R0,
        R1=R1, C1=C1, R2=R2, C2=C2,
        C_th=C_th, R_th=R_th, T_amb=T_amb_C,
    )
    return params, ocv_coeffs


if __name__ == "__main__":
    print("Calibrating a 2-RC ECM to the PyBAMM Chen2020 cell ...")
    params, ocv_coeffs = calibrate_ecm()
    print(f"  Q = {params.Q_Ah} Ah,  R0 = {params.R0*1000:.1f} mOhm")
    for z in (0.1, 0.5, 0.9):
        v = np.polyval(ocv_coeffs, z)
        print(f"  OCV({z:.1f}) = {v:.3f} V")
    print("Stepping the electrochemical plant (10 A charge from 20% SOC):")
    plant = PyBaMMPlant(initial_soc=0.2, seed=0)
    for k in range(20):
        plant.step(10.0, 5.0)
    V, T = plant.measure()
    print(f"  after 100 s: SOC={plant.soc:.3f}, V={V:.3f} V, T={T:.2f} degC")
