"""
battery_model.py
================
The PLANT: a 2-RC Thevenin equivalent-circuit battery cell with a lumped
thermal model. This object stands in for a *real physical cell*. It holds the
"true" internal states that, in real life, you can never measure directly --
only the terminal voltage and current are observable (and those are noisy).

Everything downstream (the EKF estimator and the MPC controller) is only ever
allowed to see the noisy measurements this object produces, never its true
internal state. That separation is what makes the closed-loop simulation
honest rather than circular.

--------------------------------------------------------------------------
STATE VECTOR  x = [z, V1, V2, T]
--------------------------------------------------------------------------
    z   : State of Charge (SOC), dimensionless in [0, 1]
    V1  : voltage across the FAST RC pair   [V]  (charge-transfer / double layer)
    V2  : voltage across the SLOW RC pair   [V]  (diffusion)
    T   : cell temperature                  [degC]

SIGN CONVENTION:  I > 0 means CHARGING (current flowing *into* the cell).
    -> SOC increases when I > 0.
    -> Overpotentials (V1, V2, I*R0) ADD to the OCV during charge, so the
       terminal voltage rises above the open-circuit voltage.

--------------------------------------------------------------------------
CONTINUOUS-TIME DYNAMICS
--------------------------------------------------------------------------
    z_dot  =  eta * I / Q_cap
    V1_dot = -V1 / (R1 * C1) + I / C1
    V2_dot = -V2 / (R2 * C2) + I / C2
    T_dot  = ( Q_gen - (T - T_amb) / R_th ) / C_th

    Terminal voltage (the MEASUREMENT):
        V_t = OCV(z) + I*R0 + V1 + V2

    Heat generated (all resistive/irreversible losses):
        Q_gen = I^2 * R0 + V1^2 / R1 + V2^2 / R2

The single nonlinearity that matters is OCV(z) -- the open-circuit-voltage vs
SOC curve. Because the measurement V_t depends on z through this nonlinear
curve, a plain (linear) Kalman filter is not enough; we must linearize it at
each step, which is exactly what the "Extended" in Extended Kalman Filter does.
"""

from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


# ---------------------------------------------------------------------------
# Open-circuit voltage OCV(z)
# ---------------------------------------------------------------------------
# Representative NMC-style OCV lookup table (SOC -> open-circuit voltage).
# Spans ~3.0 V at empty to 4.2 V at full. We fit a smooth polynomial to it so
# that the SAME differentiable function can be evaluated with plain floats
# (plant + EKF) and with CasADi symbols (MPC). Horner evaluation below uses
# only + and *, so it works for numpy arrays and CasADi expressions alike.
_SOC_TABLE = np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.50,
                       0.60, 0.70, 0.80, 0.90, 1.00])
_OCV_TABLE = np.array([3.00, 3.45, 3.57, 3.63, 3.68, 3.73,
                       3.80, 3.87, 3.95, 4.06, 4.20])

# Degree-6 fit: high enough to follow the plateau, low enough to avoid Runge
# oscillation. Monotonicity on [0,1] is checked in tests/test_battery_model.py.
OCV_DEGREE = 6
OCV_COEFFS = np.polyfit(_SOC_TABLE, _OCV_TABLE, OCV_DEGREE)      # highest power first
DOCV_COEFFS = np.polyder(OCV_COEFFS)                            # analytic derivative


def _horner(coeffs, x):
    """Evaluate a polynomial (numpy poly1d coefficient order: highest power
    first) at x using Horner's method. Works for float, np.ndarray, and
    CasADi SX/MX because it only uses multiply and add."""
    result = coeffs[0]
    for c in coeffs[1:]:
        result = result * x + c
    return result


def ocv(z):
    """Open-circuit voltage [V] as a function of SOC z in [0,1]."""
    return _horner(OCV_COEFFS, z)


def docv_dz(z):
    """d OCV / d z  [V per unit SOC]. This is the term that gets folded into
    the EKF measurement Jacobian H."""
    return _horner(DOCV_COEFFS, z)


# ---------------------------------------------------------------------------
# Parameter container
# ---------------------------------------------------------------------------
@dataclass
class BatteryParams:
    """All physical parameters of the cell. Defaults are physically sane values
    for a ~3 Ah Li-ion cell, chosen so that the current, voltage, AND
    temperature limits all become *active* during aggressive fast charging --
    which is what makes the control problem interesting.

    At a steady 10 A charge these values give roughly:
        I*R0  = 0.10 V,  V1 -> 0.15 V,  V2 -> 0.25 V   (~0.5 V total overpotential)
        Q_gen ~ 5 W  ->  steady dT ~ Q_gen * R_th ~ 15 degC above ambient
    so terminal voltage reaches 4.2 V and temperature approaches 45 degC well
    before SOC hits 100%, forcing the controller to taper the current.
    """
    # --- Capacity / efficiency ---
    Q_Ah: float = 3.0                 # nominal capacity [Ah]
    eta: float = 0.99                 # Coulombic efficiency [-]

    # --- Electrical (Thevenin 2-RC) ---
    R0: float = 0.010                 # series ohmic resistance [Ohm] -> instant IR jump
    R1: float = 0.015                 # fast RC resistance [Ohm]
    C1: float = 2000.0                # fast RC capacitance [F]  -> tau1 = R1*C1 = 30 s
    R2: float = 0.025                 # slow RC resistance [Ohm]
    C2: float = 12000.0               # slow RC capacitance [F]  -> tau2 = R2*C2 = 300 s

    # --- Thermal (lumped single-node) ---
    C_th: float = 45.0                # heat capacity [J/K]
    R_th: float = 3.0                 # thermal resistance to ambient [K/W]
    T_amb: float = 25.0               # ambient temperature [degC]

    @property
    def Q_cap(self) -> float:
        """Capacity in ampere-seconds (Coulombs). SOC math uses this."""
        return self.Q_Ah * 3600.0

    @property
    def tau1(self) -> float:
        return self.R1 * self.C1

    @property
    def tau2(self) -> float:
        return self.R2 * self.C2


# ---------------------------------------------------------------------------
# The plant
# ---------------------------------------------------------------------------
class BatteryPlant:
    """Ground-truth battery simulator.

    Integrates the continuous-time dynamics with fixed-step RK4 (accurate for
    the timescales here) and can emit noisy measurements to mimic real sensors.
    """

    def __init__(self, params: BatteryParams | None = None,
                 x0=None, seed: int | None = None):
        self.p = params if params is not None else BatteryParams()
        # Default initial state: 20% SOC, relaxed (no polarization), at ambient.
        if x0 is None:
            x0 = np.array([0.20, 0.0, 0.0, self.p.T_amb])
        self.x = np.asarray(x0, dtype=float).copy()
        self.rng = np.random.default_rng(seed)

    # ---- core physics -----------------------------------------------------
    def derivatives(self, x, I):
        """Continuous-time state derivative x_dot = f(x, I)."""
        z, V1, V2, T = x
        p = self.p
        z_dot = p.eta * I / p.Q_cap
        V1_dot = -V1 / p.tau1 + I / p.C1
        V2_dot = -V2 / p.tau2 + I / p.C2
        Q_gen = I**2 * p.R0 + V1**2 / p.R1 + V2**2 / p.R2
        T_dot = (Q_gen - (T - p.T_amb) / p.R_th) / p.C_th
        return np.array([z_dot, V1_dot, V2_dot, T_dot])

    def terminal_voltage(self, x=None, I=0.0):
        """Terminal voltage V_t = OCV(z) + I*R0 + V1 + V2  (charge-positive)."""
        if x is None:
            x = self.x
        z, V1, V2, T = x
        return float(ocv(z) + I * self.p.R0 + V1 + V2)

    # ---- integration ------------------------------------------------------
    def step(self, I, dt):
        """Advance the true state one step of length dt [s] under current I [A]
        using classic 4th-order Runge-Kutta. Returns the new state."""
        f = self.derivatives
        k1 = f(self.x, I)
        k2 = f(self.x + 0.5 * dt * k1, I)
        k3 = f(self.x + 0.5 * dt * k2, I)
        k4 = f(self.x + dt * k3, I)
        self.x = self.x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # SOC physically cannot leave [0,1]; clip to guard against numeric drift.
        self.x[0] = np.clip(self.x[0], 0.0, 1.0)
        return self.x.copy()

    def measure(self, I, v_noise_std=0.0, t_noise_std=0.0):
        """Return sensor readings for the CURRENT state:
            V_t  : terminal voltage with optional Gaussian noise [V]
            T    : temperature with optional Gaussian noise [degC]
        The controller/estimator are only allowed to use these, never self.x."""
        Vt = self.terminal_voltage(self.x, I)
        if v_noise_std > 0:
            Vt += self.rng.normal(0.0, v_noise_std)
        T_meas = self.x[3]
        if t_noise_std > 0:
            T_meas += self.rng.normal(0.0, t_noise_std)
        return Vt, T_meas

    # ---- convenience ------------------------------------------------------
    @property
    def soc(self):
        return self.x[0]

    @property
    def temperature(self):
        return self.x[3]


if __name__ == "__main__":
    # Quick self-check: pulse the cell and print a few quantities.
    p = BatteryParams()
    print(f"Capacity        : {p.Q_Ah} Ah  = {p.Q_cap:.0f} A*s")
    print(f"Time constants  : tau1 = {p.tau1:.0f} s, tau2 = {p.tau2:.0f} s")
    print(f"OCV(0%)={ocv(0.0):.3f} V  OCV(50%)={ocv(0.5):.3f} V  OCV(100%)={ocv(1.0):.3f} V")
    plant = BatteryPlant(p, seed=0)
    dt = 1.0
    for k in range(600):          # 600 s of 10 A charging
        plant.step(10.0, dt)
    print(f"After 600 s @ 10 A: SOC={plant.soc:.3f}, "
          f"V_t={plant.terminal_voltage(plant.x, 10.0):.3f} V, "
          f"T={plant.temperature:.2f} degC")
