"""
ekf.py
======
Extended Kalman Filter (EKF) for State-of-Charge estimation on the 2-RC
Thevenin model.

WHAT IT DOES
------------
Given only the measurable signals -- applied current I and noisy terminal
voltage V_t -- it reconstructs the hidden electrical state

        x_hat = [ z, V1, V2 ]         (SOC, fast & slow polarization voltages)

Temperature T is measured directly by a sensor, so it is NOT part of the
filter state; the controller reads T straight from the sensor.

WHY A KALMAN FILTER AT ALL (concept check)
------------------------------------------
Two naive ways to get SOC, each broken on its own:
  1. Coulomb counting:  z = z0 + integral(eta*I dt)/Q_cap.
     Exact in theory, but it INTEGRATES current-sensor bias -> unbounded drift,
     and needs a perfect z0.
  2. OCV lookup:  invert V_t ~ OCV(z).
     Needs the cell at rest (no I*R0 / RC overpotentials), and is nearly
     useless on the flat OCV plateau.
The EKF fuses them optimally: current drives the PREDICT step, voltage
corrects drift in the UPDATE step, and the Kalman gain automatically weights
each source by how trustworthy it currently is (via the covariances).

DISCRETE-TIME MODEL (exact ZOH discretization of the linear RC dynamics)
------------------------------------------------------------------------
    z_{k+1}  = z_k + (eta*dt/Q_cap) * I_k
    V1_{k+1} = a1*V1_k + R1*(1-a1)*I_k ,   a1 = exp(-dt/tau1)
    V2_{k+1} = a2*V2_k + R2*(1-a2)*I_k ,   a2 = exp(-dt/tau2)

    Measurement:  V_t = OCV(z) + I*R0 + V1 + V2

JACOBIANS
---------
    F = d f / d x = diag(1, a1, a2)              (dynamics are linear in x)
    H = d h / d x = [ dOCV/dz(z),  1,  1 ]       (nonlinear via OCV -> "Extended")

EKF RECURSION
-------------
  Predict:  x^- = f(x_hat, I)
            P^- = F P F^T + Q
  Update:   innov  y = V_meas - h(x^-, I)
            S = H P^- H^T + R                    (innovation variance, scalar)
            K = P^- H^T / S                      (Kalman gain, 3x1)
            x_hat = x^- + K*y
            P = (I - K H) P^-

TUNING KNOBS
------------
    Q : 3x3 process-noise covariance. Large Q => "trust the model less" =>
        filter reacts faster to voltage but is noisier.
    R : scalar measurement-noise variance (voltage sensor). Large R =>
        "trust the sensor less" => smoother but slower to correct drift.
    P0: initial state covariance. Large P0 on SOC => "I'm unsure of z0" =>
        the filter is allowed to move z quickly at the start.
"""
from __future__ import annotations
import numpy as np
from battery_model import BatteryParams, ocv, docv_dz, _horner, OCV_COEFFS


class SOCEKF:
    def __init__(self, params: BatteryParams, dt: float,
                 x0=None, P0=None, Q=None, R=None, ocv_coeffs=None):
        """
        params : cell parameters used by the FILTER's internal model. These may
                 deliberately differ from the plant's true parameters -- that is
                 how we test robustness to model mismatch.
        dt     : sample time [s].
        x0     : initial estimate [z, V1, V2]. Default (0.5, 0, 0): a
                 deliberately-wrong SOC so we can watch the filter converge.
        P0     : initial covariance (3x3). Default: big on SOC (unsure of z0).
        Q, R   : process / measurement noise covariances (see class docstring).
        """
        self.p = params
        self.dt = dt

        # Precompute the constant discrete-time dynamics coefficients.
        self.a1 = np.exp(-dt / params.tau1)
        self.a2 = np.exp(-dt / params.tau2)
        self.b_soc = params.eta * dt / params.Q_cap
        self.b1 = params.R1 * (1.0 - self.a1)
        self.b2 = params.R2 * (1.0 - self.a2)

        # Constant state-transition Jacobian (dynamics linear in x).
        self.F = np.diag([1.0, self.a1, self.a2])

        self.x = np.array([0.5, 0.0, 0.0]) if x0 is None else np.asarray(x0, float).copy()
        self.P = np.diag([0.20**2, 1e-4, 1e-4]) if P0 is None else np.asarray(P0, float).copy()
        # Defaults: modest process noise, ~5 mV voltage sensor sigma.
        self.Q = np.diag([1e-8, 1e-6, 1e-7]) if Q is None else np.asarray(Q, float).copy()
        self.R = (5e-3)**2 if R is None else float(R)
        # OCV curve (polynomial coefficients). Defaults to the synthetic cell;
        # pass a different set to model another cell (e.g. a PyBAMM-calibrated one).
        self.ocv_coeffs = OCV_COEFFS if ocv_coeffs is None else np.asarray(ocv_coeffs, float)
        self.docv_coeffs = np.polyder(self.ocv_coeffs)

    # ---- model pieces -----------------------------------------------------
    def _predict_state(self, x, I):
        z, V1, V2 = x
        return np.array([
            z + self.b_soc * I,
            self.a1 * V1 + self.b1 * I,
            self.a2 * V2 + self.b2 * I,
        ])

    def _measurement(self, x, I):
        z, V1, V2 = x
        return _horner(self.ocv_coeffs, z) + I * self.p.R0 + V1 + V2

    def _H(self, x):
        # Measurement Jacobian row vector [dOCV/dz, 1, 1] at the current z.
        return np.array([_horner(self.docv_coeffs, x[0]), 1.0, 1.0])

    # ---- one EKF cycle ----------------------------------------------------
    def step(self, I, V_meas):
        """Run one predict+update cycle. Returns the updated estimate x_hat."""
        # --- PREDICT ---
        x_pred = self._predict_state(self.x, I)
        P_pred = self.F @ self.P @ self.F.T + self.Q

        # --- UPDATE ---
        H = self._H(x_pred)                       # (3,)
        y = V_meas - self._measurement(x_pred, I)  # innovation (scalar)
        S = float(H @ P_pred @ H.T + self.R)       # innovation variance (scalar)
        K = (P_pred @ H.T) / S                     # Kalman gain (3,)

        x_new = x_pred + K * y
        # Joseph-free simple form; keep P symmetric and SOC in [0,1].
        self.P = (np.eye(3) - np.outer(K, H)) @ P_pred
        self.P = 0.5 * (self.P + self.P.T)         # numerical symmetry guard
        x_new[0] = np.clip(x_new[0], 0.0, 1.0)
        self.x = x_new

        # Expose the innovation for diagnostics/tests.
        self.last_innovation = y
        return self.x.copy()

    # ---- convenience ------------------------------------------------------
    @property
    def soc(self):
        return self.x[0]

    @property
    def soc_std(self):
        """1-sigma uncertainty on the SOC estimate [-]."""
        return float(np.sqrt(self.P[0, 0]))


if __name__ == "__main__":
    # Self-check: run the EKF against the true plant with a WRONG initial SOC
    # and confirm it converges.
    from battery_model import BatteryPlant
    p = BatteryParams()
    dt = 1.0
    true_z0 = 0.35
    plant = BatteryPlant(p, x0=[true_z0, 0.0, 0.0, p.T_amb], seed=1)
    ekf = SOCEKF(p, dt, x0=[0.60, 0.0, 0.0])     # filter starts 25% SOC too high

    I = 4.0
    for k in range(400):
        plant.step(I, dt)
        Vt, _ = plant.measure(I, v_noise_std=5e-3)
        ekf.step(I, Vt)
    print(f"true SOC   = {plant.soc:.4f}")
    print(f"EKF SOC    = {ekf.soc:.4f}  (+/- {ekf.soc_std:.4f})")
    print(f"abs error  = {abs(plant.soc - ekf.soc)*100:.2f} %")
