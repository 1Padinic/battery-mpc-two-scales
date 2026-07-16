"""
nmpc.py
=======
Nonlinear Model Predictive Controller (NMPC) for the 2-RC + thermal cell,
built directly on CasADi's `Opti` optimization stack.

WHAT MPC IS (concept check)
---------------------------
At every control instant we solve a finite-horizon optimal-control problem:

    "Given where the cell is RIGHT NOW (from the EKF), find the sequence of
     currents over the next Np steps that minimizes a cost while never
     violating the current / voltage / temperature limits. Apply only the
     FIRST current, then throw the rest away and re-solve next step."

That 'apply first move, re-solve' loop is the RECEDING HORIZON. Re-solving with
fresh state each step is what turns an open-loop plan into feedback control and
gives MPC its robustness.

HORIZONS
--------
    Np : prediction horizon -- how many steps ahead we simulate/optimize (10-20).
    Nc : control horizon    -- how many *independent* current moves we optimize
         (3-5). After Nc, the current is held constant. This "move blocking"
         shrinks the decision space (fewer variables => faster, smoother) while
         still predicting the full Np ahead.

DECISION VARIABLES
------------------
    U  in R^Nc            : the optimized current moves [A]
    sV in R^Np  (>= 0)    : per-step slack on the voltage limits
    sT in R^Np  (>= 0)    : per-step slack on the temperature limits
Slacks make the voltage/temperature limits SOFT: the solver may violate them a
little at a large penalty rather than declaring the problem infeasible. Current
limits stay HARD (a real driver physically cannot exceed the charger's rating).

CONFIGURABLE COST  (one formulation, four behaviours via the weights)
---------------------------------------------------------------------
    J = sum_k [  w_soc   * (z_k   - z_ref)^2          # track / fast-charge
               + w_pol   * (V1_k + V2_k)^2            # health: penalize polarization
               + w_temp  * max(0, T_k - T_soft)^2     # health: discourage hot operation
               + w_power * (V_t,k * u_k - p_ref)^2    # load-following / power tracking
               + w_dI    * (u_k - u_{k-1})^2 ]        # smoothness (move penalty)
      + w_soc_term * (z_Np - z_ref)^2                 # terminal SOC cost
      + rho * sum_k (sV_k^2 + sT_k^2)                 # soft-constraint penalty

Set a weight to zero to switch a behaviour off. Presets for the four scenarios
you chose live in PRESETS below.

PREDICTION MODEL (discrete, exact ZOH on the RC states)
-------------------------------------------------------
    z+  = z + (eta*dt/Q_cap) * u
    V1+ = a1*V1 + R1*(1-a1)*u
    V2+ = a2*V2 + R2*(1-a2)*u
    T+  = T + dt*( u^2*R0 + V1^2/R1 + V2^2/R2 - (T-T_amb)/R_th ) / C_th
    V_t = OCV(z) + u*R0 + V1 + V2
"""
from __future__ import annotations
import numpy as np
import casadi as ca
from battery_model import BatteryParams, OCV_COEFFS


def _ocv_ca(z):
    """OCV(z) as a CasADi expression (Horner on the shared polynomial coeffs)."""
    result = OCV_COEFFS[0]
    for c in OCV_COEFFS[1:]:
        result = result * z + c
    return result


# Weight presets for the four objectives you selected. They can be combined
# (e.g. fast-charge + health) by merging dictionaries.
PRESETS = {
    # Strong SOC pull + tiny move penalty -> current saturates at the limit
    # (true CC phase) until a voltage/temperature constraint forces a taper.
    "fast_charge":   dict(w_soc=1.0e4, w_soc_term=1.0e5, w_pol=0.0,   w_temp=0.0,  w_power=0.0, w_dI=5.0),
    # Same SOC target, but polarization + heat are penalized -> trades a little
    # speed for lower stress.
    "health_aware":  dict(w_soc=1.0e4, w_soc_term=1.0e5, w_pol=60.0,  w_temp=10.0, w_power=0.0, w_dI=1.0),
    "soc_tracking":  dict(w_soc=1.0e4, w_soc_term=1.0e4, w_pol=0.0,   w_temp=0.0,  w_power=0.0, w_dI=0.5),
    "load_following":dict(w_soc=0.0,   w_soc_term=0.0,   w_pol=0.0,   w_temp=1.0,  w_power=1.0, w_dI=0.5),
}


class NMPCController:
    def __init__(self, params: BatteryParams, dt: float,
                 Np: int = 20, Nc: int = 5,
                 weights: dict | None = None,
                 z_ref: float = 0.80, p_ref: float = 0.0,
                 T_soft: float = 40.0,
                 I_max: float = 10.0, I_min: float | None = None,
                 dI_max: float | None = None,
                 V_min: float = 2.5, V_max: float = 4.2,
                 T_min: float = 0.0, T_max: float = 45.0,
                 rho: float = 1.0e5, rho_lin: float = 1.0e3, ocv_coeffs=None):
        """
        params  : cell parameters for the controller's INTERNAL model (may differ
                  from the plant -> tests model mismatch).
        dt      : sample time [s].
        Np, Nc  : prediction and control horizons.
        weights : cost weights (see PRESETS). Defaults to fast_charge.
        z_ref   : target SOC. p_ref: target power [W] for load-following.
        T_soft  : temperature above which the health penalty starts biting [degC].
        I_max, V_*, T_* : the hard/soft operating limits from the brief.
        rho     : penalty weight on the soft-constraint slacks.
        """
        self.p = params
        self.dt = dt
        self.Np, self.Nc = Np, Nc
        w = dict(PRESETS["fast_charge"]) if weights is None else dict(weights)
        self.w = w
        self.z_ref_val, self.p_ref_val = z_ref, p_ref
        self.I_max = I_max
        # I_min lets a charging scenario forbid discharge (I_min=0); default is
        # the symmetric +/-I_max envelope from the brief.
        self.I_min = -I_max if I_min is None else I_min
        # Optional current slew-rate limit [A per step]: a physical charger can't
        # change its current arbitrarily fast, and it keeps the current smooth
        # when the temperature limit is active (no bang-bang).
        self.dI_max = dI_max

        # Discrete-time model coefficients (shared with the EKF derivation).
        a1 = np.exp(-dt / params.tau1)
        a2 = np.exp(-dt / params.tau2)
        b_soc = params.eta * dt / params.Q_cap
        b1 = params.R1 * (1 - a1)
        b2 = params.R2 * (1 - a2)

        def f_d(x, u):
            z, V1, V2, T = x[0], x[1], x[2], x[3]
            Qgen = u**2 * params.R0 + V1**2 / params.R1 + V2**2 / params.R2
            return ca.vertcat(
                z + b_soc * u,
                a1 * V1 + b1 * u,
                a2 * V2 + b2 * u,
                T + dt * (Qgen - (T - params.T_amb) / params.R_th) / params.C_th,
            )

        # OCV as a CasADi expression using this controller's coefficients
        # (defaults to the synthetic cell; pass ocv_coeffs for another cell).
        coeffs = OCV_COEFFS if ocv_coeffs is None else np.asarray(ocv_coeffs, float)

        def ocv_ca(z):
            r = coeffs[0]
            for c in coeffs[1:]:
                r = r * z + c
            return r

        def V_terminal(x, u):
            return ocv_ca(x[0]) + u * params.R0 + x[1] + x[2]

        # ---- Build the NLP once with `Opti`; parameters get set each solve ----
        opti = ca.Opti()
        U = opti.variable(Nc)            # control moves
        sV = opti.variable(Np)           # voltage slacks
        sT = opti.variable(Np)           # temperature slacks
        x0 = opti.parameter(4)           # current (estimated) state
        z_ref = opti.parameter()
        p_ref = opti.parameter()
        u_prev = opti.parameter()        # last applied current (for move penalty)

        J = 0
        x = x0
        u_last = u_prev
        for k in range(Np):
            u_k = U[k] if k < Nc else U[Nc - 1]     # move blocking
            z, V1, V2, T = x[0], x[1], x[2], x[3]
            Vt = V_terminal(x, u_k)

            J += w["w_soc"]   * (z - z_ref) ** 2
            J += w["w_pol"]   * (V1 + V2) ** 2
            J += w["w_temp"]  * ca.fmax(0, T - T_soft) ** 2
            J += w["w_power"] * (Vt * u_k - p_ref) ** 2
            J += w["w_dI"]    * (u_k - u_last) ** 2
            # Soft-constraint penalty. Voltage gets a quadratic + linear (exact)
            # penalty so it is held tight to the limit. Temperature gets a
            # quadratic-only penalty: near the thermal limit this yields a smooth
            # proportional back-off (steady current) instead of the bang-bang
            # limit cycle an exact penalty would induce.
            J += rho * (sV[k] ** 2 + sT[k] ** 2) + rho_lin * sV[k]

            # Soft voltage & temperature limits.
            opti.subject_to(Vt <= V_max + sV[k])
            opti.subject_to(Vt >= V_min - sV[k])
            opti.subject_to(T <= T_max + sT[k])
            opti.subject_to(T >= T_min - sT[k])
            if self.dI_max is not None and k < Nc:      # hard current slew limit
                # (only on the free moves; held steps don't change by construction)
                opti.subject_to(opti.bounded(-self.dI_max, u_k - u_last, self.dI_max))

            u_last = u_k
            x = f_d(x, u_k)

        J += w["w_soc_term"] * (x[0] - z_ref) ** 2   # terminal cost on SOC

        opti.minimize(J)
        opti.subject_to(opti.bounded(self.I_min, U, I_max))   # HARD current limit
        opti.subject_to(sV >= 0)
        opti.subject_to(sT >= 0)

        opti.solver("ipopt", {
            "ipopt.print_level": 0, "print_time": 0,
            "ipopt.sb": "yes", "ipopt.max_iter": 300,
            "ipopt.tol": 1e-6,
        })

        # Stash handles for use in solve().
        self.opti, self.U, self.sV, self.sT = opti, U, sV, sT
        self.x0, self._z_ref, self._p_ref, self._u_prev = x0, z_ref, p_ref, u_prev
        self._last_U = np.zeros(Nc)      # warm-start memory
        self.last_status = "init"

    # ----------------------------------------------------------------------
    def solve(self, x_est, u_prev=0.0):
        """Solve the OCP for the current estimated state x_est = [z,V1,V2,T]
        and the previously applied current u_prev. Returns the first optimal
        current (the only one we actually apply)."""
        opti = self.opti
        opti.set_value(self.x0, ca.DM(list(x_est)))
        opti.set_value(self._z_ref, self.z_ref_val)
        opti.set_value(self._p_ref, self.p_ref_val)
        opti.set_value(self._u_prev, u_prev)
        # Warm start from the previous solution -> faster, more reliable.
        opti.set_initial(self.U, self._last_U)

        try:
            sol = opti.solve()
            U_opt = np.atleast_1d(sol.value(self.U))
            self._last_U = U_opt
            self.last_status = "optimal"
        except RuntimeError:
            # Solver failed: fall back to the best iterate CasADi reached, then
            # clip to the hard current bound so we always return something safe.
            U_opt = np.atleast_1d(opti.debug.value(self.U))
            self.last_status = "fallback"
        u0 = float(np.clip(U_opt[0], self.I_min, self.I_max))
        return u0


if __name__ == "__main__":
    # Self-check: single MPC solve from a low-SOC state should command a strong
    # (near-max) charging current toward the 0.8 target.
    p = BatteryParams()
    mpc = NMPCController(p, dt=1.0, Np=20, Nc=5,
                         weights=PRESETS["fast_charge"], z_ref=0.80)
    x_est = np.array([0.30, 0.0, 0.0, p.T_amb])
    u = mpc.solve(x_est, u_prev=0.0)
    print(f"MPC status: {mpc.last_status}")
    print(f"Commanded current from SOC=0.30 -> {u:.3f} A (expect near +10 A)")
