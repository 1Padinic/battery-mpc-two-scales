"""
bess_dispatch.py
================
PART 3: the MPC framework at the grid EMS layer -- an HONEST comparison.

An earlier version of this demo compared MPC against a naive rule that charged at
night and missed the midday solar valley. That is a strawman: real dispatch is
already optimization-based, and even a decent heuristic (charge in the cheapest
window, discharge into the peak) captures most of the value. So "MPC beats rules
by 29%" was misleading.

The honest question is: against a STRONG baseline and WITH forecast error, what
does receding-horizon MPC actually buy you? Answer (see run_bess_demo.py): under a
perfect forecast a good heuristic is already near-optimal, so MPC's real value is
not the optimizer -- it is RE-PLANNING under uncertainty. A day-ahead schedule
executed open-loop loses revenue when the forecast is wrong; a receding-horizon
MPC re-solves as the forecast sharpens and recovers most of that loss.

Strategies compared, all scored on the SAME realized (true) day:
  * oracle      : perfect-foresight optimum   (unattainable upper bound)
  * heuristic   : charge cheapest window / discharge priciest window (uses forecast)
  * day-ahead   : optimize on the day-ahead forecast, execute the locked schedule
  * receding    : re-optimize every interval as the forecast improves  (MPC)

Units: MW, MWh, hours, $/MWh.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import casadi as ca


@dataclass
class BESSParams:
    E_cap: float = 20.0        # usable energy [MWh]
    P_max: float = 10.0        # inverter rating [MW] (0.5C)
    eta_rt: float = 0.88       # AC-AC round-trip efficiency
    soc_min: float = 0.10
    soc_max: float = 0.90
    soc0: float = 0.30

    @property
    def eta_c(self):
        return np.sqrt(self.eta_rt)

    @property
    def eta_d(self):
        return np.sqrt(self.eta_rt)


# ---------------------------------------------------------------------------
# The realized day and a day-ahead FORECAST of it (deliberately imperfect).
# ---------------------------------------------------------------------------
def make_day(dt_h=0.25):
    n = int(round(24 / dt_h))
    h = np.arange(n) * dt_h
    pv = 15.0 * np.clip(np.sin(np.pi * (h - 6.5) / 13.0), 0, None) ** 1.4
    pv[(h < 6.5) | (h > 19.5)] = 0.0
    hourly = np.array([40, 40, 38, 38, 40, 55, 70, 60, 40, 28, 20, 15,
                       12, 12, 18, 35, 60, 110, 180, 175, 130, 80, 55, 45])
    price = hourly[np.clip(h.astype(int), 0, 23)].astype(float)
    return h, pv, price


def make_forecast(pv, price, seed=1):
    """A day-ahead forecast: forecasts smooth peaks and misjudge cloud cover.
    Here PV is over-forecast (sunnier than reality) and the evening price peak is
    under-forecast -- both typical, and both punish an open-loop schedule."""
    rng = np.random.default_rng(seed)
    pv_fc = pv * 1.12 + rng.normal(0, 0.3, len(pv))          # 12% high + small noise
    pv_fc = np.clip(pv_fc, 0, None)
    price_fc = price.copy()
    peak = price > 100
    price_fc[peak] *= 0.80                                    # peak shaved 20% (magnitude error)
    price_fc = np.clip(price_fc + rng.normal(0, 1.5, len(price)), 0, None)
    price_fc = np.roll(price_fc, -4)                          # peak placed ~1 h early (timing error)
    return pv_fc, price_fc


def _blend_from(k, truth, fc0, tau_steps=10):
    """Forecast available AT step k: near-term ~ truth, far-term ~ day-ahead."""
    j = np.arange(len(truth))
    w = np.exp(-np.maximum(0, j - k) / tau_steps)
    out = truth * w + fc0 * (1 - w)
    out[:k] = truth[:k]
    return out


# ---------------------------------------------------------------------------
# Core open-loop optimizer and a realized-day executor (with SOC clipping).
# ---------------------------------------------------------------------------
def _solve(params, pv, price, dt_h, soc0, lam_deg=0.0, lam_crate=0.0):
    """lam_deg  : linear throughput penalty ($/MWh)  -> fewer equivalent cycles.
    lam_crate  : quadratic power penalty            -> lower peak C-rate (gentler,
                 cooler operation). Both are PACK-LEVEL health levers: every cell
                 in the series string sees the same power, so softening it helps
                 every cell at once -- no per-cell actuation required."""
    N = len(pv)
    opti = ca.Opti()
    Pch, Pdis, soc = opti.variable(N), opti.variable(N), opti.variable(N + 1)
    opti.subject_to(soc[0] == soc0)
    J = 0
    for k in range(N):
        opti.subject_to(soc[k + 1] == soc[k]
                        + (params.eta_c * Pch[k] - Pdis[k] / params.eta_d) * dt_h / params.E_cap)
        J += (price[k] * (pv[k] - Pch[k] + Pdis[k])
              - lam_deg * (Pch[k] + Pdis[k])
              - lam_crate * (Pch[k]**2 + Pdis[k]**2)) * dt_h
    opti.subject_to(opti.bounded(0, Pch, params.P_max))
    opti.subject_to(opti.bounded(0, Pdis, params.P_max))
    opti.subject_to(opti.bounded(params.soc_min, soc, params.soc_max))
    opti.minimize(-J)
    opti.solver("ipopt", {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes"})
    s = opti.solve()
    return np.atleast_1d(s.value(Pch)), np.atleast_1d(s.value(Pdis))


def _execute(params, pv, price, Pch_s, Pdis_s, dt_h):
    """Apply a (possibly infeasible) power schedule to the TRUE day, clipping to
    keep SOC in bounds. Returns realized revenue and the actual trajectories."""
    soc = params.soc0
    rev = 0.0
    PCH, PDIS, SOC = [], [], []
    for k in range(len(pv)):
        pch = min(max(Pch_s[k], 0.0), (params.soc_max - soc) * params.E_cap / (params.eta_c * dt_h))
        pdis = min(max(Pdis_s[k], 0.0), (soc - params.soc_min) * params.E_cap * params.eta_d / dt_h)
        soc += (params.eta_c * pch - pdis / params.eta_d) * dt_h / params.E_cap
        rev += price[k] * (pv[k] - pch + pdis) * dt_h
        PCH.append(pch); PDIS.append(pdis); SOC.append(soc)
    return rev, np.array(PCH), np.array(PDIS), np.array(SOC)


def _window(price, length, cheapest=True):
    roll = np.convolve(price, np.ones(length), mode="valid")
    return int(np.argmin(roll) if cheapest else np.argmax(roll))


# ---------------------------------------------------------------------------
# The four strategies (all scored on the true day via _execute).
# ---------------------------------------------------------------------------
def oracle(params, pv, price, dt_h=0.25, lam_deg=0.0):
    Pch, Pdis = _solve(params, pv, price, dt_h, params.soc0, lam_deg)
    return _execute(params, pv, price, Pch, Pdis, dt_h)


def heuristic(params, pv, price, price_fc, dt_h=0.25):
    N = len(pv)
    fill = int(np.ceil((params.soc_max - params.soc0) * params.E_cap / (params.eta_c * params.P_max) / dt_h))
    empt = int(np.ceil((params.soc_max - params.soc_min) * params.E_cap * params.eta_d / params.P_max / dt_h))
    cs = _window(price_fc, fill, cheapest=True)      # charge in cheapest window (forecast)
    ds = _window(price_fc, empt, cheapest=False)     # discharge in priciest window (forecast)
    Pch_s, Pdis_s = np.zeros(N), np.zeros(N)
    Pch_s[cs:cs + fill] = params.P_max
    Pdis_s[ds:ds + empt] = params.P_max
    return _execute(params, pv, price, Pch_s, Pdis_s, dt_h)


def day_ahead(params, pv, price, pv_fc, price_fc, dt_h=0.25, lam_deg=0.0):
    Pch, Pdis = _solve(params, pv_fc, price_fc, dt_h, params.soc0, lam_deg)   # optimize on forecast
    return _execute(params, pv, price, Pch, Pdis, dt_h)                       # execute on truth (locked)


def receding(params, pv, price, pv_fc, price_fc, dt_h=0.25, lam_deg=0.0):
    N = len(pv)
    soc = params.soc0
    rev = 0.0
    PCH, PDIS, SOC = [], [], []
    for k in range(N):
        pv_k = _blend_from(k, pv, pv_fc)
        pr_k = _blend_from(k, price, price_fc)
        p = BESSParams(params.E_cap, params.P_max, params.eta_rt,
                       params.soc_min, params.soc_max, soc)          # current SOC as start
        Pch, Pdis = _solve(p, pv_k[k:], pr_k[k:], dt_h, soc, lam_deg)
        pch, pdis = float(Pch[0]), float(Pdis[0])                    # apply first move on truth
        pch = min(pch, (params.soc_max - soc) * params.E_cap / (params.eta_c * dt_h))
        pdis = min(pdis, (soc - params.soc_min) * params.E_cap * params.eta_d / dt_h)
        soc += (params.eta_c * pch - pdis / params.eta_d) * dt_h / params.E_cap
        rev += price[k] * (pv[k] - pch + pdis) * dt_h
        PCH.append(pch); PDIS.append(pdis); SOC.append(soc)
    return rev, np.array(PCH), np.array(PDIS), np.array(SOC)


def cycles(Pch, Pdis, dt_h, E_cap=20.0):
    return float(np.sum(Pch + Pdis) * dt_h) / 2.0 / E_cap


if __name__ == "__main__":
    p = BESSParams()
    h, pv, price = make_day()
    pv_fc, price_fc = make_forecast(pv, price)
    print(f"Plant: {p.E_cap} MWh / {p.P_max} MW, eta_rt={p.eta_rt}\n")
    ro = oracle(p, pv, price)[0]
    for name, out in {
        "oracle (perfect)": oracle(p, pv, price),
        "good heuristic  ": heuristic(p, pv, price, price_fc),
        "day-ahead (open)": day_ahead(p, pv, price, pv_fc, price_fc),
        "receding MPC    ": receding(p, pv, price, pv_fc, price_fc),
    }.items():
        rev = out[0]
        print(f"  {name}: ${rev:,.0f}/day  ({100*rev/ro:.1f}% of oracle)")
