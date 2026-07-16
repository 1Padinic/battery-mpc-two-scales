# Adaptive BMS with State-of-Charge Estimation using MPC

A battery-management algorithm that charges a lithium-ion cell **optimally under hard
safety limits** using nonlinear Model Predictive Control (MPC), while an **Extended
Kalman Filter (EKF)** estimates the cell's hidden internal state from noisy sensors.

Built in Python with **CasADi / IPOPT**. Open **`explainer.html`** in a browser for the
full illustrated walkthrough (equations, variables, and result figures).

---

## What it does

- **Plant** — a 2-RC Thévenin equivalent-circuit cell with a lumped thermal model. Acts
  as the "real" battery; exposes only noisy terminal voltage and current.
- **EKF** — reconstructs SOC and the two polarization voltages from `I` and `V_t`.
- **MPC** — a nonlinear predictive controller that picks the optimal current subject to
  current (±10 A), voltage (2.5–4.2 V) and temperature (0–45 °C) limits.
- **Configurable objective** — one cost function covers fast-charge, health-aware,
  reference-tracking and load-following by changing weights.

The three parts are kept separate and communicate only through measurements, so the
closed-loop simulation is honest (and can be stress-tested with model mismatch).

## Key results

| Scenario | MPC | CC-CV baseline |
|---|---|---|
| **A** mild fast-charge (voltage-limited) | 80% in **15.4 min**, peak 4.19 V ✓ | 16.5 min, peak **4.23 V** ✗ |
| **B** thermally-stressed charge | 80% in 14.7 min, peak **44.5 °C** ✓ | 12.8 min, peak **47.2 °C** ✗ (overheats) |
| **C** health-aware vs fast | mean polarization **155 mV**, cooler | fast: 172 mV |

- EKF converges to **< 0.2% SOC** from a deliberately 15%-wrong start.
- MPC has **zero** constraint violations across all scenarios; CC-CV violates voltage
  (Scenario A) and temperature (Scenario B) because it cannot anticipate.

## Project structure

```
src/
  battery_model.py   2-RC Thévenin + thermal plant (ground truth)
  ekf.py             Extended Kalman Filter for SOC
  nmpc.py            Nonlinear MPC (CasADi Opti + IPOPT), configurable cost
  simulate.py        Closed-loop integration + CC-CV baseline + metrics
run_demo.py          Runs scenarios A/B/C, writes figures/
run_pybamm_demo.py   Closed loop on a PyBAMM electrochemical cell (real mismatch)
src/pybamm_plant.py  PyBAMM SPMe plant + ECM calibration
run_bess_demo.py     Part 3: 20 MWh PV+BESS EMS dispatch MPC (grid-scale)
src/bess_dispatch.py Energy-reservoir model + dispatch MPC + rule-based baseline
run_bess_longrun.py  150-day fair test (battery-only capture accounting)
run_cell_degradation_proof.py  Cell-level aging proof: both dispatch profiles
                     replayed on a PyBAMM cell with SEI + cracking (OKane2022)
run_lfp_degradation.py  LFP companion: Prada2013-LFP + O'Kane-anode hybrid, plus
                     Wang-2011 empirical LFP fade overlay (same two profiles)
scripts/
  tune_weights_optuna.py   Automated (data-free) MPC weight tuning via Optuna
tests/               22 unit + closed-loop tests
figures/             Generated plots + cached run artifacts
explainer.html       Detailed illustrated explainer
REPORT.md / .pdf     Publication-ready project report
HOW_IT_WORKS.html    Module-by-module algorithm walkthrough (semi-technical)
VERIFICATION_REPORT.md  Independent implementation audit (all numbers reproduced)
```

## Automated weight tuning (beyond hand-tuning)

Uses only the simulator — no external data. `scripts/tune_weights_optuna.py` treats
"find good MPC weights" as black-box optimization of a scalar objective (charge time +
violation penalties). Optuna found weights **6.4% faster while staying safe** than the
hand-tuned set, landing on a lower terminal weight + more smoothing.

```bash
python3 scripts/tune_weights_optuna.py 20
```

## Running it

```bash
pip install numpy scipy matplotlib casadi pytest

python3 run_demo.py all        # regenerate architecture + all scenario figures
python3 -m pytest tests/ -v    # full verification suite (22 tests)
```

Individual pieces are self-checking: `python3 src/battery_model.py`,
`python3 src/ekf.py`, and `python3 src/nmpc.py` each print a sanity check.

## Testing on a real electrochemical cell (PyBAMM)

The scenarios above use our own 2-RC ECM as the plant. The stronger test replaces it
with a **physics-based** plant — PyBAMM's SPMe electrochemical model of a real LG M50 cell
(Chen2020, 5 Ah) with lumped thermal — while the EKF and MPC still only know a 2-RC ECM.
A rough ECM (OCV, R0, thermal) is auto-identified from the PyBAMM cell; the RC pairs stay
nominal, so the mismatch is real.

- **EKF** tracks the true electrochemical SOC to within **~2–4%** (vs 0.2% when the model
  matched) — bounded bias, not drift.
- **MPC** reaches 80% in ~29 min holding the cell at **44.8 °C** and within the voltage
  limit; **CC-CV overheats to 49.4 °C** and overshoots voltage to 4.3 V.

```bash
pip install "pybamm==24.9.0"          # (CasADi solver; no compiled solver needed)
python3 run_pybamm_demo.py calib      # identify ECM from the PyBAMM cell -> cache
python3 run_pybamm_demo.py mpc         # closed loop with MPC
python3 run_pybamm_demo.py cccv        # closed loop with CC-CV
python3 run_pybamm_demo.py plot        # comparison + EKF-tracking figures
```

## Part 3 — does it scale to a grid battery? (PV + BESS)

The cell fast-charge controller does **not** run a 20 MWh grid battery — wrong objective,
wrong level. But the pieces transfer to *two different tiers* of a real BESS:

| Our component | Grid BESS tier | What changes |
|---|---|---|
| 2-RC ECM + EKF (SOC) | **BMS** (cell/module) | per-module, embedded, cell imbalance/balancing |
| MPC **framework** | **EMS** (dispatch) | energy-reservoir model + economic objective |
| Health-aware cost | EMS (degradation-aware dispatch) | penalize throughput/power ($ cycle-cost) |
| Fast-charge objective | — | doesn't transfer; grid batteries arbitrage/firm |

`run_bess_demo.py` re-points the *same* CasADi receding-horizon optimizer at the EMS layer
(20 MWh / 10 MW PV+BESS, one day) and — importantly — compares it **honestly**: against a
strong baseline and with realistic forecast error, not a strawman rule.

Tested honestly over **150 sampled days** with persistent forecast error, against a **strong**
window heuristic tuned to each day's day-ahead prices (`run_bess_longrun.py`). (We also
verified that *giving* that heuristic hourly intraday updates doesn't close the gap — a
myopic window rule re-picked every hour scores slightly worse — so MPC's edge is
foresight + re-optimization, not privileged information.)

Because the plant has no export limit, PV sales are a strategy-independent constant
(~$3.4k/day, ~49% of oracle revenue); quoting "% of oracle" on the total would flatter
every strategy, so the headline numbers below are **battery-only** capture:

- A day-ahead LP and the window heuristic realize **~76–79% of the perfect-foresight
  oracle's battery revenue** — they're locked to an uncertain forecast.
- **Receding MPC (hourly re-plan, 15-min resolution) reaches ~92%**, not ~100%: re-planning
  recovers most of the forecast-error gap but ~8% is irreducible. MPC is also far more
  *consistent* day to day (std 3% vs 7–8%).
- Net: MPC is worth **+$538/day ≈ $196k/yr on this synthetic market** — **+20% battery
  revenue** (+8.9% of total plant revenue) over the fair baseline. Real but **modest**,
  because arbitrage is forecast-robust. MPC's edge grows with volatility, tight
  SOC/degradation limits, and multi-service co-optimization.
- A **4th bar** adds health-awareness to that *same* predictive controller: it keeps
  **~98% of the battery revenue for ~66% fewer cycles** (3.2 → 1.1 EFC/day). Nearly free,
  because the pure-economic MPC over-cycles chasing marginal spreads — the health term
  removes exactly those near-worthless cycles. Verified at cell level with a PyBAMM
  degradation model (`run_cell_degradation_proof.py`): the two dispatch profiles, applied
  as C-rates to a single cell with SEI growth + particle cracking, show the health-aware
  profile ages the cell **3.3× slower** in cycling terms — matching the optimizer's 3.2×
  EFC prediction (see `figures/scenario_I_cell_degradation.png`). An LFP companion
  (`run_lfp_degradation.py`) confirms the same ratio on an LFP-hybrid PyBAMM cell (3.3×)
  and via the published Wang-2011 empirical LFP fade law (3.2× cycle-life;
  `figures/scenario_J_lfp_degradation.png`) — the modelled aging mechanisms live on the
  graphite anode that both chemistries share.

```bash
python3 run_bess_demo.py       # one-day mechanism  -> figures/scenario_F_bess.png
python3 run_bess_longrun.py    # 150-day fair test  -> scenario_G (4 strategies) +
                               #   scenario_H (revenue-focused λ=0 vs health-aware λ>0, head-to-head)
python3 run_cell_degradation_proof.py   # cell-level SEI aging under both dispatch profiles
python3 run_lfp_degradation.py          # LFP companion: hybrid cell + empirical overlay
python3 scripts/bess_mpc_explainer.py   # diagram, receding-horizon timeline, health levers
```

Per-cell 2-RC models *are* used — at the BMS tier (Parts 1–2 are a template). They don't go
inside the hours-long dispatch optimizer; instead they feed it via **derating** (weakest/
hottest cell caps pack SOC/power). The SOC the dispatch consumes is exactly what the EKF
estimates — the real seam between Part 1 and Part 3.

## Modelling notes

- Sign convention: **`I > 0` = charging**.
- `OCV(z)` is a degree-6 polynomial fit to a representative NMC lookup table, shared by
  all modules so plant/filter/controller agree on chemistry.
- Sample time is **`dt = 5 s`** → a 100 s prediction horizon (`Np = 20`). This matters:
  the thermal time constant is hundreds of seconds, so a shorter horizon can't anticipate
  heating and the current chatters. Matching the horizon to the dynamics fixes it.
- Voltage/temperature limits are **soft** (slack variables) with a small back-off, so the
  optimizer stays feasible and the true cell stays inside the real limits.

## References

- Zou, Manzie & Nešić — *Model Predictive Control for Lithium-Ion Battery Optimal Charging*.
- Xavier & Trimboli — *Cell-level control using constrained MPC and equivalent-circuit models*, J. Power Sources 2015.
- *Actively temperature-controlled health-aware fast charging using nonlinear MPC*, Applied Energy 2020.
- Mayne, Rawlings, Rao & Scokaert — *Constrained MPC: Stability and Optimality*, Automatica 2000.
- Plett — *Extended Kalman Filtering for BMS* (Parts 1–3), J. Power Sources 2004; *Battery Management Systems, Vol. II*, 2015.
- Lucia et al. — do-mpc / CasADi.

(Full citations with links in `REPORT.md` → References.)
