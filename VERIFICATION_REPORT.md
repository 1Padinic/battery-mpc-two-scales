# Independent Verification Report

> **Post-audit update (2026-07-16).** The material findings below have since been fixed
> in this repository: F1 (baseline wording corrected everywhere; the info-matched rolling
> heuristic counter-test is documented), F2 (all capture rates now reported battery-only,
> with the PV constant removed — code, figures, README and explainer updated), F3/F6
> (wording and labels corrected; stale artifact removed). Two additions post-date the
> audit: the cell-level degradation proof (`run_cell_degradation_proof.py`) and its LFP
> companion (`run_lfp_degradation.py`). F4 (noise-free voltage not logged in the PyBAMM
> loop) remains open. The audit text is preserved unchanged below for transparency.

Rigorous audit of both parts: (1) cell-level NMPC fast charging with EKF, (2) grid-scale BESS dispatch/trading MPC. Method: line-by-line review of all source, hand re-derivation of every model equation, full re-run of the test suite and demos in a clean Linux sandbox (Python 3.10, CasADi 3.7.2, SciPy 1.15.3), inspection of cached artifacts (`.npz`, `tuned_weights.json`, reference PDFs), plus four adversarial experiments the codebase does not contain.

**Verdict: the implementation is correct and essentially every headline number reproduces bit-for-bit (seeded).** The math is right, the baselines are not strawmen, and the code is more self-critical than most research code. There is no fabrication and no material far-fetching in the results themselves. The issues found are documentation/framing-level: one claim about the fairness setup is not what the code does (though the conclusion survives my counter-test), and the BESS "% of oracle" figures are diluted by passive PV revenue.

---

## 1. What reproduced exactly

| Claim (README/explainer) | Reproduced | Verdict |
|---|---|---|
| 22 unit + closed-loop tests pass | 22/22 passed, 31.6 s | ✓ |
| A: MPC 80% in 15.4 min, peak 4.19 V | 15.4 min, 4.190 V | ✓ exact |
| A: CC-CV 16.5 min, peak 4.23 V (violates) | 16.5 min, 4.225 V, flagged | ✓ exact |
| B: MPC 14.7 min, 44.5 °C; CC-CV 12.8 min, 47.2 °C | 14.7/44.49 vs 12.8/47.17 | ✓ exact |
| C: polarization 172→155 mV, ~0.9 °C cooler, 14.7→16.6 min | 172→155 mV, 41.3→40.4 °C, 14.7→16.6 | ✓ exact |
| EKF < 0.2 % SOC from 15-pp-wrong start | final 0.072 %, converged in ~1 min | ✓ |
| MPC zero constraint violations (A/B/C) | no violations (tol 2 mV / 0.01 °C on noise-free signals) | ✓ |
| PyBAMM: MPC ~29 min, 44.8 °C; CC-CV 49.4 °C, 4.3 V; EKF 2–4 % bounded | cached logs: 29.0 min, 44.80 °C; 49.38 °C, 4.303 V; EKF max 4.03 %, no drift | ✓ (from cached logs — see F4) |
| Optuna 6.4 % faster, safe, 16 trials | json: 13.50 vs 14.42 min = 6.4 %; I re-simulated both weight sets: both violation-free | ✓ |
| BESS 150-day: ~88 % / ~96 % of oracle | 87.7 % (heuristic), 89.4 % (day-ahead), 95.9 % (MPC), 95.0 % (health) | ✓ exact |
| MPC edge ~9 % ≈ $196k/yr | +$538/day = +8.9 % → $196,441/yr | ✓ exact |
| Health-aware: ~99 % revenue, ~66 % fewer cycles, ~3× life | −1.0 % revenue, −66 % cycles (3.23→1.09), 2.96× | ✓ exact |

Determinism comes from fixed seeds throughout — good for reproducibility; the numbers are single-realization, not confidence intervals (except the 150-day BESS study, which reports std).

## 2. Correctness of the math (re-derived by hand)

**Plant (`battery_model.py`).** 2-RC Thévenin + lumped thermal is standard and correctly implemented. ZOH discretization used by EKF/MPC is exact for the RC states: `a = exp(−dt/τ)`, `b = R(1−a)` — correct. Coulomb term `η·dt/Q` exact for piecewise-constant current. Heat `Q̇ = I²R0 + V1²/R1 + V2²/R2` is the correct irreversible loss for the RC branches (resistor current is V/R); reversible entropic heat is omitted and disclosed. RK4 plant vs Euler-thermal/ZOH controller model is a deliberate, realistic integration mismatch absorbed by the 4.18 V / 44.5 °C back-off — empirically verified: zero true-signal violations. Parameter sanity checks (0.5 V total overpotential and +15 °C at 10 A) match hand calculation.

**EKF (`ekf.py`).** Standard EKF; `F = diag(1, a1, a2)` and `H = [dOCV/dz, 1, 1]` are the correct Jacobians (dynamics linear in state, the only nonlinearity is OCV). Measurement and predict both use the previous interval's current, consistent with the loop ordering in `simulate.py` (measure under `u_prev` → EKF(u_prev) → decide `I_k` → apply). Covariance symmetrization and SOC clipping are pragmatic and harmless. Fast initial convergence is legitimate: at 20 % SOC the OCV slope is steep, so one voltage sample is highly informative.

**NMPC (`nmpc.py`).** Sound Opti/IPOPT formulation: hard current bounds, soft V/T via nonnegative slacks (quadratic + linear-exact on V, quadratic-only on T — reasoning documented), move blocking after Nc, slew constraint only on free moves (held moves can't change — correct), warm start, safe clipped fallback on solver failure. Tests confirm sane decisions (saturate far from target, taper at target, discharge above target, never exceed ±10 A).

**BESS LP/QP (`bess_dispatch.py`, `run_bess_longrun.py`).** SOC recursion `soc⁺ = soc + (η_c·P_ch − P_dis/η_d)·dt/E` with η_c = η_d = √0.88 — correct. Execution clipping formulas correct in both directions (I re-derived both caps). The scipy-HiGHS LP and the CasADi/IPOPT version give identical revenue to the cent on the same day ($6,565.74 both) — the "same model" claim holds. LP cost vector correctly prices charge at +price and discharge at −price with a symmetric λ throughput penalty. All strategies are scored by the same executor on the same realized day — the comparison harness is honest.

## 3. Adversarial checks (things the repo does not test)

**A. CC-CV baseline fairness (Scenario A).** Is the 4.225 V violation an artifact of the 5-s sample rate or the specific Kp/band tuning? No: the violation persists at dt = 1 s (4.209 V), with the MPC's own 4.18 V back-off at dt = 5 s (4.212 V), and across noise seeds (4.224–4.228 V). Only back-off + dt = 1 s is safe (4.190 V) — and then CC-CV takes 17.8 min vs MPC's 15.4. The "reactive control can't anticipate the slow diffusion voltage" story is genuine, not a strawman.

**B. Info-matched rolling heuristic (150 days, identical sampled days).** The README claims the baseline "also gets intraday updates" — it does not (see F1). I implemented one that does: every hour it re-picks cheapest-fill/priciest-empty windows from the current SOC using the exact same blended intraday forecast the MPC sees. Result: 86.8 % of oracle — *worse* than the open-loop window heuristic (87.7 %), and the MPC edge grows to +$598/day. Re-planning without optimization does not rescue a window heuristic, so the substantive conclusion ("the edge is foresight + re-optimization, not information access") survives, even though the stated setup is inaccurate.

**C. LP degeneracy.** Simultaneous charge+discharge (possible in principle in this formulation when prices are ~0): 0 occurrences across all 150 oracle solves. Prices are clipped ≥ 0 and strictly positive in practice, so the known LP exploit (free energy-burning at negative prices) cannot trigger.

**D. PV-revenue decomposition (150 days).** Passive PV sales are 49 % of oracle revenue and are identical for every strategy — with no export limit or curtailment, the problem is separable and the battery schedule never interacts with PV (the LP objective in `run_bess_longrun.py` correctly omits PV, proving the point). Battery-only capture rates: day-ahead 79.0 %, heuristic 76.0 %, MPC 91.9 %.

## 4. Findings

**F1 — Baseline "intraday updates" claim is not implemented (documentation bug, material).**
README ("a strong baseline that also gets intraday updates"), explainer, the figure label "Rolling heuristic (updates, myopic)", and the `run_bess_longrun.py` header docstring all say the heuristic gets intraday updates. The implemented `heuristic()` (run_bess_longrun.py:108) computes its windows once from day-ahead prices and executes open-loop. Per check B the conclusion is robust, but as written the "fair test" description is false. Fix: reword ("adapts to today's day-ahead prices"), or ship the rolling variant.

**F2 — "% of oracle" is diluted by passive PV revenue (framing, material).**
"~88 % vs ~96 %, ~4 % irreducible" is really "~76–79 % vs ~92 %, ~8 % irreducible" for the battery decisions actually being compared (check D). Cuts both ways: capture rates are overstated, but MPC's relative edge is understated (+8.9 % total = +20 % battery-only). Dollar figures are unaffected. Fix: report battery-only percentages, or state that PV is a strategy-independent constant. Relatedly, "PV+BESS EMS dispatch" overstates coupling — with no grid-connection limit the PV is decorative to the optimization.

**F3 — "smooth ~7 A hold" (Scenario B) is half-true (cosmetic).**
Mean hold current is 6.9–7.0 A and temperature is held beautifully flat at 44.3–44.5 °C, but the current itself sawtooths ~3–9 A step-to-step at the slew bound — the quadratic-T-penalty "no bang-bang" rationale in `nmpc.py` is only partially realized. Temperature is smooth; current is not.

**F4 — PyBAMM voltage claim is plausible but unproven from the logs (verifiability).**
`run_pybamm_demo.py` logs only noisy Vt (σ = 5 mV); 3/240 MPC samples read up to 4.2066 V. Consistent with a true voltage ≤ 4.2 (~1σ), but "within the voltage limit" can't be strictly verified — unlike the ECM runs, which log `Vt_true` precisely to avoid this. Also note the PyBAMM logs are cached artifacts; I verified their internal consistency and calibration values (R0 = 24 mΩ is plausible for an LG M50) but did not regenerate them. Fix: log the noise-free voltage in the PyBAMM loop too. Minor adjacent point: CC-CV reaches 80 % slightly *faster* there (27.8 vs 29.0 min) while overheating — not hidden, but worth stating.

**F5 — Scenario B's CC-CV has no thermal protection at all (framing nuance, minor).**
"CC-CV overheats because it cannot anticipate" — for temperature it's "cannot see": the baseline has no thermal input whatsoever, and any real charger would have a dumb thermal derate. The voltage-anticipation claim is the robust one (check A). The code docstring discloses this; the README framing slightly oversells the thermal comparison.

**F6 — Minor nits.**
(a) `REPLAN=4` re-plans hourly; "15-min updates" in the `mpc()` docstring and figure title is inaccurate (15-min *control resolution* is correct). (b) "~3× longer cycle-life" assumes life ∝ 1/EFC, ignoring calendar aging; `bess_mpc_explainer.py`'s "~X yr cycle-life" has no calendar cap. (c) Optuna's 6.4 % is measured on the same scenario/seed it tuned on (no held-out seed) — I confirmed safety on that seed, but expect some shrinkage elsewhere. (d) Scenarios A–C have zero parameter mismatch between plant and controller (identical `BatteryParams`); the loop is honest via separation/noise/init-error, but the true mismatch test is the PyBAMM part — the README is accurate about this, just easy to over-read. (e) η = 0.99 applied symmetrically on charge and discharge. (f) $196k/yr extrapolates 150 synthetic sampled days ×365 — synthetic-market dollars, not a backtest (the synthetic price process is disclosed). (g) Stale `figures/bess_longrun.npz` from an old 5-day run; unused by any claim. (h) `np.roll` for forecast timing errors wraps circularly across midnight — harmless stylization.

**References check.** All three PDFs in `Papers/` match the cited works (titles verified inside the PDFs: Zou/Manzie/Nešić; Xavier & Trimboli 2015; Applied Energy 2020 health-aware NMPC). The methods used are appropriate implementations of the cited ideas, and notably the project does not claim to reproduce those papers' results — it only borrows the problem formulations.

## 5. Overall assessment

The nice property of this repo is that its numbers are *checkable and they check out*: every quantitative claim in the README and explainer traces to a deterministic script, and all of them reproduced exactly in a fresh environment. The self-critical moves are real (constraint back-off, noise-free violation accounting, true-SOC timing, the explicit retraction of the earlier 29 %-vs-strawman and 99.6 % too-benign-forecast results). The two things I'd fix before showing this to a battery/controls audience are F1 (say what the baseline actually is) and F2 (battery-only percentages); F3/F4 are one-line fixes. Nothing found affects the direction or approximate magnitude of any conclusion.

*Verified 2026-07-16. Environment: Python 3.10.12, numpy 2.2.6, scipy 1.15.3, casadi 3.7.2 (IPOPT), pytest; PyBAMM claims checked against the repo's cached logs. Adversarial scripts available on request.*
