# Model Predictive Control for Batteries, at Two Scales

### Part 1 — safe fast charging of a single cell (NMPC + EKF, validated on an electrochemical model)
### Part 2 — health-aware energy arbitrage for a 20 MWh grid battery (with a cell-level degradation proof)

*Python · CasADi/IPOPT · PyBAMM · all results deterministic and reproducible from the repository*

---

Batteries are controlled at two very different scales: a battery management system (BMS)
keeps each cell inside its safety envelope on a seconds timescale, and an energy
management system (EMS) decides how a whole plant trades energy on a minutes-to-hours
timescale. This project builds a model predictive controller for each tier, benchmarks
both against honest baselines, and then connects them: the grid controller's degradation
penalty — an abstract $/MWh number in the dispatch optimizer — is verified at the bottom
of the stack by replaying both dispatch policies on a physics-based cell with a real
aging model and measuring which one degrades it faster.

**Headline results.** At cell level, the nonlinear MPC charges to 80% as fast as or
faster than an aggressive CC-CV while never leaving the voltage/temperature envelope that
CC-CV violates — including on a plant it has the wrong model of (a PyBAMM electrochemical
cell). At grid level, receding-horizon re-optimization captures ~92% of the
perfect-foresight arbitrage revenue vs ~76–79% for strong open-loop baselines (+$538/day
on a 20 MWh system), and adding a degradation price of ~$15/MWh gives up ~1% of revenue
while cutting cycling by 66% — a claim the cell-level replay confirms almost exactly
(3.3× less cycling-driven aging measured, 3.2× predicted).

---

## Model predictive control in sixty seconds

Both parts of this project use the same control idea, so it is worth stating once,
plainly. A model predictive controller is a planner in a loop:

1. **Measure** where the system is right now (for a cell: its estimated state of charge,
   polarization, temperature).
2. **Predict and optimize.** Using a mathematical model of the system, search over the
   next N control moves for the sequence that minimizes a **cost function** — a single
   number that encodes everything we care about (charge fast, stay cool, don't waste
   money…) — while satisfying **constraints** (voltage, temperature, current, power
   limits) at every predicted step.
3. **Apply only the first move** of that optimal plan.
4. **Slide the window forward and repeat** from the new measurement.

Step 3–4 is the *receding horizon*, and it is what turns an open-loop plan into feedback
control: any error in the model, any disturbance, any wrong forecast is corrected at the
next re-solve, because the next plan starts from reality rather than from the old plan.
The plan is a forecast; only its first step is ever trusted.

Two kinds of constraints appear throughout. **Hard constraints** can never be crossed in
the optimization (a charger physically cannot exceed its current rating). **Soft
constraints** may be violated slightly at a steep price, implemented with slack variables
— this keeps the optimizer from declaring the problem unsolvable when noise pushes a
prediction a millivolt over a limit. The optimization problems themselves are solved by
off-the-shelf numerical engines: **IPOPT**, an interior-point solver for the nonlinear
cell problem (10–50 ms per solve on a laptop — comfortable inside a 5 s control period),
and **HiGHS**, a linear-programming solver for the grid dispatch problem (about a
millisecond for a 24-hour plan).

---

# Part 1 — Fast charging one cell with NMPC and an EKF

## Introduction

Fast charging is a constrained-control problem. Push current into a lithium-ion cell too
gently and charging takes hours; push too hard and the terminal voltage exceeds 4.2 V
(lithium-plating risk, permanent damage) or the cell overheats past 45 °C (accelerated
aging, safety). The optimal strategy is to ride *along* the limits without crossing them
— which requires knowing where the limits will be in the near future, not just where the
measurements are now.

The industry default, CC-CV (constant current, then constant voltage), is a *reactive*
heuristic: hold maximum current until the measured voltage reaches the limit, then taper
to hold it there. It has two structural blind spots. First, a cell's voltage contains
slow "diffusion" components that keep rising for minutes after the current changes — by
the time the measured voltage crosses the limit, an overshoot is already committed.
Second, classic CC-CV has no temperature input at all. A predictive controller with a
thermal model has neither blind spot: it sees the overshoot and the heating *coming*.

There is a second, orthogonal problem: the controller needs the cell's state of charge
(SOC), and **SOC is not measurable**. It must be estimated from what sensors actually
provide — current and a noisy terminal voltage. That is the estimator's job, and the two
problems are solved by two cooperating components.

## Architecture

Three components, deliberately separated so the simulation cannot cheat — the controller
and estimator never see the plant's true state, only noisy sensors:

- **Plant** — a 2-RC Thévenin equivalent-circuit cell (3 Ah) with a lumped thermal node,
  integrated with RK4. States: SOC, two polarization voltages, temperature. Exposes only
  noisy terminal voltage (σ = 5 mV) and temperature (σ = 0.2 °C).
- **EKF (extended Kalman filter)** — reconstructs SOC and both polarization voltages from
  current and voltage alone. Conceptually it fuses the two broken naive methods: Coulomb
  counting (integrate current — exact short-term, but drifts without bound) and OCV
  lookup (invert the voltage–SOC curve — drift-free, but noisy and invalid under load).
  The filter predicts with the first, corrects with the second, and weighs each by its
  current trustworthiness.
- **NMPC** — the predictive controller described next.

![Closed-loop architecture](figures/architecture.png)

## The optimization problem the controller solves

Every 5 seconds, the controller solves: over the next Np = 20 predicted steps (a 100 s
lookahead — deliberately matched to the cell's thermal time constant, so heating is
visible inside the horizon), choose the current sequence *u* that minimizes

> **J = Σₖ [ w_soc·(zₖ − z_ref)² + w_pol·(V1ₖ+V2ₖ)² + w_temp·max(0, Tₖ−T_soft)² +
> w_dI·(uₖ−uₖ₋₁)² ] + w_term·(z_Np − z_ref)² + Σₖ [ ρ·(sVₖ² + sTₖ²) + ρ_lin·sVₖ ]**

where each term has a physical meaning:

| Term | Meaning | Effect of increasing its weight |
|---|---|---|
| (zₖ − z_ref)² | distance of predicted SOC from the 80% target | charge harder / faster |
| (V1ₖ + V2ₖ)² | polarization (internal overpotential — a lithium-plating stress proxy) | gentler, healthier charge |
| max(0, Tₖ − T_soft)² | predicted temperature above a soft threshold (40 °C) | back off before the hard limit |
| (uₖ − uₖ₋₁)² | change in current between steps | smoother current |
| sVₖ, sTₖ | slack variables — how far the soft voltage/temperature limits may be bent | (kept near zero by ρ) |

subject to: the battery model as equality constraints (the prediction), a **hard** bound
|u| ≤ 10 A and a slew limit |Δu| ≤ 3 A/step, and **soft** bounds 2.5 V ≤ V_t ≤ 4.18 V,
T ≤ 44.5 °C. The controller deliberately aims at 4.18 V / 44.5 °C instead of the true
4.2 V / 45 °C — a *constraint back-off* that absorbs model error so the real cell stays
inside the real limits.

This is a nonlinear program (the OCV curve and the V·I power term are nonlinear), built
once with CasADi and solved by IPOPT with warm starting — each solve starts from the
previous plan shifted by one step, so it converges in a few iterations, 10–50 ms.
Setting weights to zero switches behaviour: one formulation covers fast-charge,
health-aware, SOC-tracking, and load-following presets.

## Results (identical cell, noise and estimator for both controllers)

| Scenario | MPC | CC-CV baseline |
|---|---|---|
| **A** — mild fast charge, voltage-limited | 80% in **15.4 min**, peak 4.190 V, no violations | 16.5 min, peak **4.225 V** — violates |
| **B** — hot ambient, poor cooling (thermally limited) | 80% in 14.7 min, peak **44.5 °C** | 12.8 min but **47.2 °C** — overheats |
| **C** — health-aware weights on the stressed cell | mean polarization **155 mV**, ~0.9 °C cooler, +1.9 min | fast preset: 172 mV |

Scenario A is the "does MPC at least tie?" test: when only the voltage limit binds, a
well-tuned CC-CV is near time-optimal, and MPC beats it slightly *while* respecting the
limit CC-CV nicks. The violation is not an artifact of the baseline's tuning: it persists
with a 5× faster CC-CV control loop, with the same 20 mV back-off the MPC gets, and
across sensor-noise seeds. Only back-off *plus* the faster loop makes CC-CV safe — and
then it is 2.4 min slower than the MPC. Anticipation, not reaction speed, is the
mechanism. Scenario B makes the same point on temperature: CC-CV has no thermal input at
all, so it wins on time but cooks the cell; the MPC holds the temperature trace flat
against the 44.5 °C ceiling (average hold current ≈ 7 A) and arrives 2 min later, safely.

![Scenario B](figures/scenario_B_compare.png)

The EKF, started deliberately 15 percentage points wrong, converges to the true SOC
within ~1 minute and tracks it to **< 0.2%** thereafter — the low-SOC OCV slope is steep,
so the first voltage measurements are highly informative.

![EKF convergence](figures/scenario_A_ekf.png)

The MPC weights were also re-derived mechanically: treating "find good weights" as
black-box optimization of charge time + violation penalties (closed-loop simulation as
the objective, Optuna TPE as the search), 16 trials found a weight set **6.4% faster than
the hand-tuned one** (13.5 vs 14.4 min) with no violations — landing on a lower terminal
weight and more move-smoothing, a non-obvious corner of weight space.

## The real test: a plant the controller has the wrong model of

Everything above uses the same model family for plant and controller. The stronger test
swaps the plant for a **physics-based electrochemical model** — PyBAMM's SPMe of a real
LG M50 cell (Chen2020 parameter set, 5 Ah) with lumped thermal — while the EKF and MPC
still think in 2-RC-ECM terms. A rough ECM is auto-identified from the PyBAMM cell (OCV
from a C/20 discharge, R0 from a pulse, thermal parameters from a step-response fit); the
RC pairs stay at nominal values, so genuine structural mismatch remains.

- The **EKF** tracks the true electrochemical SOC to within **2–4%** — a bounded bias
  (the price of the wrong model), not a drift.
- The **MPC** reaches 80% in ~29 min holding the cell at **44.8 °C**, inside its
  backed-off voltage envelope. **CC-CV is 1 min faster but overheats to 49.4 °C and
  overshoots voltage to 4.30 V.**

![PyBAMM validation](figures/scenario_E_pybamm.png)

## Part 1 — conclusion

A predictive controller with a 100-second lookahead does what no reactive rule can: it
rides the voltage and temperature limits without crossing them, because it sees both
coming inside its own model. The margin over CC-CV is modest when only voltage binds
(that is the honest finding — CC-CV is a strong baseline in its home regime) and decisive
when temperature binds. The architecture survives its hardest test, controlling physics
it has the wrong model of: feedback plus state estimation absorb a wholesale change of
plant. And the whole loop is verified — 22 unit and closed-loop tests check each
component against hand-derivable physics (Coulomb counting, RC steady states, thermal
balance, EKF convergence, constraint satisfaction), and every number regenerates
deterministically from seeded scripts.

---

# Part 2 — Health-aware arbitrage for a 20 MWh grid battery

## Introduction

A grid-scale battery earns money mostly by *time-shifting energy*: buy (charge) when
electricity is cheap, sell (discharge) into the evening peak when it is expensive. The
plant here is a 20 MWh / 10 MW (0.5C) battery co-located with a 15 MW solar array,
trading on a 15-minute market with a duck-curve price shape — cheap midday when solar
floods the grid, expensive in the evening ramp.

The same receding-horizon loop from Part 1 applies directly; only the model and the cost
change. The "battery" is now an energy reservoir (electrical transients that matter at
5 s are invisible at 15 min), and the cost function is money instead of charge time. One
honest framing matters before any results: **optimization-based dispatch is already
standard commercial practice** at this tier — automated bid optimizers run grid batteries
today, and a perfect-foresight linear program is a solved problem. So this part does not
claim "MPC beats a dumb rule." It asks two sharper questions: under *realistic,
persistent forecast error*, how much of the theoretical arbitrage value does re-planning
actually recover over a strong baseline? And what does **health-awareness** — the part
that is *not* yet universal — cost in revenue, and does its predicted aging benefit
survive contact with real electrochemistry?

## The optimization problem the dispatcher solves

At each re-planning instant, choose charge/discharge powers over the rest of the day that
maximize

> **J = Σₖ [ πₖ·(PVₖ − P_ch,ₖ + P_dis,ₖ) − λ_thr·(P_ch,ₖ + P_dis,ₖ) − λ_C·(P_ch,ₖ² + P_dis,ₖ²) ] · Δt**

| Symbol | Meaning |
|---|---|
| πₖ | electricity price in interval k [$/MWh] |
| PVₖ | solar generation [MW] — sold at πₖ regardless of what the battery does |
| P_ch,ₖ , P_dis,ₖ | battery charge / discharge power [MW] — the decision variables |
| λ_thr | **wear price** [$ per MWh cycled] — the health lever (next section) |
| λ_C | optional quadratic penalty on power — caps C-rate and I²R heating |
| Δt | market interval, 0.25 h |

subject to the reservoir dynamics SOCₖ₊₁ = SOCₖ + (η_c·P_ch,ₖ − P_dis,ₖ/η_d)·Δt/E_cap
(η_c = η_d = √0.88, so a full round trip keeps 88% of the energy), power bounds
0 ≤ P ≤ 10 MW, and the SOC window 10–90%. With λ_C = 0 this is a linear program — HiGHS
solves a full 24-hour, 96-interval plan in about a millisecond. The receding-horizon
loop re-solves it every hour as forecasts sharpen and applies the next four 15-minute
moves.

Two accounting choices keep the comparison honest. First, every strategy is scored by the
same executor on the same realized day, with SOC-feasibility clipping. Second, because
the plant has no export limit, PV sales (~49% of oracle revenue) are identical for every
strategy — so capture rates are quoted **battery-only**, with the PV constant removed
from both the strategy and the oracle. (Quoting totals would flatter everyone; it is also
why the MPC edge below is +20% of battery revenue but only +8.9% of total plant revenue.)

## The 150-day test

Each sampled day gets its own PV/price realization (cloud fields, price scaling, peak
timing shifts, occasional price spikes), a day-ahead forecast that only partly knows the
truth (a blend with climatology plus noise), and an intraday view whose near term (~1–2 h)
sharpens toward truth but never reaches it. Four strategies, identical constraints:

| Strategy | Information | Battery-only capture (mean over 150 days) |
|---|---|---|
| Oracle LP | perfect foresight | 100% (definition) |
| Day-ahead LP, locked | day-ahead forecast | **79.0%** (σ 7.9) |
| Window heuristic | day-ahead prices | **76.0%** (σ 6.9) |
| **Receding MPC** (hourly re-plan, 15-min resolution) | day-ahead + intraday | **91.9%** (σ 3.0) |

Re-planning recovers most — not all — of the forecast-error gap: ~8% of battery revenue
is irreducibly lost to near-term uncertainty. The edge over the strong baseline is
**+$538/day ≈ $196k/yr** on this synthetic market (+20% battery revenue), and the MPC is
also far more consistent day-to-day. Two robustness notes: the window heuristic was also
given hourly intraday updates in a side experiment and scored slightly *worse* (myopic
window re-picking churns), so the MPC's edge is genuinely foresight + re-optimization
rather than information access; and the day-ahead LP and heuristic bracket each other, so
the result is not sensitive to which "strong baseline" is chosen.

![Long-run comparison](figures/scenario_G_longrun.png)

## Where "health" comes from, exactly

Health-awareness enters the dispatch optimizer in two places:

**As a price.** Cycling wear is charged to the objective through λ_thr — and the number
is calibrated from pack economics, not tuned:

> λ_thr ≈ replacement cost / (2 × cycle life × usable energy)
> ≈ $3M / (2 × 6,000 cycles × 20 MWh) ≈ **$12–15 per MWh cycled**

i.e. every MWh pushed through the battery consumes about that much of its finite cycle
life. With λ_thr = 15 $/MWh the controller simply *declines* any trade whose price spread
doesn't clear the wear cost — no rules, no thresholds, just a corrected price of doing
business.

**As an envelope.** The SOC window and power limit the optimizer works inside are the
BMS's derated values — the weakest cell caps usable SOC, the hottest cell caps power. The
wear price protects *average* aging; the envelope protects the *worst* cell. (The SOC fed
to this optimizer is exactly what Part 1's EKF estimates at module level — that is the
seam between the two tiers.)

The long-run effect of the wear price, with everything else identical: **1.0% of revenue
given up, 66% fewer equivalent full cycles (3.23 → 1.09 per day)**. The economic MPC
over-cycles by design — it chases every marginal wiggle; the health term deletes exactly
those near-worthless cycles.

![Economic vs health-aware](figures/scenario_H_econ_vs_health.png)

## The proof: replaying both dispatches on a degrading electrochemical cell

A $/MWh penalty and a cycle count are still bookkeeping. The claim behind them — *the
health-aware dispatch physically ages cells slower* — is testable, because every cell in
a series string sees the pack's C-rate and SOC swing. So: take one representative day,
run the same dispatch MPC with λ = 0 and λ = 15, map each pack schedule to a single cell
by SOC-path equivalence (with a gentle overnight buy-back so the day repeats), and replay
**28 days of each profile on a PyBAMM cell with a real degradation stack** — SEI growth,
particle swelling and cracking, SEI on cracks (O'Kane 2022 parameter set) — plus a
resting cell as the calendar-aging baseline.

![Cell-level degradation proof](figures/scenario_I_cell_degradation.png)

Result: subtracting the calendar baseline, the economic dispatch drives
**0.00020%/day** of dispatch-attributable lithium-inventory loss vs **0.00006%/day** for
the health-aware dispatch — **3.3× slower aging, against 3.2× predicted** by the EFC
accounting in the optimizer, at a revenue cost of 0.7% on the replayed day. The $/MWh
abstraction survives contact with the electrochemistry.

One honest caveat stands: calendar aging dominates the *absolute* rate in this model
(25 °C) — dispatch choices control the cycling share of aging, not the clock.

### Does this hold for LFP, the chemistry grid packs actually use?

The degradation-parameterized cell above is an NMC LG M50 (the only complete aging
parameter set shipped with PyBAMM — its LFP set, Prada2013, carries no degradation
parameters). Three things close the chemistry gap. First, a structural point: every
mechanism in the aging stack — SEI growth, particle cracking, SEI-on-cracks — lives on
the **graphite anode**, which LFP cells share; the LFP cathode mainly contributes *less*
degradation of its own. Second, a **hybrid physics model**: Prada2013's LFP cathode and
electrolyte with the entire O'Kane graphite anode (including its aging parameters)
grafted on — the correct flat 3.2–3.4 V LFP window around the same anode mechanisms.
Third, an independent **empirical check**: the published graphite-LFP cycle-fade
structure of Wang et al. 2011 (capacity loss ∝ Ah-throughput^0.55) plus a
depth-of-discharge-weighted variant, applied to the same two dispatch profiles.

![LFP relevance check](figures/scenario_J_lfp_degradation.png)

All views agree with the optimizer's own prediction: dispatch EFC accounting says
**3.2×**, the NMC cell physics measured **3.3×**, the LFP hybrid measures **3.3×**, and
the empirical LFP life ratio is **3.2×** (≈2.6 → 8.3 years of cycle life at these
throughputs). The one nuance worth stating: under damage models that weight *deep* cycles
disproportionately, the advantage narrows to ~**1.8×** — the health-aware dispatch keeps
the one deep evening cycle and sheds the shallow ones — still a large, robust gain. The
absolute LFP-hybrid rates remain illustrative (its anode parameters were fitted inside an
NMC cell); the economic-vs-health *ratio* is the meaningful, and consistent, output.

## Part 2 — conclusion

Against honest baselines and honest forecasts, receding-horizon dispatch is worth a real
but bounded premium — about a fifth more battery revenue than a strong open-loop
operator, with far lower variance, and ~8% of the theoretical value unrecoverable at any
sophistication level because the near future is simply not known. The more interesting
result is the health term: a single calibrated $/MWh coefficient converts the optimizer
from a revenue-maximizer that shreds cycle life chasing pennies into one that keeps 99%
of the money for a third of the wear — and the cell-level replay shows this is physical
reality, not accounting. In economic terms, health-awareness here is nearly free
longevity; in control terms, it is one extra linear term in the cost function.

---

# Discussion — why not run the Part 1 controller on the grid battery?

Given a working cell-level NMPC, the tempting extension is to scale it up: model every
cell, optimize every cell's current, dispatch the pack as the sum. It is worth being
precise about why that is the wrong design, because each reason survives generous
assumptions:

**No actuator.** A pack is series strings — every cell in a string carries the same
current by Kirchhoff, and balancing circuits shuffle milliamp-hours, not amps. A per-cell
optimal current command has no hardware to execute it. The only per-cell "knob" that
exists is the envelope: derate the *pack* so the worst cell stays safe — which is a
constraint to hand upward, not an optimization to run.

**Wrong regime.** The fast-charge controller earns its keep where limits bind: 3.3C
charging, voltage knee, thermal ceiling. A trading battery runs at ≤ 0.5C, where terminal
voltage sits far from 4.2 V and self-heating is a few degrees. The constraints Part 1's
NMPC exists to manage are simply not active; its objective (minimum time-to-SOC) is never
the grid objective (dollars vs wear) — grid batteries have no reason to charge fast, and
degradation actively rewards charging *slowly*.

**Wrong timescale, wasted compute.** Dispatch decisions are 15-minute energy blocks
against prices over a 24 h horizon; the RC transients Part 1 models decay in 30–300 s and
are invisible at that resolution. The energy-reservoir LP that captures everything the
market can see has ~200 variables and solves in milliseconds. The per-cell alternative —
~22,000 prismatic cells × a 100-variable NLP every 5 s — is thousands of IPOPT solves per
second, sustained, to compute currents that (per the first point) would all be forced
equal anyway. The added model fidelity changes the *dispatch* decision only through total
energy and losses, which the efficiency and the derates already carry.

**What actually transfers** is exactly what this project moved: the ECM + EKF run
per-module at the BMS tier (SOC/SOH estimation — Part 1's estimator, thousands of cheap
copies); the safety envelope flows upward as time-varying derates; the health-vs-speed
trade reappears one level up as the λ wear price; and the receding-horizon pattern itself
is scale-free — the same solve/apply-first-move/re-solve loop runs at 5 s on a cell and
15 min on a plant. The economics flip only when per-module power electronics exist
(modular/second-life packs with heterogeneous cells) — then per-module state *and* a
per-module actuator justify per-module controllers, and the Part 1 design becomes the
right template again.

---

## Reproducibility

Everything regenerates from seeded scripts: `run_demo.py all` (Part 1),
`run_pybamm_demo.py` (electrochemical validation), `run_bess_longrun.py 150` (Part 2),
`run_cell_degradation_proof.py 28` (degradation proof),
`run_lfp_degradation.py 28` (LFP hybrid + empirical companion), `pytest tests/` (22/22).
Python 3.10, NumPy/SciPy, CasADi 3.7 (IPOPT), PyBAMM 24.9. An independent audit of the
implementation (equations re-derived, all headline numbers reproduced bit-for-bit,
baselines stress-tested) is included in the repository as `VERIFICATION_REPORT.md`. A
module-by-module walkthrough of the algorithms and code, written for a semi-technical
reader, is in `SUBMISSION/HOW_IT_WORKS.html`.

## References

- C. Zou, C. Manzie, D. Nešić — *Model Predictive Control for Lithium-Ion Battery Optimal Charging.*
- M. A. Xavier, M. S. Trimboli — *Lithium-ion battery cell-level control using constrained model predictive control and equivalent circuit models*, J. Power Sources 285 (2015). [sciencedirect.com/science/article/pii/S0378775315004905](https://www.sciencedirect.com/science/article/pii/S0378775315004905)
- *Actively temperature controlled health-aware fast charging method for lithium-ion battery using nonlinear model predictive control*, Applied Energy (2020). [sciencedirect.com/science/article/pii/S0306261920307443](https://www.sciencedirect.com/science/article/pii/S0306261920307443)
- D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. M. Scokaert — *Constrained model predictive control: Stability and optimality*, Automatica 36 (2000).
- G. L. Plett — *Extended Kalman filtering for battery management systems*, Parts 1–3, J. Power Sources 134 (2004); *Battery Management Systems, Vol. II*, Artech House (2015).
- C.-H. Chen et al. — *Development of Experimental Techniques for Parameterization of Multi-scale Lithium-ion Battery Models*, J. Electrochem. Soc. 167 (2020) — the "Chen2020" LG M50 parameter set.
- S. E. J. O'Kane et al. — *Lithium-ion battery degradation: how to model it*, Phys. Chem. Chem. Phys. 24 (2022) — the "OKane2022" degradation parameter set.
- J. Wang et al. — *Cycle-life model for graphite-LiFePO₄ cells*, J. Power Sources 196 (2011) — the empirical LFP throughput power law.
- M. Prada et al. — *A Simplified Electrochemical and Thermal Aging Model of LiFePO₄-Graphite Li-ion Batteries*, J. Electrochem. Soc. (2013) — the "Prada2013" LFP parameter set.
- V. Sulzer et al. — *Python Battery Mathematical Modelling (PyBaMM)*, J. Open Research Software (2021). [pybamm.org](https://pybamm.org)
- J. A. E. Andersson et al. — *CasADi: a software framework for nonlinear optimization and optimal control*, Math. Prog. Comp. (2019). [web.casadi.org](https://web.casadi.org)
- T. Akiba et al. — *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD (2019). [optuna.org](https://optuna.org)
