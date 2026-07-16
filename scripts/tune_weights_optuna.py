"""
tune_weights_optuna.py
======================
Systematic, DATA-FREE tuning of the MPC cost weights.

The point this demonstrates: choosing MPC weights is not a learning-from-data
problem -- it is black-box optimization of a scalar objective, where every
"evaluation" is just a closed-loop simulation we generate for free from the
model. Optuna (a Bayesian/TPE optimizer) proposes weights, we score them by
running the loop, and it homes in on good ones.

Objective (to MINIMIZE), on the thermally-stressed fast-charge scenario:
    score = time_to_80%_SOC  [min]
          + 200 * max(0, T_peak - 45)     # penalty per degree over the limit
          + 200 * max(0, V_peak - 4.2)    # penalty per volt over the limit
          + big penalty if the target is never reached
So the optimizer is rewarded for charging FAST while STAYING SAFE -- the same
trade-off we tuned by hand, now made mechanical.

Usage:  python3 scripts/tune_weights_optuna.py [n_trials]
"""
import os, sys, json
import numpy as np
import optuna

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from battery_model import BatteryParams
from nmpc import NMPCController
from simulate import simulate, make_mpc_policy, time_to_soc, constraint_report

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Same thermally-stressed cell as demo Scenario B (temperature is the binding limit).
STRESSED = BatteryParams(R0=0.006, R1=0.010, C1=2000.0, R2=0.015, C2=12000.0,
                         T_amb=32.0, R_th=8.0)
DT, ZREF, X0 = 5.0, 0.80, (0.20, 0.0, 0.0, 32.0)


def score(w_soc, w_soc_term, w_dI, Np=15, Nc=4, t_end=1200, seed=1):
    """Run the closed loop with the given fast-charge weights; return the scalar
    objective (lower is better)."""
    weights = dict(w_soc=w_soc, w_soc_term=w_soc_term,
                   w_pol=0.0, w_temp=0.0, w_power=0.0, w_dI=w_dI)
    mpc = NMPCController(STRESSED, DT, Np=Np, Nc=Nc, weights=weights, z_ref=ZREF,
                         I_min=0.0, dI_max=3.0, V_max=4.18, T_max=44.5)
    log = simulate(make_mpc_policy(mpc), STRESSED, STRESSED, dt=DT, t_end=t_end,
                   x0_true=X0, seed=seed)
    rep = constraint_report(log)
    tt = time_to_soc(log, ZREF, DT)
    if tt is None:                              # never reached target
        return 1000.0 + (ZREF - float(log["soc_true"].max())) * 1000.0
    penalty = 200.0 * max(0.0, rep["T_peak"] - 45.0) + \
              200.0 * max(0.0, rep["V_peak"] - 4.2)
    return tt / 60.0 + penalty


def objective(trial):
    w_soc = trial.suggest_float("w_soc", 1e2, 1e5, log=True)
    w_soc_term = trial.suggest_float("w_soc_term", 1e3, 1e6, log=True)
    w_dI = trial.suggest_float("w_dI", 0.1, 100.0, log=True)
    return score(w_soc, w_soc_term, w_dI)


if __name__ == "__main__":
    n_trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20

    # Reference point: our hand-tuned fast-charge weights.
    hand = score(1.0e4, 1.0e5, 5.0)
    print(f"hand-tuned weights (w_soc=1e4, w_soc_term=1e5, w_dI=5): score = {hand:.3f}")

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=0))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    b = study.best_params
    print(f"\nOptuna best over {n_trials} trials: score = {study.best_value:.3f}")
    print(f"  w_soc      = {b['w_soc']:.1f}")
    print(f"  w_soc_term = {b['w_soc_term']:.1f}")
    print(f"  w_dI       = {b['w_dI']:.3f}")
    improve = (hand - study.best_value) / hand * 100
    print(f"\nimprovement over hand-tuned: {improve:+.1f}% on the objective")

    out = os.path.join(os.path.dirname(__file__), "..", "figures", "tuned_weights.json")
    with open(out, "w") as f:
        json.dump({"best_params": b, "best_score": study.best_value,
                   "hand_score": hand, "n_trials": n_trials}, f, indent=2)
    print(f"saved -> {os.path.relpath(out)}")
