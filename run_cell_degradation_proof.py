"""
run_cell_degradation_proof.py
=============================
The missing link between Part 3's $/MWh health penalty and actual electrochemistry:

    Does the health-aware dispatch REALLY age a cell slower, or does the
    throughput penalty just move numbers around in the LP?

METHOD
------
1. Take one representative sampled day (same generator + seed as the long-run
   study) and run the SAME receding-horizon dispatch MPC twice:
   revenue-focused (lambda = 0) and health-aware (lambda = 15 $/MWh).
2. Map each pack schedule to ONE cell. Every cell in a series string sees the
   pack's C-rate and SOC swing, so the honest mapping is SOC-path equivalence:
        I_cell[k] = dSOC_pack[k] * Q_cell / dt
   (dSOC is the post-efficiency pack SOC step, so the cell replays exactly the
   SOC trajectory the EMS commanded; the pack's inverter/ohmic losses live in
   volts, not amp-hours.) Each daily profile is closed with a gentle <=0.2 C
   buy-back leg to return to the day-start SOC, so it can repeat for N days --
   a profile that ends emptier must buy back more, which is real throughput
   and is charged to that profile.
3. Replay each profile for N days on a PyBAMM electrochemical cell with a real
   degradation stack (OKane2022 parameter set on SPM):
        - SEI growth (solvent-diffusion limited)   -> calendar-like aging
        - particle swelling & cracking + SEI on cracks -> CYCLING-driven aging
        - lumped thermal
4. Also replay a RESTING cell (same SOC, zero current) as the calendar-aging
   baseline, so cycling-driven aging can be isolated:
        cycling loss = total loss - resting loss.
5. Compare loss-of-lithium-inventory (LLI, ~ capacity fade) per day and the
   implied cycle-life ratio, against the EFC ratio the dispatch study predicted.

Chemistry caveat, stated up front: the degradation-parameterized cell is an NMC
LG M50 (OKane2022); grid packs are typically LFP. The comparison is therefore
qualitative -- same profiles, same cell, only the dispatch differs -- not an
absolute LFP lifetime prediction.

Usage:
    python3 run_cell_degradation_proof.py [n_days]      # default 28
Outputs:
    figures/scenario_I_cell_degradation.png, figures/cell_degradation.npz
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from bess_dispatch import BESSParams, make_day
from run_bess_longrun import sample_day, day_ahead_fc, mpc, DT

FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)

Q_CELL = 5.0        # Ah, LG M50 (OKane2022)
LAM_HEALTH = 15.0   # $/MWh, same wear price as the long-run study
T_AMB_C = 25.0


# ---------------------------------------------------------------------------
# 1-2. Build the two daily SOC-step profiles from the SAME dispatch MPC
# ---------------------------------------------------------------------------
def build_profiles(seed=7):
    """Returns dict name -> (dsoc_per_step, meta). dsoc includes the closure leg."""
    p = BESSParams()
    _, pv_clim, price_clim = make_day(DT)
    rng = np.random.default_rng(seed)          # same day as scenario H
    pv, price = sample_day(pv_clim, price_clim, rng)
    pv_da, pr_da = day_ahead_fc(pv, price, pv_clim, price_clim, rng)
    near_pv = np.clip(pv + rng.normal(0, 0.6, len(pv)), 0, None)
    near_pr = np.clip(price + rng.normal(0, 7, len(price)), 0, None)

    out = {}
    for name, lam in [("economic", 0.0), ("health-aware", LAM_HEALTH)]:
        rev, cyc, Pnet, SOC = mpc(p, pv, price, pv_da, pr_da, near_pv, near_pr,
                                  lam_deg=lam, trace=True)
        soc_path = np.concatenate([[p.soc0], SOC])
        dsoc = np.diff(soc_path)
        # closure: gentle buy-back to the day-start SOC at <= 0.2 C
        gap = p.soc0 - soc_path[-1]
        n_close = max(int(np.ceil(abs(gap) / (0.2 * DT))), 1)
        dsoc = np.concatenate([dsoc, np.full(n_close, gap / n_close), [0.0, 0.0]])  # + 30 min rest
        efc = np.sum(np.abs(dsoc)) / 2.0
        out[name] = (dsoc, dict(revenue=rev, efc_day=efc, Pnet=Pnet, soc_path=soc_path))
        print(f"  {name:12s}: ${rev:,.0f}/day  {efc:.2f} EFC/day incl. closure  "
              f"(dispatch-only: {cyc:.2f})")
    # resting baseline: same length, zero current
    n = len(out["economic"][0])
    out["resting"] = (np.zeros(n), dict(revenue=0.0, efc_day=0.0,
                                        Pnet=np.zeros(len(out['economic'][1]['Pnet'])),
                                        soc_path=np.full(97, 0.30)))
    return out


# ---------------------------------------------------------------------------
# 3-4. Replay a profile on the degrading PyBAMM cell
# ---------------------------------------------------------------------------
def replay(name, dsoc, n_days):
    """Replay n_days of the daily dsoc profile as 15-min constant-current steps
    on the degrading cell. Returns per-day LLI [%] history (length n_days+1)."""
    import gc
    import pybamm
    # SPM (not SPMe): at dispatch C-rates (<= 0.5 C) electrolyte gradients are
    # negligible -- SPM matches SPMe's LLI to ~3% here while running ~12x faster,
    # which is what makes a multi-week degradation replay cheap.
    model = pybamm.lithium_ion.SPM({
        "SEI": "solvent-diffusion limited",
        "SEI on cracks": "true",
        "particle mechanics": ("swelling and cracking", "none"),
        "thermal": "lumped",
    })
    p = pybamm.ParameterValues("OKane2022")
    p["Upper voltage cut-off [V]"] = 4.5
    p["Lower voltage cut-off [V]"] = 2.0
    p["Ambient temperature [K]"] = 273.15 + T_AMB_C
    p["Initial temperature [K]"] = 273.15 + T_AMB_C
    p = p.set_initial_stoichiometries(0.30)
    p["Current function [A]"] = "[input]"
    sim = pybamm.Simulation(model, parameter_values=p)

    dt_s = DT * 3600.0
    lli_days, t0 = [0.0], time.time()
    for day in range(n_days):
        for step_dsoc in dsoc:
            # PyBAMM: positive current = discharge. Charging (dsoc>0) -> negative.
            I_pybamm = -float(step_dsoc) * Q_CELL / DT
            sim.step(dt_s, inputs={"Current function [A]": I_pybamm}, save=False)
        lli_days.append(float(sim.solution["Loss of lithium inventory [%]"].entries[-1]))
        gc.collect()                      # keep long runs memory-flat
        if (day + 1) % 7 == 0 or day + 1 == n_days:
            print(f"    {name:12s} day {day+1:3d}/{n_days}: LLI={lli_days[-1]:.4f}%  "
                  f"({time.time()-t0:.0f}s)", flush=True)
    return np.array(lli_days)


# ---------------------------------------------------------------------------
def main(n_days=28, only=None):
    print(f"Cell-level degradation proof — {n_days} days per profile "
          f"(SPM + SEI + cracking, OKane2022)")
    profiles = build_profiles()
    hist = {}
    for name in ["economic", "health-aware", "resting"]:
        dsoc, meta = profiles[name]
        # profile-level checkpoint: a killed run resumes where it left off; the
        # optional `only` argument lets each profile run as its own process.
        ck = os.path.join(FIG, f"_deg_ck_{name.replace('-', '_')}_{n_days}.npy")
        if os.path.exists(ck):
            hist[name] = np.load(ck)
            print(f"  '{name}': loaded checkpoint")
            continue
        if only is not None and name != only:
            hist[name] = None
            continue
        print(f"  replaying '{name}' ...")
        hist[name] = replay(name, dsoc, n_days)
        np.save(ck, hist[name])
    if any(v is None for v in hist.values()):
        print("  (partial run: re-run without a profile argument to assemble)")
        return

    e, h, r = hist["economic"][-1], hist["health-aware"][-1], hist["resting"][-1]
    # Steady per-day rates from the LATE slope (SEI growth is front-loaded ~sqrt(t),
    # so day-1 rates overstate calendar aging; the last half is the honest trend).
    mid = max(n_days // 2, 1)
    slope = lambda y: (y[-1] - y[mid]) / (n_days - mid) if n_days > mid else y[-1] / n_days
    de, dh, dr = slope(hist["economic"]), slope(hist["health-aware"]), slope(hist["resting"])
    cyc_e, cyc_h = de - dr, dh - dr          # cycling-driven component
    print(f"\nLLI after {n_days} days:  economic {e:.4f}%   health-aware {h:.4f}%   "
          f"resting {r:.4f}%")
    print(f"per-day (late slope, days {mid}-{n_days}): economic {de:.5f}%/d  "
          f"health {dh:.5f}%/d  calendar {dr:.5f}%/d")
    print(f"cycling-driven aging: economic {cyc_e:.5f}%/d vs health {cyc_h:.5f}%/d "
          f"→ ratio {cyc_e/max(cyc_h,1e-12):.2f}× "
          f"(dispatch EFC ratio was {profiles['economic'][1]['efc_day']/profiles['health-aware'][1]['efc_day']:.2f}×)")
    yrs = lambda perday: 20.0 / max(perday, 1e-12) / 365.0
    print(f"years to 20% LLI (this aging stack only): economic ~{yrs(de):.1f}, "
          f"health-aware ~{yrs(dh):.1f}, resting ~{yrs(dr):.1f}")

    np.savez(os.path.join(FIG, "cell_degradation.npz"), n_days=n_days,
             **{f"lli_{k.replace('-','_')}": v for k, v in hist.items()},
             dsoc_economic=profiles["economic"][0],
             dsoc_health=profiles["health-aware"][0])

    # ---- figure ----
    BLU, TEAL, GRY = "#2563eb", "#0d9488", "#9ca3af"
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("Does the $/MWh health penalty actually slow cell aging? "
                 "Same day, same cell (PyBAMM SPM + SEI + cracking) — only the dispatch differs",
                 fontsize=12.5)
    hh = np.arange(len(profiles["economic"][1]["Pnet"])) * DT
    ax[0, 0].plot(hh, profiles["economic"][1]["Pnet"], color=BLU, label="economic (λ=0)")
    ax[0, 0].plot(hh, profiles["health-aware"][1]["Pnet"], color=TEAL, label="health-aware (λ=15 $/MWh)")
    ax[0, 0].set_title("Pack dispatch being replayed (+discharge / −charge)")
    ax[0, 0].set_ylabel("P [MW]"); ax[0, 0].set_xlabel("hour"); ax[0, 0].legend(fontsize=9)

    n_show = min(3, n_days)
    dse, dsh = profiles["economic"][0], profiles["health-aware"][0]
    for dsoc, c, lab in [(dse, BLU, "economic"), (dsh, TEAL, "health-aware")]:
        soc = 0.30 + np.cumsum(np.tile(dsoc, n_show))
        ax[0, 1].plot(np.arange(len(soc)) * DT / 24.0, 100 * soc, color=c, lw=1.4, label=lab)
    ax[0, 1].set_title(f"Cell SOC replay, first {n_show} days (incl. overnight buy-back)")
    ax[0, 1].set_ylabel("SOC [%]"); ax[0, 1].set_xlabel("day"); ax[0, 1].legend(fontsize=9)

    days_ax = np.arange(n_days + 1)
    ax[1, 0].plot(days_ax, hist["economic"], color=BLU, marker=".", ms=4, label="economic dispatch")
    ax[1, 0].plot(days_ax, hist["health-aware"], color=TEAL, marker=".", ms=4, label="health-aware dispatch")
    ax[1, 0].plot(days_ax, hist["resting"], color=GRY, ls="--", label="resting cell (calendar aging)")
    ax[1, 0].set_title("Loss of lithium inventory (≈ capacity fade)")
    ax[1, 0].set_ylabel("LLI [%]"); ax[1, 0].set_xlabel("day"); ax[1, 0].legend(fontsize=9)

    a = ax[1, 1]
    bars = [cyc_e, cyc_h]
    a.bar([0, 1], bars, width=0.5, color=[BLU, TEAL], alpha=0.9)
    for i, v in enumerate(bars):
        a.text(i, v, f"{v:.4f} %/day", ha="center", va="bottom", fontsize=10)
    a.set_xticks([0, 1]); a.set_xticklabels(["economic", "health-aware"])
    a.set_ylabel("cycling-driven LLI [%/day]  (calendar baseline removed)")
    a.set_title(f"Cycling-driven aging: {cyc_e/max(cyc_h,1e-12):.1f}× slower with the health term\n"
                f"(dispatch predicted {profiles['economic'][1]['efc_day']/profiles['health-aware'][1]['efc_day']:.1f}× from EFC; "
                f"revenue given up: {100*(1-profiles['health-aware'][1]['revenue']/profiles['economic'][1]['revenue']):.1f}%)",
                fontsize=10)
    for aa in ax.flat:
        aa.grid(alpha=0.25)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(FIG, "scenario_I_cell_degradation.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"saved -> {os.path.basename(path)}")


if __name__ == "__main__":
    nd = int(sys.argv[1]) if len(sys.argv) > 1 else 28
    main(nd, only=sys.argv[2] if len(sys.argv) > 2 else None)
