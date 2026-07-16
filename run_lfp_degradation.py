"""
run_lfp_degradation.py
======================
LFP companion to run_cell_degradation_proof.py. The main proof runs on an NMC
cell (LG M50 / OKane2022) because that is PyBAMM's only fully parameterized
degradation stack; grid packs are typically LFP. This script closes that gap
from two independent directions, using the SAME two dispatch profiles
(economic lambda=0 vs health-aware lambda=15 $/MWh):

A. EMPIRICAL LFP OVERLAY (published-model structure, graphite-LFP)
   Cycle aging follows the widely used throughput power law of
   Wang et al. 2011 ("Cycle-life model for graphite-LiFePO4 cells",
   J. Power Sources 196):  Q_loss[%] = B * exp((-Ea + b*C)/(R*T)) * Ah^0.55.
   Because both profiles run at the same temperature and C <= 0.5, the
   profile comparison reduces cleanly to their Ah-throughput ratio:
     - capacity fade at any FIXED time scales as (throughput ratio)^0.55,
     - TIME to reach a fixed fade (cycle life) scales as the ratio itself.
   A depth-of-discharge-weighted variant (damage ~ sum DOD_i^xi from a
   rainflow-style count; xi=1 reproduces pure throughput, xi=2 weights deep
   cycles, the structure used by DOD-dependent models such as Naumann et al.)
   brackets the sensitivity to cycle depth.

B. PYBAMM LFP HYBRID (illustrative, physics-based)
   PyBAMM's LFP set (Prada2013, A123 26650) ships no degradation parameters,
   so a hybrid cell is assembled: Prada2013 LFP cathode + electrolyte, with
   the ENTIRE OKane2022 graphite anode (including its SEI, swelling/cracking
   and SEI-on-cracks parameters) grafted on. This is defensible because every
   degradation mechanism modelled lives on the graphite anode -- which LFP
   cells share -- while the LFP cathode contributes the correct flat 3.2-3.4 V
   voltage window and (famously) little degradation of its own. Absolute
   rates remain illustrative (anode parameters were fitted inside an NMC
   cell); the economic-vs-health RATIO is the meaningful output.

Usage:
    python3 run_lfp_degradation.py [n_days]     # default 28
Outputs:
    figures/scenario_J_lfp_degradation.png, figures/lfp_degradation.npz
"""
import os, re, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from run_cell_degradation_proof import build_profiles, DT

FIG = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG, exist_ok=True)
T_AMB_C = 25.0
EOL_LOSS = 20.0            # % capacity loss defining end of life

# Wang et al. 2011 constants (graphite/LFP), low-rate branch:
WANG_B, WANG_EA, WANG_BC, R_GAS = 31630.0, 31700.0, 370.3, 8.314
WANG_EXP = 0.55


# ---------------------------------------------------------------------------
# A. Empirical overlay
# ---------------------------------------------------------------------------
def _half_cycle_dods(dsoc):
    """Rainflow-style half-cycle depths from the daily SOC path: split the
    path at turning points; each monotonic run is a half-cycle of depth |sum|."""
    soc = 0.30 + np.cumsum(dsoc)
    d = np.diff(np.concatenate([[0.30], soc]))
    d = d[np.abs(d) > 1e-9]
    if len(d) == 0:
        return np.array([])
    dods, run = [], d[0]
    for x in d[1:]:
        if np.sign(x) == np.sign(run):
            run += x
        else:
            dods.append(abs(run)); run = x
    dods.append(abs(run))
    return np.array(dods)


def empirical_overlay(profiles, Q_cell=2.3):
    """Wang-2011 cycle fade for each profile + DOD-weighted sensitivity."""
    out = {}
    k_arr = WANG_B * np.exp((-WANG_EA + WANG_BC * 0.5) / (R_GAS * (273.15 + T_AMB_C)))
    for name in ["economic", "health-aware"]:
        dsoc, meta = profiles[name]
        efc_day = float(np.sum(np.abs(dsoc)) / 2.0)
        ah_day = efc_day * 2.0 * Q_cell                     # cell Ah throughput / day
        years = np.linspace(0.01, 25, 400)
        fade = k_arr * (ah_day * 365.0 * years) ** WANG_EXP  # [%]
        life_yr = (EOL_LOSS / k_arr) ** (1.0 / WANG_EXP) / (ah_day * 365.0)
        dods = _half_cycle_dods(dsoc)
        out[name] = dict(efc_day=efc_day, ah_day=ah_day, years=years, fade=fade,
                         life_yr=life_yr,
                         dmg_x1=float(np.sum(dods)),        # ~ throughput
                         dmg_x2=float(np.sum(dods ** 2)))   # deep-cycle weighted
    e, h = out["economic"], out["health-aware"]
    out["ratios"] = dict(
        life=e["ah_day"] / h["ah_day"],                     # time-to-EOL ratio
        fade_fixed_t=(e["ah_day"] / h["ah_day"]) ** WANG_EXP,
        dod_x1=e["dmg_x1"] / h["dmg_x1"],
        dod_x2=e["dmg_x2"] / h["dmg_x2"],
    )
    return out


# ---------------------------------------------------------------------------
# B. PyBAMM LFP hybrid: Prada2013 LFP cathode + full OKane2022 graphite anode
# ---------------------------------------------------------------------------
def _lfp_hybrid_params():
    import pybamm
    prada = pybamm.ParameterValues("Prada2013")
    okane = pybamm.ParameterValues("OKane2022")
    # graft the whole OKane negative electrode + SEI family onto the LFP cell
    for k in okane.keys():
        if k.startswith("Negative ") or "SEI" in k or \
           k in ("Ratio of lithium moles to SEI moles", "Bulk solvent concentration [mol.m-3]"):
            prada.update({k: okane[k]}, check_already_exists=False)
    return prada, okane


def replay_lfp(name, dsoc, n_days):
    import pybamm
    model = pybamm.lithium_ion.SPM({
        "SEI": "solvent-diffusion limited",
        "SEI on cracks": "true",
        "particle mechanics": ("swelling and cracking", "none"),
        "thermal": "lumped",
    })
    p, okane = _lfp_hybrid_params()
    # port any remaining missing parameters (thermal densities etc.)
    for _ in range(120):
        try:
            pybamm.Simulation(model, parameter_values=p).build()
            break
        except KeyError as e:
            key = re.search(r"^['\"](.+)['\"] not found", e.args[0]).group(1)
            p.update({key: okane[key]}, check_already_exists=False)
    p["Upper voltage cut-off [V]"] = 4.2
    p["Lower voltage cut-off [V]"] = 1.5
    p["Ambient temperature [K]"] = 273.15 + T_AMB_C
    p["Initial temperature [K]"] = 273.15 + T_AMB_C
    p = p.set_initial_stoichiometries(0.30)
    p["Current function [A]"] = "[input]"
    Q_cell = float(p["Nominal cell capacity [A.h]"])
    sim = pybamm.Simulation(model, parameter_values=p)

    import gc
    dt_s = DT * 3600.0
    lli, t0 = [0.0], time.time()
    for day in range(n_days):
        for step_dsoc in dsoc:
            I = -float(step_dsoc) * Q_cell / DT       # pybamm: + = discharge
            sim.step(dt_s, inputs={"Current function [A]": I}, save=False)
        lli.append(float(sim.solution["Loss of lithium inventory [%]"].entries[-1]))
        gc.collect()
    print(f"    {name:12s}: {n_days} d in {time.time()-t0:.0f}s  LLI={lli[-1]:.4f}%", flush=True)
    return np.array(lli), Q_cell


# ---------------------------------------------------------------------------
def main(n_days=28):
    print(f"LFP degradation companion — empirical overlay + Prada/O'Kane hybrid ({n_days} days)")
    profiles = build_profiles()

    # B first (gives Q_cell for A's throughput scaling)
    hist, Q_cell = {}, 2.3
    for name in ["economic", "health-aware", "resting"]:
        dsoc = profiles[name][0]
        hist[name], Q_cell = replay_lfp(name, dsoc, n_days)
    mid = max(n_days // 2, 1)
    slope = lambda y: (y[-1] - y[mid]) / (n_days - mid)
    de, dh, dr = slope(hist["economic"]), slope(hist["health-aware"]), slope(hist["resting"])
    cyc_e, cyc_h = de - dr, dh - dr
    hyb_ratio = cyc_e / max(cyc_h, 1e-15)

    ov = empirical_overlay(profiles, Q_cell=Q_cell)
    r = ov["ratios"]
    efc_ratio = profiles["economic"][1]["efc_day"] / profiles["health-aware"][1]["efc_day"]

    print(f"\n  hybrid (LFP cathode + O'Kane graphite anode), cycling-driven LLI:")
    print(f"    economic {cyc_e:.6f} %/d  vs  health {cyc_h:.6f} %/d  → ratio {hyb_ratio:.2f}×")
    print(f"  empirical (Wang 2011 structure): cycle-life {ov['health-aware']['life_yr']:.1f} yr "
          f"(health) vs {ov['economic']['life_yr']:.1f} yr (econ) → life ratio {r['life']:.2f}×")
    print(f"    fade at fixed time ratio (Ah^0.55): {r['fade_fixed_t']:.2f}×;  "
          f"DOD-weighted damage ratio: ξ=1 {r['dod_x1']:.2f}× / ξ=2 {r['dod_x2']:.2f}×")
    print(f"  dispatch EFC ratio (the optimizer's own prediction): {efc_ratio:.2f}×")

    np.savez(os.path.join(FIG, "lfp_degradation.npz"),
             n_days=n_days, Q_cell=Q_cell,
             **{f"lli_{k.replace('-', '_')}": v for k, v in hist.items()},
             wang_life_econ=ov["economic"]["life_yr"], wang_life_health=ov["health-aware"]["life_yr"],
             ratios=[r["life"], r["fade_fixed_t"], r["dod_x1"], r["dod_x2"], hyb_ratio, efc_ratio])

    # ---- figure ----
    BLU, TEAL, GRY = "#2563eb", "#0d9488", "#9ca3af"
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("LFP relevance check — same two dispatch profiles, two independent LFP views "
                 "(hybrid physics + published empirical structure)", fontsize=12.5)

    days_ax = np.arange(n_days + 1)
    ax[0, 0].plot(days_ax, hist["economic"], color=BLU, marker=".", ms=4, label="economic dispatch")
    ax[0, 0].plot(days_ax, hist["health-aware"], color=TEAL, marker=".", ms=4, label="health-aware dispatch")
    ax[0, 0].plot(days_ax, hist["resting"], color=GRY, ls="--", label="resting (calendar)")
    ax[0, 0].set_title("PyBAMM LFP hybrid: Prada2013 LFP cathode + O'Kane graphite anode\n"
                       "(all modelled degradation lives on the shared graphite anode)", fontsize=10)
    ax[0, 0].set_xlabel("day"); ax[0, 0].set_ylabel("LLI [%]"); ax[0, 0].legend(fontsize=9)

    a = ax[0, 1]
    a.bar([0, 1], [cyc_e, cyc_h], width=0.5, color=[BLU, TEAL], alpha=0.9)
    for i, v in enumerate([cyc_e, cyc_h]):
        a.text(i, v, f"{v:.5f} %/d", ha="center", va="bottom", fontsize=9.5)
    a.set_xticks([0, 1]); a.set_xticklabels(["economic", "health-aware"])
    a.set_ylabel("cycling-driven LLI [%/day] (calendar removed)")
    a.set_title(f"Hybrid: {hyb_ratio:.1f}× slower cycling aging with the health term", fontsize=10)

    a = ax[1, 0]
    for name, c in [("economic", BLU), ("health-aware", TEAL)]:
        a.plot(ov[name]["years"], ov[name]["fade"], color=c,
               label=f"{name}  (life ≈ {ov[name]['life_yr']:.1f} yr)")
    a.axhline(EOL_LOSS, ls="--", lw=1, color="#dc2626")
    a.text(0.4, EOL_LOSS + 0.5, "80% EOL", fontsize=8.5, color="#dc2626")
    a.set_xlim(0, 25); a.set_ylim(0, 32)
    a.set_title("Empirical LFP cycle fade (Wang 2011 structure, Ah^0.55, 25 °C)\n"
                "cycle aging only — calendar aging adds equally to both", fontsize=10)
    a.set_xlabel("years"); a.set_ylabel("capacity loss [%]"); a.legend(fontsize=9)

    a = ax[1, 1]
    labels = ["dispatch\nEFC ratio\n(predicted)", "NMC cell\nphysics\n(main proof)",
              "LFP hybrid\nphysics", "LFP empirical\nlife ratio", "LFP empirical\nDOD-weighted"]
    vals = [efc_ratio, 3.26, hyb_ratio, r["life"], r["dod_x2"]]
    cols = ["#6b7280", "#7c3aed", "#0d9488", "#f59e0b", "#f59e0b"]
    a.bar(range(5), vals, color=cols, alpha=0.85, width=0.6)
    for i, v in enumerate(vals):
        a.text(i, v, f"{v:.1f}×", ha="center", va="bottom", fontsize=10)
    a.set_xticks(range(5)); a.set_xticklabels(labels, fontsize=8)
    a.set_ylabel("economic ÷ health-aware aging ratio")
    a.set_title("The health term's benefit is robust across methods & chemistry views", fontsize=10)
    for aa in ax.flat:
        aa.grid(alpha=0.25)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = os.path.join(FIG, "scenario_J_lfp_degradation.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"saved -> {os.path.basename(path)}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 28)
