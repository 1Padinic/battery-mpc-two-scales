"""
bess_mpc_explainer.py
=====================
Graphical explanations of the grid-EMS dispatch MPC:
  1) bess_mpc_diagram.png   - what it receives, the process inside, what it outputs
  2) bess_mpc_timeline.png  - the receding-horizon loop (solve / apply first / slide)
  3) bess_health_levers.png - HOW it is health-aware at pack scale (no per-cell control)
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from bess_dispatch import BESSParams, make_day, _solve, _execute, cycles

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
DT = 0.25
CYCLE_LIFE = 6000.0        # full-cycle-equivalents to 80% capacity (typical LFP)


# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc, fs=9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#111827", lw=1.4, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            zorder=3, weight=weight)


def _arrow(ax, x1, y1, x2, y2, text="", color="#111827", fs=8):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=1.8, color=color), zorder=1)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, text, ha="center", fontsize=fs, color="#374151")


def diagram():
    fig, ax = plt.subplots(figsize=(13, 6.2)); ax.axis("off")
    ax.set_xlim(0, 13); ax.set_ylim(0, 6.2)
    ax.text(6.5, 5.95, "The grid EMS dispatch MPC — inputs, process, output",
            ha="center", fontsize=14, weight="medium")

    # inputs (left)
    _box(ax, 0.2, 4.0, 3.1, 1.1,
         "from the BMS tier\nSOC estimate (EKF), SOH,\ncell temps → pack DERATING\n(P and SOC limits)", "#dcfce7", 8.5)
    _box(ax, 0.2, 2.5, 3.1, 1.1,
         "forecasts\nPV generation · price ·\nload  (day-ahead +\nintraday updates)", "#dbeafe", 8.5)
    _box(ax, 0.2, 1.0, 3.1, 1.1,
         "fixed limits\nP_max (inverter), SOC\nwindow, grid contract,\nservice commitments", "#f3f4f6", 8.5)

    # MPC (middle)
    _box(ax, 4.2, 1.2, 4.4, 3.7,
         "EMS DISPATCH MPC\n(re-solve every Δt ≈ 1–15 min)\n\n"
         "1  read state x_k (SOC) + forecasts\n"
         "2  predict SOC over horizon H (≈24 h)\n"
         "3  minimize  J = −revenue + degradation\n"
         "4  subject to power / SOC / derate limits\n\n"
         "→ optimal power plan  P_k, P_{k+1}, … P_{k+H}", "#fee2e2", 9.5)

    # output (right)
    _box(ax, 9.5, 3.1, 3.2, 1.4,
         "APPLY FIRST MOVE ONLY\nP_k  →  PCS / inverter → grid\n(the rest of the plan\nis discarded)", "#ede9fe", 8.8, "bold")
    _box(ax, 9.5, 1.3, 3.2, 1.1,
         "battery pack\n(20 MWh, ~20k cells)\nall cells see this power", "#fef9c3", 8.5)

    _arrow(ax, 3.3, 4.55, 4.2, 3.9)
    _arrow(ax, 3.3, 3.05, 4.2, 3.1)
    _arrow(ax, 3.3, 1.55, 4.2, 2.4)
    _arrow(ax, 8.6, 3.4, 9.5, 3.8, "P_k")
    _arrow(ax, 11.1, 3.1, 11.1, 2.4, "apply")
    # feedback loop pack -> BMS -> inputs
    _arrow(ax, 9.5, 1.85, 1.75, 1.0 + 1.1, color="#6b7280")
    ax.text(5.5, 0.75, "measured V/I/T → BMS re-estimates SOC/SOH → new x_k, new derating (closed loop)",
            ha="center", fontsize=8.5, style="italic", color="#6b7280")
    fig.tight_layout()
    p = os.path.join(FIG, "bess_mpc_diagram.png"); fig.savefig(p, dpi=140); plt.close(fig)
    return p


def timeline():
    fig, ax = plt.subplots(figsize=(12, 4.3)); ax.axis("off")
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.3)
    ax.text(6, 4.05, "Receding horizon: solve the whole plan, apply only the first step, slide, re-solve",
            ha="center", fontsize=13, weight="medium")
    rows = [(3.1, 0, "at t = k"), (1.9, 1, "at t = k+1"), (0.7, 2, "at t = k+2")]
    step = 0.62
    for y, shift, lab in rows:
        ax.text(0.1, y + 0.18, lab, fontsize=9, color="#374151")
        for i in range(12):
            x = 1.7 + (i + shift) * step
            if x > 11.6:
                continue
            applied = (i == 0)
            fc = "#2563eb" if applied else "#dbeafe"
            ax.add_patch(plt.Rectangle((x, y), step * 0.9, 0.42, fc=fc, ec="#93c5fd", lw=0.8))
        # bracket the horizon
        x0 = 1.7 + shift * step
        ax.annotate("", xy=(x0 + 11 * step, y - 0.12), xytext=(x0, y - 0.12),
                    arrowprops=dict(arrowstyle="-", lw=1, color="#9ca3af"))
    ax.text(1.95, 3.75, "■ applied (first move)", color="#2563eb", fontsize=8.5)
    ax.text(4.6, 3.75, "■ planned but discarded, then re-optimised next step", color="#60a5fa", fontsize=8.5)
    ax.text(6, 0.2, "each step uses the SAME cost J — only the state x_k and the forecast are refreshed",
            ha="center", fontsize=9, color="#374151")
    fig.tight_layout()
    p = os.path.join(FIG, "bess_mpc_timeline.png"); fig.savefig(p, dpi=140); plt.close(fig)
    return p


def health():
    p = BESSParams()
    h, pv, price = make_day(DT)
    # perfect-foresight, to isolate the health trade from forecast error
    Pch_a, Pdis_a = _solve(p, pv, price, DT, p.soc0, lam_deg=0.0, lam_crate=0.0)
    Pch_h, Pdis_h = _solve(p, pv, price, DT, p.soc0, lam_deg=10.0, lam_crate=9.0)
    ra, PcA, PdA, socA = _execute(p, pv, price, Pch_a, Pdis_a, DT)
    rh, PcH, PdH, socH = _execute(p, pv, price, Pch_h, Pdis_h, DT)

    def stats(Pc, Pd, rev):
        cyc = cycles(Pc, Pd, DT)
        peak_c = float(np.max(np.maximum(Pc, Pd)) / p.E_cap)
        life = CYCLE_LIFE / max(cyc, 1e-6) / 365.0
        return cyc, peak_c, life, rev
    ca_, pa_, la_, _ = stats(PcA, PdA, ra)
    ch_, ph_, lh_, _ = stats(PcH, PdH, rh)
    print(f"arbitrage : ${ra:,.0f}/day  {ca_:.2f} cyc/day  peak {pa_:.2f}C  ~{la_:.0f} yr cycle-life")
    print(f"health-aware: ${rh:,.0f}/day  {ch_:.2f} cyc/day  peak {ph_:.2f}C  ~{lh_:.0f} yr cycle-life")

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("How the dispatch MPC is health-aware at pack scale (no per-cell control)", fontsize=14)
    RED, BLU = "#dc2626", "#2563eb"

    ax[0, 0].plot(h, PdA - PcA, color=RED, label="pure arbitrage")
    ax[0, 0].plot(h, PdH - PcH, color=BLU, label="health-aware")
    ax[0, 0].axhline(p.P_max, ls="--", lw=1, color="#9ca3af"); ax[0, 0].axhline(-p.P_max, ls="--", lw=1, color="#9ca3af")
    ax[0, 0].set_title("Pack power (+ discharge / − charge)"); ax[0, 0].set_ylabel("P [MW]")

    ax[0, 1].plot(h, (PcA + PdA) / p.E_cap, color=RED, label="pure arbitrage")
    ax[0, 1].plot(h, (PcH + PdH) / p.E_cap, color=BLU, label="health-aware")
    ax[0, 1].set_title("C-rate seen by EVERY cell  (|P| / capacity)"); ax[0, 1].set_ylabel("C-rate [1/h]")

    ax[1, 0].plot(h, 100 * socA, color=RED, label="pure arbitrage")
    ax[1, 0].plot(h, 100 * socH, color=BLU, label="health-aware")
    ax[1, 0].axhline(100 * p.soc_min, ls="--", lw=1, color="#9ca3af"); ax[1, 0].axhline(100 * p.soc_max, ls="--", lw=1, color="#9ca3af")
    ax[1, 0].set_title("State of charge (shallower swing = less stress)"); ax[1, 0].set_ylabel("SOC [%]")

    a = ax[1, 1]
    groups = ["cycles/day", "peak C-rate", "cycle-life [yr]"]
    arb = [ca_, pa_, la_]; hea = [ch_, ph_, lh_]
    xx = np.arange(3); wdt = 0.36
    a.bar(xx - wdt/2, arb, wdt, color=RED, label=f"arbitrage  (${ra:,.0f}/day)")
    a.bar(xx + wdt/2, hea, wdt, color=BLU, label=f"health-aware (${rh:,.0f}/day)")
    a.set_xticks(xx); a.set_xticklabels(groups, fontsize=9); a.set_title("Aging levers & implied life")
    for xi, (va, vh) in enumerate(zip(arb, hea)):
        a.text(xi - wdt/2, va, f"{va:.2f}", ha="center", va="bottom", fontsize=8)
        a.text(xi + wdt/2, vh, f"{vh:.2f}", ha="center", va="bottom", fontsize=8)

    for aa in [ax[0, 0], ax[0, 1], ax[1, 0]]:
        aa.grid(alpha=0.25); aa.set_xlim(0, 24); aa.set_xticks(range(0, 25, 4)); aa.set_xlabel("hour"); aa.legend(fontsize=9)
    a.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = os.path.join(FIG, "bess_health_levers.png"); fig.savefig(p2, dpi=130); plt.close(fig)
    return p2


if __name__ == "__main__":
    print("diagram :", os.path.basename(diagram()))
    print("timeline:", os.path.basename(timeline()))
    print("health  :", os.path.basename(health()))
