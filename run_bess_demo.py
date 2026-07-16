"""
run_bess_demo.py
================
Part 3 demo (honest version): a 20 MWh / 10 MW PV+BESS dispatched over a day.

The point is NOT "MPC beats a dumb rule". Against a strong baseline and with
realistic forecast error, the optimizer itself is not the magic -- a good
heuristic and a locked day-ahead schedule both land ~85% of the perfect-foresight
optimum when the forecast mis-times the peak. MPC's real value is RECEDING-HORIZON
RE-PLANNING: it re-solves as the forecast sharpens and recovers most of that loss.

    python3 run_bess_demo.py     # writes figures/scenario_F_bess.png
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from bess_dispatch import (BESSParams, make_day, make_forecast,
                           oracle, heuristic, day_ahead, receding, cycles)

FIG = os.path.join(os.path.dirname(__file__), "figures")
DT = 0.25


def main():
    p = BESSParams()
    h, pv, price = make_day(DT)
    pv_fc, price_fc = make_forecast(pv, price)

    rev_o, _, _, soc_o = oracle(p, pv, price)
    rev_h, _, _, _ = heuristic(p, pv, price, price_fc)
    rev_d, Pch_d, Pdis_d, soc_d = day_ahead(p, pv, price, pv_fc, price_fc)
    rev_r, Pch_r, Pdis_r, soc_r = receding(p, pv, price, pv_fc, price_fc)

    # PV sales are identical for every strategy (no export limit -> the battery
    # problem separates from PV). Quote capture as BATTERY-only % of oracle so
    # the constant PV term doesn't flatter everyone.
    pv_rev = float(np.sum(price * pv) * DT)
    bat = lambda r: 100 * (r - pv_rev) / (rev_o - pv_rev)
    for name, rev in [("oracle", rev_o), ("heuristic", rev_h),
                      ("day-ahead", rev_d), ("receding MPC", rev_r)]:
        print(f"  {name:13s}: ${rev:,.0f}/day  (battery-only {bat(rev):.1f}% of oracle; "
              f"{100*rev/rev_o:.1f}% incl. the fixed ${pv_rev:,.0f} PV term)")
    # degradation-aware note (orthogonal point, still valid):
    rev_r2, Pch2, Pdis2, _ = receding(p, pv, price, pv_fc, price_fc, lam_deg=18.0)
    print(f"  deg-aware MPC: ${rev_r2:,.0f}/day, "
          f"{cycles(Pch2,Pdis2,DT):.2f} vs {cycles(Pch_r,Pdis_r,DT):.2f} cycles")

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("20 MWh PV + BESS — MPC's real value is re-planning under forecast error", fontsize=14)

    # (0,0) realized vs forecast price (+ PV)
    a = ax[0, 0]; a2 = a.twinx()
    a2.fill_between(h, pv, color="#f59e0b", alpha=0.22)
    a2.set_ylabel("PV [MW]", color="#b45309"); a2.set_ylim(0, 16)
    a.plot(h, price, color="#111827", lw=2, label="price (realized)")
    a.plot(h, price_fc, color="#6b7280", lw=1.6, ls="--", label="price (day-ahead forecast)")
    a.set_title("Realized vs forecast — peak is under- and early-forecast"); a.set_ylabel("price [$/MWh]")
    a.set_xlabel("hour"); a.legend(loc="upper left", fontsize=9)

    # (0,1) realized BATTERY revenue as % of oracle (PV constant removed)
    a = ax[0, 1]
    names = ["Good\nheuristic", "Day-ahead\n(open-loop)", "Receding\nMPC"]
    pct = [bat(rev_h), bat(rev_d), bat(rev_r)]
    dollars = [rev_h, rev_d, rev_r]
    bars = a.bar(range(3), pct, color=["#f59e0b", "#dc2626", "#2563eb"], width=0.6)
    a.axhline(100, ls="--", color="#111827", lw=1); a.text(2.5, 100.4, "oracle", fontsize=8, ha="right")
    a.set_ylim(0, 108); a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=9)
    a.set_ylabel("battery revenue [% of oracle, PV removed]")
    a.set_title("MPC recovers the forecast-error loss")
    for xi, pc, d in zip(range(3), pct, dollars):
        a.text(xi, pc + 1.2, f"{pc:.0f}%\n${d:,.0f} total", ha="center", fontsize=9)

    # (1,0) discharge timing: day-ahead fires early (forecast peak), MPC waits for the real peak
    a = ax[1, 0]; a2 = a.twinx()
    a2.plot(h, price, color="#9ca3af", lw=1.2, label="price")
    a2.set_ylabel("price [$/MWh]", color="#6b7280")
    a.plot(h, Pdis_d, color="#dc2626", lw=1.8, label="discharge: day-ahead")
    a.plot(h, Pdis_r, color="#2563eb", lw=1.8, label="discharge: receding MPC")
    a.set_title("Discharge timing (day-ahead fires on the wrong peak)")
    a.set_ylabel("P discharge [MW]"); a.set_xlabel("hour"); a.legend(loc="upper left", fontsize=9)

    # (1,1) SOC
    a = ax[1, 1]
    a.plot(h, 100*soc_d, color="#dc2626", label="day-ahead (open-loop)")
    a.plot(h, 100*soc_r, color="#2563eb", label="receding MPC")
    a.axhline(100*p.soc_min, ls="--", lw=1, color="#9ca3af"); a.axhline(100*p.soc_max, ls="--", lw=1, color="#9ca3af")
    a.set_title("State of charge"); a.set_ylabel("SOC [%]"); a.set_xlabel("hour"); a.legend(fontsize=9)

    for aa in [ax[0, 0], ax[1, 0], ax[1, 1]]:
        aa.grid(alpha=0.25); aa.set_xlim(0, 24); aa.set_xticks(range(0, 25, 4))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(FIG, "scenario_F_bess.png")
    fig.savefig(path, dpi=130); plt.close(fig)
    print(f"saved -> {os.path.basename(path)}")


if __name__ == "__main__":
    main()
