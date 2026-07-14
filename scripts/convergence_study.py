"""Grid-refinement convergence study.

Verifies that the Crank-Nicolson scheme is second-order accurate. For a European
put the error is measured against the exact Black-Scholes value; for an American
put it is measured against a high-resolution binomial reference. Refining the
grid with M proportional to N and fitting log(error) vs log(dx) should give a
slope of ~2, and successive errors should fall by ~4x as dx is halved.

Run:  python scripts/convergence_study.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fdm_options import bs_price, crr_price, solve_pde  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def _fit_order(dx, err):
    """Slope of log(err) vs log(dx) = observed order of accuracy."""
    coef = np.polyfit(np.log(dx), np.log(err), 1)
    return coef[0]


def run(S0=100, K=100, r=0.05, sigma=0.2, T=1.0, resolutions=(25, 50, 100, 200, 400)):
    print(f"Convergence study  (S0={S0}, K={K}, r={r}, sigma={sigma}, T={T})\n")

    # European reference: exact analytic value
    euro_ref = bs_price(S0, K, r, sigma, T, "put")
    # American reference: fine binomial tree
    amer_ref = crr_price(S0, K, r, sigma, T, "put", american=True, steps=20000)

    rows = []
    header = f"{'N=M':>6} {'dx':>10} {'Euro err':>12} {'ratio':>7} " \
             f"{'Amer err':>12} {'ratio':>7}"
    print(header)
    print("-" * len(header))

    prev_e = prev_a = None
    dxs, eu_errs, am_errs = [], [], []
    for n in resolutions:
        eu = solve_pde(S0, K, r, sigma, T, "put", american=False, N=n, M=n)
        am = solve_pde(S0, K, r, sigma, T, "put", american=True, N=n, M=n)
        dx = eu.grid.dx
        e_err = abs(eu.price - euro_ref)
        a_err = abs(am.price - amer_ref)

        er = prev_e / e_err if prev_e else float("nan")
        ar = prev_a / a_err if prev_a else float("nan")
        print(f"{n:>6} {dx:>10.5f} {e_err:>12.2e} {er:>7.2f} "
              f"{a_err:>12.2e} {ar:>7.2f}")
        prev_e, prev_a = e_err, a_err

        rows.append((n, dx, e_err, a_err))
        dxs.append(dx)
        eu_errs.append(e_err)
        am_errs.append(a_err)

    dxs = np.array(dxs)
    eu_errs = np.array(eu_errs)
    am_errs = np.array(am_errs)

    p_eu = _fit_order(dxs, eu_errs)
    p_am = _fit_order(dxs, am_errs)
    print(f"\nFitted order of accuracy:  European = {p_eu:.2f},  "
          f"American = {p_am:.2f}   (expect ~2.0)")

    _plot(dxs, eu_errs, am_errs, p_eu, p_am)
    return rows, p_eu, p_am


def _plot(dxs, eu_errs, am_errs, p_eu, p_am):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("(matplotlib not available; skipping plot)")
        return

    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(dxs, eu_errs, "o-", label=f"European (order {p_eu:.2f})")
    ax.loglog(dxs, am_errs, "s-", label=f"American (order {p_am:.2f})")
    ref = eu_errs[0] * (dxs / dxs[0]) ** 2
    ax.loglog(dxs, ref, "k--", alpha=0.6, label=r"slope-2 reference $O(\Delta x^2)$")
    ax.set_xlabel(r"$\Delta x$")
    ax.set_ylabel("absolute pricing error")
    ax.set_title("Crank-Nicolson spatial convergence")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "convergence.png")
    fig.savefig(out, dpi=130)
    print(f"Saved plot -> {os.path.relpath(out)}")


if __name__ == "__main__":
    run()
