"""Visualise the American put solution.

Produces two figures:
  1. Option value vs spot, against the intrinsic payoff and the European value,
     highlighting the early-exercise premium and the contact (exercise) region.
  2. The early-exercise free boundary S*(t) traced backward from expiry.

Run:  python scripts/plot_results.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fdm_options import bs_price, solve_pde  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def main(S0=100, K=100, r=0.05, sigma=0.2, T=1.0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available; nothing to plot.")
        return

    os.makedirs(FIG_DIR, exist_ok=True)
    sol = solve_pde(S0, K, r, sigma, T, "put", american=True,
                    N=500, M=500, record_boundary=True)

    S = sol.grid.S
    V = sol.values
    mask = (S > 0.4 * K) & (S < 1.8 * K)
    payoff = np.maximum(K - S, 0.0)
    euro = np.array([bs_price(s, K, r, sigma, T, "put") for s in S])

    # Figure 1: value curve
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(S[mask], payoff[mask], "k--", label="intrinsic payoff")
    ax.plot(S[mask], euro[mask], color="tab:orange", label="European (analytic)")
    ax.plot(S[mask], V[mask], color="tab:blue", lw=2, label="American (FDM)")
    ax.set_xlabel("spot price S")
    ax.set_ylabel("option value")
    ax.set_title(f"American put value  (K={K}, r={r}, sigma={sigma}, T={T})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out1 = os.path.join(FIG_DIR, "value_curve.png")
    fig.savefig(out1, dpi=130)
    print(f"Saved -> {os.path.relpath(out1)}")

    # Figure 2: free boundary S*(t), plotted in calendar time t = T - tau
    fig, ax = plt.subplots(figsize=(7, 5))
    t = T - sol.taus
    ax.plot(t, sol.boundary, color="tab:red", lw=2)
    ax.axhline(K, color="gray", ls=":", label="strike K")
    ax.set_xlabel("calendar time t")
    ax.set_ylabel("critical exercise price  S*(t)")
    ax.set_title("Early-exercise boundary of the American put")
    ax.fill_between(t, 0, sol.boundary, alpha=0.12, color="tab:red",
                    label="exercise region")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out2 = os.path.join(FIG_DIR, "exercise_boundary.png")
    fig.savefig(out2, dpi=130)
    print(f"Saved -> {os.path.relpath(out2)}")


if __name__ == "__main__":
    main()
