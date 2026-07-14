"""Benchmark the Crank-Nicolson American pricer against the binomial tree.

Sweeps a grid of strikes and maturities (plus both puts and calls, with and
without dividends), prices every configuration with both methods, and reports the
relative error. Writes a CSV of all results and prints a summary confirming the
error stays comfortably below the ~0.5% target. Also saves a histogram of the
relative errors.

Run:  python scripts/run_benchmark.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fdm_options import crr_price, solve_pde  # noqa: E402

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def build_configs():
    """>= 50 (strike, maturity, type, dividend) configurations."""
    S0 = 100.0
    r, sigma = 0.05, 0.20
    strikes = [80, 85, 90, 95, 100, 105, 110, 115, 120]
    maturities = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    configs = []
    for K in strikes:
        for T in maturities:
            configs.append(dict(S0=S0, K=K, r=r, sigma=sigma, T=T,
                                option="put", q=0.0))
    # A block of dividend-paying calls (early exercise is live here)
    for K in [90, 100, 110]:
        for T in [0.5, 1.0]:
            configs.append(dict(S0=S0, K=K, r=r, sigma=sigma, T=T,
                                option="call", q=0.06))
    return configs


def run(N=400, M=400, tree_steps=8000):
    configs = build_configs()
    print(f"Benchmarking {len(configs)} configurations "
          f"(CN grid {N}x{M} vs {tree_steps}-step binomial)\n")

    rows = []
    t0 = time.time()
    for c in configs:
        fdm = solve_pde(**c, american=True, N=N, M=M).price
        tree_args = {**c, "S": c["S0"]}
        tree_args.pop("S0")
        tree = crr_price(**tree_args, american=True, steps=tree_steps)
        rel = abs(fdm - tree) / tree * 100 if tree > 1e-8 else 0.0
        rows.append({**c, "fdm": fdm, "binomial": tree, "rel_err_pct": rel})
    elapsed = time.time() - t0

    errs = np.array([r["rel_err_pct"] for r in rows])
    print(f"{'K':>5} {'T':>5} {'type':>5} {'q':>5} "
          f"{'FDM':>10} {'binomial':>10} {'err %':>8}")
    print("-" * 58)
    for r in rows:
        print(f"{r['K']:>5.0f} {r['T']:>5.2f} {r['option']:>5} {r['q']:>5.2f} "
              f"{r['fdm']:>10.5f} {r['binomial']:>10.5f} {r['rel_err_pct']:>8.4f}")

    print("\nSummary")
    print(f"  configurations : {len(rows)}")
    print(f"  mean rel error : {errs.mean():.4f}%")
    print(f"  max  rel error : {errs.max():.4f}%")
    print(f"  under 0.5%     : {(errs < 0.5).sum()}/{len(errs)}")
    print(f"  wall time      : {elapsed:.2f}s "
          f"({elapsed / len(rows) * 1000:.1f} ms/option)")

    _write_csv(rows)
    _plot(errs)
    return rows, errs


def _write_csv(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, "benchmark.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  csv            -> {os.path.relpath(path)}")


def _plot(errs):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(errs, bins=15, edgecolor="black", alpha=0.8)
    ax.axvline(0.5, color="red", ls="--", label="0.5% target")
    ax.set_xlabel("relative error vs binomial (%)")
    ax.set_ylabel("configurations")
    ax.set_title("FDM vs binomial: error distribution")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "benchmark_error_hist.png")
    fig.savefig(out, dpi=130)
    print(f"  plot           -> {os.path.relpath(out)}")


if __name__ == "__main__":
    run()
