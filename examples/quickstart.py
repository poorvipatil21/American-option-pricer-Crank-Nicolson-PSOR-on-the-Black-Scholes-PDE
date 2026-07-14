"""Quickstart: price an American put and inspect its greeks & early exercise."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fdm_options import AmericanOption, crr_price

opt = AmericanOption(S0=100, K=100, r=0.05, sigma=0.20, T=1.0, option="put")

g = opt.greeks(N=400, M=400)
print("American put (S0=100, K=100, r=5%, sigma=20%, T=1y)")
print(f"  FDM price               : {g.price:.5f}")
print(f"  binomial (10k steps)    : {crr_price(100,100,0.05,0.20,1.0,'put',steps=10000):.5f}")
print(f"  European analytic       : {opt.european_analytic():.5f}")
print(f"  early-exercise premium  : {opt.early_exercise_premium():.5f}")
print(f"  delta / gamma           : {g.delta:.4f} / {g.gamma:.4f}")
print(f"  theta (per year)        : {g.theta:.4f}")
print(f"  vega (per 1 vol pt)     : {g.vega:.4f}")
print(f"  rho  (per 1% rate)      : {g.rho:.4f}")
