"""Test suite for the FDM option pricer.

Run with:  pytest -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fdm_options import (  # noqa: E402
    AmericanOption,
    bs_price,
    crr_price,
    solve_pde,
)

BASE = dict(S0=100.0, K=100.0, r=0.05, sigma=0.2, T=1.0)


# --------------------------------------------------------------------------
# European FDM must match the closed-form Black-Scholes value.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("option", ["put", "call"])
@pytest.mark.parametrize("K", [80, 100, 120])
def test_european_matches_analytic(option, K):
    p = dict(BASE, K=K)
    fdm = solve_pde(**p, option=option, american=False, N=400, M=400).price
    exact = bs_price(p["S0"], K, p["r"], p["sigma"], p["T"], option)
    assert abs(fdm - exact) / exact < 2e-3  # < 0.2%


# --------------------------------------------------------------------------
# American FDM must match a high-resolution binomial tree within 0.5%.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("K", [90, 100, 110])
@pytest.mark.parametrize("T", [0.5, 1.0, 2.0])
def test_american_put_matches_binomial(K, T):
    p = dict(BASE, K=K, T=T)
    fdm = solve_pde(**p, option="put", american=True, N=400, M=400).price
    tree = crr_price(p["S0"], K, p["r"], p["sigma"], T, "put",
                     american=True, steps=8000)
    assert abs(fdm - tree) / tree < 5e-3


def test_american_call_with_dividend_matches_binomial():
    fdm = solve_pde(**BASE, option="call", american=True, q=0.06,
                    N=400, M=400).price
    tree = crr_price(BASE["S0"], BASE["K"], BASE["r"], BASE["sigma"], BASE["T"],
                     "call", american=True, steps=8000, q=0.06)
    assert abs(fdm - tree) / tree < 5e-3


# --------------------------------------------------------------------------
# Second-order spatial convergence: halving dx should cut error ~4x.
# --------------------------------------------------------------------------
def test_second_order_convergence():
    ref = bs_price(BASE["S0"], BASE["K"], BASE["r"], BASE["sigma"], BASE["T"], "put")
    errs = []
    for n in (50, 100, 200, 400):
        v = solve_pde(**BASE, option="put", american=False, N=n, M=n).price
        errs.append(abs(v - ref))
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    order = np.log2(np.mean(ratios))
    assert 1.8 < order < 2.2


# --------------------------------------------------------------------------
# Financial sanity checks.
# --------------------------------------------------------------------------
def test_american_put_at_least_european():
    amer = solve_pde(**BASE, option="put", american=True).price
    euro = bs_price(BASE["S0"], BASE["K"], BASE["r"], BASE["sigma"], BASE["T"], "put")
    assert amer >= euro - 1e-6


def test_american_call_no_dividend_equals_european():
    # Without dividends, early exercise of a call is never optimal.
    amer = solve_pde(**BASE, option="call", american=True).price
    euro = bs_price(BASE["S0"], BASE["K"], BASE["r"], BASE["sigma"], BASE["T"], "call")
    assert abs(amer - euro) / euro < 3e-3


def test_price_decreasing_in_strike_for_call():
    prices = [
        AmericanOption(**dict(BASE, K=k), option="call").price()
        for k in (90, 100, 110)
    ]
    assert prices[0] > prices[1] > prices[2]


def test_put_call_parity_european():
    c = solve_pde(**BASE, option="call", american=False).price
    p = solve_pde(**BASE, option="put", american=False).price
    S0, K, r, T = BASE["S0"], BASE["K"], BASE["r"], BASE["T"]
    lhs = c - p
    rhs = S0 - K * np.exp(-r * T)
    assert abs(lhs - rhs) < 1e-2
